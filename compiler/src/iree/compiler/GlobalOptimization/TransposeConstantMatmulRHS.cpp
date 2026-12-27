// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
// Rewrites contractions whose RHS is a constant expression stored N x K (the
// nn.Linear weight layout, K innermost) to read a K x N copy instead, on GPU
// targets that have no matrix (MMA/WMMA) intrinsic for the operand types.
//
// Without intrinsics, contractions go through the SIMT matmul pipeline, where
// each thread walks K and reads a vector of N from the RHS. With K innermost
// those reads are strided; with N innermost they are contiguous. Measured on
// sm_75 (fp32), a 196x768x768 matmul runs 2.7x faster with a K x N RHS.
//
// The inserted linalg.transpose only consumes constant expressions, so it is
// hoisted and evaluated at compile time by the global expression hoisting /
// const-eval pipeline: the runtime cost is zero. The pass must therefore run
// after transpose propagation (which would otherwise fold the transpose back
// into the contraction's indexing map) and before expression hoisting.
//===----------------------------------------------------------------------===//

#include "iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUAttrs.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "iree/compiler/Dialect/HAL/Analysis/DeviceAnalysis.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Stream/Analysis/Affinity.h"
#include "iree/compiler/Dialect/Util/Analysis/Constant/ConstExpr.h"
#include "iree/compiler/GlobalOptimization/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

#define DEBUG_TYPE "iree-global-opt-transpose-constant-matmul-rhs"

namespace mlir::iree_compiler::GlobalOptimization {

#define GEN_PASS_DEF_TRANSPOSECONSTANTMATMULRHSPASS
#include "iree/compiler/GlobalOptimization/Passes.h.inc"

namespace {

/// Returns the single GPU target `op` executes on, or null if it runs on a
/// non-GPU device or on several devices.
static IREE::GPU::TargetAttr
getUniqueGPUTarget(Operation *op,
                   ArrayRef<IREE::HAL::ExecutableTargetAttr> targets) {
  if (targets.size() == 1) {
    return getGPUTargetAttr(targets.front().getConfiguration());
  }
  if (targets.empty()) {
    // For lit tests: allow the target to be attached directly to the IR.
    return getGPUTargetAttr(op);
  }
  return {};
}

static bool hasMatchingIntrinsic(IREE::GPU::TargetAttr target, Type lhsType,
                                 Type rhsType) {
  return llvm::any_of(target.getWgp().getMma(), [&](IREE::GPU::MMAAttr mma) {
    auto [aType, bType, cType] = mma.getABCElementTypes();
    return aType == lhsType && bType == rhsType;
  });
}

/// Describes how to make the RHS of `op` K-before-N.
struct RHSRewrite {
  linalg::LinalgOp op;
  /// linalg.transpose permutation: newDim[i] = oldDim[permutation[i]].
  SmallVector<int64_t> permutation;
};

/// If the RHS of `op` is a ranked tensor whose results are all plain loop
/// dimensions and some N dimension comes after a K dimension, returns the
/// permutation that orders the RHS as (batch..., K..., N...), preserving the
/// relative order within each group.
static std::optional<SmallVector<int64_t>>
getKBeforeNPermutation(linalg::LinalgOp op) {
  FailureOr<linalg::ContractionDimensions> dims =
      linalg::inferContractionDims(op);
  if (failed(dims) || dims->k.empty() || dims->n.empty()) {
    return std::nullopt;
  }
  OpOperand *rhs = op.getDpsInputOperand(1);
  AffineMap rhsMap = op.getMatchingIndexingMap(rhs);
  if (!rhsMap.isProjectedPermutation(/*allowZeroInResults=*/false)) {
    return std::nullopt;
  }

  SmallVector<int64_t> batch, k, n;
  for (auto [idx, expr] : llvm::enumerate(rhsMap.getResults())) {
    unsigned pos = cast<AffineDimExpr>(expr).getPosition();
    if (llvm::is_contained(dims->batch, pos)) {
      batch.push_back(idx);
    } else if (llvm::is_contained(dims->k, pos)) {
      k.push_back(idx);
    } else if (llvm::is_contained(dims->n, pos)) {
      n.push_back(idx);
    } else {
      return std::nullopt;
    }
  }
  // Already K x N (N innermost): nothing to do.
  if (k.back() < n.front()) {
    return std::nullopt;
  }
  SmallVector<int64_t> permutation = batch;
  llvm::append_range(permutation, k);
  llvm::append_range(permutation, n);
  return permutation;
}

struct TransposeConstantMatmulRHSPass
    : impl::TransposeConstantMatmulRHSPassBase<TransposeConstantMatmulRHSPass> {
  using Base::Base;
  void runOnOperation() override;
};

} // namespace

void TransposeConstantMatmulRHSPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  IREE::Stream::AffinityAnalysis affinityAnalysis(moduleOp);
  if (failed(affinityAnalysis.run())) {
    return signalPassFailure();
  }
  IREE::HAL::DeviceAnalysis deviceAnalysis(moduleOp);
  if (failed(deviceAnalysis.run())) {
    return signalPassFailure();
  }
  // Same analysis that expression hoisting uses: anything it reports as a
  // constant expression will be evaluated at compile time.
  IREE::Util::ConstExprAnalysis constExprAnalysis(moduleOp);

  auto getExecutableTargets = [&](Operation *op) {
    SetVector<IREE::HAL::ExecutableTargetAttr> targets;
    SmallVector<IREE::Stream::AffinityAttr> affinities;
    if (affinityAnalysis.tryInferExecutionAffinity(op, affinities)) {
      for (IREE::Stream::AffinityAttr affinity : affinities) {
        deviceAnalysis.gatherRequiredExecutableTargets(affinity, op, targets);
      }
    }
    return targets;
  };

  SmallVector<RHSRewrite> rewrites;
  moduleOp.walk([&](linalg::LinalgOp op) {
    // Only plain generics and named matmuls whose indexing maps are carried
    // as an attribute we can update.
    if (!isa<linalg::GenericOp, linalg::MatmulOp, linalg::BatchMatmulOp>(op) ||
        !linalg::isaContractionOpInterface(op) ||
        !op.hasPureTensorSemantics() || op.getNumDpsInputs() != 2) {
      return;
    }
    Value rhs = op.getDpsInputOperand(1)->get();
    auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
    if (!rhsType || !rhsType.hasStaticShape() ||
        !constExprAnalysis.isConstExprValue(rhs)) {
      return;
    }

    IREE::GPU::TargetAttr target =
        getUniqueGPUTarget(op, getExecutableTargets(op).getArrayRef());
    if (!target) {
      LDBG() << "skip (no unique GPU target): " << op;
      return;
    }
    Type lhsElemType =
        getElementTypeOrSelf(op.getDpsInputOperand(0)->get().getType());
    if (hasMatchingIntrinsic(target, lhsElemType, rhsType.getElementType())) {
      LDBG() << "skip (target has a matching MMA intrinsic): " << op;
      return;
    }

    std::optional<SmallVector<int64_t>> permutation =
        getKBeforeNPermutation(op);
    if (!permutation) {
      return;
    }
    rewrites.push_back({op, std::move(*permutation)});
  });

  IRRewriter rewriter(&getContext());
  for (RHSRewrite &rw : rewrites) {
    linalg::LinalgOp op = rw.op;
    OpOperand *rhsOperand = op.getDpsInputOperand(1);
    Value rhs = rhsOperand->get();
    auto rhsType = cast<RankedTensorType>(rhs.getType());

    // Materialize the K x N copy right after the constant is defined so it is
    // shared (after CSE) by every consumer and trivially hoistable.
    rewriter.setInsertionPointAfterValue(rhs);
    SmallVector<int64_t> newShape =
        applyPermutation(rhsType.getShape(), rw.permutation);
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), newShape,
                                         rhsType.getElementType());
    Value transposed = linalg::TransposeOp::create(rewriter, op.getLoc(), rhs,
                                                   init, rw.permutation)
                           ->getResult(0);

    // Permute the RHS indexing map results the same way.
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    AffineMap oldRhsMap = maps[rhsOperand->getOperandNumber()];
    SmallVector<AffineExpr> newResults = llvm::map_to_vector(
        rw.permutation, [&](int64_t i) { return oldRhsMap.getResult(i); });
    maps[rhsOperand->getOperandNumber()] =
        AffineMap::get(oldRhsMap.getNumDims(), oldRhsMap.getNumSymbols(),
                       newResults, op.getContext());

    rewriter.modifyOpInPlace(op, [&]() {
      rhsOperand->set(transposed);
      op->setAttr("indexing_maps", rewriter.getAffineMapArrayAttr(maps));
    });
    LDBG() << "rewrote RHS to K-before-N: " << op;
  }
}

} // namespace mlir::iree_compiler::GlobalOptimization
