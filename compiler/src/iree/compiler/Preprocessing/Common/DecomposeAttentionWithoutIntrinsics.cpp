// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
// Decomposes `iree_linalg_ext.attention` into QK^T matmul -> softmax -> PV
// matmul *before* dispatch formation, for GPU targets that have no matrix
// (MMA/WMMA) intrinsic for the attention operand types.
//
// Rationale: without intrinsics, the GPU backend lowers the fused online
// attention op with a heuristic tuned for memory-bound decode (one query row
// per workgroup, K2 reduced one element at a time). For prefill / encoder
// attention with many query rows this re-reads K and V once per query row.
// Decomposing at the graph level instead produces ordinary contractions and a
// softmax that the SIMT matmul and reduction pipelines handle well, at the cost
// of materializing the B x M x K2 score tensor in global memory.
//
// Decode-shaped attention (few query rows) is left fused, since that is the
// case the fused heuristic is designed for.
//===----------------------------------------------------------------------===//

#include "iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUAttrs.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "iree/compiler/Dialect/HAL/Analysis/DeviceAnalysis.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/IndexingUtils.h"
#include "iree/compiler/Dialect/Stream/Analysis/Affinity.h"
#include "iree/compiler/Preprocessing/Common/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

#define DEBUG_TYPE "iree-preprocessing-decompose-attention-without-intrinsics"

namespace mlir::iree_compiler::Preprocessing {

#define GEN_PASS_DEF_DECOMPOSEATTENTIONWITHOUTINTRINSICSPASS
#include "iree/compiler/Preprocessing/Common/Passes.h.inc" // IWYU pragma: export

namespace {

/// Returns the single GPU target the op will execute on, or a null attribute
/// if it runs on a non-GPU device, or on several devices with possibly
/// different capabilities.
static IREE::GPU::TargetAttr getUniqueGPUTarget(
    Operation *op,
    ArrayRef<IREE::HAL::ExecutableTargetAttr> executableTargets) {
  if (executableTargets.size() == 1) {
    return getGPUTargetAttr(executableTargets.front().getConfiguration());
  }
  if (executableTargets.empty()) {
    // For lit tests: allow the target to be attached directly to the IR.
    return getGPUTargetAttr(op);
  }
  return {};
}

/// Returns true if `target` has a matrix intrinsic whose A/B operand types
/// match the query/key element types of the attention op.
static bool hasMatchingIntrinsic(IREE::GPU::TargetAttr target, Type qType,
                                 Type kType) {
  IREE::GPU::MMAOpsArrayAttr mmaKinds = target.getWgp().getMma();
  return llvm::any_of(mmaKinds, [&](IREE::GPU::MMAAttr mma) {
    auto [aType, bType, cType] = mma.getABCElementTypes();
    return aType == qType && bType == kType;
  });
}

/// Returns the product of the static query-sequence (M) dimensions, or
/// std::nullopt if any of them is dynamic.
static std::optional<int64_t>
getStaticQueryLength(IREE::LinalgExt::AttentionOp op) {
  SmallVector<int64_t> bounds = op.getStaticLoopRanges();
  FailureOr<IREE::LinalgExt::AttentionOpDetail> detail =
      IREE::LinalgExt::AttentionOpDetail::get(op.getQueryMap(), op.getKeyMap(),
                                              op.getValueMap(),
                                              op.getOutputMap());
  if (failed(detail)) {
    return std::nullopt;
  }
  int64_t m = 1;
  for (int64_t dim : detail->getMDims()) {
    if (ShapedType::isDynamic(bounds[dim])) {
      return std::nullopt;
    }
    m *= bounds[dim];
  }
  return m;
}

struct DecomposeAttentionWithoutIntrinsicsPass
    : impl::DecomposeAttentionWithoutIntrinsicsPassBase<
          DecomposeAttentionWithoutIntrinsicsPass> {
  using Base::Base;
  void runOnOperation() override;
};

} // namespace

void DecomposeAttentionWithoutIntrinsicsPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  IREE::Stream::AffinityAnalysis affinityAnalysis(moduleOp);
  if (failed(affinityAnalysis.run())) {
    return signalPassFailure();
  }
  IREE::HAL::DeviceAnalysis deviceAnalysis(moduleOp);
  if (failed(deviceAnalysis.run())) {
    return signalPassFailure();
  }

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

  SmallVector<IREE::LinalgExt::AttentionOp> candidates;
  moduleOp.walk([&](IREE::LinalgExt::AttentionOp op) {
    // Only decompose ops with tensor semantics (i.e. that produce a result);
    // the decomposition builds tensor-valued linalg ops.
    if (op->getNumResults() == 0) {
      return;
    }

    IREE::GPU::TargetAttr target =
        getUniqueGPUTarget(op, getExecutableTargets(op).getArrayRef());
    if (!target) {
      LDBG() << "skip (no unique GPU target): " << op;
      return;
    }

    Type qType = getElementTypeOrSelf(op.getQuery().getType());
    Type kType = getElementTypeOrSelf(op.getKey().getType());
    if (hasMatchingIntrinsic(target, qType, kType)) {
      LDBG() << "skip (target has a matching MMA intrinsic): " << op;
      return;
    }

    std::optional<int64_t> queryLength = getStaticQueryLength(op);
    if (queryLength && *queryLength < minQueryLength) {
      LDBG() << "skip (decode-shaped, M=" << *queryLength << "): " << op;
      return;
    }
    candidates.push_back(op);
  });

  IRRewriter rewriter(&getContext());
  for (IREE::LinalgExt::AttentionOp op : candidates) {
    rewriter.setInsertionPoint(op);
    FailureOr<SmallVector<Value>> results = op.decomposeOperation(rewriter);
    if (failed(results)) {
      op.emitOpError("failed to decompose attention");
      return signalPassFailure();
    }
    rewriter.replaceOp(op, *results);
  }
  LDBG() << "decomposed " << candidates.size() << " attention op(s)";
}

} // namespace mlir::iree_compiler::Preprocessing
