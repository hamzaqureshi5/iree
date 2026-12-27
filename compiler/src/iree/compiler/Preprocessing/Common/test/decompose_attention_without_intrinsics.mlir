// RUN: iree-opt --split-input-file --iree-gpu-test-target=sm_80 --pass-pipeline="builtin.module(iree-preprocessing-decompose-attention-without-intrinsics)" %s | FileCheck %s --check-prefixes=CHECK,SM80
// RUN: iree-opt --split-input-file --iree-gpu-test-target=sm_75 --pass-pipeline="builtin.module(iree-preprocessing-decompose-attention-without-intrinsics)" %s | FileCheck %s --check-prefixes=CHECK,SM75
// RUN: iree-opt --split-input-file --iree-gpu-test-target=sm_80 --pass-pipeline="builtin.module(iree-preprocessing-decompose-attention-without-intrinsics{min-query-length=256})" %s | FileCheck %s --check-prefix=MINLEN
// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(iree-preprocessing-decompose-attention-without-intrinsics)" %s | FileCheck %s --check-prefix=NOTARGET

// f32 prefill attention: no target has an f32 matrix intrinsic, so it is
// decomposed into QK^T contraction -> softmax -> PV contraction.
func.func @prefill_f32(%q: tensor<12x197x64xf32>, %k: tensor<12x197x64xf32>, %v: tensor<12x197x64xf32>, %scale: f32) -> tensor<12x197x64xf32> {
  %empty = tensor.empty() : tensor<12x197x64xf32>
  %0 = iree_linalg_ext.attention <
    indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
                     affine_map<(d0, d1, d2, d3, d4) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]>
    ins(%q, %k, %v, %scale : tensor<12x197x64xf32>, tensor<12x197x64xf32>, tensor<12x197x64xf32>, f32)
    outs(%empty : tensor<12x197x64xf32>) {
    ^bb0(%score: f32):
      iree_linalg_ext.yield %score : f32
  } -> tensor<12x197x64xf32>
  return %0 : tensor<12x197x64xf32>
}
// CHECK-LABEL: func.func @prefill_f32
// CHECK-SAME:    %[[Q:[a-zA-Z0-9]+]]: tensor<12x197x64xf32>, %[[K:[a-zA-Z0-9]+]]: tensor<12x197x64xf32>, %[[V:[a-zA-Z0-9]+]]: tensor<12x197x64xf32>
// CHECK-NOT:     iree_linalg_ext.attention
// CHECK:         %[[S:.+]] = linalg.batch_matmul
// CHECK-SAME:      %[[K]]
// CHECK-SAME:      -> tensor<12x197x197xf32>
// CHECK:         arith.maximumf
// CHECK:         math.exp2
// CHECK:         arith.addf
// CHECK:         %[[P:.+]] = linalg.generic
// CHECK:           arith.divf
// CHECK:         %[[O:.+]] = linalg.batch_matmul ins(%[[P]], %[[V]] : tensor<12x197x197xf32>, tensor<12x197x64xf32>)
// CHECK-NOT:     iree_linalg_ext.attention
// CHECK:         return %[[O]]

// MINLEN-LABEL: func.func @prefill_f32
// MINLEN:         iree_linalg_ext.attention

// NOTARGET-LABEL: func.func @prefill_f32
// NOTARGET:         iree_linalg_ext.attention

// -----

// Decode-shaped attention (single query row) stays fused.
func.func @decode_f32(%q: tensor<12x1x64xf32>, %k: tensor<12x2048x64xf32>, %v: tensor<12x2048x64xf32>, %scale: f32) -> tensor<12x1x64xf32> {
  %empty = tensor.empty() : tensor<12x1x64xf32>
  %0 = iree_linalg_ext.attention <
    indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
                     affine_map<(d0, d1, d2, d3, d4) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]>
    ins(%q, %k, %v, %scale : tensor<12x1x64xf32>, tensor<12x2048x64xf32>, tensor<12x2048x64xf32>, f32)
    outs(%empty : tensor<12x1x64xf32>) {
    ^bb0(%score: f32):
      iree_linalg_ext.yield %score : f32
  } -> tensor<12x1x64xf32>
  return %0 : tensor<12x1x64xf32>
}
// CHECK-LABEL: func.func @decode_f32
// CHECK:         iree_linalg_ext.attention

// -----

// f16 attention: sm_80 has f16 MMA intrinsics, so it stays fused there.
// sm_75 only lists WMMA intrinsics, which also accept f16, so it stays fused
// as well.
func.func @prefill_f16(%q: tensor<12x197x64xf16>, %k: tensor<12x197x64xf16>, %v: tensor<12x197x64xf16>, %scale: f16) -> tensor<12x197x64xf16> {
  %empty = tensor.empty() : tensor<12x197x64xf16>
  %0 = iree_linalg_ext.attention <
    indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
                     affine_map<(d0, d1, d2, d3, d4) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]>
    ins(%q, %k, %v, %scale : tensor<12x197x64xf16>, tensor<12x197x64xf16>, tensor<12x197x64xf16>, f16)
    outs(%empty : tensor<12x197x64xf16>) {
    ^bb0(%score: f32):
      iree_linalg_ext.yield %score : f32
  } -> tensor<12x197x64xf16>
  return %0 : tensor<12x197x64xf16>
}
// SM80-LABEL: func.func @prefill_f16
// SM80:         iree_linalg_ext.attention
// SM75-LABEL: func.func @prefill_f16
// SM75:         iree_linalg_ext.attention
