// RUN: iree-opt --split-input-file --iree-gpu-test-target=sm_80 --pass-pipeline="builtin.module(iree-global-opt-transpose-constant-matmul-rhs)" %s | FileCheck %s
// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(iree-global-opt-transpose-constant-matmul-rhs)" %s | FileCheck %s --check-prefix=NOTARGET

// nn.Linear-style f32 matmul: constant weight stored N x K. sm_80 has no f32
// matrix intrinsic, so the weight is transposed to K x N and the RHS map is
// permuted accordingly.
func.func @linear_f32(%x: tensor<197x768xf32>) -> tensor<197x2304xf32> {
  %w = arith.constant dense<1.0> : tensor<2304x768xf32>
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<197x2304xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<197x2304xf32>) -> tensor<197x2304xf32>
  %r = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                       affine_map<(d0, d1, d2) -> (d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x, %w : tensor<197x768xf32>, tensor<2304x768xf32>) outs(%f : tensor<197x2304xf32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %m = arith.mulf %a, %b : f32
      %s = arith.addf %c, %m : f32
      linalg.yield %s : f32
  } -> tensor<197x2304xf32>
  return %r : tensor<197x2304xf32>
}
// CHECK-DAG:   #[[$RHS:.+]] = affine_map<(d0, d1, d2) -> (d2, d1)>
// CHECK-LABEL: func.func @linear_f32
// CHECK:         %[[W:.+]] = arith.constant dense<1.000000e+00> : tensor<2304x768xf32>
// CHECK:         %[[INIT:.+]] = tensor.empty() : tensor<768x2304xf32>
// CHECK:         %[[WT:.+]] = linalg.transpose ins(%[[W]] : tensor<2304x768xf32>) outs(%[[INIT]] : tensor<768x2304xf32>) permutation = [1, 0]
// CHECK:         linalg.generic
// CHECK-SAME:      #[[$RHS]]
// CHECK-SAME:      ins(%{{.+}}, %[[WT]] : tensor<197x768xf32>, tensor<768x2304xf32>)

// NOTARGET-LABEL: func.func @linear_f32
// NOTARGET-NOT:     linalg.transpose

// -----

// Named linalg.matmul with an explicit transposed-B map.
func.func @matmul_transpose_b(%x: tensor<197x768xf32>) -> tensor<197x768xf32> {
  %w = arith.constant dense<2.0> : tensor<768x768xf32>
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<197x768xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<197x768xf32>) -> tensor<197x768xf32>
  %r = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                                      affine_map<(d0, d1, d2) -> (d1, d2)>,
                                      affine_map<(d0, d1, d2) -> (d0, d1)>]
      ins(%x, %w : tensor<197x768xf32>, tensor<768x768xf32>) outs(%f : tensor<197x768xf32>) -> tensor<197x768xf32>
  return %r : tensor<197x768xf32>
}
// CHECK-LABEL: func.func @matmul_transpose_b
// CHECK:         %[[WT:.+]] = linalg.transpose
// CHECK-SAME:      permutation = [1, 0]
// CHECK:         linalg.matmul
// CHECK-SAME:      ins(%{{.+}}, %[[WT]] :

// -----

// Batched contraction with a transposed constant RHS: batch dims stay first.
func.func @batch_matmul_transpose_b(%x: tensor<4x64x32xf32>) -> tensor<4x64x16xf32> {
  %w = arith.constant dense<1.0> : tensor<4x16x32xf32>
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4x64x16xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<4x64x16xf32>) -> tensor<4x64x16xf32>
  %r = linalg.generic {
      indexing_maps = [affine_map<(b, m, n, k) -> (b, m, k)>,
                       affine_map<(b, m, n, k) -> (b, n, k)>,
                       affine_map<(b, m, n, k) -> (b, m, n)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%x, %w : tensor<4x64x32xf32>, tensor<4x16x32xf32>) outs(%f : tensor<4x64x16xf32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %m = arith.mulf %a, %b : f32
      %s = arith.addf %c, %m : f32
      linalg.yield %s : f32
  } -> tensor<4x64x16xf32>
  return %r : tensor<4x64x16xf32>
}
// CHECK-DAG:   #[[$BRHS:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
// CHECK-LABEL: func.func @batch_matmul_transpose_b
// CHECK:         linalg.transpose ins(%{{.+}} : tensor<4x16x32xf32>) outs(%{{.+}} : tensor<4x32x16xf32>) permutation = [0, 2, 1]
// CHECK:         linalg.generic
// CHECK-SAME:      #[[$BRHS]]

// -----

// Already K x N: unchanged.
func.func @already_k_by_n(%x: tensor<197x768xf32>) -> tensor<197x768xf32> {
  %w = arith.constant dense<1.0> : tensor<768x768xf32>
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<197x768xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<197x768xf32>) -> tensor<197x768xf32>
  %r = linalg.matmul ins(%x, %w : tensor<197x768xf32>, tensor<768x768xf32>) outs(%f : tensor<197x768xf32>) -> tensor<197x768xf32>
  return %r : tensor<197x768xf32>
}
// CHECK-LABEL: func.func @already_k_by_n
// CHECK-NOT:     linalg.transpose
// CHECK:         linalg.matmul

// -----

// Non-constant RHS: transposing it would cost a runtime dispatch, so skip.
func.func @dynamic_rhs(%x: tensor<197x768xf32>, %w: tensor<768x768xf32>) -> tensor<197x768xf32> {
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<197x768xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<197x768xf32>) -> tensor<197x768xf32>
  %r = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                                      affine_map<(d0, d1, d2) -> (d1, d2)>,
                                      affine_map<(d0, d1, d2) -> (d0, d1)>]
      ins(%x, %w : tensor<197x768xf32>, tensor<768x768xf32>) outs(%f : tensor<197x768xf32>) -> tensor<197x768xf32>
  return %r : tensor<197x768xf32>
}
// CHECK-LABEL: func.func @dynamic_rhs
// CHECK-NOT:     linalg.transpose

// -----

// f16 on sm_80: the target has f16 MMA intrinsics, which pick their own
// operand layouts, so leave the contraction alone.
func.func @linear_f16_has_intrinsic(%x: tensor<197x768xf16>) -> tensor<197x768xf32> {
  %w = arith.constant dense<1.0> : tensor<768x768xf16>
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<197x768xf32>
  %f = linalg.fill ins(%zero : f32) outs(%e : tensor<197x768xf32>) -> tensor<197x768xf32>
  %r = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                       affine_map<(d0, d1, d2) -> (d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x, %w : tensor<197x768xf16>, tensor<768x768xf16>) outs(%f : tensor<197x768xf32>) {
    ^bb0(%a: f16, %b: f16, %c: f32):
      %ae = arith.extf %a : f16 to f32
      %be = arith.extf %b : f16 to f32
      %m = arith.mulf %ae, %be : f32
      %s = arith.addf %c, %m : f32
      linalg.yield %s : f32
  } -> tensor<197x768xf32>
  return %r : tensor<197x768xf32>
}
// CHECK-LABEL: func.func @linear_f16_has_intrinsic
// CHECK-NOT:     linalg.transpose
