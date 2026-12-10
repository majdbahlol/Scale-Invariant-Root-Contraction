# Scale-Invariant Phase-Locked Rational Contraction & Branchless SIMD/SIMT Root Kernels

[![Lean 4](https://shields.io)](./UnifiedRootContraction.lean)
[![C++17](https://shields.io)](./unified_root_kernels.hpp)
[![CUDA](https://shields.io)](./unified_root_kernels.hpp)

Official reference implementation, benchmarking suite, and machine-checked Lean 4 proofs accompanying the paper:
> **"Scale-Invariant Phase-Locked Rational Contraction and Branchless SIMD/SIMT Kernels for Polynomial and Transcendental Root-Finding"**

---

## Repository Structure

* `UnifiedRootContraction.lean`: Self-contained Lean 4 (`Mathlib`) formal proofs verifying:
  * Unconditional non-vanishing curvature bound `|b - 3as| >= |a| > 0` for the Bounded Binary Smart-Shift (`s in {0, 1}`).
  * Exact division-free linear seed reduction for depressed cubics (`t^(0) = 10/9 - (1/3)p - (1/9)q`).
  * Central arithmetic symmetry criterion (`2b^3 - 9abc + 27a^2d = 0`).
  * Composite 9th-order contraction bounds (`O(e_0^9)`) and inductive stage guarantees.
* `unified_root_kernels.hpp`: Header-only C++17 / AVX2 / CUDA kernels featuring:
  * `solve_cubic_scalar_fp64`: Overflow-immune (`S in [10^-150, 10^150]`) full-precision solver with structural fast-paths and FMA-polished Horner deflation (`max eps_rel < 10^-15`).
  * `solve_cubic_avx2_4x_fp64`: Branchless 4-wide AVX2 double-precision all-3-roots extractor.
  * `solve_cubic_cuda_all3_branchless`: Strictly branchless CUDA SIMT kernel with predicated inflection guards.
  * `solve_16cubics_octo_montgomery_safe`: Bounded `FP16x2` batch inverter strictly guarded for `|dn_i| <= 3.99` (`3.99^8 = 64,234 < 65,504`).
* `manuscript_final.pdf`: Full peer-review ready manuscript.

---

## Quick Verification & Compilation

### 1. Verify Formal Proofs (Lean 4)
```bash
lake env lean UnifiedRootContraction.lean
```

### 2. Compile CPU AVX2 / Scalar Benchmarks (GCC / Clang)
```bash
g++ -O3 -march=native -mfma -std=c++17 benchmark_cpu.cpp -lquadmath -o benchmark_cpu
./benchmark_cpu
```

### 3. Compile GPU CUDA Kernels (NVIDIA NVCC)
```bash
nvcc -O3 -arch=sm_75 -std=c++17 benchmark_gpu.cu -o benchmark_gpu
./benchmark_gpu
```
