# 0005: RFP model storage, Krylov-free MixedPrecision fallback, backward-compatible RFP persistence, and `< 0.55 ULP` SIMD `KernelExp::Accurate`

- Status: Accepted
- Date: 2026-12-06
- Issue: #161
- Amends: [0004-external-blas-and-fmath.md](0004-external-blas-and-fmath.md)

## Context

Three structural bottlenecks remained in `cxxgpr` after introducing external/BuiltIn dense BLAS-3 (`ADR 0004`) and the internal Rectangular Full Packed (RFP) linear-algebra foundation (`REL-16`):

1. **Duplicate $n^2$ storage in models and training workspaces**: Holding `k_matrix`, `w_matrix`, `exp_buf`, and fitted/loaded `l_factor` in dense $n \times n$ column-major buffers wastes nearly half of the dominant $O(n^2)$ memory footprint, increases L3 cache and TLB pressure during training, and forces `save_with_factor` / `mmap` checkpoints to carry zeros above the lower triangle of $L$.
2. **Ill-conditioned `MixedPrecision` slowdown under shifted `float` preconditioners + FGMRES-IR (Issue `#156`)**: When Gram matrices are ill-conditioned ($\kappa(B) \gtrsim 10^5$), unshifted `float` Cholesky fails or stationary iterative refinement contracts too slowly. Escalating to shifted `float` preconditioners and restarted double-precision FGMRES-IR (`max_krylov_iterations = 100`) performs up to 100 exact $O(n^2)$ `double` kernel matvecs, making ill-conditioned `MixedPrecision` fits slower than factoring directly in `DoublePrecision` while retaining extra preconditioner state (`preconditioner_shift`, `used_krylov`) in the public API.
3. **Scalar `KernelExp::Accurate` in built-in kernels**: `KernelExp::Accurate` (`DES-12`) calls scalar `std::exp` inside built-in radial kernels (`RBF`, `Matérn`, `Periodic`, `RQ`), preventing SIMD vectorization under the default configuration and widening the gap between `Accurate` and `FastApprox`.

## Decision

1. **Public `RfpRef<T>` / `RfpMut<T>` views and normal lower RFP model/workspace storage (`DES-01`, `DES-03`, `DES-13`, `DES-15`, `DES-16`, `DES-17`, `DES-21`)**:
   - Introduce `RfpRef<T>` and `RfpMut<T>` in `include/cxxgpr/core/views.hpp` alongside `MatrixRef<T>` and `MatrixMut<T>`, exposing non-owning views over normal lower Rectangular Full Packed storage (`TRANSR='N'`, `UPLO='L'`, length $n(n+1)/2$) with checked `from_span` factories (`EmptyInput`, `SizeOverflow`, `LengthMismatch`), `order()`, `size()`, `is_empty()`, `data()`, `as_span()`, `operator()(row, col)` ($row \ge col$), `at_symmetric(row, col)`, and `RfpRef<T>::unpack_lower(MatrixMut<T>)`. Internal `src/linalg/rfp.hpp` uses `cxxgpr::RfpRef<T>` / `cxxgpr::RfpMut<T>` directly.
   - `FittedGpr::l_factor()` and `FittedDistanceGpr::l_factor()` return `RfpRef<Storage>`, preserving $O(1)$ zero-copy element access (`l_factor()(row, col)`), direct packed span access (`as_span()`) for persistence and LAPACK interop, and halved factor storage.
   - Store `WorkspaceCore::k_matrix`, `WorkspaceCore::exp_buf`, and `FitBuffers::w_matrix` in `n(n+1)/2` normal lower RFP scalars (`k_mut()`/`k_ref()`, `w_mut()`/`w_ref()`, and `exp_mut()`/`exp_ref()` return `RfpMut<Storage>` / `RfpRef<Storage>`). `WorkspaceCore::kernel_scratch` (lazy-allocated) remains dense $n \times n$ (`MatrixMut<Storage>`) for `CustomKernel` (`DES-08`) leaf boundaries and analytical `Hessian` (`DES-14`), and `HessianScratch` keeps dense $n \times n$ storage for non-symmetric $S_i = L^{-1} A_i L^{-\top}$ intermediates while solving against `RfpRef<Storage>` $L$.
   - Update `include/cxxgpr/workspace/inference.hpp` low-level functions (`predict_into`, `predict`, `predict_covariance`, `sample`, `loo_predict_into`, `loo_predict`) to take `RfpRef<typename P::Storage> l_factor` directly, and add direct RFP overloads on `CompiledKernel<T>` and `CompiledDistanceKernel<T>` (`RfpMut<T>` for symmetric Gram evaluation, `RfpRef<T>` for `weighted_grads`) so the MLL+gradient loop uses zero dense $n \times n$ allocations for built-in kernels while keeping dense `MatrixMut<T>` / `MatrixRef<T>` overloads for `CustomKernel` (`DES-08`) and `Hessian` (`DES-14`).

2. **Krylov-free `MixedPrecision` with direct `double` RFP Cholesky fallback (`REQ-07`, `DES-04`, `DES-05`, `DES-21`)**:
   - Remove shifted `float` preconditioning and restarted double-precision FGMRES-IR, along with their `0.5.0` public API symbols (`max_krylov_iterations`, `krylov_restart_dim`, `RefinementSummary::preconditioner_shift`, `RefinementSummary::used_krylov`).
   - Add `RefinementStatus::FloatFactorFailed` (`used_fallback() == true`). When unshifted `float` RFP Cholesky fails, `ReevaluateKernel` skips shifted/Krylov heuristics and records `FloatFactorFailed` (`iterations = 0`) when handing directly to `double` RFP Cholesky fallback at $j = 0$ before `JitterPolicy` advances $j > 0$.
   - When unshifted `float` RFP Cholesky succeeds, stationary iterative refinement runs up to `max_refinement_corrections = 10` steps using infinity-norm scaled `float` RFP triangular solves. Under `ReevaluateKernel`, slow contraction (`r_inf / prev_r_inf > 0.25`) or stagnation immediately triggers `RefinementStatus::Stagnated` and jumps directly to `double` RFP Cholesky factorization of $B_{\text{f64}} = K_{\text{f64}}(X) + (\sigma_n^2 + j)I$ in `n(n+1)/2` `double` scalars (half the footprint of dense `double`, equal to dense `float` and $4\times$ smaller than prior dual dense fallback), solves $\alpha$, and refreshes `l_f32` RFP from `L_f64` RFP.
   - `PromoteStorage` preserves its `DES-04` float jitter retry ladder and $\max(10 n \varepsilon_{64},\, 10 \varepsilon_{32})$ post-convergence acceptance rule, falling back to direct `double` RFP Cholesky without increasing $j$ when rejected, stagnating, or exhausting `max_refinement_corrections`.
   - Preserve column-blocked `double` posterior mean $\mu_* = K_{*,\text{f64}}^\top \alpha$ accumulation for `MixedPrecision<ReevaluateKernel>` inference without materializing an $n \times m$ `double` cross matrix.

3. **Backward-compatible `factor_layout: "rfp"` persistence (`FMT-03`, `FMT-04`, `FMT-05`, `FMT-07`, `FMT-08`)**:
   - Keep `FORMAT_VERSION = 1` and add an optional top-level `config.json` key `factor_layout` (`"dense"` or `"rfp"`, defaulting to `"dense"` when omitted on load; invalid type or value fails with `PersistFailed(Config)`).
   - `save_with_factor` writes `"factor_layout": "rfp"` alongside the 1D tensor `l` of shape `[n(n+1)/2]` in normal lower RFP order; `save` (`has_factor == false`) omits `factor_layout` (if present externally, `load` validates `"dense"`/`"rfp"` and ignores it when `has_factor == false`).
   - On load with `has_factor == true`, `"rfp"` reads the 1D `[n(n+1)/2]` tensor `l`, memory-mapping `F64` `DoublePrecision` factors directly (`has_mmap_factor() == true`, 8-byte aligned) and copying `F32` factors; legacy `"dense"` (or omitted `factor_layout`) validates the 2D `[n, n]` column-major lower-triangular `l` and packs it into owned RFP memory (`has_mmap_factor() == false`, `has_factor() == true`).

4. **`< 0.55 ULP` SIMD `KernelExp::Accurate` (`DES-12`)**:
   - Implement `KernelExp::Accurate` inside built-in kernels via self-contained SIMD range-reduced minimax/table-assisted evaluation (AVX-512 / AVX2+FMA / SSE2) guaranteed within `< 0.55 ULP` across the normal floating-point domain for both `double` and `float`, with exact IEEE-754 handling of `0`, `-0`, subnormals, underflow, overflow, and `NaN`, and bitwise invariance across SIMD register widths and OpenMP thread counts. `KernelExp::FastApprox` remains at `1–2 ULP`, and `std::exp` remains unchanged for log-parameter transforms and `Custom` leaves.

## Consequences

- Symmetric $O(n^2)$ model and training buffers drop from $n^2$ to $n(n+1)/2$ scalars (~50% memory savings across `k_matrix`, `w_matrix`, `exp_buf`, `l_factor`, and direct `double` RFP fallback).
- Ill-conditioned `MixedPrecision` training avoids up to 100 $O(n^2)$ exact `double` Krylov matvecs by falling back directly to `double` RFP Cholesky.
- Pre-`0.5.0` dense `FORMAT_VERSION = 1` checkpoints remain readable via legacy `"dense"`-to-RFP packing while `0.5.0` `save_with_factor` checkpoints retain zero-copy `mmap` for `DoublePrecision`.
- The public view and refinement surface (`RfpRef`/`RfpMut`, `FittedGpr::l_factor()`, `FittedDistanceGpr::l_factor()`, `workspace/inference.hpp`, `RefinementStatus::FloatFactorFailed`, and removal of Krylov fields/constants) is updated cleanly in `0.5.0` while keeping Eigen, JSON, and OpenMP isolated from `include/cxxgpr/`.
- Default `KernelExp::Accurate` benefits from SIMD vectorization across built-in radial kernels without sacrificing sub-ULP numerical accuracy.
