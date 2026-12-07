# cxxgpr design specification (Exact GPR)

This specification is the canonical source of the requirements (`REQ-01` to `REQ-12`) and design decisions (`DES-01` to `DES-21`) for the **Exact GPR** model implemented by the C++23 static library `cxxgpr`. The details of the persistence format are defined in [docs/internal/persist-format.md](persist-format.md), and the dependency boundaries between modules in [docs/internal/architecture.md](architecture.md).

---

## 1. Product requirements (REQ-01 to REQ-12)

| ID | Title | Requirement |
|---|---|---|
| REQ-01 | Exact GPR scope | Port `Gpr` / `FittedGpr`, the supplied-distance models `DistanceGpr` / `FittedDistanceGpr` (DES-21, [ADR 0003](adr/0003-supplied-distance-models.md)), all 10 built-in kernel leaves, `+`/`*` composition, `Custom` leaves, supplied squared distances `DistanceKernel`, preprocessing transforms, `Double`/`Single`/`MixedPrecision`, `KernelExp`, the 5 optimizers, and `persist` completely. `Sgpr`/`Svgp`/`OnlineGpr` and inducing-point coordinate derivatives are out of scope |
| REQ-02 | C++23 non-throwing, value-returning API | Do not throw exceptions across the API boundary; return `[[nodiscard]] std::expected<T, GprError>`. `Gpr::fit(...)` and `Gpr::factor(...)` are `const` members and, on failure, leave `*this` and output arguments unchanged |
| REQ-03 | Column-major input and input validation order | Matrix input is column-major `std::span<const double>` (`x`, `n_rows`, `n_cols`). Empty input, dimension overflow, array length mismatch, dimension mismatch, non-finite values (`NaN`/`±∞`), and insufficient data are detected in a deterministic order and returned as `GprError` |
| REQ-04 | Kernel system and composition | Provide the 10 built-in kernel leaves (Isotropic/ARD variants of RBF, Matérn, and RQ; Periodic; Constant; Linear; White), `+`/`*` flattening composition, `Custom` leaves (`KernelTerm<T>`), and depth-first left-to-right $\theta$ binding |
| REQ-05 | Supplied squared distances | Provide `ScalarDistance` / `ArdDistance` / `DistanceKernel<DistanceOnly | WithPoints>` with `tidy(rel_tol)`, strict validation, and slot-misuse detection. Must be neither slower than nor allocate more than a `Cached` coordinate model under the same conditions. Models trained on supplied distances (`DistanceGpr` / `FittedDistanceGpr`, DES-21) are part of this requirement |
| REQ-06 | Separation of noise and Jitter | Separate the log observation noise $\theta_{\text{noise}} = \log(\sigma_n^2)$ from the numerical-stabilization `JitterPolicy` (`Fixed`/`Adaptive`). The first attempt always uses $j=0$, retries happen only on failure, and the adopted `factor_jitter` is retained and saved |
| REQ-07 | Three precision policies and IR | Provide `DoublePrecision`, `SinglePrecision`, and `MixedPrecision<PromoteStorage | ReevaluateKernel>`. `MixedPrecision` refines $\alpha$ by `f64`-residual stationary iterative refinement on an `f32` RFP Cholesky factor and falls back directly to an `f64` RFP Cholesky solve (`n(n+1)/2` storage, without Krylov/FGMRES-IR) on factor failure or slow contraction / non-convergence |
| REQ-08 | MLL, derivatives, LOO | Implement the negative marginal log likelihood (MLL), the single-pass analytic gradient, the analytic Hessian, and Leave-One-Out inference of GPML §5.4.2 according to the exact formulas |
| REQ-09 | In-house optimizers | Without relying on external solvers, implement `Lbfgs` (Moré–Thuente), `NelderMead`, `TrustRegion` (Steihaug–Toint CG), `FastSimulatedAnnealing` (Cauchy/Metropolis/Ingber + incremental evaluation), `Fixed`, the logit interval transform, and deterministic restarts |
| REQ-10 | Preprocessing pipeline | Provide `Identity`, `Standardize`, `MinMax`, `Pipeline`, `ColumnwiseInput`, `TargetPipeline`, and custom transforms, and map the predictive mean, variance, and covariance back to the original scale with a closed-form affine inverse transform |
| REQ-11 | Zero allocation, deterministic parallelism, boundaries | The hot paths (MLL+grad, and `predict_into` after warm-up) perform zero new allocations. OpenMP parallelism keeps bitwise agreement independent of the thread count. Eigen, `nlohmann/json`, and OpenMP are not exposed in `include/cxxgpr/` |
| REQ-12 | Persistence, random numbers, independent verification | Provide `config.json` + `model.safetensors` saving, `mmap` loading, and `PersistRegistry`; perform deterministic sampling with `Xoshiro256++`; and compare numerically against analytic solutions and frozen reference-implementation output |

---

## 2. Architecture and type contracts (DES-01 to DES-02)

### DES-01 Type design, construction contracts, and the public boundary

The public namespace is `cxxgpr`, with `cxxgpr::kernel`, `cxxgpr::transform`, and `cxxgpr::persist` beneath it (detailed types live in `cxxgpr::detail`). Public headers are placed in `include/cxxgpr/<module>/` and never `#include` `<Eigen/...>`, `<nlohmann/...>`, or `<omp.h>` ([architecture.md](architecture.md)).

1. **Separation of construction and validation**:
   - Types whose validation cannot fail (default-valued configurations such as `Gpr`, `Lbfgs`, `NelderMead`, `TrustRegion`, `FastSimulatedAnnealing`, `Fixed`, `IdentityInput`, `StandardizeInput`, `MinMaxInput`, and non-empty default settings) are built with ordinary constructors.
   - Types that can fail on input ranges or constraints (`RbfKernel`, `RbfArdKernel`, `MaternKernel`, `MaternArdKernel`, `PeriodicKernel`, `RationalQuadraticKernel`, `RationalQuadraticArdKernel`, `ConstantKernel`, `LinearKernel`, `WhiteKernel`, `GaussianLikelihood`, `Interval`, `JitterPolicy::fixed/adaptive`, `MinMaxInput::create(lo, hi)`, etc.) make the constructor private and expose only a `[[nodiscard]] static std::expected<T, GprError> create(...)` factory.
2. **Separate types for unfitted and fitted**:
   - The unfitted trainer `Gpr<O, P, K>` has no `predict`, `loo_predict`, or `save`.
   - Both `fit(...)` and `factor(...)` (for `O = Fixed`, or the fixed-factorization factory) are **`const` member functions** returning `[[nodiscard]] std::expected<FittedGpr<O, P, K>, GprError>`. On failure, `*this` is never modified.
   - Preprocessing likewise separates types into `UnfittedInputTransform` / `FittedInputTransform` and `UnfittedTargetTransform` / `FittedTargetTransform`. An unfitted `apply` / `transform` cannot be called, by type.
3. **Extensible and closed enumerations**:
   - Code that exhaustively handles the error classification of `GprError` or extension tags that may grow in the future is expected to have a default branch for unknown values, whereas `Triangle` (`Lower`, `Upper`, `Full`), `MaternNu` (`Nu1_2`, `Nu3_2`, `Nu5_2`), `VarianceKind` (`Latent`, `Observation`), and `CholeskyBuffer` (`Retain`, `Reuse`) are closed enumerations.
4. **Matrix and RFP views (`MatrixRef<T>` / `MatrixMut<T>` and `RfpRef<T>` / `RfpMut<T>`)**:
   - The views are non-owning and store a pointer, `rows`, `cols`, and `col_stride`, but not the length of the buffer. Their constructors are the default constructor (null pointer, zero extents), `(data, rows, cols, col_stride)`, and `(data, rows, cols)` with `col_stride == rows`. These constructors take a pointer (`const T*` / `T*`), are `noexcept`, and perform no validation: the caller guarantees that the pointer addresses $(\text{cols} - 1) \cdot \text{col\_stride} + \text{rows}$ elements when both extents are non-zero, and the Doxygen of each constructor states this as a precondition.
   - A view over a `std::span` is built only through the checked factories `[[nodiscard]] static std::expected<MatrixRef<T>, GprError> MatrixRef<T>::from_span(std::span<const T> data, std::size_t rows, std::size_t cols)` and `[[nodiscard]] static std::expected<MatrixMut<T>, GprError> MatrixMut<T>::from_span(std::span<T> data, std::size_t rows, std::size_t cols)`. On success they return a tightly packed view (`col_stride == rows`) whose `data()` is `data.data()`. They check, in the DES-02 validation order, `EmptyInput` (`data.empty()`, `rows == 0`, or `cols == 0`; an empty span is rejected even when its pointer is non-null), then `SizeOverflow` (`rows * cols` overflows `std::size_t`), then `LengthMismatch` (`data.size() != rows * cols`; a longer span is rejected as well as a shorter one). They do not inspect element values, so `NonFiniteInput` is left to the entry point that consumes the view. They do not allocate on success.
   - There is no constructor taking `(std::span, rows, cols)`. Such a constructor would discard `data.size()` and build views that read or write past the end of a short span, which REQ-03 and the principle of unrepresentable invalid states forbid. The factories are the only way to build a view from a span. The shape check they apply is the same routine as the one behind `validate_matrix`, so the order of these three checks is implemented in one place.
   - `RfpRef<T>` and `RfpMut<T>` (`include/cxxgpr/core/views.hpp`) provide matching non-owning views over normal lower Rectangular Full Packed storage (`TRANSR='N'`, `UPLO='L'`, length $n(n+1)/2$), exposing checked `from_span(span, order)` factories (`EmptyInput` / `SizeOverflow` / `LengthMismatch`), `order()`, `size()`, `is_empty()`, `data()`, `as_span()`, `operator()(row, col)` ($row \ge col$), `at_symmetric(row, col)`, and `RfpRef<T>::unpack_lower(MatrixMut<T>)`.

### DES-02 Error type `GprError` and the input validation contract

There is no `NotFitted`. All failures of numerical computation, input, and persistence are returned as the value type `GprError`.

| Error code (`GprErrorCode`) | Main conditions and attached information |
|---|---|
| `EmptyInput` | $n = 0$ or $d = 0$ (except for `DistanceOnly`), or an empty length-scale array |
| `SizeOverflow` | A size product such as `n_rows * n_cols` or $n(n+1)/2$ exceeds the `std::size_t` limit |
| `LengthMismatch` | `x.size() != n_rows * n_cols`, `y.size() != n_rows`, `out.size() != p`, etc. |
| `DimensionMismatch` | Mismatch of the number of features $d$ in prediction, query, or transform application |
| `IndexOutOfRange` | Parameter index `i >= p`, or a coordinate not designated changed in an incremental update |
| `InsufficientData` | $n$ is below the minimum number of points of the kernel / model (in principle $n \ge 1$ for Exact GPR, including special requirements such as LOO) |
| `NonFiniteInput` | `NaN` / `±∞` in `x`, `y`, the parameters $\theta$, or configured floating-point values |
| `NonFiniteKernelValue` | A kernel evaluation, or a quantity derived from it (the marginal likelihood, a latent predictive variance before its clamp at $0$, a LOO reciprocal/mean/variance, an inverse-scaled moment), became non-finite |
| `InvalidHyperparameter` | Domain violation of $\ell, \sigma^2, \alpha, p$, etc. (non-positive, non-finite, or outside the interval) |
| `InvalidNoiseVariance` | $\sigma_n^2 \le 0$ or non-finite in `GaussianLikelihood` |
| `InvalidInterval` | `Interval` lower bound $\ge$ upper bound, non-positive (for positive intervals), or non-finite |
| `InvalidConfig` | Invalid optimizer settings, Jitter settings, `tidy` tolerance, or `ColumnwiseInput` configuration |
| `InvalidDistance` | Supplied squared distance that is non-finite, negative, has a non-zero diagonal, or violates symmetry (`slot`, `dim`, `pair`, `reason`) |
| `DistanceSlot` | Missing, duplicate, or unknown slot (`SlotErrorKind`, `slot`) |
| `UnsupportedKernelOperation` | Passing a supply meant for another kernel, performing a coordinate operation on a `DistanceOnly` kernel, etc. |
| `CholeskyFailed` | Cholesky factorization failure (the last `jitter` tried, `matrix_size`, `CholeskyStage::{Fit, Predict}`) |
| `NonPositiveDefiniteMatrix` | Failure for a matrix that is not positive definite |
| `OptimizationNotConverged` | A user-defined optimizer gave up (elapsed `iterations`). The built-in optimizers never return it: non-convergence is reported as success with `OptimizerResult::converged == false` (DES-19) |
| `WorkspaceTooSmall` | Insufficient external or pre-allocated buffer |
| `PersistFailed` | Persistence errors: I/O, JSON configuration, tensor validation, wrong model, unregistered ID, etc. (`PersistErrorKind`) |
| `UnsupportedPersistVersion` | `format_version != 1` (`found`, `supported`) |

**Principle of validation order**: when several validation violations hold at the same time, the first `GprError` that applies in the following strict total order is returned.
`EmptyInput` ($n = 0$, $d = 0$ for coordinate models, empty slices and arrays) → `SizeOverflow` (`std::size_t` multiplication overflow in `n_rows * n_cols`, $n(n+1)/2$, etc.) → `LengthMismatch` (`x.size() != n_rows * n_cols`, `y.size() != n_rows`, output slice length mismatch) → `DimensionMismatch` (mismatch between the feature dimension $d$ expected by the fitted model, preprocessing transform, or ARD kernel and the number of input columns `n_cols`) → `NonFiniteInput` (`NaN` / `±∞` in `x`, `y`, $\theta$, etc.) → `InsufficientData` (fewer samples than the processing requires). IEEE 754 subnormal numbers are processed as valid finite values, and MXCSR / FPCR are not manipulated.

---

## 3. Linear algebra, noise, Jitter, and precision (DES-03 to DES-05)

### DES-03 Linear algebra backend (BuiltIn SIMD / OpenBLAS / oneMKL + OpenMP)

Internal linear algebra supports selectable backends via `CXXGPR_BLAS_BACKEND=AUTO|OpenBLAS|MKL|BuiltIn` (default `AUTO`: `BuiltIn` cache-packed SIMD+OpenMP on Windows MSVC to avoid MSVC generic-C OpenBLAS kernels and thread contention; OpenBLAS 0.3.34 on Linux/MinGW, falling back to Intel oneMKL then `BuiltIn`), while retaining Eigen 5.0.1 pinned by vcpkg (`EIGEN_MPL2_ONLY` + `EIGEN_DONT_PARALLELIZE`) for small panel factorizations and auxiliary transforms ([ADR 0004](adr/0004-external-blas-and-fmath.md)).

- **Storage order**: public matrices (`X`, `CustomKernel` operands/outputs, and non-symmetric `HessianScratch` intermediates $S_i = L^{-1} A_i L^{-\top}$) are column-major (`Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>`), whereas symmetric model and workspace storage (`k_matrix`, `w_matrix`, `exp_buf`, and fitted/loaded `l_factor`) uses normal lower Rectangular Full Packed layout (`TRANSR='N'`, `UPLO='L'`, length $n(n+1)/2$; [ADR 0005](adr/0005-rfp-storage-and-krylov-free-mixed.md)).
- **Cholesky factorization, triangular solve, and inverse gram $W$**: both dense (`uplo = Lower`, strictly upper triangle untouched) and RFP (`TRANSR='N'`, `UPLO='L'`, length $n(n+1)/2$) paths allocate zero heap memory. With MKL, `LAPACKE_?pftrf`, `LAPACKE_?pftri`, and `cblas_?tfsm` operate directly on RFP arrays (`LAPACKE_?potrf`/`LAPACKE_?potri` for dense paths); with OpenBLAS (CBLAS-only), split-block BLAS-3 combines packed triangular solves/multiplications and `cblas_?trsm`/`cblas_?syrk`/`cblas_?gemm` ($\frac{2}{3} n^3$ FLOPs); with `BuiltIn`, single-parallel-region SIMD+OpenMP blocked Cholesky and 2-stage inversion+contraction (`W = alpha * alpha^T - A^{-1}`) preserve bitwise thread-count invariance.
- **Header isolation & allocation detection**: `<cblas.h>` and `<mkl.h>` remain strictly inside `src/linalg/blas_backend.cpp` (plus version metadata in `src/core/build_info.cpp`). `EIGEN_RUNTIME_NO_MALLOC` is combined with global `operator new` auditing in `NoAllocationScope` to enforce zero hot-path allocations.
- **Floating-point and SIMD policy**: MSVC `/fp:precise` and GCC/Clang `-fno-fast-math` are imposed, keeping IEEE 754 `NaN`/`Inf` checks valid while allowing vectorized kernels under `CXXGPR_X86_ISA` (default `AVX2`; `AVX512` / `AVX2` / `SSE2`).

### DES-04 Observation noise `GaussianLikelihood` and `JitterPolicy`

The observation noise $\sigma_n^2$ and the numerical regularization jitter $j$ are cleanly separated.

- **`GaussianLikelihood`**: a concrete class holding the log-space $\theta_{\text{noise}} = \log(\sigma_n^2)$ over an `Interval` (default `(1e-5, 1e5)`). Since $\sigma_n^2 = \exp(\theta_{\text{noise}})$, $\partial K / \partial \theta_{\text{noise}} = \sigma_n^2 I$.
- **`JitterPolicy`**: takes `Fixed` (default: $j = 0.0$; on failure, one retry, or immediate termination when $j=0$) and `Adaptive(initial, multiplier, max_retries, max_jitter)`.
- **Retry algorithm**:
  1. Always try the lower-triangular RFP Cholesky factorization of $A = K + \sigma_n^2 I$ with $j = 0$ first. For `MixedPrecision<ReevaluateKernel>`, if the unshifted `float` RFP factorization fails at $j = 0$ (`RefinementStatus::FloatFactorFailed`) or stationary IR contracts too slowly, fall back directly to the `double` RFP Cholesky factorization of the unjittered system ($j = 0$, DES-05) before `JitterPolicy` advances $j > 0$. Equation jitter $j > 0$ is attempted only if the true `double` system $(A + (\sigma_n^2 + j)I)$ itself fails Cholesky.
  2. On success, set `factor_jitter = 0.0`.
  3. Only on failure, follow the `JitterPolicy`: `Fixed(j)` retries exactly once when $j > 0$, and `Adaptive` retries the factorization of $(A + jI)$ starting from `initial`, multiplying by `multiplier` each time, within `max_retries` attempts and while $j \le \text{max\_jitter}$.
  4. The final successful $j$ is recorded and persisted as `factor_jitter`, and the subsequent solve for $\alpha$ and the `MixedPrecision` iterative refinement are consistently performed on the same system $(A + jI)$ (no iterative refinement back to $A$ is performed for a jittered factor).

### DES-05 Precision policies and mixed-precision iterative refinement (IR)

```cpp
struct PromoteStorage {};    // residual r = y_f64 - cast_f64(A_f32) * alpha
struct ReevaluateKernel {};  // residual r = y_f64 - kernel_f64(X) * alpha (blocked O(n) buffer)

struct DoublePrecision { using Storage = double; using Refine = double; };
struct SinglePrecision { using Storage = float;  using Refine = float;  };
template <typename ResidualFormula = PromoteStorage>
struct MixedPrecision  { using Storage = float;  using Refine = double; using Residual = ResidualFormula; };
```

- **`DoublePrecision`**: storage, arithmetic, and inference are all `double` (the default).
- **`SinglePrecision`**: storage, arithmetic, and inference are all `float`. No iterative refinement.
- **`MixedPrecision<R>`**: `K + σn²I + jI` is factorized and stored as a normal lower RFP factor in `float` ($u_f \approx 1.19 \times 10^{-7}$), and only the prediction weights $\alpha$ are iteratively refined with `double` residuals. The MLL and analytic gradient during the training loop use the `float` RFP factor as is.
- **Notation**: $B = A + (\sigma_n^2 + j)I$ (the training-system matrix including the adopted jitter $j \ge 0$), $w_k = \alpha^{(k)} \in \mathbb{R}^n$ (the approximate weights at iteration $k$), $b = y \in \mathbb{R}^n$ (the transformed target vector), $r_k = b - B w_k$ (the residual vector evaluated in `double`). $\|\cdot\|_\infty$ is the maximum-absolute-value norm for vectors ($\|v\|_\infty = \max_i |v_i|$) and the maximum absolute row-sum norm for matrices ($\|B\|_\infty = \max_i \sum_j |B_{ij}|$). $\varepsilon_{64} = 2^{-52} \approx 2.220446049250313 \times 10^{-16}$ (`std::numeric_limits<double>::epsilon()`), and the stopping threshold is $\text{tol} = 10 \cdot n \cdot \varepsilon_{64}$.
- **Iterative-refinement parameters and the Krylov-free RFP fallback contract** (`0.5.0`, [ADR 0005](adr/0005-rfp-storage-and-krylov-free-mixed.md)):
  - Maximum number of stationary correction iterations: `10` (`max_refinement_corrections = 10`)
  - Convergence condition: the denominator $\|B\|_\infty \|w_k\|_\infty + \|b\|_\infty > 0$ and $\|r_k\|_\infty / (\|B\|_\infty \|w_k\|_\infty + \|b\|_\infty) < 10 \cdot n \cdot \varepsilon_{64}$
  - Stagnation cutoff: for generic `RefineSystem` / `PromoteStorage`, the residual-norm ratio $\|r_k\|_\infty / \|r_{k-1}\|_\infty > 0.9$ (`refinement_stagnation_ratio`) twice in a row (`refinement_stagnation_steps = 2`).
  - **Krylov-free direct `double` RFP Cholesky fallback for `MixedPrecision<ReevaluateKernel>`**:
    - Shifted `float` preconditioners and restarted double-precision FGMRES-IR (`max_krylov_iterations`, `krylov_restart_dim`, `RefinementSummary::preconditioner_shift`, and `RefinementSummary::used_krylov`) are removed in `0.5.0` (`ADR 0005`).
    - If unshifted `float` RFP Cholesky fails on $B_{\text{f32}}$, `ReevaluateKernel` immediately records `RefinementStatus::FloatFactorFailed` (`used_fallback() == true`, `iterations = 0`) and falls back to direct `double` RFP Cholesky of $B_{\text{f64}} = K_{\text{f64}}(X) + (\sigma_n^2 + j)I$ (`n(n+1)/2` `double` scalars, half the dense `double` footprint) without trying shifted/Krylov heuristics. At $j = 0$, if that `double` RFP Cholesky itself fails with `CholeskyFailed`, `JitterPolicy` advances $j > 0$ as in `DES-04`.
    - When unshifted `float` RFP Cholesky succeeds, stationary IR (up to `10` steps using inf-norm scaled `float` RFP triangular solves) runs; on slow contraction (`r_inf / prev_r_inf > 0.25`) or stagnation, `ReevaluateKernel` aborts stationary IR immediately (`RefinementStatus::Stagnated`) and runs direct `double` RFP Cholesky fallback (first releasing transient `float` buffers so peak memory stays within the double footprint), solves $\alpha$, and **retains the factored `L_f64` RFP directly** (`l_factor_f64()`, `uses_f64_factor() == true`, while `l_factor()` returns an empty view) instead of truncating or re-factoring into `l_f32` (removing downstream variance drift and redundant jittered float re-factorization).
    - During prediction (`predict`, `predict_into`, `predict_covariance`, `sample`, `loo_predict`), whenever `uses_f64_factor()` is `true`, both mean and variance/covariance/samples/LOO use the retained `L_f64` RFP factor and `double` kernel (`CompiledKernel<double>` / `CompiledDistanceKernel<double>`); in `predict_into`, mean and $V = L_{\text{f64}}^{-1} K_{*,\text{f64}}$ are computed in a single width-`32` blocked `double` pass with zero post-warmup heap allocations. Otherwise (`uses_f64_factor() == false`), `MixedPrecision<ReevaluateKernel>` evaluates the posterior mean $\mu_* = K_{*,\text{f64}}^\top \alpha$ in `double` using width-`32` column blocks without materializing an `n x m` double matrix, while variance/covariance/LOO use `l_f32` RFP with post-warmup zero heap allocation in `predict_into`.
  - Post-convergence verification for `PromoteStorage`: for a solution $w$ that satisfied the convergence test under `PromoteStorage`, the system $B_{\text{f64}} = K_{\text{f64}}(X) + (\sigma_n^2 + j)I$ from the true `f64` kernel matrix is evaluated in column blocks (lower-triangle symmetric column panels up to width 128; the whole $n \times n$ `f64` matrix is not held) to compute the true residual $r_{\text{f64}} = b - B_{\text{f64}} w$ and the row-sum norm $\|B_{\text{f64}}\|_\infty$ once, and it is checked whether the same relative-residual formula as the iteration stopping condition
    $$\|r_{\text{f64}}\|_\infty / \left(\|B_{\text{f64}}\|_\infty \|w\|_\infty + \|b\|_\infty\right) < 10 \cdot n \cdot \varepsilon_{64}$$
    (with denominator $> 0$) holds. If it does not hold (for example $\kappa(A) u_{32}$ too large), or if IR did not converge within the maximum iterations or by the stagnation test, **no error is returned; transient `float` buffers are released and the same system $(A + (\sigma_n^2 + j)I)$ is solved again with an `f64` RFP Cholesky factorization**, retaining `L_f64` directly (`uses_f64_factor() == true`, `l_factor_f64()`) with no jittered `float` re-factorization. Jitter is not increased when IR fails to converge.
  - **Acceptance rule for `PromoteStorage` (storage rounding)**: the iterate solves the float-stored system, so against the exact `f64` kernel its relative residual is the backward error of the stored matrix. When every stored entry is within a few float epsilons of the exact entry, that residual is of the order of the storage rounding $u_{32}$ (independent of $n$), and it meets $10 n \varepsilon_{64}$ only when the entries of the matrix are exactly representable in `float`. For `PromoteStorage`, the post-convergence verification therefore replaces the right-hand side $10 n \varepsilon_{64}$ of the inequality above with the threshold $\max(10 n \varepsilon_{64},  10\,  \varepsilon_{32})$ with $\varepsilon_{32} = 2^{-23}$ (`std::numeric_limits<float>::epsilon()`); the fallback to the `f64` RFP Cholesky factorization (`n(n+1)/2` `double`s, retaining `L_f64` directly) is taken only when the exact residual exceeds it, which happens when the `float` evaluation misses the exact kernel by more than its rounding (for example inputs far from the origin, whose coordinates lose digits when rounded to `float`); the status is then `RejectedByAccept`. The weights are then the double-accuracy solution of the stored system, not of the exact system; their distance from the double-precision weights grows with the conditioning. `ReevaluateKernel` keeps the $10 n \varepsilon_{64}$ tolerance because its residual already uses the exact kernel.

---

## 4. Kernels, distance caches, and supplied squared distances (DES-06 to DES-12, DES-21)

### DES-06 `KernelSpec` (declaration layer) and `CompiledKernel<T>` (execution layer)

`KernelSpec` holds the parameters and the tree structure in `double`, independent of precision, and is composed with the operators `+` (sum) and `*` (product). `compile<T>()` flattens `Sum` and `Product` according to associativity and compiles to `CompiledKernel<T>` (`double` or `float`) for static dispatch at run time.

- **Parameter binding (`ParameterBinding`)**: the optimization vector $\theta$ of the whole model is the concatenation `[\text{kernel\_params} \mid \theta_{\text{noise}}]`, and the kernel part is assigned flatly in depth-first, left-to-right leaf order and, within a leaf, in local index order.
- **Atomicity of `set_params`**: if an out-of-range or non-finite value is detected in a partial leaf, the state of all leaves, including those already modified, is kept as before the call (unchanged on failure).
- **`CoordMode`**: the whole tree is inspected at compile time and classified as `Dist` (isotropic distance leaves only), `Points` (contains ARD/Linear coordinate leaves), `Either` (Constant/White only), or `Mixed` (a mix of distance leaves and coordinate leaves).
- **`nested_depth` and scratch estimation**: the number of intermediate `n×n` (and, for prediction, `n×m`) buffers required is precomputed from the tree structure and borrowed from the workspace, so that dynamic allocation during the tree traversal is zero.

### DES-07 Mathematical definitions and intervals of all 10 built-in kernel leaves

Every positive parameter $v > 0$ uses the logarithmic representation $\theta = \log(v)$ as the optimization space, and the default interval is `Interval::DEFAULT_POSITIVE = (1e-5, 1e5)`. For isotropic kernels, write the Euclidean distance as $r = \|x - x'\|_2$ and the squared distance as $d^2 = \|x - x'\|_2^2$; for ARD, write the scaled distance as $s^2 = \sum_{k=1}^d (x_k - x'_k)^2 / \ell_k^2$ ($r_{\text{ard}} = \sqrt{s^2}$).

| Kernel leaf class | Formula $k(x, x')$ | Optimization parameters $\theta$ |
|---|---|---|
| `RbfKernel` | $\exp\!\left(-\frac{d^2}{2\ell^2}\right)$ | $[\log \ell]$ |
| `RbfArdKernel` | $\exp\!\left(-\frac{1}{2}\sum_k \frac{(x_k - x'_k)^2}{\ell_k^2}\right)$ | $[\log \ell_0, \dots, \log \ell_{d-1}]$ |
| `MaternKernel` ($\nu = 1/2$) | $\exp\!\left(-\frac{r}{\ell}\right)$ | $[\log \ell]$ |
| `MaternKernel` ($\nu = 3/2$) | $\left(1 + \frac{\sqrt{3}\,r}{\ell}\right)\exp\!\left(-\frac{\sqrt{3}\,r}{\ell}\right)$ | $[\log \ell]$ |
| `MaternKernel` ($\nu = 5/2$) | $\left(1 + \frac{\sqrt{5}\,r}{\ell} + \frac{5 r^2}{3\ell^2}\right)\exp\!\left(-\frac{\sqrt{5}\,r}{\ell}\right)$ | $[\log \ell]$ |
| `MaternArdKernel` | The same $1/2, 3/2, 5/2$ radial functions as above, applied to $u = \sqrt{s^2}$ | $[\log \ell_0, \dots, \log \ell_{d-1}]$ |
| `PeriodicKernel` | $\exp\!\left(-\frac{2\sin^2(\pi r / p)}{\ell^2}\right)$ | $[\log \ell, \log p]$ |
| `RationalQuadraticKernel` | $\left(1 + \frac{d^2}{2\alpha\ell^2}\right)^{-\alpha}$ | $[\log \ell, \log \alpha]$ |
| `RationalQuadraticArdKernel` | $\left(1 + \frac{s^2}{2\alpha}\right)^{-\alpha}$ | $[\log \ell_0, \dots, \log \ell_{d-1}, \log \alpha]$ |
| `ConstantKernel` | $c$ | $[\log c]$ |
| `LinearKernel` | $\sigma^2 x^\top x'$ | $[\log \sigma^2]$ |
| `WhiteKernel` | $\sigma_w^2 \delta_{x, x'}$ (non-zero only on the training Gram diagonal; cross-covariance 0) | $[\log \sigma_w^2]$ |

The first derivatives $\partial K / \partial \theta_i$ and the second derivatives $\partial^2 K / \partial \theta_i \partial \theta_j$ (`hess` for squared-distance input and `hess_points` for coordinate leaves) are implemented analytically for each leaf. The first and second derivatives of `Matern(Ard)` at $r=0$ (the diagonal and duplicate points) take the continuous limit value $0$ and never divide by zero.

### DES-08 User-defined kernel extension `KernelTerm<T>`

A user-defined custom leaf is defined as a leaf interface evaluated from a squared-distance matrix `dist` (or a distance block), and is accepted through the virtual base classes `KernelTerm<float>` and `KernelTerm<double>` (via a common class template or a type-erasing wrapper). Even when used in a coordinate model, the `cxxgpr` side computes the squared-distance matrix `dist` from the coordinates `x` (or supplies it from the distance cache) before calling `apply`, `apply_cross`, `grad`, and `hess`. To keep Eigen types out of public headers, the distance and output matrices are passed as the lightweight views `MatrixRef<T>` / `MatrixMut<T>` (`data()`, `rows()`, `cols()`, `col_stride()`).

```cpp
// Public concept / interface signature overview (no Eigen headers)
template <typename T>
class KernelTerm {
public:
    virtual ~KernelTerm() = default;
    virtual std::size_t num_params() const = 0;
    virtual std::expected<void, GprError> get_params(std::span<double> out) const = 0;
    virtual std::expected<void, GprError> set_params(std::span<const double> params) = 0;
    virtual std::expected<void, GprError> bounds_into(std::span<Interval> out) const = 0;
    virtual std::expected<void, GprError> apply(MatrixRef<T> dist, MatrixMut<T> out, Triangle uplo) const = 0;
    virtual std::expected<void, GprError> apply_cross(MatrixRef<T> dist, MatrixMut<T> out) const = 0;
    virtual std::expected<void, GprError> fill_diag(std::span<T> out) const = 0;
    virtual std::expected<void, GprError> grad(MatrixRef<T> dist, MatrixMut<T> d_k, std::size_t param_idx, Triangle uplo) const = 0;
    virtual std::expected<void, GprError> hess(MatrixRef<T> dist, MatrixMut<T> d2_k, std::size_t i, std::size_t j, Triangle uplo) const = 0;
    virtual std::string_view persist_id() const { return ""; }
    virtual std::expected<std::string, GprError> persist_state_json() const;
};
```

Built-in kernel leaves use `std::variant` / `enum` static dispatch on the hot path, and dynamic dispatch is limited to `Custom` leaves.

### DES-09 Distance cache policy (`DistanceCachePolicy`)

`DistanceCachePolicy::{Cached, Uncached}` is held as a run-time enumeration (default `Cached`).

- **`Cached`**: at the start of `fit`/`factor`, the squared Euclidean distances between training points (a dense $n \times n$ column-major matrix, for isotropic leaves) and the per-dimension raw squared differences $(\Delta x_m)^2$ (for ARD leaves; on a contiguous array of length $\text{dims} \cdot n(n+1)/2$, the blocks for dimensions $m \in [0, \text{dims})$ are laid out in order, and within each block the lower-triangular elements $(i \ge j)$ are stored at the column-major packed position $p = jn - j(j-1)/2 + (i - j)$, that is, at flat index `m * (n*(n+1)/2) + p`) are computed and held exactly once and reused in every iteration of the optimization. If the compiled kernel reads neither the distance nor the ARD cache (for example a standalone `Constant` / `Linear` / `White`), nothing is allocated.
- **`Uncached`**: these intermediate distance buffers are not allocated, and each evaluation computes directly from the coordinates `X`.

### DES-10 Supplied squared distances (`ScalarDistance` / `ArdDistance` / `DistanceKernel<C>`)

Kernels are evaluated from a table of squared distances computed by the caller (geodesic distance, graph distance, etc.) instead of coordinates.

- **Slots, bindings, and `float` inputs (`ScalarDistance` / `ArdDistance` / `DistanceSource`)**:
  - `ScalarDistance` (one scalar $d^2$ per pair of points) and `ArdDistance(dims)` (one $d^2$ per pair and per dimension) are declared, and kernel leaves are bundled into a `DistanceKernel<DistanceOnly>` or a `DistanceKernel<WithPoints>` mixed with coordinate leaves.
  - Each slot has a unique slot ID in depth-first order (and a number within its kind); passing the slot supply of another kernel returns `GprError::UnsupportedKernelOperation`. Missing or duplicate slots are `DistanceSlot`.
  - `DistanceSource::bind_scalar` and `bind_ard` accept both `MatrixRef<double>` and `MatrixRef<float>` (per-slot scalar choice). `SinglePrecision` uses `MatrixRef<float>` directly without conversion; `DoublePrecision` and `MixedPrecision` widen `float` entries to `double` where double precision is required. When `double` tables are converted to `float` storage (`SinglePrecision` or `MixedPrecision` float storage), out-of-range values fail with `InvalidDistance`.
- **Table validation, `tidy(rel_tol)`, and `assume_valid()`**:
  - By default (`tidy` unset and `assumes_valid() == false`), a `DistanceSource` is validated in a single parallel pass ($O(n^2)$ for square, $O(nm)$ for cross) for finiteness, non-negativity, and—for square blocks—zero diagonal and symmetry; tiny negative values and mirror mismatches are not silently repaired and `InvalidDistance` is returned (recording the first failing `(row, col)`, dimension, and slot in priority order: non-finite $\to$ diagonal / negative $\to$ asymmetry).
  - Only when `source.tidy(rel_tol)` is enabled are diagonal and negative violations within `rel_tol` clamped to $0$ and asymmetric pairs averaged; exceeding tolerance returns `InvalidDistance`.
  - Explicit validation skip (`DistanceSource::assume_valid(bool skip = true)`, getter `assumes_valid() const noexcept`): caller asserts that every bound entry is finite, non-negative, representable in `Storage`, and (for square tables) symmetric with zero diagonal. All $O(1)$ structural checks (slot coverage, `EmptyInput`, `SizeOverflow`, `LengthMismatch`, `DimensionMismatch`) still execute so out-of-bounds access or undefined behavior cannot occur; only the $O(n^2)$ / $O(nm)$ element-value scan is skipped, and square evaluation reads only the lower triangle. Setting both `assume_valid(true)` and `tidy(rel_tol)` on the same `DistanceSource` is contradictory and fails with `GprErrorCode::InvalidConfig` (enforcing this at validation time preserves backward-compatible fluent `DistanceSource::tidy(rel_tol)` chaining rather than splitting it into a mutually exclusive variant/enum). Downstream numerical guards (`NonFiniteKernelValue`, `CholeskyFailed`) remain active.
- **Zero-copy borrowing, packed storage, and `CheckedDistanceStore` reuse**:
  - **Zero-copy borrowing on the default transient path**: when bound table scalars match `Storage` and `tidy` is unset, transient evaluations (`predict`, `predict_into`, `predict_covariance`, `sample`, and `fit` / `factor` / `refit` with `with_retain_distances(false)`) validate entries in parallel and borrow both scalar and ARD square and cross caller `MatrixRef<Storage>` views directly without copying $n \times n$ or $n \times m$ buffers (evaluating square lower-triangle column slices directly from caller matrices with zero extra table allocation); caller buffers must remain valid for the duration of that call.
  - **Packed owned storage**: owned square scalar tables bound only to built-in leaves are packed into the column-major lower triangle ($n(n+1)/2$, half of dense $n \times n$); scalar slots bound to a `CustomKernel` keep dense $n \times n$ layout as required by `DES-08`. Owned ARD ingestion validates and packs lower triangles in a single pass without creating an extra dense $d \cdot n^2$ copy.
  - **Pre-validated store reuse**: `CheckedDistanceStore<T>` is copyable ($O(1)$ shared immutable payload via internal reference counting) and movable in the public API—consistent with `DistanceKernel`, `KernelSpec`, `FittedGpr`, and `FittedDistanceGpr`—and packs owned square scalar/ARD tables into contiguous lower triangles ($n(n+1)/2$ per block) for compact L3/TLB locality during iterative optimization reuse, allowing `DistanceGpr` and `FittedDistanceGpr` to consume `const CheckedDistanceStore<Storage>&` without re-validating or copying even when `retain_distances == true`.
- **Performance guarantee**: relative to a coordinate `Cached` model with the same $n, d$, precision, and kernel, neither time nor allocation count may be higher.

### DES-11 Incremental update support (`LeafCache`, trial isolation, and forward-to-backward $s^2$ reuse)

When `OptimizerTraits<O>::uses_change_indices` (`true` for `FastSimulatedAnnealing`, `false` for others) holds and `CholeskyBuffer::Retain` is in effect, `GprObjective` and `DistanceObjective` maintain the accepted and evaluated $\theta$ vectors, per-leaf Gram matrices, dynamic $O(d)$-sized per-ARD-leaf lengthscale snapshots (`ard_prev_ls_`, with zero ARD snapshot or $s^2$ storage for non-ARD leaves), and per-ARD-leaf $O(n^2)$ packed $s^2$ buffers inside `LeafCache<S>`.

- When `value_at_changes(params, indices)` is called, the supplied `params` are first compared bitwise, component by component, with the last evaluated vector (`last_eval_params_`) using `std::bit_cast<std::uint64_t>`; if a component outside `indices` has changed, `GprError::IndexOutOfRange` is returned immediately (the same applies to duplicate or out-of-range indices).
- Both cached (`DistanceCache::has_ard()` or supplied `DistanceStore`) and `Uncached` ARD leaves evaluate dirty single/few-dimension steps in $O(n^2)$ directly via a single fused column-wise delta-$s^2$ + radial kernel pass (`leaf_apply_ard_incremental`), supporting arbitrary dimensionality $d$ without any fixed coordinate cap while checking finiteness only on touched columns in `Uncached` mode.
- Objective proposal trials pass `commit_s2 = false` so `ard_s2_cache` and `ard_prev_ls` stay isolated from unaccepted moves; `Objective::notify_candidate_accepted(bool)` commits `pending_params_` into `ard_s2_cache` when accepted and discards rejected trials in $O(1)$ without triggering multi-dimension rebuilds on subsequent moves. Under `CholeskyBuffer::Reuse`, incremental updates are disabled and everything is rebuilt.
- During `mll_and_gradient_into` and `DistanceObjective::fill_gradient`, forward kernel evaluation captures per-ARD-leaf packed $s^2$ into pre-allocated storage (`WorkspaceCore::ard_s2_storage`) and reuses it directly in `weighted_grads` / `distance_weighted_grads`, eliminating redundant $O(d n^2)$ $s^2$ recomputation.

### DES-12 Exponential evaluation backend `KernelExp`

`KernelExp::{Accurate, FastApprox}` is held in each model as a run-time choice (default `Accurate`).

- `Accurate`: evaluates $\exp$ inside built-in kernels via self-contained, `< 0.55 ULP` range-reduced minimax / table-assisted inline SIMD evaluation (AVX-512 / AVX2+FMA / SSE2) across the normal domain for both `double` and `float`, with exact IEEE-754 handling of `0`, `-0`, subnormals, underflow, overflow, and `NaN`, and bitwise invariance across SIMD widths and OpenMP thread counts ([ADR 0005](adr/0005-rfp-storage-and-krylov-free-mixed.md)). Parameter transforms and `Custom` leaves continue to use `std::exp`.
- `FastApprox`: evaluates $\exp$ inside built-in kernels via self-contained, 1–2 ULP range-reduced Estrin minimax polynomial inline SIMD evaluation (pinned Chebyshev degree 11 for `double`, degree 6 for `float`, Cody-Waite subtraction, 2x-unrolled AVX2+FMA / AVX-512 / SSE2 fused directly with Matérn evaluation and IEEE-754 boundary guards for `0`, underflow, overflow, and `NaN`, [ADR 0004](adr/0004-external-blas-and-fmath.md)). `ExpJet` returns `{e, e, e}` (`std::exp` for parameter transforms and `Custom` leaves is unchanged).

---

### DES-21 Supplied-distance models (`DistanceGpr` / `FittedDistanceGpr`)

A model whose covariance is a `DistanceKernel<C>` evaluated on squared distances supplied by the caller. It has the same lifecycle as the coordinate model (DES-01, DES-02, DES-16): an unfitted trainer returns a fitted model by value, errors are `std::expected<T, GprError>`, and a failed call leaves the trainer and every previously fitted model unchanged.

- **Types**: `DistanceGpr<O = optimizer::Lbfgs, P = DoublePrecision, C = DistanceOnly>` (trainer) and `FittedDistanceGpr<O, P, C>` (fitted model), with `C` in `{DistanceOnly, WithPoints}`, `P` any of the four precision policies and `O` any of the five optimizers or a user optimizer. The trainer is built from a `DistanceKernel<C>` and an optimizer: `DistanceGpr(DistanceKernel<C> kernel, O optimizer = O{})`.
- **Builder methods** (each returns a new `DistanceGpr`, or `std::expected` when the argument can be invalid, with the same validation and errors as `Gpr`): `with_likelihood`, `with_noise_variance`, `with_jitter`, `with_kernel_exp`, `with_target_transform`, `with_optimizer`, and `with_retain_distances(bool retain = true)` (default `true`; getter `retains_distances() const noexcept` on both `DistanceGpr` and `FittedDistanceGpr`). `with_likelihood(GaussianLikelihood)` mirrors `Gpr::with_likelihood` and permits custom observation-noise `Interval` bounds; `into_trainer()` preserves both the fitted likelihood bounds and `retains_distances()`. `with_input_transform` exists only for `C = WithPoints` and transforms coordinates; supplied distances are never transformed. When `retain_distances == false`, `fit` and `factor` omit retained training distance tables (borrowing caller views directly on the transient path when compatible): inference (`predict`, `predict_into`, `predict_covariance`, `sample`, `loo_predict`), `refit`, and `into_trainer()` still operate normally, while `persist::save` / `save_with_factor` fails cleanly with `PersistFailed(PersistErrorKind::NotPersistable)` before touching the filesystem (`FMT-07`, `FMT-08`). There is no `FitPolicy`: distance kernels use no external `DistanceCache`, value-only trainers (`Fixed`, `NelderMead`, `FastSimulatedAnnealing`) use `CholeskyBuffer::Reuse`, gradient/Hessian trainers retain `W`, and `FastSimulatedAnnealing` enables `LeafCache` incremental state when `optimizer_uses_change_indices_v<O>` holds.
- **Training and query input forms (`DistanceSource`, `CheckedDistanceStore<Storage>`, and `float` inputs)**:
  - `fit(train, y)` / `factor(train, y)` / `FittedDistanceGpr::refit(train, y)` for `DistanceOnly` (and `(train, x, y)` for `WithPoints`) accept `const DistanceSource& train` or a pre-validated `const CheckedDistanceStore<Storage>& train`. Targets `y` accept both `std::span<const double>` and `std::span<const float>`, and `WithPoints` coordinates `x` accept both `MatrixRef<double>` and `MatrixRef<float>` (with checked span helpers via `MatrixRef<T>::from_span`, `DES-02`).
  - `FittedDistanceGpr` query methods (`predict`, `predict_into`, `predict_covariance`, `sample`) accept `const DistanceSource&` or `const CheckedDistanceStore<Storage>&` for `cross` (and `query`), and `MatrixRef<double>` or `MatrixRef<float>` for `WithPoints` `xq`. `LoadedDistanceGpr` query methods (`predict`, `predict_covariance`, `sample`) accept `MatrixRef<double>` or `MatrixRef<float>` for `WithPoints` `xq` (plus `DistanceSource` binding either scalar type).
  - As in `DES-16`, `float` targets `y` and `WithPoints` coordinates (`x`, `xq`) are $O(n)$ / $O(nd)$ and are widened element-wise to `double` at the API boundary so `DES-18` preprocessing and `FMT-04` `F64` persistence keep one representation; `predict_into` widens `MatrixRef<float> xq` into the monotonically grown query workspace without post-warm-up allocations (`REQ-11`). For supplied tables, `SinglePrecision` consumes `MatrixRef<float>` without conversion and widens only `Double` inputs if supplied; `DoublePrecision` and `MixedPrecision` widen `MatrixRef<float>` entries to `double`, and under `MixedPrecision` a supplied `CheckedDistanceStore<float>` widens its float tables into transient `double` storage for `ReevaluateKernel` refinement during training (discarded before `fit` returns).
- **Validation order**: a call checks its inputs in the following phases and reports the first failing check; inside each phase the order of DES-02 holds (`EmptyInput` → `SizeOverflow` → `LengthMismatch` → `DimensionMismatch` → `NonFiniteInput` → `InsufficientData`), and the value checks of the tables (`InvalidDistance`) come after every shape check of every input. Validated `DistanceSource` tables are checked once per call, not per objective evaluation.
  1. **Empty arguments**: `EmptyInput` when `y` is empty or, for `WithPoints`, `x` has zero rows or columns (or a null data pointer).
  2. **Supply structure** (`prepare_square` for training tables, `prepare_cross` for query tables): `InvalidConfig` for an invalid `tidy` tolerance or contradictory `assume_valid(true)` with `tidy` set; `UnsupportedKernelOperation` for a slot of another kernel or an incompatible pre-validated `CheckedDistanceStore`; `DistanceSlot` for a missing, duplicate or wrong-kind slot; then `EmptyInput` for an empty table or empty/moved-from `CheckedDistanceStore`, `SizeOverflow` for $n(n+1)/2$ or $d \cdot n^2$, and `LengthMismatch` for tables of different shapes or a training table that is not square. No table value is read in this phase.
  3. **Lengths**: `LengthMismatch` when the table order differs from `y.size()` (training) or from `n_train` (rows of a query table), when `x` / `xq` has a different number of rows than the table (`n` for training, the query count $m$ for prediction), and, for `predict_covariance` and `sample`, when the query-to-query table is not $m \times m$.
  4. **Dimensions**: `DimensionMismatch` when an ARD slot supplies a different number of per-dimension tables than its `ArdDistance(dims)`, or when the columns of `x` / `xq` differ from what the coordinate leaves need (training) or from `n_features` (prediction).
  5. **Finiteness**: `NonFiniteInput` for `NaN` / `±∞` in `y`, `x` or `xq`.
  6. **Table values**: `InvalidDistance` for a non-finite, negative, non-zero-diagonal or asymmetric entry (after `tidy` when enabled, or scalar overflow when narrowing `double` to `float`), training table first, then the cross table, then the query-to-query table. Skipped when `assume_valid(true)` is set on the `DistanceSource` or when a pre-validated `CheckedDistanceStore` is passed directly.
  7. **Remaining**: `InsufficientData` and the argument checks of DES-16 (for example the number of draws of `sample`), then the numerics (`CholeskyFailed`, `NonFiniteKernelValue`, ...).
- **Objective and derivatives**: the parameters are the kernel's log-space parameters followed by $\log \sigma_n^2$, with the intervals of `bounds_into` and of the likelihood. Value, gradient and Hessian are the exact formulas of DES-13 and DES-14 with $A_i = \partial A / \partial \theta_i$ and $A_{ij}$ supplied by `CompiledDistanceKernel::grad` and `::hess` (and forward-captured per-ARD-leaf $s^2$ reused in `DistanceObjective::fill_gradient`); $\sigma_n^2$ and $j$ are separated as in DES-04 and DES-06. All five optimizers work, including `FastSimulatedAnnealing` (using `LeafCache<S>` incremental leaf and ARD $s^2$ updates with non-destructive trial isolation via `notify_candidate_accepted`) and `Fixed`.
- **Precision and zero-copy distance borrowing**: `DoublePrecision`, `SinglePrecision`, and the two `MixedPrecision` residual formulas behave as in DES-05, using the same Krylov-free stationary IR + early bailout + direct `double` RFP Cholesky fallback (freeing transient `float` buffers before factoring `gram_f64` and retaining `L_f64` directly with `uses_f64_factor() == true`), `FloatFactorFailed` status, `PromoteStorage` acceptance rule (taken from one constant shared with the coordinate engine), and `JitterPolicy` ordering. When `with_retain_distances(false)` is set or during prediction queries, if a `DistanceSource` supplies `MatrixRef<double>` without `tidy()`, `CheckedDistanceStore<float>` validates the caller's `double` tables in place (rejecting `double` values that overflow `float` with `InvalidDistance`) and borrows built-in scalar/ARD slots without copying a `float` table, casting slices to `float` on the fly during `float` evaluation. Under `MixedPrecision`, if fallback occurred (`uses_f64_factor() == true`), inference uses the retained `L_f64` and `double` distance evaluations directly (skipping the `float` `cross_store` completely when predicting); otherwise `ReevaluateKernel` evaluates $\mu_* = K_{*,\text{f64}}^\top \alpha$ in width-`32` column blocks over `cross_store64` without materializing an `n x m` `double` matrix.
- **Fitted-model API**: `predict`, `predict_into` (mean and diagonal variance, `VarianceKind`), `predict_covariance`, `sample` (seeded, deterministic) and `loo_predict`, plus `refit`, `into_trainer` and the getters `kernel`, `likelihood`, `n_train`, `n_features`, `factor_jitter`, `neg_log_marginal_likelihood`, `alpha`, `l_factor` (an `RfpRef<Storage>`, empty when a `MixedPrecision` fallback retained `L_f64`), `l_factor_f64` (an `RfpRef<double>` for `DoublePrecision` or fallback `MixedPrecision`, empty otherwise), `uses_f64_factor` (true when `DoublePrecision` or fallback `MixedPrecision`), `refinement_summary` and `optimizer_result`. A query is described by a rectangular `DistanceSource` of $n \times m$ tables (column $j$ holds the squared distances from the $n$ training points to query $j$), bound to the slots of the fitted kernel, and, for `WithPoints`, the $m \times d$ query coordinates. `predict_covariance` and `sample` additionally take a square $m \times m$ `DistanceSource` of query-to-query distances. The prior variance $k(x_*, x_*)$ is evaluated at zero distance (`fill_diag`) and needs only the coordinates of a `WithPoints` kernel. The latent variance $k(x_*, x_*) - \|L^{-1} k_*\|_2^2$ is clamped at $0$ only to absorb rounding: a value that is `NaN` or $\pm\infty$ before the clamp returns `NonFiniteKernelValue`, the same rule as the coordinate `predict`. A failed query returns its error without changing the fitted state, the output arguments or the result of any later query (the query workspace is scratch and is not observable). `sample` factors the predictive covariance with the default adaptive sampling jitter, like the coordinate model.
- **Workspace and allocation**: each fitted model owns a query workspace: the validated cross-distance store (and, for `predict_covariance` / `sample`, the query-to-query store), the dense query buffers (cross matrix, scratch, nested pool, prior variances, query coordinates in the storage scalar) and the scratch of `fill_diag`. These grow monotonically to the largest query count $m$ and slot shape seen and are reused, so a call of the same or a smaller size passes only the active $m$-sized views to the size-checked routines. As for the coordinate model (REQ-05, REQ-11, DES-10, DES-16, DES-17), `predict_into` performs **no heap allocation** after a warm-up call with the same slots and an $m$ at least as large, when `out` already has capacity for $m$; only the first call and a call with a larger $m$ (or more ARD dimensions) allocate. `predict`, `predict_covariance`, `sample` and `loo_predict` return owned results and, as in the coordinate model, may allocate their results and temporaries on every call. The training tables are owned by the fitted model; the caller's tables are not referenced after `fit` returns. Copies of a fitted model share the immutable fitted state and own independent query workspaces; one object must not be queried from two threads at once.
- **Independent reference**: feeding the Euclidean squared distances of a coordinate dataset to a `DistanceKernel` of the same leaves must reproduce the coordinate model, in MLL, gradient, Hessian, weights, predictions, covariance and LOO, within $10^{-10}$ in `double` and a documented float tolerance in `float`, for scalar and ARD slots, products and sums.
- **Persistence**: `save` and `save_with_factor` accept a `FittedDistanceGpr`, and `LoadedDistanceGpr<C>::load` restores it (FMT-05, FMT-07).

## 5. Exact GPR numerical algorithms, buffers, and inference (DES-13 to DES-17)

### DES-13 Single-pass algorithm for MLL and the analytic gradient (`keep_plan`)

The negative marginal log likelihood (the minimization target) and its gradient are defined by the following formulas ($A = K + \sigma_n^2 I = L L^\top$, $\alpha = A^{-1} y$, $W = \alpha \alpha^\top - A^{-1}$):

$$
\mathcal{L}(\theta) = \frac{1}{2} y^\top A^{-1} y + \frac{1}{2} \log |A| + \frac{n}{2} \log(2\pi), \qquad
\log |A| = 2 \sum_{i=0}^{n-1} \log L_{ii}
$$

$$
\frac{\partial \mathcal{L}}{\partial \theta_i} = -\frac{1}{2} \alpha^\top \frac{\partial A}{\partial \theta_i} \alpha + \frac{1}{2} \operatorname{Tr}\!\left(A^{-1} \frac{\partial A}{\partial \theta_i}\right) = -\frac{1}{2} \langle W, \frac{\partial A}{\partial \theta_i} \rangle_F
$$

`value_and_gradient_into` carries out the following steps in a single pass (total cost $O(n^3 + p n^2)$):

1. Build $A = K + \sigma_n^2 I$ in normal lower RFP layout in `k_matrix` (`n(n+1)/2` scalars) via the RFP `CompiledKernel` / `CompiledDistanceKernel` overloads (`Custom` leaves evaluate into lazy dense `kernel_scratch` and pack into RFP at the leaf boundary). When a multi-factor product other than a constant factor ($A \times B$) benefits the gradient computation, intermediate factor Grams are kept in the reserved buffers according to `keep_plan`.
2. Perform the in-place normal lower RFP Cholesky factorization on `k_matrix` (on failure, retry with $A + jI$ according to `JitterPolicy`) to obtain RFP $L$.
3. Obtain $\log |A|$ from the RFP diagonal and $\alpha$ by RFP forward/back substitution.
4. Build RFP `W = ααᵀ - A⁻¹` (`Retain` uses a dedicated RFP `w_matrix`; `Reuse` overwrites `k_matrix` via RFP `exp_buf`).
5. Traverse the tree once with `CompiledKernel::weighted_grads`: sums pass through as is, and for products the product of the other factors is multiplied into the weight, computing $\langle W_{\text{eff}}, \partial K/\partial \theta_i \rangle_F$ directly over RFP storage for built-in leaves (and bridging lazy dense `kernel_scratch` only for `Custom` leaves). The gradient of `GaussianLikelihood` is obtained from the diagonal sum alone ($\sigma_n^2 \sum_k W_{kk}$). The sums of the Frobenius inner products are folded deterministically in column-index order after parallel evaluation.

### DES-14 Analytic Hessian (`HessianScratch`)

$$
H_{ij} = \frac{\partial^2 \mathcal{L}}{\partial \theta_i \partial \theta_j}
= -\frac{1}{2} \langle W, \frac{\partial^2 A}{\partial \theta_i \partial \theta_j} \rangle_F
  - \frac{1}{2} \operatorname{Tr}\!\left(A^{-1} A_i A^{-1} A_j\right)
  + \alpha^\top A_i A^{-1} A_j \alpha
$$

Letting $A_i = \partial A / \partial \theta_i$, $S_i = L^{-1} A_i L^{-\top}$, and $v_i = L^{-1} A_i \alpha$, we obtain $\operatorname{Tr}(A^{-1} A_i A^{-1} A_j) = \langle S_i, S_j \rangle_F$ and $\alpha^\top A_i A^{-1} A_j \alpha = v_i^\top v_j$, and the analytic Hessian (column-major / symmetric $p \times p$) is computed in $O(p n^3 + p^2 n^2)$ overall. `HessianScratch` ($p$ dense column-major matrices $S_i$ of size $n\times n$ solving against RFP $L$, plus an $n \times p$ matrix $v$) is empty inside `WorkspaceCore` until the first call and is reused from the second call on without additional allocation.

### DES-15 `CholeskyBuffer::{Retain, Reuse}` and memory / speed preference

- **Speed preference (`with_prefer_speed()`, the default)**: `DistanceCachePolicy::Cached` + `CholeskyBuffer::Retain`. RFP $L$ and RFP $W$ are kept in separate `n(n+1)/2` buffers, avoiding unnecessary refactorization.
- **Memory preference (`with_prefer_memory()`)**: `DistanceCachePolicy::Uncached` + `CholeskyBuffer::Reuse`. There is no `w_matrix`; RFP $W$ overwrites `k_matrix`, and RFP $L$ is refactorized at the end of `fit` and at the end of a standalone `value_and_gradient_into` / `hessian_into` to restore consistency. On persistence, the model is always loaded as the equivalent of `Retain`.

### DES-16 Inference API, covariance, sampling, `float` boundary inputs, and LOO

A fitted model `FittedGpr<O, P, K>` holds RFP `L` (`l_factor()`, returned as `RfpRef<Storage>`), `alpha`, `X`, the kernel, the likelihood, and the preprocessing, and provides the following operations (low-level `workspace/inference.hpp` functions likewise take `RfpRef<typename P::Storage> l_factor`, and the output scalar type is `P::Refine`):

- **`float` matrix and target overloads (`Gpr`, `FittedGpr`, `LoadedGpr`)**: `Gpr` (`fit`, `factor`), `FittedGpr` (`predict`, `predict_with`, `predict_into`, `predict_with_into`, `predict_covariance`, `predict_covariance_with`, `sample`, `sample_with`, `refit`), and `LoadedGpr` (`predict`, `predict_covariance`, `sample` on `MatrixRef<double|float>` and checked `(std::span<const double|float>, n_rows, n_cols)`, plus `predict_into` on `MatrixRef<double|float>`) accept `MatrixRef<float>`, checked `(std::span<const float>, n_rows, n_cols)`, and `std::span<const float> y` in addition to their `double` counterparts. Because coordinate matrices `X` / `xs` ($O(nd)$) and target vectors `y` ($O(n)$) are small relative to $O(n^2)$ distance tables, `float` inputs are validated in `DES-02` order and widened element-wise to `double` at the API boundary so `DES-18` transforms (`double`), `DES-05` `MixedPrecision` exact residual refinement, and `FMT-04` `F64` persistence keep one uniform representation. Inside `FittedGpr::predict_into` / `predict_with_into` and `LoadedGpr::predict_into`, widening `MatrixRef<float> xs` writes into the monotonically grown `QueryWorkspace::query_xs` buffer so repeated calls at most `m` allocate zero heap memory (`REQ-11`).
- `predict(xs, n_rows, n_cols)` / `predict_with(xs, n_rows, n_cols, PredictOptions)`: mean $\mu_* = K_*^\top \alpha$ and variance $v_* = \max\!\left(0,\; \operatorname{diag}(K_{**}) - \|L^{-1} K_*\|_2^2\right)$ (adding $\sigma_n^2$ for `VarianceKind::Observation`, not for `Latent`). Under `MixedPrecision<ReevaluateKernel>`, $\mu_*$ is accumulated using column-blocked `double` $K_{*,\text{f64}}$ (`DES-05`). The clamp at $0$ only absorbs rounding: a latent variance that is `NaN` or $\pm\infty$ before the clamp (for example from a factor whose solve overflows) is not clamped and the prediction fails with `NonFiniteKernelValue`. Finally the mean and the variance (multiplied by $s^2$) are inverse-transformed by `TargetTransform` and returned.
- `predict_into(..., Prediction<Refine>& out)` / `predict_with_into(...)`: once a call has sized them, later calls whose query count $m$ is no larger than the largest earlier $m$ reuse the `QueryWorkspace` and the output `mean`/`variance` capacity, achieving **zero new allocations**. Query batch sizes may change freely between calls: a larger $m$ grows the buffers once, and a smaller $m$ gives the same values as on a model that never saw a larger batch.
- `predict_covariance` / `predict_covariance_with`: return the full posterior covariance matrix $\Sigma_* = K_{**} - (L^{-1} K_*)^\top (L^{-1} K_*)$ (column-major $m \times m$; $\sigma_n^2$ is added to the diagonal for `Observation`).
- `sample(xs, n_rows, n_cols, n_draws, seed)` / `sample_with`: compute the Cholesky factor of the symmetrized posterior covariance with a tiny numerical jitter, and generate $n_{\text{draws}}$ posterior samples (length $n_{\text{draws}} \cdot m$) from `Xoshiro256++` + Box–Muller standard normal random numbers.
- `loo_predict()` / `loo_predict_with()` (the closed form of GPML §5.4.2): using $Q_{ii} = (A^{-1})_{ii} = \|L^{-1} e_i\|_2^2$ and the training targets $\tilde{y}_i$ after applying `TargetTransform`, compute $\tilde{\mu}_{\text{LOO}, i}$ and $\tilde{\sigma}_{\text{LOO}, i}^2$ in the transformed space, and **then** apply the closed-form affine inverse transform of `TargetTransform` (inverse transform of the mean and multiplication of the variance by $s^2$) to return a `Prediction<T>` on the original scale:

$$
\tilde{\mu}_{\text{LOO}, i} = \tilde{y}_i - \frac{\alpha_i}{Q_{ii}}, \qquad
\tilde{\sigma}_{\text{LOO}, \text{obs}, i}^2 = \frac{1}{Q_{ii}}, \qquad
\tilde{\sigma}_{\text{LOO}, \text{lat}, i}^2 = \max\!\left(0,\; \frac{1}{Q_{ii}} - \sigma_n^2\right)
$$

  If $Q_{ii}$ is non-finite or non-positive, LOO fails with `NonPositiveDefiniteMatrix`; if $Q_{ii}$ is finite and positive (including IEEE 754 subnormals) but $1/Q_{ii}$, $\tilde{\mu}_{\text{LOO}, i}$, or $\tilde{\sigma}_{\text{LOO}, i}^2$ becomes non-finite, LOO fails with `NonFiniteKernelValue`.

### DES-17 Workspace structure and lifecycle

```mermaid
flowchart LR
  FITSTART["fit start: n, d fixed, bulk allocation"] --> DIST["DistanceCache first build (when Cached)"]
  DIST --> LOOP["optimization loop: MLL+grad reuse, zero allocation"]
  LOOP -->|"done / Reuse refactorization"| FITTED["FittedGpr: keeps L, α, X, QueryWorkspace (W/H discarded)"]
  FITTED --> PRED["predict_into: 1st call allocates Query, 2nd and later zero allocation"]
```

- `WorkspaceCore<P>`: `k_matrix` (RFP `n(n+1)/2`), `exp_buf` (RFP `n(n+1)/2`), `kernel_scratch` (lazy dense `n x n`, allocated only for `CustomKernel` or `Hessian`), `thread_scratch` (per-OpenMP-thread scratch), `rhs`, the `theta` backup, `nested` (RFP `n(n+1)/2` pools), `hessian`, and `factor_jitter`.
- `FitBuffers<P>`: `WorkspaceCore<P>` + `dist` (optional `DistCache`) + `w_matrix` (optional RFP `n(n+1)/2`, under `Retain`). Released at the end of `fit` and not kept in `FittedGpr`.
- `QueryWorkspace<P>`: belongs to `FittedGpr` and holds the query transform, `k_star`, `k_ss`, and nested scratch.

---

## 6. Preprocessing, optimizers, random numbers, and parallelism (DES-18 to DES-20)

### DES-18 Preprocessing class hierarchy (`cxxgpr::transform`)

All preprocessing is applied in `double` (independent of the precision policy).

- **Input transforms (`UnfittedInputTransform` / `FittedInputTransform`)**: `IdentityInput` (the default), `StandardizeInput` (matching the convention for zero-variance columns), `MinMaxInput` (default range `[0, 1]`, `create(lo, hi)`), `Pipeline` (serial composition), `ColumnwiseInput` (a separate transform per feature, with the check `maps.size() == d`), and user-defined custom bases. All provide the inverse `inverse_apply`.
- **Target transforms (`UnfittedTargetTransform` / `FittedTargetTransform`)**: `IdentityTarget` (the default), `StandardizeTarget`, `MinMaxTarget`, `TargetPipeline`, and user-defined custom bases. The inverse transform of variances and covariances multiplies by the affine scale $s^2$.

### DES-19 In-house optimizers (`cxxgpr::optimizer`)

The objective abstraction has three tiers: `Objective` (`value`, `value_at_changes`, `notify_candidate_accepted`, `fill_intervals`) $\subset$ `Differentiable` (`gradient_into`, `value_and_gradient_into`) $\subset$ `TwiceDifferentiable` (`hessian_into`).

- **Interval mapping (logit transform)**: `Lbfgs`, `NelderMead`, and `TrustRegion` logit-map the log-transformed $\theta \in (\log a, \log b)$, on the positive open interval $(a, b)$ of each parameter, to the unconstrained space $z \in \mathbb{R}$ (with Jacobian scaling $1$ at the midpoint), and pass `TrustRegion` the chain-rule-transformed Hessian as well.
- **Specification of each algorithm (defaults `max_iterations = 100`, `tolerance = sqrt(eps)`)**:
  - `Lbfgs`: the Hestenes/Nocedal two-loop recursion (default `history_size = 10`) + the **Moré–Thuente line search**. It has a shared-evaluation `EvalCache`.
    - **First step**: while no curvature pair is stored, the direction is the raw negative gradient, so the initial trial step is $\min(1, 1/\lVert g_z\rVert)$ in the unconstrained space. The reciprocal gradient norm follows the first step of Liu and Nocedal's L-BFGS (the 1990 Fortran `LBFGS.f` sets `STP1 = ONE/GNORM`; checked in a published copy of that source, not in the netlib original); the cap at $1$ is this implementation's choice. A unit step along a large gradient otherwise jumps to the saturated bounds and stops on a flat plateau.
    - **Value resolution in the line search**: let $\varepsilon_f = \sqrt{\varepsilon}\,(1 + \lvert f_0\rvert)$ at the start $f_0$ of the line search ($\varepsilon$ the machine epsilon). When the first-order decrease of a trial step $\alpha$ is at most $\varepsilon_f$ ($-\alpha\,\varphi'(0) \le \varepsilon_f$) and the computed value satisfies $\lvert f(\alpha) - f_0\rvert \le \varepsilon_f$, the value difference is rounding noise and the line search uses the trapezoidal value $f_0 + \tfrac{\alpha}{2}(\varphi'(0) + \varphi'(\alpha))$ in place of $f(\alpha)$ in its acceptance tests and interpolation. The iterate's value is still the computed $f(\alpha)$, so successive iterates may rise by at most $\varepsilon_f$.
  - `TrustRegion`: the analytic Hessian and the **Steihaug–Toint conjugate-gradient subproblem** (`initial_radius = 1.0`, `max_radius = 100.0`). Indefinite or singular Hessians and out-of-bounds trial steps are absorbed by shrinking the trust-region radius. When the predicted reduction is at most $\varepsilon_f = \sqrt{\varepsilon}\,(1 + \lvert f\rvert)$ and the actual change stays within $\varepsilon_f$, the reduction ratio is taken as $1$.
  - `NelderMead`: the standard reflection, expansion, contraction, and shrink simplex method (uses only `Objective`).
  - `FastSimulatedAnnealing`: searches the log-$\theta$ space directly (no logit), using Cauchy proposals, Metropolis acceptance, Ingber exponential cooling (defaults `initial_temperature = 1.0`, `cooling_rate = 3.0`, `seed = 0`, `BoundaryPolicy::Clamp | Reflect`), incremental updates via `value_at_changes` when one coordinate changes, and trial isolation via `notify_candidate_accepted`.
  - `Fixed`: a marker dedicated to `factor()` of `Gpr<Fixed>` (no optimization iterations).
- **Stopping rule of `Lbfgs` and `TrustRegion`**: both decide convergence in the log-parameter space $\theta$ on the closed box $[\log a, \log b]$, never in the unconstrained space $z$, whose gradient $g_z = g_\theta \odot \partial\theta/\partial z$ vanishes wherever the logit transform saturates.
  - **Stationarity measure**: the projected gradient $\chi(\theta) = \lVert \theta - \Pi(\theta - g_\theta)\rVert_2$, where $\Pi$ clamps each component to $[\log a_i, \log b_i]$ and $g_\theta$ is the objective's own gradient in $\theta$ (it is not recovered from $g_z$). An interior component equals $g_{\theta,i}$; a component whose descent direction points out of the box is cut to the distance to that bound, so a minimizer on a bound with an outward gradient has $\chi \to 0$, while an inward gradient at a bound keeps its full size.
  - **Test**: an iterate is stationary when $\chi(\theta) \le \text{tolerance} \cdot \max(1, \lVert\theta\rVert_2)$. The loop stops there; the joint test (relative function change at most $\text{tolerance}^2$ together with the same stationarity test) only saves one iteration. Relation to a test in $z$: $\lvert g_{z,i}\rvert = \lvert g_{\theta,i}\rvert\,\partial\theta_i/\partial z_i \le \lvert g_{\theta,i}\rvert$, and for an interval whose log-midpoint is $0$ (such as the default $(10^{-5}, 10^5)$) $\lvert z_i\rvert \ge \lvert\theta_i\rvert$, with equality at the midpoint; so the test coincides with $\lVert g_z\rVert_2 \le \text{tolerance} \cdot \max(1, \lVert z\rVert_2)$ at the midpoint and is stricter elsewhere, by up to the factor $1/(\partial\theta/\partial z)$ that grows without limit as a parameter approaches a bound.
  - **Failed step**: a line search that finds no acceptable step (`Lbfgs`) or a trust-region radius that collapses below $10^{-15}$ (`TrustRegion`) ends the run. It counts as convergence only when $\chi(\theta) \le \sqrt{\varepsilon}\,(1 + \lvert f\rvert)$ at the iterate: along a direction of curvature $h$, $\chi$ can buy at most the decrease $\chi^2 / (2h)$, which with the rounding level $\varepsilon\,(1 + \lvert f\rvert)$ and $h = 1 + \lvert f\rvert$ stays below half the rounding level exactly at that floor. The floor depends only on $\varepsilon$ and the scale of $f$, never on `tolerance`.
  - **Returned point and `converged`**: when the last iterate passes the test (or the floor after a failed step), it is returned with `converged = true`. Otherwise the run returns the lowest-value point it evaluated (for `Lbfgs` this can be a line-search trial point), and `converged` states whether that returned point passes the stationarity test. Exhausting `max_iterations` therefore returns `converged = false` unless the returned point is stationary. `converged` always describes the returned parameters.
- **`with_restarts(n, seed)`**: in addition to the first search point, searches from $n$ additional points generated deterministically by `Xoshiro256++`, log-uniformly within the interval (logit-space aware), and returns the minimum value and the corresponding parameters.
- **Non-convergence is not an error**: when `Lbfgs`, `TrustRegion`, or `NelderMead` stops before its stopping test holds (the `max_iterations` limit of a start is reached, or no further step is accepted, such as a Moré–Thuente line search that finds no acceptable step), it returns success with the best point found, the completed `iterations`, and `converged == false`, and `fit` succeeds with that result. `FastSimulatedAnnealing` has no stopping test, runs its whole `max_iterations` schedule, and reports `converged == true`. `Fixed` reports `iterations == 0` and `converged == true`. With `with_restarts`, the result (including `iterations` and `converged`) is that of the best run. The built-in optimizers return `GprError` only for invalid configuration or input and for objective failures.
- **User-defined optimizers**: `Gpr<O>` accepts a copyable optimizer type `O` that is none of the built-in ones when it provides a `const` member `optimize(TwiceDifferentiable&, std::span<const double>)` returning `std::expected<OptimizerResult, GprError>` (an optional `static constexpr bool uses_change_indices` selects DES-11; it defaults to `false`). Such an optimizer may report giving up with `GprError::optimization_not_converged(iterations)` or any other `GprError`; `fit` returns that error unchanged (same code, message, and payload) and leaves `*this` unchanged (REQ-02).

### DES-20 Deterministic random numbers (`Xoshiro256++`) and thread-invariant OpenMP parallelism

- **`Xoshiro256++`**: every `seed` is expanded into the 256-bit state by SplitMix64, and `next_u64()`, a uniform $[0, 1)$ `double`, and Box–Muller standard normal random numbers are generated. The output sequence for the same seed matches exactly across OSes (Windows / Linux) and build configurations.
- **OpenMP parallel design**:
  - The lower-triangular column blocks of the Gram matrix are parallelized with OpenMP using a partition (`lower_block_start`) that equalizes the area assigned to each worker.
  - Sums such as `weighted_grads` compute per-worker, per-column partial sums and then **add them sequentially in ascending column-index order**, guaranteeing **bitwise-identical** floating-point results across OpenMP thread counts for coordinate kernels and Frobenius reductions.
  - External vendor BLAS libraries (OpenBLAS / oneMKL) execute deterministically within fixed thread configuration; cross-thread-count bitwise identity on `TRSM` / `SYRK` / `GEMM` applies when vendor BLAS threads are pinned consistently ([ADR 0004](adr/0004-external-blas-and-fmath.md)).
