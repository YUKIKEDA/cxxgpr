// SPDX-License-Identifier: Apache-2.0
/// @file persist.cpp
/// @brief Implementation of PersistRegistry, LoadedGpr checkpoint loading/inference, and atomic model saving.
/// @details Implements persist_id validation, factory registry lookups, config.json + model.safetensors
/// loading with zero-copy mmap for F64 Cholesky factors or factor reconstruction when has_factor is false,
/// double-promoted inference methods, typed FittedPayload extraction, and staged atomic persistence writes.

#include "cxxgpr/persist/persist.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/cholesky.hpp"
#include "cxxgpr/linalg/dense.hpp"
#include "cxxgpr/workspace/inference.hpp"
#include "cxxgpr/workspace/mll.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "checkpoint_io.hpp"
#include "config_json.hpp"
#include "linalg/rfp.hpp"
#include "persist/save_id.hpp"
#include "safetensors.hpp"
#include "workspace/predict_diagonal.hpp"
#include "workspace/sample_draws.hpp"

namespace cxxgpr::persist
{

    /// @brief Validates a custom persist_id against the empty, reserved prefix, and encoding rules.
    /// @details Rejects empty strings, identifiers beginning with RESERVED_PREFIX ("cxxgpr."), and identifiers
    /// that are not valid UTF-8.
    /// @param[in] persist_id Candidate custom extension identifier.
    /// @return Empty expected on success, or PersistFailed(InvalidPersistId) on violation.
    /// @retval GprErrorCode::PersistFailed When persist_id is empty, starts with "cxxgpr.", or is not valid UTF-8.
    std::expected<void, GprError> validate_persist_id(std::string_view persist_id)
    {
        // Reject empty, reserved, and unencodable identifiers before registration or serialization.
        if (persist_id.empty())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::InvalidPersistId, "persist_id must not be empty")
            );
        }
        if (persist_id.starts_with(RESERVED_PREFIX))
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::InvalidPersistId, "persist_id must not start with 'cxxgpr.'")
            );
        }
        // config.json is UTF-8 JSON, so an identifier that is not valid UTF-8 could never be written into it.
        if (!detail::is_valid_utf8(persist_id))
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::InvalidPersistId, "persist_id must be valid UTF-8")
            );
        }
        return {};
    }

    namespace
    {

        /// @brief Validates persist_id and inserts factory into map if not already registered.
        /// @tparam MapT Associative container mapping std::string to factory function.
        /// @tparam FnT Factory callable type matching MapT::mapped_type.
        /// @param[in,out] map Registry map receiving the new entry.
        /// @param[in] persist_id Candidate unique extension identifier.
        /// @param[in] factory Factory callable stored under persist_id.
        /// @return Empty expected on success, or PersistFailed(InvalidPersistId) on error or duplicate key.
        template <typename MapT, typename FnT>
        [[nodiscard]] std::expected<void, GprError> register_impl(MapT& map, std::string persist_id, FnT factory)
        {
            if (auto v = validate_persist_id(persist_id); !v.has_value())
            {
                return v;
            }
            if (map.contains(persist_id))
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::InvalidPersistId, "duplicate persist_id registration")
                );
            }
            map.emplace(std::move(persist_id), std::move(factory));
            return {};
        }

        /// @brief Looks up persist_id in map and invokes the registered factory with state_json.
        /// @tparam MapT Associative container mapping std::string to factory function.
        /// @param[in] map Registry map queried for persist_id.
        /// @param[in] persist_id Extension identifier read from config.json.
        /// @param[in] state_json Serialized JSON state passed to the factory.
        /// @return Factory return expected, or PersistFailed(UnregisteredId) if missing.
        template <typename MapT>
        [[nodiscard]] auto create_impl(const MapT& map, std::string_view persist_id, std::string_view state_json)
            -> decltype(map.begin()->second(state_json))
        {
            const auto it = map.find(std::string(persist_id));
            if (it == map.end())
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::UnregisteredId, "unregistered persist_id in config.json")
                );
            }
            return it->second(state_json);
        }

        /// @brief Reinterprets a contiguous typed read-only span as raw byte view for Safetensors output.
        /// @tparam T Element scalar type.
        /// @param[in] s Typed read-only span.
        /// @return Non-owning byte span covering s.
        template <typename T> [[nodiscard]] std::span<const std::byte> as_bytes(std::span<const T> s) noexcept
        {
            return std::as_bytes(s);
        }

        /// @brief Precision-typed runtime inference state held inside LoadedGpr::Impl.
        /// @details Stores compiled kernel, transformed training tensors, Cholesky factor L view (zero-copy
        /// mmap when F64 and has_factor, owned otherwise), weights alpha, and reusable query workspace.
        /// @tparam P Precision policy defining Storage and Refine scalar types.
        template <typename P> struct LoadedTypedState
        {
            /// @brief Storage scalar type for training coordinates and Cholesky factor L.
            using Storage = P::Storage;
            /// @brief Refinement and output scalar type for transformed targets and weights alpha.
            using Refine = P::Refine;

            /// @brief Compiled kernel evaluator configured with restored kernel_spec and kernel_exp.
            std::shared_ptr<const CompiledKernel<Storage>> compiled_kernel;
            /// @brief Double-precision compiled kernel used by MixedPrecision<ReevaluateKernel> prediction.
            std::shared_ptr<const CompiledKernel<double>> compiled_kernel_f64;
            /// @brief Transformed column-major training features cast to Storage precision (n * d).
            std::vector<Storage> x_train;
            /// @brief Double-precision transformed training features (MixedPrecision<ReevaluateKernel> only).
            std::vector<double> x_train_f64;
            /// @brief Transformed training targets cast to Refine precision (n).
            std::vector<Refine> y_transformed;
            /// @brief Owned Cholesky factor L storage (empty when zero-copy mmap backs l_view or fallback L_f64 is
            /// used).
            std::vector<Storage> l_owned;
            /// @brief Active read-only view of L (pointing to mmap for F64 has_factor, or l_owned otherwise).
            std::span<const Storage> l_view;
            /// @brief Owned double fallback Cholesky factor storage for non-mmap MixedPrecision fallback states.
            std::vector<double> l_f64_owned;
            /// @brief Active read-only view of double fallback factor L_f64 (mmap for has_factor RFP or l_f64_owned).
            std::span<const double> l_f64_view;
            /// @brief Owned copy of refined prediction weights alpha (n).
            std::vector<Refine> alpha_owned;
            /// @brief Active read-only span over alpha_owned (n).
            std::span<const Refine> alpha_view;
            /// @brief Negative log marginal likelihood computed from loaded or reconstructed factor.
            double neg_log_marginal_likelihood{0.0};
            /// @brief Mutable reusable query scratch buffers avoiding allocations on repeated predict_into().
            mutable QueryWorkspace<P> query_ws;
            /// @brief Temporary typed prediction buffer used to promote SinglePrecision outputs to double.
            mutable Prediction<Refine> tmp_pred;
        };

        /// @brief Constructs LoadedTypedState<P> from parsed config and mapped safetensors.
        /// @details Applies restored transforms to raw (x, y), checks finiteness, and either binds zero-copy
        /// mmap F64 / owned F32 factors when has_factor is true or reconstructs L and alpha via factor_and_mll()
        /// when has_factor is false.
        /// @tparam P Target precision policy matching cfg.precision_kind.
        /// @param[in] cfg Parsed checkpoint metadata and cloned transforms.
        /// @param[in] st Validated MappedSafetensors handle keeping mapped memory alive.
        /// @param[in] x_raw Raw column-major training features in double precision (n * d).
        /// @param[in] y_raw Raw training targets in double precision (n).
        /// @param[out] out_is_mmap Output flag set true iff L is backed directly by zero-copy mmap.
        /// @param[out] out_factor_jitter Output adopted diagonal jitter matching the built factor.
        /// @return Constructed LoadedTypedState<P> on success, or GprError on transform, tensor, or factor failure.
        /// @retval GprErrorCode::PersistFailed When transforms fail, tensor validation fails, or L_ii <= 0.
        /// @retval GprErrorCode::CholeskyFailed When factor reconstruction fails when has_factor is false.
        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<LoadedTypedState<P>, GprError> build_typed_state(
            const detail::ParsedConfig& cfg,
            const std::shared_ptr<const detail::MappedSafetensors>& st,
            std::span<const double> x_raw,
            std::span<const double> y_raw,
            bool& out_is_mmap,
            double& out_factor_jitter
        )
        {
            using Storage = P::Storage;
            using Refine = P::Refine;

            const std::size_t n = cfg.n;
            const std::size_t d = cfg.d;
            if (!cfg.kernel_spec.has_value() || !cfg.likelihood.has_value())
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Config, "missing kernel or likelihood configuration")
                );
            }

            // Re-apply fitted input and target transforms to raw double tensors and verify finiteness.
            std::vector<double> x_trans(x_raw.begin(), x_raw.end());
            if (auto ap = cfg.x_transform->apply(x_trans, n, d); !ap.has_value())
            {
                return std::unexpected(std::move(ap).error());
            }
            std::vector<double> y_trans(y_raw.begin(), y_raw.end());
            if (auto tf = cfg.y_transform->transform(y_trans); !tf.has_value())
            {
                return std::unexpected(std::move(tf).error());
            }
            for (const double v : x_trans)
            {
                if (!std::isfinite(v))
                {
                    return std::unexpected(
                        GprError::persist_failed(
                            PersistErrorKind::Tensor, "non-finite value after applying x_transform"
                        )
                    );
                }
            }
            for (const double v : y_trans)
            {
                if (!std::isfinite(v))
                {
                    return std::unexpected(
                        GprError::persist_failed(
                            PersistErrorKind::Tensor, "non-finite value after applying y_transform"
                        )
                    );
                }
            }

            LoadedTypedState<P> state;
            {
                auto ck =
                    std::make_shared<CompiledKernel<Storage>>(CompiledKernel<Storage>::from_spec(*cfg.kernel_spec));
                ck->set_kernel_exp(cfg.kernel_exp);
                state.compiled_kernel = std::move(ck);
            }

            state.x_train.resize(x_trans.size());
            for (std::size_t i = 0; i < x_trans.size(); ++i)
            {
                state.x_train[i] = static_cast<Storage>(x_trans[i]);
            }
            state.y_transformed.resize(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                state.y_transformed[i] = static_cast<Refine>(y_trans[i]);
            }

            if (cfg.has_factor)
            {
                auto rfp_len = checked_rfp_size(n);
                if (!rfp_len.has_value())
                {
                    return std::unexpected(std::move(rfp_len).error());
                }
                const std::array<std::size_t, 1> rfp_shape{*rfp_len};
                const std::array<std::size_t, 2> dense_shape{n, n};
                const std::array<std::size_t, 1> a_shape{n};
                const bool is_rfp_layout = (cfg.factor_layout == detail::FactorLayout::Rfp);
                bool load_f64_for_mixed = false;
                if constexpr (std::same_as<Storage, float> && std::same_as<Refine, double>)
                {
                    const auto dtype = st->dtype_of("l");
                    if (!dtype.has_value())
                    {
                        return std::unexpected(
                            GprError::persist_failed(PersistErrorKind::Tensor, "missing tensor in model.safetensors")
                        );
                    }
                    if (*dtype == detail::TensorDtype::F64)
                    {
                        load_f64_for_mixed = true;
                    }
                }
                if (is_rfp_layout)
                {
                    // Bind persisted RFP factor L directly via zero-copy mmap for F64 (DoublePrecision or
                    // MixedPrecision fallback), or copy F32 Storage.
                    if (std::same_as<Storage, double> || load_f64_for_mixed)
                    {
                        auto l_sp = st->read_f64("l", rfp_shape);
                        if (!l_sp.has_value())
                        {
                            return std::unexpected(std::move(l_sp).error());
                        }
                        if constexpr (std::same_as<Storage, double>)
                        {
                            state.l_view = *l_sp;
                        }
                        else
                        {
                            state.l_f64_view = *l_sp;
                        }
                        out_is_mmap = true;
                    }
                    else
                    {
                        auto l_sp = st->read_f32("l", rfp_shape);
                        if (!l_sp.has_value())
                        {
                            return std::unexpected(std::move(l_sp).error());
                        }
                        state.l_owned.assign(l_sp->begin(), l_sp->end());
                        state.l_view = state.l_owned;
                        out_is_mmap = false;
                    }
                }
                else
                {
                    // Legacy dense [n, n] layout: validate finiteness via read_f64/read_f32 and pack lower triangle.
                    if (std::same_as<Storage, double> || load_f64_for_mixed)
                    {
                        auto l_sp = st->read_f64("l", dense_shape);
                        if (!l_sp.has_value())
                        {
                            return std::unexpected(std::move(l_sp).error());
                        }
                        std::span<const double> l_dense = *l_sp;
                        if constexpr (std::same_as<Storage, double>)
                        {
                            state.l_owned.resize(*rfp_len);
                            if (auto pk = linalg::rfp::dense_lower_to_rfp(
                                    MatrixRef<double>(l_dense.data(), n, n, n), RfpMut<double>(state.l_owned.data(), n)
                                );
                                !pk.has_value())
                            {
                                return std::unexpected(std::move(pk).error());
                            }
                            state.l_view = state.l_owned;
                        }
                        else
                        {
                            state.l_f64_owned.resize(*rfp_len);
                            if (auto pk = linalg::rfp::dense_lower_to_rfp(
                                    MatrixRef<double>(l_dense.data(), n, n, n),
                                    RfpMut<double>(state.l_f64_owned.data(), n)
                                );
                                !pk.has_value())
                            {
                                return std::unexpected(std::move(pk).error());
                            }
                            state.l_f64_view = state.l_f64_owned;
                        }
                    }
                    else if constexpr (!std::same_as<Storage, double>)
                    {
                        auto l_sp = st->read_f32("l", dense_shape);
                        if (!l_sp.has_value())
                        {
                            return std::unexpected(std::move(l_sp).error());
                        }
                        std::span<const float> l_dense = *l_sp;
                        state.l_owned.resize(*rfp_len);
                        if (auto pk = linalg::rfp::dense_lower_to_rfp(
                                MatrixRef<float>(l_dense.data(), n, n, n), RfpMut<float>(state.l_owned.data(), n)
                            );
                            !pk.has_value())
                        {
                            return std::unexpected(std::move(pk).error());
                        }
                        state.l_view = state.l_owned;
                    }
                    out_is_mmap = false;
                }
                if constexpr (std::same_as<Refine, double>)
                {
                    auto a_sp = st->read_f64("alpha", a_shape);
                    if (!a_sp.has_value())
                    {
                        return std::unexpected(std::move(a_sp).error());
                    }
                    state.alpha_owned.assign(a_sp->begin(), a_sp->end());
                    state.alpha_view = state.alpha_owned;
                }
                else
                {
                    auto a_sp = st->read_f32("alpha", a_shape);
                    if (!a_sp.has_value())
                    {
                        return std::unexpected(std::move(a_sp).error());
                    }
                    state.alpha_owned.assign(a_sp->begin(), a_sp->end());
                    state.alpha_view = state.alpha_owned;
                }
                // Validate positive Cholesky diagonal entries via RfpRef and compute MLL for extracted payloads.
                double quad = 0.0;
                double log_det = 0.0;
                if (!state.l_f64_view.empty())
                {
                    const RfpRef<double> l_rfp(state.l_f64_view.data(), n);
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        quad += static_cast<double>(state.y_transformed[i]) * static_cast<double>(state.alpha_view[i]);
                        const double l_ii = l_rfp(i, i);
                        if (!(l_ii > 0.0) || !std::isfinite(l_ii))
                        {
                            return std::unexpected(
                                GprError::persist_failed(
                                    PersistErrorKind::Tensor, "loaded Cholesky factor has non-positive diagonal"
                                )
                            );
                        }
                        log_det += std::log(l_ii);
                    }
                }
                else
                {
                    const RfpRef<Storage> l_rfp(state.l_view.data(), n);
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        quad += static_cast<double>(state.y_transformed[i]) * static_cast<double>(state.alpha_view[i]);
                        const auto l_ii = static_cast<double>(l_rfp(i, i));
                        if (!(l_ii > 0.0) || !std::isfinite(l_ii))
                        {
                            return std::unexpected(
                                GprError::persist_failed(
                                    PersistErrorKind::Tensor, "loaded Cholesky factor has non-positive diagonal"
                                )
                            );
                        }
                        log_det += std::log(l_ii);
                    }
                }
                const double log_2pi = std::log(2.0 * std::numbers::pi);
                state.neg_log_marginal_likelihood = (0.5 * quad) + log_det + (0.5 * static_cast<double>(n) * log_2pi);
                if (std::same_as<P, MixedPrecision<ReevaluateKernel>> || !state.l_f64_view.empty())
                {
                    auto ck64 =
                        std::make_shared<CompiledKernel<double>>(CompiledKernel<double>::from_spec(*cfg.kernel_spec));
                    ck64->set_kernel_exp(cfg.kernel_exp);
                    state.compiled_kernel_f64 = std::move(ck64);
                    state.x_train_f64 = std::move(x_trans);
                }
                out_factor_jitter = cfg.factor_jitter;
                return state;
            }

            // Reconstruct L and alpha from transformed data and saved configuration (has_factor == false).
            out_is_mmap = false;
            auto jitter_to_use = cfg.jitter;
            if (cfg.factor_jitter > 0.0)
            {
                auto fj = JitterPolicy::fixed(cfg.factor_jitter);
                if (fj.has_value())
                {
                    jitter_to_use = *fj;
                }
            }
            if constexpr (std::same_as<P, MixedPrecision<ReevaluateKernel>>)
            {
                const MatrixRef<double> x_f64_ref(x_trans.data(), n, d, n);
                const MatrixRef<float> x_f32_ref(state.x_train.data(), n, d, n);
                auto res = cxxgpr::detail::factor_mixed_reevaluate_transformed(
                    *cfg.kernel_spec, *cfg.likelihood, jitter_to_use, cfg.kernel_exp, cfg.factor_jitter, x_f64_ref,
                    x_f32_ref, y_trans, *state.compiled_kernel
                );
                if (!res.has_value())
                {
                    return std::unexpected(std::move(res).error());
                }
                state.compiled_kernel_f64 = std::move(res->compiled_kernel_f64);
                state.x_train_f64 = std::move(x_trans);
                state.l_owned = std::move(res->l_factor);
                state.l_view = state.l_owned;
                state.l_f64_owned = std::move(res->l_factor_f64);
                state.l_f64_view = state.l_f64_owned;
                state.alpha_owned = std::move(res->alpha);
                state.alpha_view = state.alpha_owned;
                state.neg_log_marginal_likelihood = res->neg_log_marginal_likelihood;
                out_factor_jitter = res->factor_jitter;
                return state;
            }
            else if constexpr (std::same_as<P, MixedPrecision<PromoteStorage>>)
            {
                const MatrixRef<double> x_f64_ref(x_trans.data(), n, d, n);
                const MatrixRef<float> x_f32_ref(state.x_train.data(), n, d, n);
                auto res = cxxgpr::detail::factor_mixed_promote_transformed(
                    *cfg.kernel_spec, *cfg.likelihood, jitter_to_use, cfg.kernel_exp, x_f64_ref, x_f32_ref, y_trans,
                    *state.compiled_kernel
                );
                if (!res.has_value())
                {
                    return std::unexpected(std::move(res).error());
                }
                state.compiled_kernel_f64 = std::move(res->compiled_kernel_f64);
                if (!res->l_factor_f64.empty())
                {
                    state.x_train_f64 = std::move(x_trans);
                }
                state.l_owned = std::move(res->l_factor);
                state.l_view = state.l_owned;
                state.l_f64_owned = std::move(res->l_factor_f64);
                state.l_f64_view = state.l_f64_owned;
                state.alpha_owned = std::move(res->alpha);
                state.alpha_view = state.alpha_owned;
                state.neg_log_marginal_likelihood = res->neg_log_marginal_likelihood;
                out_factor_jitter = res->factor_jitter;
                return state;
            }
            else
            {
                auto buffers = FitBuffers<P>::create(
                    n, FitPolicy{.distance_cache = cfg.distance_cache, .cholesky_buffer = CholeskyBuffer::Retain}
                );
                if (!buffers.has_value())
                {
                    return std::unexpected(std::move(buffers).error());
                }
                std::vector<Storage> y_storage(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    y_storage[i] = static_cast<Storage>(y_trans[i]);
                }
                const MatrixRef<Storage> x_ref(state.x_train.data(), n, d, n);
                auto mll = factor_and_mll(
                    *state.compiled_kernel, *cfg.likelihood, x_ref, y_storage, jitter_to_use, *buffers, 0U
                );
                if (!mll.has_value())
                {
                    return std::unexpected(std::move(mll).error());
                }
                state.neg_log_marginal_likelihood = *mll;
                state.l_owned = std::move(buffers->core.k_matrix);
                state.l_view = state.l_owned;

                state.alpha_owned.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    state.alpha_owned[i] = static_cast<Refine>(buffers->core.rhs[i]);
                }
                state.alpha_view = state.alpha_owned;
                out_factor_jitter = buffers->core.factor_jitter;
                return state;
            }
        }

        /// @brief Validates, stages, transforms, and casts a query matrix into a loaded state's query workspace.
        /// @details Grows st.query_ws when needed, copies xs column-major into query_xs while checking
        /// finiteness, applies in_tf to exactly the first m * d staged values, and casts them to Storage in
        /// query_x. The workspace only grows, so every access is bounded by m * d rather than by the vector
        /// sizes; a smaller batch may therefore follow a larger one on the same loaded model.
        /// @tparam P Precision policy active in st.
        /// @param[in] st Loaded typed precision state owning the mutable query workspace.
        /// @param[in] in_tf Restored fitted input feature transform.
        /// @param[in] n Training sample count n.
        /// @param[in] d Training feature dimension d.
        /// @param[in] xs_var Column-major query feature matrix (m x d), double or float.
        /// @return Column-major MatrixRef<Storage> (m x d) backed by st.query_ws.query_x, or GprError.
        /// @retval GprErrorCode::EmptyInput When xs is empty or null.
        /// @retval GprErrorCode::DimensionMismatch When xs.cols() != d.
        /// @retval GprErrorCode::NonFiniteInput When xs contains NaN or Inf.
        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<MatrixRef<typename P::Storage>, GprError> stage_loaded_query(
            const LoadedTypedState<P>& st,
            const transform::FittedInputTransform& in_tf,
            std::size_t n,
            std::size_t d,
            cxxgpr::detail::PointMatrixRef xs_var
        )
        {
            using Storage = P::Storage;

            return std::visit(
                [&](auto xs) -> std::expected<MatrixRef<Storage>, GprError>
            {
                if (xs.is_empty() || xs.data() == nullptr)
                {
                    return std::unexpected(GprError::empty_input());
                }
                const std::size_t m = xs.rows();
                if (xs.cols() != d)
                {
                    return std::unexpected(GprError::dimension_mismatch(xs.cols(), d));
                }
                // ensure() rejects an overflowing m * d before any buffer is indexed below.
                if (auto ens = st.query_ws.ensure(n, m, d, st.compiled_kernel->nested_depth()); !ens.has_value())
                {
                    return std::unexpected(std::move(ens).error());
                }
                // Copy/widen query coordinates column-major while checking finiteness before transform.
                for (std::size_t col = 0; col < d; ++col)
                {
                    for (std::size_t row = 0; row < m; ++row)
                    {
                        const auto val = static_cast<double>(xs(row, col));
                        if (!std::isfinite(val))
                        {
                            return std::unexpected(GprError::non_finite_input());
                        }
                        st.query_ws.query_xs[(col * m) + row] = val;
                    }
                }
                // The transform checks its span length against m * d, so pass exactly the staged prefix.
                const std::size_t md = m * d;
                const std::span<double> staged(st.query_ws.query_xs.data(), md);
                if (auto ap = in_tf.apply(staged, m, d); !ap.has_value())
                {
                    return std::unexpected(std::move(ap).error());
                }
                for (std::size_t i = 0; i < md; ++i)
                {
                    st.query_ws.query_x[i] = static_cast<Storage>(st.query_ws.query_xs[i]);
                }
                return MatrixRef<Storage>(st.query_ws.query_x.data(), m, d, m);
            }, xs_var
            );
        }

        /// @brief Evaluates double-promoted posterior mean and variance on a loaded precision state.
        /// @details Validates xs, applies in_tf, casts to Storage, invokes detail::predict_diagonal_into<P>() with
        /// FactorValidation::AlreadyValidated (the factor was checked once by load), promotes float outputs to double
        /// when Refine is float, and applies tgt_tf inverse mean and variance transforms.
        /// @tparam P Precision policy active in st.
        /// @param[in] st Loaded typed precision state owning compiled kernel, factor view, and query workspace.
        /// @param[in] lik Restored Gaussian observation noise likelihood.
        /// @param[in] in_tf Restored fitted input feature transform.
        /// @param[in] tgt_tf Restored fitted target transform.
        /// @param[in] n Training sample count n.
        /// @param[in] d Training feature dimension d.
        /// @param[in] xs Column-major query feature matrix (m x d) in double or float precision.
        /// @param[in] options Prediction variance controls.
        /// @param[out] out Destination double-precision Prediction struct populated on the original target scale.
        /// @return Empty expected on success, or GprError on query validation, prediction, or transform failure.
        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<void, GprError> loaded_predict_typed(
            const LoadedTypedState<P>& st,
            const GaussianLikelihood& lik,
            const transform::FittedInputTransform& in_tf,
            const transform::FittedTargetTransform& tgt_tf,
            std::size_t n,
            std::size_t d,
            cxxgpr::detail::PointMatrixRef xs,
            const PredictOptions& options,
            Prediction<double>& out
        )
        {
            using Storage = P::Storage;
            using Refine = P::Refine;

            auto xq = stage_loaded_query(st, in_tf, n, d, xs);
            if (!xq.has_value())
            {
                return std::unexpected(std::move(xq).error());
            }
            const MatrixRef<Storage> xq_ref = *xq;
            const std::size_t m = xq_ref.rows();
            const MatrixRef<Storage> x_train_ref(st.x_train.data(), n, d, n);
            const RfpRef<Storage> l_ref(st.l_view.data(), n);

            // Predict directly into out for double Refine, or promote via tmp_pred for SinglePrecision.
            if constexpr (std::same_as<Refine, double>)
            {
                if (!st.l_f64_view.empty() && st.compiled_kernel_f64 && st.x_train_f64.size() == n * d)
                {
                    const MatrixRef<double> x_train_f64_ref(st.x_train_f64.data(), n, d, n);
                    const MatrixRef<double> xq_f64_ref(st.query_ws.query_xs.data(), m, d, m);
                    const RfpRef<double> l_f64_ref(st.l_f64_view.data(), n);
                    if (auto pr = cxxgpr::detail::predict_f64_fallback_into(
                            *st.compiled_kernel_f64, lik, x_train_f64_ref, l_f64_ref, st.alpha_view, xq_f64_ref,
                            options, st.query_ws, out
                        );
                        !pr.has_value())
                    {
                        return pr;
                    }
                }
                else
                {
                    // The factor was validated when the model was loaded (finite, positive diagonal), so skip the
                    // per-call rescan of the whole lower triangle.
                    if (auto pr = cxxgpr::detail::predict_diagonal_into<P>(
                            *st.compiled_kernel, lik, x_train_ref, l_ref, st.alpha_view, xq_ref, options, st.query_ws,
                            out, linalg::detail::FactorValidation::AlreadyValidated
                        );
                        !pr.has_value())
                    {
                        return pr;
                    }
                    if constexpr (std::same_as<P, MixedPrecision<ReevaluateKernel>>)
                    {
                        if (st.compiled_kernel_f64 && st.x_train_f64.size() == n * d)
                        {
                            const MatrixRef<double> x_train_f64_ref(st.x_train_f64.data(), n, d, n);
                            const MatrixRef<double> xq_f64_ref(st.query_ws.query_xs.data(), m, d, m);
                            if (auto mr = cxxgpr::detail::compute_reeval_cross_mean_f64(
                                    *st.compiled_kernel_f64, x_train_f64_ref, xq_f64_ref, st.alpha_view, st.query_ws,
                                    out.mean
                                );
                                !mr.has_value())
                            {
                                return mr;
                            }
                        }
                    }
                }
            }
            else
            {
                if (auto pr = cxxgpr::detail::predict_diagonal_into<P>(
                        *st.compiled_kernel, lik, x_train_ref, l_ref, st.alpha_view, xq_ref, options, st.query_ws,
                        st.tmp_pred, linalg::detail::FactorValidation::AlreadyValidated
                    );
                    !pr.has_value())
                {
                    return pr;
                }
                out.mean.resize(m);
                out.variance.resize(m);
                for (std::size_t i = 0; i < m; ++i)
                {
                    out.mean[i] = static_cast<double>(st.tmp_pred.mean[i]);
                    out.variance[i] = static_cast<double>(st.tmp_pred.variance[i]);
                }
                out.variance_kind = st.tmp_pred.variance_kind;
            }
            if (auto im = tgt_tf.inverse_transform_mean(out.mean); !im.has_value())
            {
                return im;
            }
            return tgt_tf.inverse_transform_variance(out.variance);
        }

        /// @brief Computes double-promoted joint predictive covariance on a loaded precision state.
        /// @tparam P Precision policy active in st.
        /// @param[in] st Loaded typed precision state.
        /// @param[in] lik Restored Gaussian observation noise likelihood.
        /// @param[in] in_tf Restored fitted input feature transform.
        /// @param[in] tgt_tf Restored fitted target transform.
        /// @param[in] n Training sample count n.
        /// @param[in] d Training feature dimension d.
        /// @param[in] xs Query coordinates in double or float precision.
        /// @param[in] options Prediction variance controls.
        /// @return Double-promoted PredictiveCovariance on original scale, or GprError.
        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<PredictiveCovariance<double>, GprError> loaded_predict_cov_typed(
            const LoadedTypedState<P>& st,
            const GaussianLikelihood& lik,
            const transform::FittedInputTransform& in_tf,
            const transform::FittedTargetTransform& tgt_tf,
            std::size_t n,
            std::size_t d,
            cxxgpr::detail::PointMatrixRef xs,
            const PredictOptions& options
        )
        {
            using Storage = P::Storage;
            auto xq = stage_loaded_query(st, in_tf, n, d, xs);
            if (!xq.has_value())
            {
                return std::unexpected(std::move(xq).error());
            }
            const MatrixRef<Storage> xq_ref = *xq;
            const std::size_t m = xq_ref.rows();
            if constexpr (std::same_as<typename P::Refine, double>)
            {
                if (!st.l_f64_view.empty() && st.compiled_kernel_f64 && st.x_train_f64.size() == n * d)
                {
                    const MatrixRef<double> x_train_f64_ref(st.x_train_f64.data(), n, d, n);
                    const MatrixRef<double> xq_f64_ref(st.query_ws.query_xs.data(), m, d, m);
                    const RfpRef<double> l_f64_ref(st.l_f64_view.data(), n);
                    auto cov_res = cxxgpr::detail::predict_covariance_f64_fallback(
                        *st.compiled_kernel_f64, lik, x_train_f64_ref, l_f64_ref, st.alpha_view, xq_f64_ref, options
                    );
                    if (!cov_res.has_value())
                    {
                        return cov_res;
                    }
                    if (auto im = tgt_tf.inverse_transform_mean(cov_res->mean); !im.has_value())
                    {
                        return std::unexpected(std::move(im).error());
                    }
                    if (auto ic = tgt_tf.inverse_transform_covariance(cov_res->covariance); !ic.has_value())
                    {
                        return std::unexpected(std::move(ic).error());
                    }
                    return cov_res;
                }
            }
            const MatrixRef<Storage> x_train_ref(st.x_train.data(), n, d, n);
            const RfpRef<Storage> l_ref(st.l_view.data(), n);
            auto cov_res = cxxgpr::predict_covariance<P>(
                *st.compiled_kernel, lik, x_train_ref, l_ref, st.alpha_view, xq_ref, options, st.query_ws
            );
            if (!cov_res.has_value())
            {
                return std::unexpected(std::move(cov_res).error());
            }
            PredictiveCovariance<double> out{
                .mean = std::vector<double>(cov_res->mean.begin(), cov_res->mean.end()),
                .covariance = std::vector<double>(cov_res->covariance.begin(), cov_res->covariance.end()),
                .n_points = m,
                .variance_kind = cov_res->variance_kind,
            };
            if constexpr (std::same_as<P, MixedPrecision<ReevaluateKernel>>)
            {
                if (st.compiled_kernel_f64 && st.x_train_f64.size() == n * d)
                {
                    const MatrixRef<double> x_train_f64_ref(st.x_train_f64.data(), n, d, n);
                    const MatrixRef<double> xq_f64_ref(st.query_ws.query_xs.data(), m, d, m);
                    if (auto mr = cxxgpr::detail::compute_reeval_cross_mean_f64(
                            *st.compiled_kernel_f64, x_train_f64_ref, xq_f64_ref, st.alpha_view, st.query_ws, out.mean
                        );
                        !mr.has_value())
                    {
                        return std::unexpected(std::move(mr).error());
                    }
                }
            }
            if (auto im = tgt_tf.inverse_transform_mean(out.mean); !im.has_value())
            {
                return std::unexpected(std::move(im).error());
            }
            if (auto ic = tgt_tf.inverse_transform_covariance(out.covariance); !ic.has_value())
            {
                return std::unexpected(std::move(ic).error());
            }
            return out;
        }

        /// @brief Draws double-promoted posterior samples on a loaded precision state.
        /// @tparam P Precision policy active in st.
        /// @param[in] st Loaded typed precision state.
        /// @param[in] lik Restored Gaussian observation noise likelihood.
        /// @param[in] in_tf Restored fitted input feature transform.
        /// @param[in] tgt_tf Restored fitted target transform.
        /// @param[in] n Training sample count n.
        /// @param[in] d Training feature dimension d.
        /// @param[in] xs Query coordinates in double or float precision.
        /// @param[in] n_draws Number of posterior draws to generate.
        /// @param[in] seed Deterministic PRNG seed.
        /// @param[in] options Prediction variance controls.
        /// @param[in] jitter Optional predictive covariance jitter override.
        /// @return Double sample matrix (m x n_draws) on original scale, or GprError.
        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<std::vector<double>, GprError> loaded_sample_typed(
            const LoadedTypedState<P>& st,
            const GaussianLikelihood& lik,
            const transform::FittedInputTransform& in_tf,
            const transform::FittedTargetTransform& tgt_tf,
            std::size_t n,
            std::size_t d,
            cxxgpr::detail::PointMatrixRef xs,
            std::size_t n_draws,
            std::uint64_t seed,
            const PredictOptions& options,
            std::optional<JitterPolicy> jitter
        )
        {
            using Storage = P::Storage;
            auto xq = stage_loaded_query(st, in_tf, n, d, xs);
            if (!xq.has_value())
            {
                return std::unexpected(std::move(xq).error());
            }
            const MatrixRef<Storage> xq_ref = *xq;
            const std::size_t m = xq_ref.rows();
            const MatrixRef<Storage> x_train_ref(st.x_train.data(), n, d, n);
            const RfpRef<Storage> l_ref(st.l_view.data(), n);
            std::vector<double> out;
            if constexpr (std::same_as<typename P::Refine, double>)
            {
                if (!st.l_f64_view.empty() && st.compiled_kernel_f64 && st.x_train_f64.size() == n * d)
                {
                    const MatrixRef<double> x_train_f64_ref(st.x_train_f64.data(), n, d, n);
                    const MatrixRef<double> xq_f64_ref(st.query_ws.query_xs.data(), m, d, m);
                    const RfpRef<double> l_f64_ref(st.l_f64_view.data(), n);
                    auto raw_draws = cxxgpr::detail::sample_f64_fallback(
                        *st.compiled_kernel_f64, lik, x_train_f64_ref, l_f64_ref, st.alpha_view, xq_f64_ref, n_draws,
                        seed, options, jitter
                    );
                    if (!raw_draws.has_value())
                    {
                        return std::unexpected(std::move(raw_draws).error());
                    }
                    out = std::move(*raw_draws);
                }
                else if constexpr (std::same_as<P, MixedPrecision<ReevaluateKernel>>)
                {
                    if (st.compiled_kernel_f64 && st.x_train_f64.size() == n * d)
                    {
                        auto cov_res = cxxgpr::predict_covariance<P>(
                            *st.compiled_kernel, lik, x_train_ref, l_ref, st.alpha_view, xq_ref, options, st.query_ws
                        );
                        if (!cov_res.has_value())
                        {
                            return std::unexpected(std::move(cov_res).error());
                        }
                        const MatrixRef<double> x_train_f64_ref(st.x_train_f64.data(), n, d, n);
                        const MatrixRef<double> xq_f64_ref(st.query_ws.query_xs.data(), m, d, m);
                        if (auto mr = cxxgpr::detail::compute_reeval_cross_mean_f64(
                                *st.compiled_kernel_f64, x_train_f64_ref, xq_f64_ref, st.alpha_view, st.query_ws,
                                cov_res->mean
                            );
                            !mr.has_value())
                        {
                            return std::unexpected(std::move(mr).error());
                        }
                        const JitterPolicy jit = jitter.has_value() ? *jitter : cxxgpr::detail::default_sample_jitter();
                        auto raw_draws = cxxgpr::detail::draw_samples_from_covariance<double>(
                            std::move(*cov_res), n_draws, seed, jit
                        );
                        if (!raw_draws.has_value())
                        {
                            return std::unexpected(std::move(raw_draws).error());
                        }
                        out = std::move(*raw_draws);
                    }
                    else
                    {
                        auto raw_draws = cxxgpr::sample<P>(
                            *st.compiled_kernel, lik, x_train_ref, l_ref, st.alpha_view, xq_ref, n_draws, seed, options,
                            st.query_ws, jitter
                        );
                        if (!raw_draws.has_value())
                        {
                            return std::unexpected(std::move(raw_draws).error());
                        }
                        out.assign(raw_draws->begin(), raw_draws->end());
                    }
                }
                else
                {
                    auto raw_draws = cxxgpr::sample<P>(
                        *st.compiled_kernel, lik, x_train_ref, l_ref, st.alpha_view, xq_ref, n_draws, seed, options,
                        st.query_ws, jitter
                    );
                    if (!raw_draws.has_value())
                    {
                        return std::unexpected(std::move(raw_draws).error());
                    }
                    out.assign(raw_draws->begin(), raw_draws->end());
                }
            }
            else
            {
                auto raw_draws = cxxgpr::sample<P>(
                    *st.compiled_kernel, lik, x_train_ref, l_ref, st.alpha_view, xq_ref, n_draws, seed, options,
                    st.query_ws, jitter
                );
                if (!raw_draws.has_value())
                {
                    return std::unexpected(std::move(raw_draws).error());
                }
                out.assign(raw_draws->begin(), raw_draws->end());
            }
            for (std::size_t draw = 0; draw < n_draws; ++draw)
            {
                const std::span<double> slice(out.data() + (draw * m), m);
                if (auto im = tgt_tf.inverse_transform_mean(slice); !im.has_value())
                {
                    return std::unexpected(std::move(im).error());
                }
            }
            return out;
        }

    }  // namespace

    /// @brief Registers a custom kernel factory under persist_id.
    /// @param[in] persist_id Unique extension identifier outside the reserved prefix.
    /// @param[in] factory Deserialization callback constructing CustomKernel from JSON state.
    /// @return Empty expected on success, or PersistFailed(InvalidPersistId).
    std::expected<void, GprError> PersistRegistry::register_kernel(std::string persist_id, CustomKernelFactory factory)
    {
        return register_impl(kernels_, std::move(persist_id), std::move(factory));
    }

    /// @brief Registers a custom unfitted input transform factory under persist_id.
    /// @param[in] persist_id Unique extension identifier outside the reserved prefix.
    /// @param[in] factory Deserialization callback constructing UnfittedInputTransform from JSON state.
    /// @return Empty expected on success, or PersistFailed(InvalidPersistId).
    std::expected<void, GprError> PersistRegistry::register_unfitted_input(
        std::string persist_id, UnfittedInputFactory factory
    )
    {
        return register_impl(unfitted_inputs_, std::move(persist_id), std::move(factory));
    }

    /// @brief Registers a custom fitted input transform factory under persist_id.
    /// @param[in] persist_id Unique extension identifier outside the reserved prefix.
    /// @param[in] factory Deserialization callback constructing FittedInputTransform from JSON state.
    /// @return Empty expected on success, or PersistFailed(InvalidPersistId).
    std::expected<void, GprError> PersistRegistry::register_fitted_input(
        std::string persist_id, FittedInputFactory factory
    )
    {
        return register_impl(fitted_inputs_, std::move(persist_id), std::move(factory));
    }

    /// @brief Registers a custom unfitted target transform factory under persist_id.
    /// @param[in] persist_id Unique extension identifier outside the reserved prefix.
    /// @param[in] factory Deserialization callback constructing UnfittedTargetTransform from JSON state.
    /// @return Empty expected on success, or PersistFailed(InvalidPersistId).
    std::expected<void, GprError> PersistRegistry::register_unfitted_target(
        std::string persist_id, UnfittedTargetFactory factory
    )
    {
        return register_impl(unfitted_targets_, std::move(persist_id), std::move(factory));
    }

    /// @brief Registers a custom fitted target transform factory under persist_id.
    /// @param[in] persist_id Unique extension identifier outside the reserved prefix.
    /// @param[in] factory Deserialization callback constructing FittedTargetTransform from JSON state.
    /// @return Empty expected on success, or PersistFailed(InvalidPersistId).
    std::expected<void, GprError> PersistRegistry::register_fitted_target(
        std::string persist_id, FittedTargetFactory factory
    )
    {
        return register_impl(fitted_targets_, std::move(persist_id), std::move(factory));
    }

    /// @brief Registers a custom optimizer factory under persist_id.
    /// @param[in] persist_id Unique extension identifier outside the reserved prefix.
    /// @param[in] factory Deserialization callback constructing CustomOptimizerHandle from JSON state.
    /// @return Empty expected on success, or PersistFailed(InvalidPersistId).
    std::expected<void, GprError> PersistRegistry::register_optimizer(
        std::string persist_id, CustomOptimizerFactory factory
    )
    {
        return register_impl(optimizers_, std::move(persist_id), std::move(factory));
    }

    /// @brief Looks up and invokes a registered custom kernel factory by persist_id.
    /// @param[in] persist_id Custom kernel identifier from config.json.
    /// @param[in] state_json Serialized JSON state string passed to the factory.
    /// @return Constructed CustomKernel or PersistFailed(UnregisteredId) / factory error.
    std::expected<CustomKernel, GprError> PersistRegistry::create_kernel(
        std::string_view persist_id, std::string_view state_json
    ) const
    {
        return create_impl(kernels_, persist_id, state_json);
    }

    /// @brief Looks up and invokes a registered custom unfitted input transform factory by persist_id.
    /// @param[in] persist_id Custom transform identifier from config.json.
    /// @param[in] state_json Serialized JSON state string passed to the factory.
    /// @return Constructed UnfittedInputTransform or PersistFailed(UnregisteredId) / factory error.
    std::expected<std::unique_ptr<transform::UnfittedInputTransform>, GprError> PersistRegistry::create_unfitted_input(
        std::string_view persist_id, std::string_view state_json
    ) const
    {
        return create_impl(unfitted_inputs_, persist_id, state_json);
    }

    /// @brief Looks up and invokes a registered custom fitted input transform factory by persist_id.
    /// @param[in] persist_id Custom transform identifier from config.json.
    /// @param[in] state_json Serialized JSON state string passed to the factory.
    /// @return Constructed FittedInputTransform or PersistFailed(UnregisteredId) / factory error.
    std::expected<std::unique_ptr<transform::FittedInputTransform>, GprError> PersistRegistry::create_fitted_input(
        std::string_view persist_id, std::string_view state_json
    ) const
    {
        return create_impl(fitted_inputs_, persist_id, state_json);
    }

    /// @brief Looks up and invokes a registered custom unfitted target transform factory by persist_id.
    /// @param[in] persist_id Custom transform identifier from config.json.
    /// @param[in] state_json Serialized JSON state string passed to the factory.
    /// @return Constructed UnfittedTargetTransform or PersistFailed(UnregisteredId) / factory error.
    std::expected<std::unique_ptr<transform::UnfittedTargetTransform>, GprError> PersistRegistry::
        create_unfitted_target(std::string_view persist_id, std::string_view state_json) const
    {
        return create_impl(unfitted_targets_, persist_id, state_json);
    }

    /// @brief Looks up and invokes a registered custom fitted target transform factory by persist_id.
    /// @param[in] persist_id Custom transform identifier from config.json.
    /// @param[in] state_json Serialized JSON state string passed to the factory.
    /// @return Constructed FittedTargetTransform or PersistFailed(UnregisteredId) / factory error.
    std::expected<std::unique_ptr<transform::FittedTargetTransform>, GprError> PersistRegistry::create_fitted_target(
        std::string_view persist_id, std::string_view state_json
    ) const
    {
        return create_impl(fitted_targets_, persist_id, state_json);
    }

    /// @brief Looks up and invokes a registered custom optimizer factory by persist_id.
    /// @param[in] persist_id Custom optimizer identifier from config.json.
    /// @param[in] state_json Serialized JSON state string passed to the factory.
    /// @return Constructed CustomOptimizerHandle or PersistFailed(UnregisteredId) / factory error.
    std::expected<CustomOptimizerHandle, GprError> PersistRegistry::create_optimizer(
        std::string_view persist_id, std::string_view state_json
    ) const
    {
        return create_impl(optimizers_, persist_id, state_json);
    }

    /// @brief Immutable checkpoint implementation shared across LoadedGpr copies.
    /// @details Owns restored configuration, transforms, mapped Safetensors handle, raw training data,
    /// and the single populated precision-typed state optional matching precision_kind.
    struct LoadedGpr::Impl
    {
        /// @brief Number of training samples n.
        std::size_t n{0};
        /// @brief Number of training feature dimensions d.
        std::size_t d{0};
        /// @brief True if checkpoint included serialized l and alpha tensors.
        bool has_factor{false};
        /// @brief True if the active F64 Cholesky factor is directly backed by read-only mmap.
        bool has_mmap_factor{false};
        /// @brief Accepted diagonal jitter offset recorded during factorization.
        double factor_jitter{0.0};
        /// @brief Active precision policy tag restored from config.json.
        PersistPrecisionKind precision_kind{PersistPrecisionKind::Double};
        /// @brief Restored exponential evaluation backend.
        KernelExp kernel_exp{KernelExp::Accurate};
        /// @brief Restored training distance cache policy.
        DistanceCachePolicy distance_cache{DistanceCachePolicy::Cached};
        /// @brief Restored kernel specification and hyperparameters.
        KernelSpec kernel_spec;
        /// @brief Restored Gaussian observation noise likelihood.
        GaussianLikelihood likelihood;
        /// @brief Restored Cholesky jitter policy.
        JitterPolicy jitter;
        /// @brief Restored unfitted input transform prototype for extract_payload().
        std::unique_ptr<transform::UnfittedInputTransform> x_unfitted;
        /// @brief Restored fitted input transform for query preprocessing.
        std::unique_ptr<transform::FittedInputTransform> x_transform;
        /// @brief Restored unfitted target transform prototype for extract_payload().
        std::unique_ptr<transform::UnfittedTargetTransform> y_unfitted;
        /// @brief Restored fitted target transform for inverse prediction scaling.
        std::unique_ptr<transform::FittedTargetTransform> y_transform;
        /// @brief Shared memory-mapped Safetensors archive keeping F64 mmap spans valid.
        std::shared_ptr<const detail::MappedSafetensors> safetensors;
        /// @brief Owned raw column-major double training features (n * d).
        std::vector<double> x_raw;
        /// @brief Owned raw double training targets (n).
        std::vector<double> y_raw;
        /// @brief Active typed state when precision_kind == Double.
        std::optional<LoadedTypedState<DoublePrecision>> double_state;
        /// @brief Active typed state when precision_kind == Single.
        std::optional<LoadedTypedState<SinglePrecision>> single_state;
        /// @brief Active typed state when precision_kind == MixedPromote.
        std::optional<LoadedTypedState<MixedPrecision<PromoteStorage>>> mixed_promote_state;
        /// @brief Active typed state when precision_kind == MixedReevaluate.
        std::optional<LoadedTypedState<MixedPrecision<ReevaluateKernel>>> mixed_reeval_state;
        /// @brief Optional optimizer configuration restored from config.json.
        std::optional<detail::OptimizerVariant> optimizer;
        /// @brief Compact JSON text of the persisted optimizer section for inspection/logging.
        std::optional<std::string> optimizer_config_json;
    };

    /// @brief Destroys LoadedGpr out-of-line where LoadedGpr::Impl is complete.
    LoadedGpr::~LoadedGpr() = default;

    namespace
    {

        /// @brief Visits the active LoadedTypedState<P> inside impl matching impl.precision_kind.
        /// @tparam ImplT LoadedGpr::Impl type.
        /// @tparam Fn Polymorphic callable accepting const LoadedTypedState<P>&.
        /// @param[in] impl Immutable LoadedGpr implementation instance.
        /// @param[in] fn Generic visitor invoked with the active typed state optional.
        /// @return Result returned by fn, or PersistFailed(Config) if the expected typed state is unset.
        template <typename ImplT, typename Fn> [[nodiscard]] auto with_typed_state(const ImplT& impl, Fn&& fn)
        {
            using Ret = decltype(fn(*impl.double_state));
            auto call_opt = [&](const auto& opt) -> Ret
            {
                if (!opt.has_value())
                {
                    return std::unexpected(
                        GprError::persist_failed(PersistErrorKind::Config, "missing typed precision state")
                    );
                }
                return fn(*opt);
            };
            // Dispatch dynamically on precision_kind to the single populated typed state optional.
            switch (impl.precision_kind)
            {
                case PersistPrecisionKind::Double:
                    return call_opt(impl.double_state);
                case PersistPrecisionKind::Single:
                    return call_opt(impl.single_state);
                case PersistPrecisionKind::MixedPromote:
                    return call_opt(impl.mixed_promote_state);
                case PersistPrecisionKind::MixedReevaluate:
                    return call_opt(impl.mixed_reeval_state);
            }
            return Ret(
                std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Config, "invalid precision state in LoadedGpr")
                )
            );
        }

    }  // namespace

    /// @brief Loads and validates a persisted Exact GPR directory (config.json and model.safetensors).
    /// @details Parses config.json, memory-maps model.safetensors, verifies raw x and y F64 tensors,
    /// and initializes the active LoadedTypedState (via zero-copy mmap for F64 factors or Cholesky
    /// reconstruction when has_factor is false).
    /// @param[in] dir Directory containing config.json and model.safetensors.
    /// @param[in] registry Extension registry providing factories for custom kernels and transforms.
    /// @return LoadedGpr handle on success, or GprError on I/O, schema, version, tensor, or factor failure.
    /// @retval GprErrorCode::PersistFailed When config, safetensors, or registry resolution fails.
    /// @retval GprErrorCode::UnsupportedPersistVersion When artifact format_version != FORMAT_VERSION.
    /// @retval GprErrorCode::CholeskyFailed When factor reconstruction fails when has_factor is false.
    std::expected<LoadedGpr, GprError> LoadedGpr::load(
        const std::filesystem::path& dir, const PersistRegistry& registry
    )
    {
        // Load and validate config.json schema before memory-mapping model.safetensors.
        auto cfg = detail::parse_config_json(dir / "config.json", registry);
        if (!cfg.has_value())
        {
            return std::unexpected(std::move(cfg).error());
        }
        auto st = detail::MappedSafetensors::open(dir / "model.safetensors");
        if (!st.has_value())
        {
            return std::unexpected(std::move(st).error());
        }
        if (auto paired = detail::check_save_id_pairing(cfg->save_id, (*st)->save_id()); !paired.has_value())
        {
            return std::unexpected(std::move(paired).error());
        }

        // Validate mandatory raw F64 training tensors x (n x d) and y (n).
        const std::array<std::size_t, 2> x_shape{cfg->n, cfg->d};
        const std::array<std::size_t, 1> y_shape{cfg->n};
        auto x_sp = (*st)->read_f64("x", x_shape);
        if (!x_sp.has_value())
        {
            return std::unexpected(std::move(x_sp).error());
        }
        auto y_sp = (*st)->read_f64("y", y_shape);
        if (!y_sp.has_value())
        {
            return std::unexpected(std::move(y_sp).error());
        }

        if (!cfg->kernel_spec.has_value() || !cfg->likelihood.has_value())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Config, "missing kernel or likelihood configuration")
            );
        }

        auto impl = std::make_shared<Impl>(Impl{
            .n = cfg->n,
            .d = cfg->d,
            .has_factor = cfg->has_factor,
            .has_mmap_factor = false,
            .factor_jitter = cfg->factor_jitter,
            .precision_kind = cfg->precision_kind,
            .kernel_exp = cfg->kernel_exp,
            .distance_cache = cfg->distance_cache,
            .kernel_spec = std::move(*cfg->kernel_spec),
            .likelihood = *cfg->likelihood,
            .jitter = cfg->jitter,
            .x_unfitted = std::move(cfg->x_unfitted),
            .x_transform = std::move(cfg->x_transform),
            .y_unfitted = std::move(cfg->y_unfitted),
            .y_transform = std::move(cfg->y_transform),
            .safetensors = *st,
            .x_raw = std::vector<double>(x_sp->begin(), x_sp->end()),
            .y_raw = std::vector<double>(y_sp->begin(), y_sp->end()),
            .double_state = std::nullopt,
            .single_state = std::nullopt,
            .mixed_promote_state = std::nullopt,
            .mixed_reeval_state = std::nullopt,
            .optimizer = std::move(cfg->optimizer),
            .optimizer_config_json = std::move(cfg->optimizer_config_json),
        });

        detail::ParsedConfig cfg_view{
            .n = impl->n,
            .d = impl->d,
            .has_factor = impl->has_factor,
            .factor_layout = cfg->factor_layout,
            .factor_jitter = impl->factor_jitter,
            .precision_kind = impl->precision_kind,
            .kernel_exp = impl->kernel_exp,
            .distance_cache = impl->distance_cache,
            .kernel_spec = impl->kernel_spec,
            .likelihood = impl->likelihood,
            .jitter = impl->jitter,
            .x_unfitted = impl->x_unfitted->clone(),
            .x_transform = impl->x_transform->clone(),
            .y_unfitted = impl->y_unfitted->clone(),
            .y_transform = impl->y_transform->clone(),
            .distance_kernel = std::nullopt,
            .distance_with_points = false,
            .save_id = std::nullopt,
            .optimizer = std::nullopt,
            .optimizer_config_json = std::nullopt,
        };

        // Construct only the precision-typed state matching precision_kind.
        switch (impl->precision_kind)
        {
            case PersistPrecisionKind::Double:
            {
                auto s = build_typed_state<DoublePrecision>(
                    cfg_view, *st, impl->x_raw, impl->y_raw, impl->has_mmap_factor, impl->factor_jitter
                );
                if (!s.has_value())
                {
                    return std::unexpected(std::move(s).error());
                }
                impl->double_state = std::move(*s);
                break;
            }
            case PersistPrecisionKind::Single:
            {
                auto s = build_typed_state<SinglePrecision>(
                    cfg_view, *st, impl->x_raw, impl->y_raw, impl->has_mmap_factor, impl->factor_jitter
                );
                if (!s.has_value())
                {
                    return std::unexpected(std::move(s).error());
                }
                impl->single_state = std::move(*s);
                break;
            }
            case PersistPrecisionKind::MixedPromote:
            {
                auto s = build_typed_state<MixedPrecision<PromoteStorage>>(
                    cfg_view, *st, impl->x_raw, impl->y_raw, impl->has_mmap_factor, impl->factor_jitter
                );
                if (!s.has_value())
                {
                    return std::unexpected(std::move(s).error());
                }
                impl->mixed_promote_state = std::move(*s);
                break;
            }
            case PersistPrecisionKind::MixedReevaluate:
            {
                auto s = build_typed_state<MixedPrecision<ReevaluateKernel>>(
                    cfg_view, *st, impl->x_raw, impl->y_raw, impl->has_mmap_factor, impl->factor_jitter
                );
                if (!s.has_value())
                {
                    return std::unexpected(std::move(s).error());
                }
                impl->mixed_reeval_state = std::move(*s);
                break;
            }
        }

        return LoadedGpr(std::move(impl));
    }

    /// @brief Returns the number of training samples n.
    /// @return Training sample count n.
    std::size_t LoadedGpr::n() const noexcept
    {
        return impl_->n;
    }

    /// @brief Returns the number of training features d.
    /// @return Training feature dimension d.
    std::size_t LoadedGpr::d() const noexcept
    {
        return impl_->d;
    }

    /// @brief Returns the persisted precision policy tag.
    /// @return Active PersistPrecisionKind.
    PersistPrecisionKind LoadedGpr::precision_kind() const noexcept
    {
        return impl_->precision_kind;
    }

    /// @brief Returns true if checkpoint tensors l and alpha were loaded from disk.
    /// @return True when config.json recorded has_factor == true.
    bool LoadedGpr::has_factor() const noexcept
    {
        return impl_->has_factor;
    }

    /// @brief Returns true if the Cholesky factor is backed directly by a read-only mmap view.
    /// @return True for DoublePrecision checkpoints loaded with has_factor == true.
    bool LoadedGpr::has_mmap_factor() const noexcept
    {
        return impl_->has_mmap_factor;
    }

    /// @brief Returns the accepted Cholesky diagonal jitter offset.
    /// @return Recorded diagonal jitter scalar.
    double LoadedGpr::factor_jitter() const noexcept
    {
        return impl_->factor_jitter;
    }

    /// @brief Returns the restored kernel specification.
    /// @return Constant reference to KernelSpec.
    const KernelSpec& LoadedGpr::kernel_spec() const noexcept
    {
        return impl_->kernel_spec;
    }

    /// @brief Returns the restored Gaussian observation noise likelihood.
    /// @return Constant reference to GaussianLikelihood.
    const GaussianLikelihood& LoadedGpr::likelihood() const noexcept
    {
        return impl_->likelihood;
    }

    /// @brief Returns the restored Cholesky stabilization jitter policy.
    /// @return Constant reference to JitterPolicy.
    const JitterPolicy& LoadedGpr::jitter() const noexcept
    {
        return impl_->jitter;
    }

    /// @brief Returns the restored exponential evaluation backend.
    /// @return Configured KernelExp mode.
    KernelExp LoadedGpr::kernel_exp() const noexcept
    {
        return impl_->kernel_exp;
    }

    /// @brief Returns the restored distance matrix caching policy.
    /// @return Configured DistanceCachePolicy.
    DistanceCachePolicy LoadedGpr::distance_cache_policy() const noexcept
    {
        return impl_->distance_cache;
    }

    /// @brief Returns true if the checkpoint recorded an optimizer configuration in config.json.
    /// @return True when an optimizer section was present.
    bool LoadedGpr::has_optimizer() const noexcept
    {
        return impl_->optimizer.has_value();
    }

    /// @brief Returns the persisted optimizer kind when present in config.json.
    /// @return PersistOptimizerKind tag, or std::nullopt when absent.
    std::optional<PersistOptimizerKind> LoadedGpr::optimizer_kind() const noexcept
    {
        if (!impl_->optimizer.has_value())
        {
            return std::nullopt;
        }
        return detail::optimizer_kind_of(*impl_->optimizer);
    }

    /// @brief Returns the compact JSON serialization of the persisted optimizer section.
    /// @return JSON text view, or std::nullopt when absent.
    std::optional<std::string_view> LoadedGpr::optimizer_config_json() const noexcept
    {
        if (!impl_->optimizer_config_json.has_value())
        {
            return std::nullopt;
        }
        return std::string_view(*impl_->optimizer_config_json);
    }

    /// @brief Returns the persist_id of a persisted custom optimizer.
    /// @return Identifier view when custom, or std::nullopt otherwise.
    std::optional<std::string_view> LoadedGpr::custom_optimizer_persist_id() const noexcept
    {
        if (!impl_->optimizer.has_value())
        {
            return std::nullopt;
        }
        const auto* custom = std::get_if<detail::CustomOptimizerDesc>(&*impl_->optimizer);
        if (custom == nullptr)
        {
            return std::nullopt;
        }
        return std::string_view(custom->persist_id);
    }

    /// @brief Returns the serialized state string of a persisted custom optimizer.
    /// @return State string view when custom, or std::nullopt otherwise.
    std::optional<std::string_view> LoadedGpr::custom_optimizer_state_json() const noexcept
    {
        if (!impl_->optimizer.has_value())
        {
            return std::nullopt;
        }
        const auto* custom = std::get_if<detail::CustomOptimizerDesc>(&*impl_->optimizer);
        if (custom == nullptr)
        {
            return std::nullopt;
        }
        return std::string_view(custom->state_json);
    }

    /// @brief Returns a pointer to the persisted optimizer descriptor, or nullptr when absent.
    /// @return Non-owning pointer to OptimizerVariant or nullptr.
    const detail::OptimizerVariant* LoadedGpr::saved_optimizer() const noexcept
    {
        return impl_->optimizer.has_value() ? &*impl_->optimizer : nullptr;
    }

    namespace
    {

        /// @brief Resolves a persisted OptimizerVariant into a runnable CustomOptimizerHandle and optimize flag.
        /// @param[in] opt Persisted optimizer descriptor.
        /// @param[in] registry Extension registry consulted only for Custom optimizers.
        /// @return Pair of (CustomOptimizerHandle, should_optimize) or GprError.
        [[nodiscard]] std::expected<std::pair<CustomOptimizerHandle, bool>, GprError> resolve_optimizer_handle(
            const detail::OptimizerVariant& opt, const PersistRegistry& registry
        )
        {
            return std::visit(
                [&registry](const auto& o) -> std::expected<std::pair<CustomOptimizerHandle, bool>, GprError>
            {
                using T = std::decay_t<decltype(o)>;
                if constexpr (std::same_as<T, detail::CustomOptimizerDesc>)
                {
                    auto handle = registry.create_optimizer(o.persist_id, o.state_json);
                    if (!handle.has_value())
                    {
                        return std::unexpected(std::move(handle).error());
                    }
                    if (!handle->optimize)
                    {
                        return std::unexpected(
                            GprError::persist_failed(
                                PersistErrorKind::Config, "custom optimizer factory returned empty optimize callback"
                            )
                        );
                    }
                    return std::pair<CustomOptimizerHandle, bool>{std::move(*handle), true};
                }
                else
                {
                    const bool should_opt = !std::same_as<T, optimizer::Fixed>;
                    CustomOptimizerHandle h{
                        .optimize = [o](optimizer::TwiceDifferentiable& obj, std::span<const double> init)
                    { return cxxgpr::detail::invoke_optimizer(o, obj, init); },
                        .uses_change_indices = optimizer_uses_change_indices_v<T>,
                        .value_only = std::same_as<T, optimizer::NelderMead>
                            || std::same_as<T, optimizer::FastSimulatedAnnealing>,
                    };
                    return std::pair<CustomOptimizerHandle, bool>{std::move(h), should_opt};
                }
            }, opt
            );
        }

        /// @brief Builds a LoadedTypedState<P> owning all buffers produced by a fresh FittedPayload<P>.
        /// @tparam P Precision policy.
        /// @param[in,out] payload Freshly trained payload whose vectors are moved into the state.
        /// @return Owned LoadedTypedState<P> with spans bound to its owned vectors.
        template <PrecisionPolicyConcept P>
        [[nodiscard]] LoadedTypedState<P> typed_state_from_payload(cxxgpr::detail::FittedPayload<P>& payload)
        {
            LoadedTypedState<P> st;
            st.compiled_kernel = std::move(payload.compiled_kernel);
            st.compiled_kernel_f64 = std::move(payload.compiled_kernel_f64);
            st.x_train = std::move(payload.x_train);
            st.x_train_f64 = std::move(payload.x_train_f64);
            st.y_transformed = std::move(payload.y_transformed);
            st.l_owned = std::move(payload.l_factor);
            st.l_view = std::span<const typename P::Storage>(st.l_owned);
            st.l_f64_owned = std::move(payload.l_factor_f64);
            st.l_f64_view = std::span<const double>(st.l_f64_owned);
            st.alpha_owned = std::move(payload.alpha);
            st.alpha_view = std::span<const typename P::Refine>(st.alpha_owned);
            st.neg_log_marginal_likelihood = payload.neg_log_marginal_likelihood;
            return st;
        }

        /// @brief Runs type-erased refit for a single precision policy P and populates a fresh LoadedGpr::Impl.
        /// @tparam P Precision policy matching src.precision_kind.
        /// @tparam ImplT LoadedGpr::Impl type.
        /// @param[in] src Source LoadedGpr::Impl.
        /// @param[in] x New training features.
        /// @param[in] y New training targets.
        /// @param[in] handle Resolved optimizer callback and trait flags.
        /// @param[in] should_optimize False for Fixed optimizer, true otherwise.
        /// @return Fresh LoadedGpr::Impl on success, or GprError.
        template <PrecisionPolicyConcept P, typename ImplT>
        [[nodiscard]] std::expected<std::shared_ptr<const ImplT>, GprError> refit_for_precision(
            const ImplT& src,
            MatrixRef<double> x,
            std::span<const double> y,
            CustomOptimizerHandle& handle,
            bool should_optimize
        )
        {
            const cxxgpr::detail::TrainConfig<P> cfg{
                .kernel_spec = src.kernel_spec,
                .likelihood = src.likelihood,
                .jitter = src.jitter,
                .input_transform = *src.x_unfitted,
                .target_transform = *src.y_unfitted,
                .kernel_exp = src.kernel_exp,
                .fit_policy = FitPolicy{src.distance_cache, CholeskyBuffer::Retain},
                .optimize = should_optimize,
                .use_change_indices = handle.uses_change_indices,
                .value_only = handle.value_only,
            };
            auto cb = [](void* ctx, optimizer::TwiceDifferentiable& obj,
                          std::span<const double> init) -> std::expected<optimizer::OptimizerResult, GprError>
            {
                return (*static_cast<CustomOptimizerHandle*>(ctx)).optimize(obj, init);
            };
            auto payload = cxxgpr::detail::train_or_factor_payload<P>(cfg, x, y, cb, &handle);
            if (!payload.has_value())
            {
                return std::unexpected(std::move(payload).error());
            }

            auto next = std::make_shared<ImplT>(ImplT{
                .n = payload->n_train,
                .d = payload->n_features,
                .has_factor = true,
                .has_mmap_factor = false,
                .factor_jitter = payload->factor_jitter,
                .precision_kind = src.precision_kind,
                .kernel_exp = src.kernel_exp,
                .distance_cache = src.distance_cache,
                .kernel_spec = std::move(payload->kernel_spec),
                .likelihood = payload->likelihood,
                .jitter = src.jitter,
                .x_unfitted = src.x_unfitted->clone(),
                .x_transform = std::move(payload->input_transform),
                .y_unfitted = src.y_unfitted->clone(),
                .y_transform = std::move(payload->target_transform),
                .safetensors = nullptr,
                .x_raw = std::move(payload->x_raw),
                .y_raw = std::move(payload->y_raw),
                .double_state = std::nullopt,
                .single_state = std::nullopt,
                .mixed_promote_state = std::nullopt,
                .mixed_reeval_state = std::nullopt,
                .optimizer = src.optimizer,
                .optimizer_config_json = src.optimizer_config_json,
            });
            if constexpr (std::same_as<P, DoublePrecision>)
            {
                next->double_state = typed_state_from_payload<P>(*payload);
            }
            else if constexpr (std::same_as<P, SinglePrecision>)
            {
                next->single_state = typed_state_from_payload<P>(*payload);
            }
            else if constexpr (std::same_as<P, MixedPrecision<PromoteStorage>>)
            {
                next->mixed_promote_state = typed_state_from_payload<P>(*payload);
            }
            else
            {
                next->mixed_reeval_state = typed_state_from_payload<P>(*payload);
            }
            return next;
        }

        /// @brief Saves a LoadedGpr with or without its factor tensors.
        /// @tparam ImplT LoadedGpr::Impl type.
        /// @param[in] impl Immutable LoadedGpr implementation.
        /// @param[in] dir Target checkpoint directory path.
        /// @param[in] registry Custom extension registry.
        /// @param[in] with_factor Whether to persist L and alpha tensors.
        /// @return Empty expected on success, or GprError.
        template <typename ImplT>
        [[nodiscard]] std::expected<void, GprError> save_loaded_impl(
            const ImplT& impl, const std::filesystem::path& dir, const PersistRegistry& registry, bool with_factor
        )
        {
            std::span<const double> l_f64;
            std::span<const float> l_f32;
            std::span<const double> alpha_f64;
            std::span<const float> alpha_f32;
            if (with_factor)
            {
                auto bind_res = with_typed_state(
                    impl, [&](const auto& st) -> std::expected<void, GprError>
                {
                    using StateT = std::decay_t<decltype(st)>;
                    if constexpr (std::same_as<typename StateT::Storage, double>)
                    {
                        l_f64 = st.l_view;
                    }
                    else if (!st.l_f64_view.empty())
                    {
                        l_f64 = st.l_f64_view;
                    }
                    else
                    {
                        l_f32 = st.l_view;
                    }
                    if constexpr (std::same_as<typename StateT::Refine, double>)
                    {
                        alpha_f64 = st.alpha_view;
                    }
                    else
                    {
                        alpha_f32 = st.alpha_view;
                    }
                    return {};
                }
                );
                if (!bind_res.has_value())
                {
                    return std::unexpected(std::move(bind_res).error());
                }
            }
            const detail::SaveInput input{
                .n_train = impl.n,
                .n_features = impl.d,
                .has_factor = with_factor,
                .precision_kind = impl.precision_kind,
                .kernel_exp = impl.kernel_exp,
                .distance_cache = impl.distance_cache,
                .factor_jitter = impl.factor_jitter,
                .kernel_spec = impl.kernel_spec,
                .likelihood = impl.likelihood,
                .jitter = impl.jitter,
                .unfitted_input = *impl.x_unfitted,
                .fitted_input = *impl.x_transform,
                .unfitted_target = *impl.y_unfitted,
                .fitted_target = *impl.y_transform,
                .x_raw = impl.x_raw,
                .y_raw = impl.y_raw,
                .l_f64 = l_f64,
                .l_f32 = l_f32,
                .alpha_f64 = alpha_f64,
                .alpha_f32 = alpha_f32,
                .optimizer = impl.optimizer.has_value() ? &*impl.optimizer : nullptr,
            };
            return detail::save_model_impl(input, dir, registry);
        }

    }  // namespace

    /// @brief Refits this LoadedGpr on new training data using its persisted precision policy and optimizer.
    /// @param[in] x Column-major training feature matrix (n x d).
    /// @param[in] y Training target vector (length n).
    /// @param[in] registry Registry supplying custom optimizer factories when optimizer_kind() == Custom.
    /// @return Newly fitted LoadedGpr, or GprError leaving *this unchanged.
    std::expected<LoadedGpr, GprError> LoadedGpr::refit(
        MatrixRef<double> x, std::span<const double> y, const PersistRegistry& registry
    ) const
    {
        if (!impl_->optimizer.has_value())
        {
            return std::unexpected(
                GprError::persist_failed(
                    PersistErrorKind::Config, "checkpoint does not contain a persisted optimizer configuration"
                )
            );
        }
        auto resolved = resolve_optimizer_handle(*impl_->optimizer, registry);
        if (!resolved.has_value())
        {
            return std::unexpected(std::move(resolved).error());
        }
        auto& [handle, should_opt] = *resolved;
        std::expected<std::shared_ptr<const Impl>, GprError> next =
            std::unexpected(GprError::persist_failed(PersistErrorKind::Config, "invalid precision state in LoadedGpr"));
        switch (impl_->precision_kind)
        {
            case PersistPrecisionKind::Double:
                next = refit_for_precision<DoublePrecision>(*impl_, x, y, handle, should_opt);
                break;
            case PersistPrecisionKind::Single:
                next = refit_for_precision<SinglePrecision>(*impl_, x, y, handle, should_opt);
                break;
            case PersistPrecisionKind::MixedPromote:
                next = refit_for_precision<MixedPrecision<PromoteStorage>>(*impl_, x, y, handle, should_opt);
                break;
            case PersistPrecisionKind::MixedReevaluate:
                next = refit_for_precision<MixedPrecision<ReevaluateKernel>>(*impl_, x, y, handle, should_opt);
                break;
        }
        if (!next.has_value())
        {
            return std::unexpected(std::move(next).error());
        }
        return LoadedGpr(std::move(*next));
    }

    /// @brief Atomically persists a LoadedGpr without factor tensors.
    /// @param[in] model Loaded or refitted LoadedGpr.
    /// @param[in] dir Target checkpoint directory path.
    /// @param[in] registry Custom extension registry.
    /// @return Empty expected on success, or GprError.
    std::expected<void, GprError> save(
        const LoadedGpr& model, const std::filesystem::path& dir, const PersistRegistry& registry
    )
    {
        return save_loaded_impl(*model.impl_, dir, registry, false);
    }

    /// @brief Atomically persists a LoadedGpr with its factor L and weights alpha.
    /// @param[in] model Loaded or refitted LoadedGpr.
    /// @param[in] dir Target checkpoint directory path.
    /// @param[in] registry Custom extension registry.
    /// @return Empty expected on success, or GprError.
    std::expected<void, GprError> save_with_factor(
        const LoadedGpr& model, const std::filesystem::path& dir, const PersistRegistry& registry
    )
    {
        return save_loaded_impl(*model.impl_, dir, registry, true);
    }

    /// @brief Computes double-promoted posterior mean and variance into out.
    /// @param[in] xs Column-major query feature matrix (m x d).
    /// @param[out] out Destination double-precision Prediction struct.
    /// @param[in] options Optional prediction variance controls.
    /// @return Empty expected on success, or GprError on query validation or transform failure.
    std::expected<void, GprError> LoadedGpr::predict_into(
        MatrixRef<double> xs, Prediction<double>& out, const PredictOptions& options
    ) const
    {
        return with_typed_state(
            *impl_, [&](const auto& st)
        {
            return loaded_predict_typed(
                st, impl_->likelihood, *impl_->x_transform, *impl_->y_transform, impl_->n, impl_->d,
                cxxgpr::detail::PointMatrixRef(xs), options, out
            );
        }
        );
    }

    /// @brief Computes double-promoted posterior mean and diagonal variance on single-precision queries.
    /// @param[in] xs Column-major float query feature matrix (m x d).
    /// @param[out] out Destination double-precision Prediction struct.
    /// @param[in] options Optional prediction variance controls.
    /// @return Empty expected on success, or GprError on query validation or transform failure.
    std::expected<void, GprError> LoadedGpr::predict_into(
        MatrixRef<float> xs, Prediction<double>& out, const PredictOptions& options
    ) const
    {
        return with_typed_state(
            *impl_, [&](const auto& st)
        {
            return loaded_predict_typed(
                st, impl_->likelihood, *impl_->x_transform, *impl_->y_transform, impl_->n, impl_->d,
                cxxgpr::detail::PointMatrixRef(xs), options, out
            );
        }
        );
    }

    /// @brief Allocates and computes double-promoted posterior mean and diagonal variance.
    /// @param[in] xs Column-major query feature matrix (m x d).
    /// @param[in] options Optional prediction variance controls.
    /// @return Double-precision Prediction on the original target scale, or GprError on failure.
    std::expected<Prediction<double>, GprError> LoadedGpr::predict(
        MatrixRef<double> xs, const PredictOptions& options
    ) const
    {
        Prediction<double> out;
        if (auto r = predict_into(xs, out, options); !r.has_value())
        {
            return std::unexpected(std::move(r).error());
        }
        return out;
    }

    /// @brief Allocates and computes double-promoted posterior mean and diagonal variance on float queries.
    /// @param[in] xs Column-major float query feature matrix (m x d).
    /// @param[in] options Optional prediction variance controls.
    /// @return Double-precision Prediction on the original target scale, or GprError on failure.
    std::expected<Prediction<double>, GprError> LoadedGpr::predict(
        MatrixRef<float> xs, const PredictOptions& options
    ) const
    {
        Prediction<double> out;
        if (auto r = predict_into(xs, out, options); !r.has_value())
        {
            return std::unexpected(std::move(r).error());
        }
        return out;
    }

    /// @brief Computes double-promoted posterior mean and full m x m covariance matrix.
    /// @param[in] xs Column-major query feature matrix (m x d).
    /// @param[in] options Optional prediction variance controls.
    /// @return Double-precision PredictiveCovariance on the original target scale, or GprError on failure.
    std::expected<PredictiveCovariance<double>, GprError> LoadedGpr::predict_covariance(
        MatrixRef<double> xs, const PredictOptions& options
    ) const
    {
        return with_typed_state(
            *impl_, [&](const auto& st)
        {
            return loaded_predict_cov_typed(
                st, impl_->likelihood, *impl_->x_transform, *impl_->y_transform, impl_->n, impl_->d,
                cxxgpr::detail::PointMatrixRef(xs), options
            );
        }
        );
    }

    /// @brief Computes double-promoted posterior mean and full m x m covariance matrix on float queries.
    /// @param[in] xs Column-major float query feature matrix (m x d).
    /// @param[in] options Optional prediction variance controls.
    /// @return Double-precision PredictiveCovariance on the original target scale, or GprError on failure.
    std::expected<PredictiveCovariance<double>, GprError> LoadedGpr::predict_covariance(
        MatrixRef<float> xs, const PredictOptions& options
    ) const
    {
        return with_typed_state(
            *impl_, [&](const auto& st)
        {
            return loaded_predict_cov_typed(
                st, impl_->likelihood, *impl_->x_transform, *impl_->y_transform, impl_->n, impl_->d,
                cxxgpr::detail::PointMatrixRef(xs), options
            );
        }
        );
    }

    /// @brief Draws deterministic posterior samples promoted to double precision on the original target scale.
    /// @param[in] xs Column-major query feature matrix (m x d).
    /// @param[in] n_draws Number of posterior draws to generate.
    /// @param[in] seed Deterministic PRNG seed.
    /// @param[in] options Optional prediction variance controls.
    /// @param[in] jitter Optional predictive covariance jitter override.
    /// @return Column-major double sample matrix (m x n_draws), or GprError on validation or Cholesky failure.
    std::expected<std::vector<double>, GprError> LoadedGpr::sample(
        MatrixRef<double> xs,
        std::size_t n_draws,
        std::uint64_t seed,
        const PredictOptions& options,
        std::optional<JitterPolicy> jitter
    ) const
    {
        return with_typed_state(
            *impl_, [&](const auto& st)
        {
            return loaded_sample_typed(
                st, impl_->likelihood, *impl_->x_transform, *impl_->y_transform, impl_->n, impl_->d,
                cxxgpr::detail::PointMatrixRef(xs), n_draws, seed, options, jitter
            );
        }
        );
    }

    /// @brief Draws deterministic posterior samples on single-precision query features.
    /// @param[in] xs Column-major float query feature matrix (m x d).
    /// @param[in] n_draws Number of posterior draws to generate.
    /// @param[in] seed Deterministic PRNG seed.
    /// @param[in] options Optional prediction variance controls.
    /// @param[in] jitter Optional predictive covariance jitter override.
    /// @return Column-major double sample matrix (m x n_draws), or GprError on validation or Cholesky failure.
    std::expected<std::vector<double>, GprError> LoadedGpr::sample(
        MatrixRef<float> xs,
        std::size_t n_draws,
        std::uint64_t seed,
        const PredictOptions& options,
        std::optional<JitterPolicy> jitter
    ) const
    {
        return with_typed_state(
            *impl_, [&](const auto& st)
        {
            return loaded_sample_typed(
                st, impl_->likelihood, *impl_->x_transform, *impl_->y_transform, impl_->n, impl_->d,
                cxxgpr::detail::PointMatrixRef(xs), n_draws, seed, options, jitter
            );
        }
        );
    }

    /// @brief Computes double-promoted closed-form Leave-One-Out predictive moments on the original scale.
    /// @param[in] options Optional prediction variance controls.
    /// @return Double-precision LOO Prediction on the original target scale, or GprError on failure.
    std::expected<Prediction<double>, GprError> LoadedGpr::loo_predict(const PredictOptions& options) const
    {
        auto loo_typed =
            [&]<PrecisionPolicyConcept P>(const LoadedTypedState<P>& st) -> std::expected<Prediction<double>, GprError>
        {
            using Storage = P::Storage;
            Prediction<double> out;
            if constexpr (std::same_as<typename P::Refine, double>)
            {
                if (!st.l_f64_view.empty())
                {
                    const RfpRef<double> l_f64_ref(st.l_f64_view.data(), impl_->n);
                    auto loo = cxxgpr::loo_predict<DoublePrecision>(
                        impl_->likelihood, l_f64_ref, st.alpha_view, st.y_transformed, options
                    );
                    if (!loo.has_value())
                    {
                        return std::unexpected(std::move(loo).error());
                    }
                    out = std::move(*loo);
                }
                else
                {
                    const RfpRef<Storage> l_ref(st.l_view.data(), impl_->n);
                    auto loo =
                        cxxgpr::loo_predict<P>(impl_->likelihood, l_ref, st.alpha_view, st.y_transformed, options);
                    if (!loo.has_value())
                    {
                        return std::unexpected(std::move(loo).error());
                    }
                    out = std::move(*loo);
                }
            }
            else
            {
                const RfpRef<Storage> l_ref(st.l_view.data(), impl_->n);
                auto loo = cxxgpr::loo_predict<P>(impl_->likelihood, l_ref, st.alpha_view, st.y_transformed, options);
                if (!loo.has_value())
                {
                    return std::unexpected(std::move(loo).error());
                }
                // Promote LOO outputs to double before inverse target scaling.
                out = Prediction<double>{
                    .mean = std::vector<double>(loo->mean.begin(), loo->mean.end()),
                    .variance = std::vector<double>(loo->variance.begin(), loo->variance.end()),
                    .variance_kind = loo->variance_kind,
                };
            }
            if (auto im = impl_->y_transform->inverse_transform_mean(out.mean); !im.has_value())
            {
                return std::unexpected(std::move(im).error());
            }
            if (auto iv = impl_->y_transform->inverse_transform_variance(out.variance); !iv.has_value())
            {
                return std::unexpected(std::move(iv).error());
            }
            return out;
        };

        return with_typed_state(*impl_, loo_typed);
    }

    /// @brief Copies restored state into an owned FittedPayload<P> decoupled from mmap lifetimes.
    /// @tparam P Target precision policy matching impl_->precision_kind.
    /// @param[out] out_unfitted_in Output pointer populated with cloned unfitted input transform.
    /// @param[out] out_unfitted_tgt Output pointer populated with cloned unfitted target transform.
    /// @return Owned FittedPayload<P> populated from impl_.
    template <PrecisionPolicyConcept P>
    std::expected<cxxgpr::detail::FittedPayload<P>, GprError> LoadedGpr::extract_payload(
        std::unique_ptr<transform::UnfittedInputTransform>& out_unfitted_in,
        std::unique_ptr<transform::UnfittedTargetTransform>& out_unfitted_tgt
    ) const
    {
        out_unfitted_in = impl_->x_unfitted->clone();
        out_unfitted_tgt = impl_->y_unfitted->clone();

        // Select the typed state matching P after precision_kind() check in into_fitted().
        const auto& st = [&]() -> const LoadedTypedState<P>&
        {
            if constexpr (std::same_as<P, DoublePrecision>)
            {
                return *impl_->double_state;
            }
            else if constexpr (std::same_as<P, SinglePrecision>)
            {
                return *impl_->single_state;
            }
            else if constexpr (std::same_as<P, MixedPrecision<PromoteStorage>>)
            {
                return *impl_->mixed_promote_state;
            }
            else
            {
                return *impl_->mixed_reeval_state;
            }
        }();

        // Copy l_view and alpha_view into owned vectors so FittedGpr has no dependency on mapped memory.
        return cxxgpr::detail::FittedPayload<P>{
            .kernel_spec = impl_->kernel_spec,
            .likelihood = impl_->likelihood,
            .compiled_kernel = st.compiled_kernel,
            .compiled_kernel_f64 = st.compiled_kernel_f64,
            .input_transform = impl_->x_transform->clone(),
            .target_transform = impl_->y_transform->clone(),
            .x_raw = impl_->x_raw,
            .y_raw = impl_->y_raw,
            .x_train = st.x_train,
            .x_train_f64 = st.x_train_f64,
            .y_transformed = st.y_transformed,
            .l_factor = std::vector<typename P::Storage>(st.l_view.begin(), st.l_view.end()),
            .l_factor_f64 = std::vector<double>(st.l_f64_view.begin(), st.l_f64_view.end()),
            .alpha = std::vector<typename P::Refine>(st.alpha_view.begin(), st.alpha_view.end()),
            .n_train = impl_->n,
            .n_features = impl_->d,
            .factor_jitter = impl_->factor_jitter,
            .neg_log_marginal_likelihood = st.neg_log_marginal_likelihood,
            .refinement_summary = std::nullopt,
            .optimizer_result = {},
        };
    }

    template std::expected<cxxgpr::detail::FittedPayload<DoublePrecision>, GprError> LoadedGpr::extract_payload<
        DoublePrecision>(
        std::unique_ptr<transform::UnfittedInputTransform>&, std::unique_ptr<transform::UnfittedTargetTransform>&
    ) const;
    template std::expected<cxxgpr::detail::FittedPayload<SinglePrecision>, GprError> LoadedGpr::extract_payload<
        SinglePrecision>(
        std::unique_ptr<transform::UnfittedInputTransform>&, std::unique_ptr<transform::UnfittedTargetTransform>&
    ) const;
    template std::expected<cxxgpr::detail::FittedPayload<MixedPrecision<PromoteStorage>>, GprError> LoadedGpr::
        extract_payload<MixedPrecision<PromoteStorage>>(
            std::unique_ptr<transform::UnfittedInputTransform>&, std::unique_ptr<transform::UnfittedTargetTransform>&
        ) const;
    template std::expected<cxxgpr::detail::FittedPayload<MixedPrecision<ReevaluateKernel>>, GprError> LoadedGpr::
        extract_payload<MixedPrecision<ReevaluateKernel>>(
            std::unique_ptr<transform::UnfittedInputTransform>&, std::unique_ptr<transform::UnfittedTargetTransform>&
        ) const;

    namespace detail
    {

        /// @brief Writes config.json and model.safetensors through staged temporary files and renames them into place.
        /// @param[in] dir Destination directory that already exists.
        /// @param[in] cfg_str Serialized config.json text.
        /// @param[in] tensors Tensors of model.safetensors.
        /// @param[in] save_id Optional pairing identifier written to model.safetensors `__metadata__`.
        /// @return Empty expected on success, or GprError when writing or renaming fails (temporary files are removed).
        /// @retval GprErrorCode::PersistFailed When a file cannot be written or renamed.
        std::expected<void, GprError> write_checkpoint_files(
            const std::filesystem::path& dir,
            const std::string& cfg_str,
            std::span<const TensorWriteView> tensors,
            std::optional<std::string_view> save_id
        )
        {
            std::error_code ec;
            // Write staged temporary files inside dir, then atomically rename into final targets.
            const std::filesystem::path tmp_st = dir / "model.safetensors.tmp";
            const std::filesystem::path tmp_cfg = dir / "config.json.tmp";

            if (auto wr = write_safetensors_file(tmp_st, tensors, save_id); !wr.has_value())
            {
                std::filesystem::remove(tmp_st, ec);
                return wr;
            }

            {
                std::ofstream ofs(tmp_cfg, std::ios::binary | std::ios::trunc);
                if (!ofs)
                {
                    std::filesystem::remove(tmp_st, ec);
                    return std::unexpected(
                        GprError::persist_failed(
                            PersistErrorKind::Io, "failed to open temporary config.json for writing"
                        )
                    );
                }
                ofs.write(cfg_str.data(), static_cast<std::streamsize>(cfg_str.size()));
                ofs.flush();
                if (!ofs)
                {
                    std::filesystem::remove(tmp_st, ec);
                    std::filesystem::remove(tmp_cfg, ec);
                    return std::unexpected(
                        GprError::persist_failed(PersistErrorKind::Io, "failed while writing temporary config.json")
                    );
                }
            }

            // Replace model.safetensors and config.json atomically and clean up leftover temporary files on error.
            std::filesystem::rename(tmp_st, dir / "model.safetensors", ec);
            if (ec)
            {
                std::filesystem::remove(tmp_st, ec);
                std::filesystem::remove(tmp_cfg, ec);
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Io, "failed to atomically replace model.safetensors")
                );
            }
            std::filesystem::rename(tmp_cfg, dir / "config.json", ec);
            if (ec)
            {
                std::filesystem::remove(tmp_cfg, ec);
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Io, "failed to atomically replace config.json")
                );
            }

            return {};
        }

        /// @brief Validates inputs and atomically writes config.json and model.safetensors into dir.
        /// @details Checks dimensions and tensor finiteness, serializes config.json, builds aligned tensor
        /// descriptors, writes temporary staging files model.safetensors.tmp and config.json.tmp inside dir,
        /// and atomically renames them into final checkpoint paths with cleanup on failure.
        /// @param[in] input Borrowed configuration and raw/factor spans for serialization.
        /// @param[in] dir Destination directory path created if needed.
        /// @param[in] registry Unused extension registry parameter kept for API symmetry.
        /// @return Empty expected on success, or GprError on validation, serialization, or I/O failure.
        /// @retval GprErrorCode::EmptyInput When n_train or n_features is zero.
        /// @retval GprErrorCode::NonFiniteInput When factor_jitter or any persisted tensor element is non-finite.
        /// @retval GprErrorCode::PersistFailed When config serialization, directory creation, writes, or renames fail.
        std::expected<void, GprError> save_model_impl(
            const SaveInput& input, const std::filesystem::path& dir, [[maybe_unused]] const PersistRegistry& registry
        )
        {
            if (input.n_train == 0U || input.n_features == 0U)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (!std::isfinite(input.factor_jitter))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            // Verify finiteness across all raw and optional factor/alpha spans before creating directories.
            auto check_finite_span = [](auto sp) -> std::expected<void, GprError>
            {
                for (const auto v : sp)
                {
                    if (!std::isfinite(v))
                    {
                        return std::unexpected(GprError::non_finite_input());
                    }
                }
                return {};
            };
            if (auto ok = check_finite_span(input.x_raw); !ok.has_value())
            {
                return ok;
            }
            if (auto ok = check_finite_span(input.y_raw); !ok.has_value())
            {
                return ok;
            }
            if (input.has_factor)
            {
                if (auto ok = check_finite_span(input.l_f64); !ok.has_value())
                {
                    return ok;
                }
                if (auto ok = check_finite_span(input.l_f32); !ok.has_value())
                {
                    return ok;
                }
                if (auto ok = check_finite_span(input.alpha_f64); !ok.has_value())
                {
                    return ok;
                }
                if (auto ok = check_finite_span(input.alpha_f32); !ok.has_value())
                {
                    return ok;
                }
            }
            auto cfg_str = serialize_config_json(input);
            if (!cfg_str.has_value())
            {
                return std::unexpected(std::move(cfg_str).error());
            }

            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec)
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Io, "failed to create target persistence directory")
                );
            }

            // Assemble raw F64 tensors and optional L / alpha tensors matching precision_kind.
            std::vector<TensorWriteView> tensors;
            tensors.push_back(
                TensorWriteView{
                    .name = "x",
                    .dtype = TensorDtype::F64,
                    .shape = {input.n_train, input.n_features},
                    .bytes = as_bytes(input.x_raw),
            }
            );
            tensors.push_back(
                TensorWriteView{
                    .name = "y",
                    .dtype = TensorDtype::F64,
                    .shape = {input.n_train},
                    .bytes = as_bytes(input.y_raw),
                }
            );
            if (input.has_factor)
            {
                auto rfp_len = checked_rfp_size(input.n_train);
                if (!rfp_len.has_value())
                {
                    return std::unexpected(std::move(rfp_len).error());
                }
                if (!input.l_f64.empty())
                {
                    tensors.push_back(
                        TensorWriteView{
                            .name = "l",
                            .dtype = TensorDtype::F64,
                            .shape = {*rfp_len},
                            .bytes = as_bytes(input.l_f64),
                        }
                    );
                }
                else
                {
                    tensors.push_back(
                        TensorWriteView{
                            .name = "l",
                            .dtype = TensorDtype::F32,
                            .shape = {*rfp_len},
                            .bytes = as_bytes(input.l_f32),
                        }
                    );
                }
                if (!input.alpha_f64.empty())
                {
                    tensors.push_back(
                        TensorWriteView{
                            .name = "alpha",
                            .dtype = TensorDtype::F64,
                            .shape = {input.n_train},
                            .bytes = as_bytes(input.alpha_f64),
                        }
                    );
                }
                else
                {
                    tensors.push_back(
                        TensorWriteView{
                            .name = "alpha",
                            .dtype = TensorDtype::F32,
                            .shape = {input.n_train},
                            .bytes = as_bytes(input.alpha_f32),
                        }
                    );
                }
            }

            const std::string sid = compute_save_id(*cfg_str, tensors);
            auto cfg_with_id = add_save_id_to_config_json(*cfg_str, sid);
            if (!cfg_with_id.has_value())
            {
                return std::unexpected(std::move(cfg_with_id).error());
            }
            return write_checkpoint_files(dir, *cfg_with_id, tensors, sid);
        }

    }  // namespace detail

}  // namespace cxxgpr::persist
