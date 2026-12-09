// SPDX-License-Identifier: Apache-2.0
// Spec: FMT-01, FMT-02, FMT-03, FMT-04, FMT-05, FMT-06, FMT-08
/// @file persist_test.cpp
/// @brief Unit and integration tests for GPR model persistence, mmap loading, and registry hooks.
/// @details Verifies save_with_factor() mmap roundtrip and bit-identical predictions/LOO, save()
/// refactor-on-load parity, into_fitted() precision checks, MixedPrecision<ReevaluateKernel> and
/// CustomKernel PersistRegistry roundtrips, and negative validation against corrupt or unsupported
/// config.json and model.safetensors artifacts.

#include "cxxgpr/persist/persist.hpp"

#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/kernel/kernel.hpp"
#include "cxxgpr/transform/transform.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "allocation_audit.hpp"
#include "small_stack.hpp"
#include "span_shape_contract.hpp"

namespace
{

    /// @brief RAII temporary directory guard creating an isolated per-test directory under temp_directory_path.
    /// @details Removes any leftover directory on construction and cleans up recursively on destruction
    /// so parallel CTest runs never collide on persistence artifacts.
    struct TempDirGuard
    {
        /// @brief Filesystem path of the managed temporary directory.
        std::filesystem::path path;

        /// @brief Creates a fresh temporary directory named with prefix `cxxgpr_test_`.
        /// @param[in] name Unique test identifier suffix appended to the directory name.
        explicit TempDirGuard(const std::string& name)
        {
            path = std::filesystem::temp_directory_path() / ("cxxgpr_test_" + name);
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
            std::filesystem::create_directories(path, ec);
        }

        /// @brief Recursively deletes the temporary directory while suppressing cleanup exceptions.
        ~TempDirGuard()
        {
            std::error_code ec;
            try
            {
                std::filesystem::remove_all(path, ec);
            }
            catch (...)
            {
                ec.clear();
            }
        }
    };

    /// @brief Double-precision custom scaled exponential kernel implementing state JSON persistence.
    /// @details Evaluates k(d2) = scale_ * exp(-d2) and emits serialized scale_ state via
    /// persist_state_json() under persist ID `"user.custom_scale"`.
    class CustomScaleKernel final : public cxxgpr::KernelTerm<double>
    {
    public:
        /// @brief Constructs the double-precision custom kernel with initial scale factor.
        /// @param[in] scale Positive kernel output scale parameter.
        /// @param[in] state_text When set, persist_state_json() returns this text instead of the decimal scale.
        /// @param[in] id Persistence identifier reported by persist_id().
        /// @param[in] persist_calls Optional shared counter incremented on each persist_state_json() call.
        explicit CustomScaleKernel(
            double scale,
            std::optional<std::string> state_text = std::nullopt,
            std::string id = "user.custom_scale",
            std::shared_ptr<int> persist_calls = nullptr
        ) :
            scale_(scale),
            state_text_(std::move(state_text)),
            id_(std::move(id)),
            persist_calls_(std::move(persist_calls))
        {
        }

        /// @brief Clones this custom kernel preserving its scale_ value.
        /// @return Owning unique_ptr copy of this CustomScaleKernel.
        [[nodiscard]] std::unique_ptr<cxxgpr::KernelTerm<double>> clone() const override
        {
            return std::make_unique<CustomScaleKernel>(scale_, state_text_, id_, persist_calls_);
        }

        /// @brief Returns the number of trainable hyperparameters (1 for scale_).
        /// @return Hyperparameter count (always 1).
        [[nodiscard]] std::size_t num_params() const noexcept override { return 1U; }

        /// @brief Writes log(scale_) into out[0].
        /// @param[out] out Destination span of length 1 receiving log-transformed scale.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> get_params(std::span<double> out) const override
        {
            out[0] = std::log(scale_);
            return {};
        }

        /// @brief Updates scale_ from log-parameter params[0].
        /// @param[in] params Input span containing log(scale) at index 0.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> set_params(std::span<const double> params) override
        {
            scale_ = std::exp(params[0]);
            return {};
        }

        /// @brief Populates default positive bounds for the scale parameter.
        /// @param[out] out Destination Interval span of length 1.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> bounds_into(std::span<cxxgpr::Interval> out) const override
        {
            out[0] = cxxgpr::Interval::default_positive();
            return {};
        }

        /// @brief Evaluates scale_ * exp(-d2) over the requested square matrix triangle.
        /// @param[in] dist Pairwise squared Euclidean distance matrix.
        /// @param[out] out Output kernel Gram matrix buffer.
        /// @param[in] uplo Triangle mask controlling which entries are written.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> apply(
            cxxgpr::MatrixRef<double> dist, cxxgpr::MatrixMut<double> out, cxxgpr::Triangle uplo
        ) const override
        {
            const std::size_t n = dist.rows();
            for (std::size_t col = 0; col < n; ++col)
            {
                const std::size_t rb = (uplo == cxxgpr::Triangle::Lower) ? col : 0U;
                const std::size_t re = (uplo == cxxgpr::Triangle::Upper) ? (col + 1U) : n;
                for (std::size_t row = rb; row < re; ++row)
                {
                    out(row, col) = scale_ * std::exp(-dist(row, col));
                }
            }
            return {};
        }

        /// @brief Evaluates rectangular cross-covariance scale_ * exp(-d2).
        /// @param[in] dist Rectangular pairwise squared Euclidean distance matrix.
        /// @param[out] out Output cross-covariance matrix buffer.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> apply_cross(
            cxxgpr::MatrixRef<double> dist, cxxgpr::MatrixMut<double> out
        ) const override
        {
            for (std::size_t col = 0; col < dist.cols(); ++col)
            {
                for (std::size_t row = 0; row < dist.rows(); ++row)
                {
                    out(row, col) = scale_ * std::exp(-dist(row, col));
                }
            }
            return {};
        }

        /// @brief Fills the prior kernel diagonal with scale_.
        /// @param[out] out Destination diagonal span of length n.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> fill_diag(std::span<double> out) const override
        {
            std::ranges::fill(out, scale_);
            return {};
        }

        /// @brief Computes derivative dk / d(log scale), which equals k itself.
        /// @param[in] dist Pairwise squared Euclidean distance matrix.
        /// @param[out] d_k Output gradient matrix buffer.
        /// @param[in] param_idx Local parameter index (unused because num_params() == 1).
        /// @param[in] uplo Triangle mask controlling which entries are written.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> grad(
            cxxgpr::MatrixRef<double> dist,
            cxxgpr::MatrixMut<double> d_k,
            [[maybe_unused]] std::size_t param_idx,
            cxxgpr::Triangle uplo
        ) const override
        {
            return apply(dist, d_k, uplo);
        }

        /// @brief Computes second derivative d^2 k / d(log scale)^2, which equals k itself.
        /// @param[in] dist Pairwise squared Euclidean distance matrix.
        /// @param[out] d2_k Output Hessian matrix buffer.
        /// @param[in] i First local parameter index (unused because num_params() == 1).
        /// @param[in] j Second local parameter index (unused because num_params() == 1).
        /// @param[in] uplo Triangle mask controlling which entries are written.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> hess(
            cxxgpr::MatrixRef<double> dist,
            cxxgpr::MatrixMut<double> d2_k,
            [[maybe_unused]] std::size_t i,
            [[maybe_unused]] std::size_t j,
            cxxgpr::Triangle uplo
        ) const override
        {
            return apply(dist, d2_k, uplo);
        }

        /// @brief Returns the persistence identifier matching CustomScaleKernelFloat and PersistRegistry.
        /// @return View of the identifier given at construction (`"user.custom_scale"` by default).
        [[nodiscard]] std::string_view persist_id() const noexcept override { return id_; }

        /// @brief Serializes the state for persistence.
        /// @return The state text given at construction, or else the decimal string representation of scale_.
        [[nodiscard]] std::expected<std::string, cxxgpr::GprError> persist_state_json() const override
        {
            if (persist_calls_ != nullptr)
            {
                ++(*persist_calls_);
            }
            return state_text_.has_value() ? *state_text_ : std::to_string(scale_);
        }

    private:
        /// @brief Positive output scale factor in linear space.
        double scale_;
        /// @brief State text persisted verbatim in place of the decimal scale, when set.
        std::optional<std::string> state_text_;
        /// @brief Persistence identifier.
        std::string id_;
        /// @brief Optional counter incremented whenever persist_state_json() is invoked.
        std::shared_ptr<int> persist_calls_;
    };

    /// @brief Single-precision companion of CustomScaleKernel required by CustomKernel::create().
    /// @details Evaluates float-precision k(d2) = scale_ * exp(-d2) and shares persist ID
    /// `"user.custom_scale"` with CustomScaleKernel.
    class CustomScaleKernelFloat final : public cxxgpr::KernelTerm<float>
    {
    public:
        /// @brief Constructs the single-precision custom kernel with initial scale factor.
        /// @param[in] scale Positive kernel output scale parameter.
        /// @param[in] id Persistence identifier reported by persist_id().
        explicit CustomScaleKernelFloat(float scale, std::string id = "user.custom_scale") :
            scale_(scale),
            id_(std::move(id))
        {
        }

        /// @brief Clones this float custom kernel preserving its scale_ value.
        /// @return Owning unique_ptr copy of this CustomScaleKernelFloat.
        [[nodiscard]] std::unique_ptr<cxxgpr::KernelTerm<float>> clone() const override
        {
            return std::make_unique<CustomScaleKernelFloat>(scale_, id_);
        }

        /// @brief Returns the number of trainable hyperparameters (1 for scale_).
        /// @return Hyperparameter count (always 1).
        [[nodiscard]] std::size_t num_params() const noexcept override { return 1U; }

        /// @brief Writes log(scale_) cast to double into out[0].
        /// @param[out] out Destination span of length 1 receiving log-transformed scale.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> get_params(std::span<double> out) const override
        {
            out[0] = std::log(static_cast<double>(scale_));
            return {};
        }

        /// @brief Updates float scale_ from log-parameter params[0].
        /// @param[in] params Input span containing log(scale) at index 0.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> set_params(std::span<const double> params) override
        {
            scale_ = static_cast<float>(std::exp(params[0]));
            return {};
        }

        /// @brief Populates default positive bounds for the scale parameter.
        /// @param[out] out Destination Interval span of length 1.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> bounds_into(std::span<cxxgpr::Interval> out) const override
        {
            out[0] = cxxgpr::Interval::default_positive();
            return {};
        }

        /// @brief Evaluates float scale_ * exp(-d2) over the requested square matrix triangle.
        /// @param[in] dist Pairwise squared Euclidean distance matrix.
        /// @param[out] out Output kernel Gram matrix buffer.
        /// @param[in] uplo Triangle mask controlling which entries are written.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> apply(
            cxxgpr::MatrixRef<float> dist, cxxgpr::MatrixMut<float> out, cxxgpr::Triangle uplo
        ) const override
        {
            const std::size_t n = dist.rows();
            for (std::size_t col = 0; col < n; ++col)
            {
                const std::size_t rb = (uplo == cxxgpr::Triangle::Lower) ? col : 0U;
                const std::size_t re = (uplo == cxxgpr::Triangle::Upper) ? (col + 1U) : n;
                for (std::size_t row = rb; row < re; ++row)
                {
                    out(row, col) = scale_ * std::exp(-dist(row, col));
                }
            }
            return {};
        }

        /// @brief Evaluates float rectangular cross-covariance scale_ * exp(-d2).
        /// @param[in] dist Rectangular pairwise squared Euclidean distance matrix.
        /// @param[out] out Output cross-covariance matrix buffer.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> apply_cross(
            cxxgpr::MatrixRef<float> dist, cxxgpr::MatrixMut<float> out
        ) const override
        {
            for (std::size_t col = 0; col < dist.cols(); ++col)
            {
                for (std::size_t row = 0; row < dist.rows(); ++row)
                {
                    out(row, col) = scale_ * std::exp(-dist(row, col));
                }
            }
            return {};
        }

        /// @brief Fills the prior float kernel diagonal with scale_.
        /// @param[out] out Destination diagonal span of length n.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> fill_diag(std::span<float> out) const override
        {
            std::ranges::fill(out, scale_);
            return {};
        }

        /// @brief Computes derivative dk / d(log scale) in single precision.
        /// @param[in] dist Pairwise squared Euclidean distance matrix.
        /// @param[out] d_k Output gradient matrix buffer.
        /// @param[in] param_idx Local parameter index (unused because num_params() == 1).
        /// @param[in] uplo Triangle mask controlling which entries are written.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> grad(
            cxxgpr::MatrixRef<float> dist,
            cxxgpr::MatrixMut<float> d_k,
            [[maybe_unused]] std::size_t param_idx,
            cxxgpr::Triangle uplo
        ) const override
        {
            return apply(dist, d_k, uplo);
        }

        /// @brief Computes second derivative d^2 k / d(log scale)^2 in single precision.
        /// @param[in] dist Pairwise squared Euclidean distance matrix.
        /// @param[out] d2_k Output Hessian matrix buffer.
        /// @param[in] i First local parameter index (unused because num_params() == 1).
        /// @param[in] j Second local parameter index (unused because num_params() == 1).
        /// @param[in] uplo Triangle mask controlling which entries are written.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> hess(
            cxxgpr::MatrixRef<float> dist,
            cxxgpr::MatrixMut<float> d2_k,
            [[maybe_unused]] std::size_t i,
            [[maybe_unused]] std::size_t j,
            cxxgpr::Triangle uplo
        ) const override
        {
            return apply(dist, d2_k, uplo);
        }

        /// @brief Returns the persistence identifier shared with CustomScaleKernel.
        /// @return View of the identifier given at construction (`"user.custom_scale"` by default).
        [[nodiscard]] std::string_view persist_id() const noexcept override { return id_; }

    private:
        /// @brief Positive output scale factor stored in float precision.
        float scale_;
        /// @brief Persistence identifier.
        std::string id_;
    };

    /// @brief Persistable indefinite custom kernel returning 1 on diagonal and 1.005 off-diagonal.
    /// @tparam T Evaluation scalar type (double or float).
    template <typename T> class PersistIndefiniteKernel final : public cxxgpr::KernelTerm<T>
    {
    public:
        /// @brief Clones this persistable indefinite kernel leaf.
        /// @return Independent copy of this kernel leaf.
        [[nodiscard]] std::unique_ptr<cxxgpr::KernelTerm<T>> clone() const override
        {
            return std::make_unique<PersistIndefiniteKernel<T>>();
        }

        /// @brief Returns zero kernel parameters.
        /// @return Always returns 0.
        [[nodiscard]] std::size_t num_params() const noexcept override { return 0U; }

        /// @brief Writes zero parameters when @p out is empty.
        /// @param[out] out Destination span (must be empty).
        /// @return Empty expected on success, or LengthMismatch.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> get_params(std::span<double> out) const override
        {
            if (!out.empty())
            {
                return std::unexpected(cxxgpr::GprError::length_mismatch("expected 0 params"));
            }
            return {};
        }

        /// @brief Accepts an empty parameter span.
        /// @param[in] params Input span (must be empty).
        /// @return Empty expected on success, or LengthMismatch.
        std::expected<void, cxxgpr::GprError> set_params(std::span<const double> params) override
        {
            if (!params.empty())
            {
                return std::unexpected(cxxgpr::GprError::length_mismatch("expected 0 params"));
            }
            return {};
        }

        /// @brief Writes zero bounds when @p out is empty.
        /// @param[out] out Destination span (must be empty).
        /// @return Empty expected on success, or LengthMismatch.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> bounds_into(std::span<cxxgpr::Interval> out) const override
        {
            if (!out.empty())
            {
                return std::unexpected(cxxgpr::GprError::length_mismatch("expected 0 bounds"));
            }
            return {};
        }

        /// @brief Writes 1 on diagonal (dist == 0) and 1.005 on off-diagonal entries.
        /// @param[in] dist Square matrix of squared distances.
        /// @param[out] out Output kernel matrix populated on @p uplo.
        /// @param[in] uplo Triangle or full region to populate.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> apply(
            cxxgpr::MatrixRef<T> dist, cxxgpr::MatrixMut<T> out, cxxgpr::Triangle uplo
        ) const override
        {
            const std::size_t n = dist.rows();
            constexpr auto diag_v = static_cast<T>(1.0);
            constexpr auto off_v = static_cast<T>(1.005);
            for (std::size_t col = 0U; col < n; ++col)
            {
                const std::size_t r_begin = (uplo == cxxgpr::Triangle::Lower) ? col : 0U;
                const std::size_t r_end = (uplo == cxxgpr::Triangle::Upper) ? (col + 1U) : n;
                for (std::size_t row = r_begin; row < r_end; ++row)
                {
                    out(row, col) = (dist(row, col) > T{0}) ? off_v : diag_v;
                }
            }
            return {};
        }

        /// @brief Evaluates rectangular cross entries matching apply().
        /// @param[in] dist Rectangular squared-distance matrix.
        /// @param[out] out Destination cross-kernel matrix.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> apply_cross(
            cxxgpr::MatrixRef<T> dist, cxxgpr::MatrixMut<T> out
        ) const override
        {
            constexpr auto diag_v = static_cast<T>(1.0);
            constexpr auto off_v = static_cast<T>(1.005);
            for (std::size_t col = 0U; col < dist.cols(); ++col)
            {
                for (std::size_t row = 0U; row < dist.rows(); ++row)
                {
                    out(row, col) = (dist(row, col) > T{0}) ? off_v : diag_v;
                }
            }
            return {};
        }

        /// @brief Fills diagonal variances with 1.
        /// @param[out] out Destination diagonal span.
        /// @return Empty expected on success.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> fill_diag(std::span<T> out) const override
        {
            std::ranges::fill(out, static_cast<T>(1.0));
            return {};
        }

        /// @brief Rejects gradient calls (no parameters).
        /// @param[in] dist Unused.
        /// @param[out] d_k Unused.
        /// @param[in] param_idx Parameter index.
        /// @param[in] uplo Unused.
        /// @return IndexOutOfRange error.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> grad(
            cxxgpr::MatrixRef<T> dist, cxxgpr::MatrixMut<T> d_k, std::size_t param_idx, cxxgpr::Triangle uplo
        ) const override
        {
            (void)dist;
            (void)d_k;
            (void)param_idx;
            (void)uplo;
            return std::unexpected(cxxgpr::GprError::index_out_of_range("no parameters"));
        }

        /// @brief Rejects Hessian calls (no parameters).
        /// @param[in] dist Unused.
        /// @param[out] d2_k Unused.
        /// @param[in] i First parameter index.
        /// @param[in] j Second parameter index.
        /// @param[in] uplo Unused.
        /// @return IndexOutOfRange error.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> hess(
            cxxgpr::MatrixRef<T> dist, cxxgpr::MatrixMut<T> d2_k, std::size_t i, std::size_t j, cxxgpr::Triangle uplo
        ) const override
        {
            (void)dist;
            (void)d2_k;
            (void)i;
            (void)j;
            (void)uplo;
            return std::unexpected(cxxgpr::GprError::index_out_of_range("no parameters"));
        }

        /// @brief Returns the persistence identifier registered in test PersistRegistry instances.
        /// @return View of `"user.indef_2x2"`.
        [[nodiscard]] std::string_view persist_id() const noexcept override { return "user.indef_2x2"; }

        /// @brief Emits empty JSON object state for checkpoint persistence.
        /// @return Empty JSON object string `"{}"`.
        [[nodiscard]] std::expected<std::string, cxxgpr::GprError> persist_state_json() const override
        {
            return std::string{"{}"};
        }
    };

    /// @brief Fitted input transform that changes nothing and persists a caller-supplied identifier and state text.
    class TextFittedInput final : public cxxgpr::transform::FittedInputTransform
    {
    public:
        /// @brief Constructs the transform.
        /// @param[in] id Persistence identifier reported by persist_id().
        /// @param[in] state State text returned by persist_state_json().
        TextFittedInput(std::string id, std::string state) : id_(std::move(id)), state_(std::move(state)) {}

        /// @brief Leaves the inputs unchanged.
        /// @param[in,out] x Column-major inputs, left as they are.
        /// @param[in] n_rows Number of rows of x.
        /// @param[in] n_cols Number of columns of x.
        /// @return Empty expected.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> apply(
            [[maybe_unused]] std::span<double> x,
            [[maybe_unused]] std::size_t n_rows,
            [[maybe_unused]] std::size_t n_cols
        ) const override
        {
            return {};
        }

        /// @brief Leaves the inputs unchanged.
        /// @param[in,out] x Column-major inputs, left as they are.
        /// @param[in] n_rows Number of rows of x.
        /// @param[in] n_cols Number of columns of x.
        /// @return Empty expected.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_apply(
            [[maybe_unused]] std::span<double> x,
            [[maybe_unused]] std::size_t n_rows,
            [[maybe_unused]] std::size_t n_cols
        ) const override
        {
            return {};
        }

        /// @brief Clones this transform.
        /// @return Owning copy.
        [[nodiscard]] std::unique_ptr<cxxgpr::transform::FittedInputTransform> clone() const override
        {
            return std::make_unique<TextFittedInput>(id_, state_);
        }

        /// @brief Returns the identifier given at construction.
        /// @return View of the identifier.
        [[nodiscard]] std::string_view persist_id() const override { return id_; }

        /// @brief Returns the state text given at construction.
        /// @return The state text.
        [[nodiscard]] std::expected<std::string, cxxgpr::GprError> persist_state_json() const override
        {
            return state_;
        }

    private:
        /// @brief Persistence identifier.
        std::string id_;
        /// @brief Persisted state text.
        std::string state_;
    };

    /// @brief Unfitted input transform persisting its own text and fitting to a TextFittedInput.
    class TextUnfittedInput final : public cxxgpr::transform::UnfittedInputTransform
    {
    public:
        /// @brief Constructs the transform.
        /// @param[in] id Persistence identifier reported by persist_id().
        /// @param[in] state State text returned by persist_state_json().
        /// @param[in] fitted The fitted transform that fit() returns a copy of.
        TextUnfittedInput(std::string id, std::string state, TextFittedInput fitted) :
            id_(std::move(id)),
            state_(std::move(state)),
            fitted_(std::move(fitted))
        {
        }

        /// @brief Returns a copy of the fitted transform given at construction.
        /// @param[in] x Column-major training inputs, ignored.
        /// @param[in] n_rows Number of rows of x.
        /// @param[in] n_cols Number of columns of x.
        /// @return Owning fitted transform.
        [[nodiscard]] std::expected<std::unique_ptr<cxxgpr::transform::FittedInputTransform>, cxxgpr::GprError> fit(
            [[maybe_unused]] std::span<const double> x,
            [[maybe_unused]] std::size_t n_rows,
            [[maybe_unused]] std::size_t n_cols
        ) const override
        {
            return fitted_.clone();
        }

        /// @brief Clones this transform.
        /// @return Owning copy.
        [[nodiscard]] std::unique_ptr<cxxgpr::transform::UnfittedInputTransform> clone() const override
        {
            return std::make_unique<TextUnfittedInput>(id_, state_, fitted_);
        }

        /// @brief Returns the identifier given at construction.
        /// @return View of the identifier.
        [[nodiscard]] std::string_view persist_id() const override { return id_; }

        /// @brief Returns the state text given at construction.
        /// @return The state text.
        [[nodiscard]] std::expected<std::string, cxxgpr::GprError> persist_state_json() const override
        {
            return state_;
        }

    private:
        /// @brief Persistence identifier.
        std::string id_;
        /// @brief Persisted state text.
        std::string state_;
        /// @brief Result of fit().
        TextFittedInput fitted_;
    };

    /// @brief Fitted target transform that changes nothing and persists a caller-supplied identifier and state text.
    class TextFittedTarget final : public cxxgpr::transform::FittedTargetTransform
    {
    public:
        /// @brief Constructs the transform.
        /// @param[in] id Persistence identifier reported by persist_id().
        /// @param[in] state State text returned by persist_state_json().
        TextFittedTarget(std::string id, std::string state) : id_(std::move(id)), state_(std::move(state)) {}

        /// @brief Leaves the targets unchanged.
        /// @param[in,out] y Targets, left as they are.
        /// @return Empty expected.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> transform(
            [[maybe_unused]] std::span<double> y
        ) const override
        {
            return {};
        }

        /// @brief Leaves the means unchanged.
        /// @param[in,out] mean Predictive means, left as they are.
        /// @return Empty expected.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_transform_mean(
            [[maybe_unused]] std::span<double> mean
        ) const override
        {
            return {};
        }

        /// @brief Leaves the variances unchanged.
        /// @param[in,out] var Predictive variances, left as they are.
        /// @return Empty expected.
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_transform_variance(
            [[maybe_unused]] std::span<double> var
        ) const override
        {
            return {};
        }

        /// @brief Clones this transform.
        /// @return Owning copy.
        [[nodiscard]] std::unique_ptr<cxxgpr::transform::FittedTargetTransform> clone() const override
        {
            return std::make_unique<TextFittedTarget>(id_, state_);
        }

        /// @brief Returns the identifier given at construction.
        /// @return View of the identifier.
        [[nodiscard]] std::string_view persist_id() const override { return id_; }

        /// @brief Returns the state text given at construction.
        /// @return The state text.
        [[nodiscard]] std::expected<std::string, cxxgpr::GprError> persist_state_json() const override
        {
            return state_;
        }

    private:
        /// @brief Persistence identifier.
        std::string id_;
        /// @brief Persisted state text.
        std::string state_;
    };

    /// @brief Unfitted target transform persisting its own text and fitting to a TextFittedTarget.
    class TextUnfittedTarget final : public cxxgpr::transform::UnfittedTargetTransform
    {
    public:
        /// @brief Constructs the transform.
        /// @param[in] id Persistence identifier reported by persist_id().
        /// @param[in] state State text returned by persist_state_json().
        /// @param[in] fitted The fitted transform that fit() returns a copy of.
        TextUnfittedTarget(std::string id, std::string state, TextFittedTarget fitted) :
            id_(std::move(id)),
            state_(std::move(state)),
            fitted_(std::move(fitted))
        {
        }

        /// @brief Returns a copy of the fitted transform given at construction.
        /// @param[in] y Training targets, ignored.
        /// @return Owning fitted transform.
        [[nodiscard]] std::expected<std::unique_ptr<cxxgpr::transform::FittedTargetTransform>, cxxgpr::GprError> fit(
            [[maybe_unused]] std::span<const double> y
        ) const override
        {
            return fitted_.clone();
        }

        /// @brief Clones this transform.
        /// @return Owning copy.
        [[nodiscard]] std::unique_ptr<cxxgpr::transform::UnfittedTargetTransform> clone() const override
        {
            return std::make_unique<TextUnfittedTarget>(id_, state_, fitted_);
        }

        /// @brief Returns the identifier given at construction.
        /// @return View of the identifier.
        [[nodiscard]] std::string_view persist_id() const override { return id_; }

        /// @brief Returns the state text given at construction.
        /// @return The state text.
        [[nodiscard]] std::expected<std::string, cxxgpr::GprError> persist_state_json() const override
        {
            return state_;
        }

    private:
        /// @brief Persistence identifier.
        std::string id_;
        /// @brief Persisted state text.
        std::string state_;
        /// @brief Result of fit().
        TextFittedTarget fitted_;
    };

    /// @brief One text per custom component of a model: the kernel and the four transforms.
    /// @details Used both for the state texts and for the persistence identifiers of the five writer sites.
    struct ComponentTexts
    {
        /// @brief Text of the custom kernel leaf.
        std::string kernel;
        /// @brief Text of the unfitted input transform.
        std::string x_unfitted;
        /// @brief Text of the fitted input transform.
        std::string x_fitted;
        /// @brief Text of the unfitted target transform.
        std::string y_unfitted;
        /// @brief Text of the fitted target transform.
        std::string y_fitted;

        /// @brief Compares all five texts.
        /// @return True when every text is equal.
        [[nodiscard]] bool operator==(const ComponentTexts&) const = default;
    };

    /// @brief Identifiers used by the five custom components unless a test replaces one.
    /// @return The default identifiers.
    [[nodiscard]] ComponentTexts default_component_ids()
    {
        return ComponentTexts{
            .kernel = "user.custom_scale",
            .x_unfitted = "user.text.x_unfitted",
            .x_fitted = "user.text.x_fitted",
            .y_unfitted = "user.text.y_unfitted",
            .y_fitted = "user.text.y_fitted",
        };
    }

    /// @brief Factors a three-point model whose kernel and four transforms are all custom components.
    /// @param[in] ids Persistence identifier of each component.
    /// @param[in] states State text of each component.
    /// @param[in] y_train Three training targets.
    /// @return The factored model.
    [[nodiscard]] auto factor_all_custom_model(
        const ComponentTexts& ids, const ComponentTexts& states, const std::array<double, 3>& y_train
    )
    {
        const std::array<double, 3> x_train{0.0, 1.0, 2.0};
        const cxxgpr::KernelSpec spec(
            cxxgpr::CustomKernel::create(
                std::make_unique<CustomScaleKernel>(2.5, states.kernel, ids.kernel),
                std::make_unique<CustomScaleKernelFloat>(2.5F, ids.kernel)
            )
                .value()
        );
        return cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec)
            .with_input_transform(
                TextUnfittedInput(ids.x_unfitted, states.x_unfitted, TextFittedInput(ids.x_fitted, states.x_fitted))
            )
            .with_target_transform(
                TextUnfittedTarget(ids.y_unfitted, states.y_unfitted, TextFittedTarget(ids.y_fitted, states.y_fitted))
            )
            .factor(x_train, 3U, 1U, y_train);
    }

    /// @brief Registers factories for the five default identifiers that record the state text they receive.
    /// @param[in,out] reg Registry receiving the factories.
    /// @param[out] received Destination of the state texts; must outlive reg.
    void register_recording_factories(cxxgpr::persist::PersistRegistry& reg, ComponentTexts& received)
    {
        const ComponentTexts ids = default_component_ids();
        ASSERT_TRUE(
            reg.register_kernel(
                   ids.kernel,
                   [&received](std::string_view state) -> std::expected<cxxgpr::CustomKernel, cxxgpr::GprError>
        {
            received.kernel = std::string(state);
            return cxxgpr::CustomKernel::create(
                std::make_unique<CustomScaleKernel>(2.5), std::make_unique<CustomScaleKernelFloat>(2.5F)
            );
        }
            ).has_value()
        );
        ASSERT_TRUE(
            reg.register_unfitted_input(
                   ids.x_unfitted,
                   [&received, ids](std::string_view state)
                       -> std::expected<std::unique_ptr<cxxgpr::transform::UnfittedInputTransform>, cxxgpr::GprError>
        {
            received.x_unfitted = std::string(state);
            return std::make_unique<TextUnfittedInput>(
                ids.x_unfitted, std::string(state), TextFittedInput(ids.x_fitted, "")
            );
        }
            ).has_value()
        );
        ASSERT_TRUE(
            reg.register_fitted_input(
                   ids.x_fitted,
                   [&received, ids](std::string_view state)
                       -> std::expected<std::unique_ptr<cxxgpr::transform::FittedInputTransform>, cxxgpr::GprError>
        {
            received.x_fitted = std::string(state);
            return std::make_unique<TextFittedInput>(ids.x_fitted, std::string(state));
        }
            ).has_value()
        );
        ASSERT_TRUE(
            reg.register_unfitted_target(
                   ids.y_unfitted,
                   [&received, ids](std::string_view state)
                       -> std::expected<std::unique_ptr<cxxgpr::transform::UnfittedTargetTransform>, cxxgpr::GprError>
        {
            received.y_unfitted = std::string(state);
            return std::make_unique<TextUnfittedTarget>(
                ids.y_unfitted, std::string(state), TextFittedTarget(ids.y_fitted, "")
            );
        }
            ).has_value()
        );
        ASSERT_TRUE(
            reg.register_fitted_target(
                   ids.y_fitted,
                   [&received, ids](std::string_view state)
                       -> std::expected<std::unique_ptr<cxxgpr::transform::FittedTargetTransform>, cxxgpr::GprError>
        {
            received.y_fitted = std::string(state);
            return std::make_unique<TextFittedTarget>(ids.y_fitted, std::string(state));
        }
            ).has_value()
        );
    }

    /// @brief Reads a whole file as bytes.
    /// @param[in] path File to read.
    /// @return The file contents (empty when the file cannot be opened).
    [[nodiscard]] std::string read_file_bytes(const std::filesystem::path& path)
    {
        std::ifstream ifs(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>()};
    }

    /// @brief Lists the file names directly under a directory, sorted.
    /// @param[in] dir Directory to list.
    /// @return Sorted entry names.
    [[nodiscard]] std::vector<std::string> list_dir(const std::filesystem::path& dir)
    {
        std::vector<std::string> names;
        for (const auto& entry : std::filesystem::directory_iterator(dir))
        {
            names.push_back(entry.path().filename().string());
        }
        std::ranges::sort(names);
        return names;
    }

    /// @brief Verifies save_with_factor() mmap roundtrip and save() refactor-on-load parity.
    /// @details Saves an L-BFGS model fitted with input/target transforms, checks bit-exact
    /// mmap predictions/LOO and typed extraction rejection/success, then checks refactor-on-load
    /// accuracy when saved without factors.
    TEST(PersistModelsTest, SaveWithFactorMmapAndSaveRefactorRoundtrip)
    {
        // Spec: FMT-01, FMT-02, FMT-03, FMT-04, FMT-05
        const auto spec =
            (cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.2).value())
                * cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(std::array<double, 2>{0.9, 1.3}).value()))
            + cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(0.02).value());

        const std::size_t n = 6;
        const std::size_t d = 2;
        const std::vector<double> x_train{
            -1.0, -0.4, 0.1, 0.6, 1.2, 1.7,  // col 0
            0.3, -0.7, 0.5, -0.2, 0.9, -0.5  // col 1
        };
        const std::vector<double> y_train{5.2, 4.1, 6.0, 5.8, 7.1, 4.9};
        const std::vector<double> x_query{-0.5, 0.8, 0.0, 0.4};

        const auto trainer = cxxgpr::Gpr<cxxgpr::optimizer::Lbfgs>(spec)
                                 .with_input_transform(cxxgpr::transform::StandardizeInput())
                                 .with_target_transform(cxxgpr::transform::StandardizeTarget())
                                 .with_noise_variance(0.05)
                                 .value();
        auto fitted = trainer.fit(x_train, n, d, y_train);
        ASSERT_TRUE(fitted.has_value());

        const auto xq_ref = cxxgpr::MatrixRef<double>(x_query.data(), 2U, d, 2U);
        auto orig_pred = fitted->predict(xq_ref);
        auto orig_loo = fitted->loo_predict();
        ASSERT_TRUE(orig_pred.has_value());
        ASSERT_TRUE(orig_loo.has_value());

        // 1. save_with_factor -> mmap F64 factor L.
        const TempDirGuard dir_factor("factor_roundtrip");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fitted, dir_factor.path).has_value());
        EXPECT_TRUE(std::filesystem::exists(dir_factor.path / "config.json"));
        EXPECT_TRUE(std::filesystem::exists(dir_factor.path / "model.safetensors"));

        {
            auto loaded = cxxgpr::persist::LoadedGpr::load(dir_factor.path);
            ASSERT_TRUE(loaded.has_value());
            EXPECT_EQ(loaded->n(), n);
            EXPECT_EQ(loaded->d(), d);
            EXPECT_EQ(loaded->precision_kind(), cxxgpr::PersistPrecisionKind::Double);
            EXPECT_TRUE(loaded->has_factor());
            EXPECT_TRUE(loaded->has_mmap_factor());

            auto loaded_pred = loaded->predict(xq_ref);
            auto loaded_loo = loaded->loo_predict();
            ASSERT_TRUE(loaded_pred.has_value());
            ASSERT_TRUE(loaded_loo.has_value());
            for (std::size_t j = 0; j < 2U; ++j)
            {
                EXPECT_EQ(
                    std::bit_cast<std::uint64_t>(loaded_pred->mean[j]), std::bit_cast<std::uint64_t>(orig_pred->mean[j])
                );
                EXPECT_EQ(
                    std::bit_cast<std::uint64_t>(loaded_pred->variance[j]),
                    std::bit_cast<std::uint64_t>(orig_pred->variance[j])
                );
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_EQ(
                    std::bit_cast<std::uint64_t>(loaded_loo->mean[i]), std::bit_cast<std::uint64_t>(orig_loo->mean[i])
                );
            }

            // Typed extraction and wrong-precision rejection.
            auto wrong_typed = loaded->into_fitted<cxxgpr::optimizer::Lbfgs, cxxgpr::SinglePrecision>();
            ASSERT_FALSE(wrong_typed.has_value());
            EXPECT_EQ(wrong_typed.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(wrong_typed.error().persist_error_kind(), cxxgpr::PersistErrorKind::WrongModel);

            auto typed = loaded->into_fitted<cxxgpr::optimizer::Lbfgs, cxxgpr::DoublePrecision>();
            ASSERT_TRUE(typed.has_value());
            EXPECT_NEAR(typed->neg_log_marginal_likelihood(), fitted->neg_log_marginal_likelihood(), 1e-12);
            auto typed_pred = typed->predict(xq_ref);
            ASSERT_TRUE(typed_pred.has_value());
            EXPECT_EQ(typed_pred->mean, orig_pred->mean);
        }

        // 2. save (has_factor = false) -> reconstructs L and alpha on load.
        const TempDirGuard dir_nofactor("nofactor_roundtrip");
        ASSERT_TRUE(cxxgpr::persist::save(*fitted, dir_nofactor.path).has_value());
        auto loaded_nf = cxxgpr::persist::LoadedGpr::load(dir_nofactor.path);
        ASSERT_TRUE(loaded_nf.has_value());
        EXPECT_FALSE(loaded_nf->has_factor());
        EXPECT_FALSE(loaded_nf->has_mmap_factor());
        auto pred_nf = loaded_nf->predict(xq_ref);
        ASSERT_TRUE(pred_nf.has_value());
        for (std::size_t j = 0; j < 2U; ++j)
        {
            EXPECT_NEAR(pred_nf->mean[j], orig_pred->mean[j], 1e-11);
            EXPECT_NEAR(pred_nf->variance[j], orig_pred->variance[j], 1e-11);
        }
        auto typed_nf = loaded_nf->into_fitted<cxxgpr::optimizer::Lbfgs, cxxgpr::DoublePrecision>();
        ASSERT_TRUE(typed_nf.has_value());
        EXPECT_NEAR(typed_nf->neg_log_marginal_likelihood(), fitted->neg_log_marginal_likelihood(), 1e-12);
    }

    /// @brief Verifies MixedPrecision<ReevaluateKernel> and CustomKernel PersistRegistry persistence.
    /// @details Confirms MixedReevaluate precision metadata and non-mmap load behavior, registry
    /// validation of empty/reserved/duplicate IDs, UnregisteredId rejection without registry, and
    /// predictive parity when loaded with a registered CustomKernel factory.
    TEST(PersistModelsTest, PrecisionVariantsAndRegistryRoundtrip)
    {
        // Spec: FMT-05, FMT-06
        const std::size_t n = 4;
        const std::size_t d = 1;
        const std::vector<double> x_train{0.0, 0.5, 1.0, 1.5};
        const std::vector<double> y_train{1.0, 1.2, 0.9, 0.5};
        const std::array<double, 1> xq{0.75};
        const auto xq_ref = cxxgpr::MatrixRef<double>(xq.data(), 1U, 1U, 1U);

        // MixedPrecision<ReevaluateKernel> roundtrip.
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto mp_trainer =
            cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>(spec);
        auto mp_fit = mp_trainer.factor(x_train, n, d, y_train);
        ASSERT_TRUE(mp_fit.has_value());

        const TempDirGuard dir_mp("mixed_reeval");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*mp_fit, dir_mp.path).has_value());
        auto mp_loaded = cxxgpr::persist::LoadedGpr::load(dir_mp.path);
        ASSERT_TRUE(mp_loaded.has_value());
        EXPECT_EQ(mp_loaded->precision_kind(), cxxgpr::PersistPrecisionKind::MixedReevaluate);
        EXPECT_FALSE(mp_loaded->has_mmap_factor());
        EXPECT_NEAR(mp_loaded->predict(xq_ref)->mean[0], mp_fit->predict(xq_ref)->mean[0], 1e-12);

        // CustomKernel + PersistRegistry validation & roundtrip.
        cxxgpr::persist::PersistRegistry reg;
        EXPECT_EQ(
            reg.register_kernel("", [](std::string_view) { return std::unexpected(cxxgpr::GprError::empty_input()); })
                .error()
                .persist_error_kind(),
            cxxgpr::PersistErrorKind::InvalidPersistId
        );
        EXPECT_EQ(
            reg.register_kernel(
                   "cxxgpr.reserved", [](std::string_view) { return std::unexpected(cxxgpr::GprError::empty_input()); }
            )
                .error()
                .persist_error_kind(),
            cxxgpr::PersistErrorKind::InvalidPersistId
        );

        auto make_custom = [](double scale)
        {
            return cxxgpr::CustomKernel::create(
                std::make_unique<CustomScaleKernel>(scale),
                std::make_unique<CustomScaleKernelFloat>(static_cast<float>(scale))
            )
                .value();
        };
        ASSERT_TRUE(
            reg.register_kernel(
                   "user.custom_scale",
                   [&](std::string_view state) -> std::expected<cxxgpr::CustomKernel, cxxgpr::GprError>
        {
            const double s = std::stod(std::string(state));
            return make_custom(s);
        }
            ).has_value()
        );
        // Duplicate registration must fail with InvalidPersistId.
        EXPECT_EQ(
            reg.register_kernel("user.custom_scale", [&](std::string_view) { return make_custom(1.0); })
                .error()
                .persist_error_kind(),
            cxxgpr::PersistErrorKind::InvalidPersistId
        );

        const cxxgpr::KernelSpec custom_spec(make_custom(2.5));
        const auto c_fit = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(custom_spec).factor(x_train, n, d, y_train);
        ASSERT_TRUE(c_fit.has_value());

        const TempDirGuard dir_custom("custom_kernel");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*c_fit, dir_custom.path, reg).has_value());

        // Loading without registration fails with UnregisteredId.
        auto unreg_load = cxxgpr::persist::LoadedGpr::load(dir_custom.path);
        ASSERT_FALSE(unreg_load.has_value());
        EXPECT_EQ(unreg_load.error().persist_error_kind(), cxxgpr::PersistErrorKind::UnregisteredId);

        // Loading with registry succeeds.
        auto reg_load = cxxgpr::persist::LoadedGpr::load(dir_custom.path, reg);
        ASSERT_TRUE(reg_load.has_value());
        EXPECT_NEAR(reg_load->predict(xq_ref)->mean[0], c_fit->predict(xq_ref)->mean[0], 1e-12);
    }

    /// @brief Verifies custom state text that is stored as a JSON string comes back byte for byte at every site.
    /// @details Covers the five writer sites (kernel leaf, unfitted and fitted input transform, unfitted and fitted
    /// target transform) through both save() and save_with_factor(). A state that is itself a JSON string literal
    /// (`"abc"`, quotes included) used to come back without its quotes, because the loader hands any string value
    /// back as it is; text that is not JSON takes the same storage path.
    TEST(PersistModelsTest, CustomStateStoredAsStringRoundTripsVerbatimAtEverySite)
    {
        // Spec: FMT-06, FMT-03
        // Every case derives a different text per site from a tag, so a text handed to the wrong factory fails too.
        using MakeText = std::string (*)(const std::string&);
        const std::array<MakeText, 8> cases{
            // A JSON string literal.
            [](const std::string& tag) { return "\"" + tag + "\""; },
            // A JSON string literal surrounded by whitespace, which the JSON grammar allows.
            [](const std::string& tag) { return "  \"" + tag + "\"\n"; },
            // A JSON string literal containing escapes: the text is "<tag>\"é\n" with the backslashes kept.
            [](const std::string& tag) { return "\"" + tag + R"(\"é\n")"; },
            // Text that is not JSON.
            [](const std::string& tag) { return tag + " raw"; },
            // Text that starts like JSON but does not parse.
            [](const std::string& tag) { return "{" + tag; },
            // Non-ASCII UTF-8 text that is not JSON (U+72B6 U+614B).
            [](const std::string& tag) { return tag + " \xE7\x8A\xB6\xE6\x85\x8B"; },
            // The empty text.
            []([[maybe_unused]] const std::string& tag) { return std::string(); },
            // Text that is not JSON and opens more brackets than the nesting limit: as a string it nests nothing.
            [](const std::string& tag) { return std::string(200, '[') + tag; },
        };
        const std::array<double, 3> y_train{0.1, 0.9, 0.4};

        for (std::size_t c = 0; c < cases.size(); ++c)
        {
            for (const bool with_factor : {false, true})
            {
                SCOPED_TRACE("case " + std::to_string(c) + (with_factor ? " save_with_factor" : " save"));
                const ComponentTexts sent{
                    .kernel = cases[c]("kernel"),
                    .x_unfitted = cases[c]("x_unfitted"),
                    .x_fitted = cases[c]("x_fitted"),
                    .y_unfitted = cases[c]("y_unfitted"),
                    .y_fitted = cases[c]("y_fitted"),
                };
                const auto fit = factor_all_custom_model(default_component_ids(), sent, y_train);
                ASSERT_TRUE(fit.has_value());

                ComponentTexts received{
                    .kernel = "unset",
                    .x_unfitted = "unset",
                    .x_fitted = "unset",
                    .y_unfitted = "unset",
                    .y_fitted = "unset"
                };
                cxxgpr::persist::PersistRegistry reg;
                register_recording_factories(reg, received);
                const TempDirGuard dir("custom_state_verbatim");
                const auto saved = with_factor ? cxxgpr::persist::save_with_factor(*fit, dir.path, reg)
                                               : cxxgpr::persist::save(*fit, dir.path, reg);
                ASSERT_TRUE(saved.has_value());
                const auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path, reg);
                ASSERT_TRUE(loaded.has_value());
                EXPECT_EQ(received.kernel, sent.kernel);
                EXPECT_EQ(received.x_unfitted, sent.x_unfitted);
                EXPECT_EQ(received.x_fitted, sent.x_fitted);
                EXPECT_EQ(received.y_unfitted, sent.y_unfitted);
                EXPECT_EQ(received.y_fitted, sent.y_fitted);
            }
        }
    }

    /// @brief Verifies custom state that is a JSON value other than a string is stored as that value.
    /// @details Such a state is not handed back verbatim: the factory receives the compact re-serialization of
    /// the parsed value. The expected texts are what the format specification documents, one per kind of change.
    TEST(PersistModelsTest, CustomStateThatIsNonStringJsonIsHandedBackReserialized)
    {
        // Spec: FMT-06, FMT-03
        struct Case
        {
            /// @brief Text returned by persist_state_json().
            std::string sent;
            /// @brief Text the factory must receive.
            std::string received;
        };

        const std::array<Case, 12> cases{
            Case{               .sent = "2.500000",                    .received = "2.5"}, // trailing zeros dropped
            Case{                    .sent = "1e2",                  .received = "100.0"}, // exponent form normalized
            Case{                     .sent = "-0",                      .received = "0"}, // sign of integer zero lost
            Case{                   .sent = "-0.0",                   .received = "-0.0"},
            Case{                    .sent = "0.1",                    .received = "0.1"}, // shortest round-trip form
            // An integer beyond 64 bits becomes the nearest double: digits are lost.
            Case{.sent = "12345678901234567890123", .received = "1.2345678901234568e+22"},
            Case{      .sent = R"({"b":1, "a":2})",       .received = R"({"a":2,"b":1})"}, // keys sorted, spaces dropped
            Case{       .sent = R"({"a":1,"a":2})",             .received = R"({"a":2})"}, // last duplicate key wins
            Case{              .sent = "[1, 2 ,3]",                .received = "[1,2,3]"},
            Case{                 .sent = " true ",                   .received = "true"},
            Case{                   .sent = "null",                   .received = "null"},
            Case{         .sent = R"({"s":"A\/"})",          .received = R"({"s":"A/"})"}, // escapes inside normalized
        };
        const std::array<double, 3> y_train{0.1, 0.9, 0.4};

        for (const auto& c : cases)
        {
            SCOPED_TRACE(c.sent);
            const ComponentTexts sent{
                .kernel = c.sent, .x_unfitted = c.sent, .x_fitted = c.sent, .y_unfitted = c.sent, .y_fitted = c.sent
            };
            const auto fit = factor_all_custom_model(default_component_ids(), sent, y_train);
            ASSERT_TRUE(fit.has_value());
            ComponentTexts received;
            cxxgpr::persist::PersistRegistry reg;
            register_recording_factories(reg, received);
            const TempDirGuard dir("custom_state_reserialized");
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir.path, reg).has_value());
            ASSERT_TRUE(cxxgpr::persist::LoadedGpr::load(dir.path, reg).has_value());
            EXPECT_EQ(received.kernel, c.received);
            EXPECT_EQ(received.x_unfitted, c.received);
            EXPECT_EQ(received.x_fitted, c.received);
            EXPECT_EQ(received.y_unfitted, c.received);
            EXPECT_EQ(received.y_fitted, c.received);
        }
    }

    /// @brief Negative control: custom text that cannot be written into UTF-8 JSON makes save fail as a value.
    /// @details config.json is UTF-8, so state text that has to be stored as a string, and every persistence
    /// identifier, must be valid UTF-8. The JSON serializer throws on anything else; save() and save_with_factor()
    /// must instead return an error, write nothing, and leave an existing directory byte for byte as it was.
    TEST(PersistModelsTest, SaveRejectsCustomTextThatIsNotValidUtf8WithoutTouchingFiles)
    {
        // Spec: FMT-06, FMT-08, FMT-02
        const std::array<double, 3> y_train{0.1, 0.9, 0.4};
        const ComponentTexts good_states{
            .kernel = "\"k\"",
            .x_unfitted = "\"xu\"",
            .x_fitted = "\"xf\"",
            .y_unfitted = "\"yu\"",
            .y_fitted = "\"yf\""
        };
        const TempDirGuard dir("invalid_utf8_existing");
        const TempDirGuard fresh_parent("invalid_utf8_fresh");
        const std::filesystem::path fresh = fresh_parent.path / "model";
        {
            const auto base = factor_all_custom_model(default_component_ids(), good_states, y_train);
            ASSERT_TRUE(base.has_value());
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*base, dir.path).has_value());
        }
        const std::string config_before = read_file_bytes(dir.path / "config.json");
        const std::string tensors_before = read_file_bytes(dir.path / "model.safetensors");
        ASSERT_FALSE(config_before.empty());
        ASSERT_FALSE(tensors_before.empty());

        auto expect_rejected =
            [&](const ComponentTexts& ids, const ComponentTexts& states, cxxgpr::PersistErrorKind expected_kind)
        {
            // Different targets, so that the model differs from the one already in dir.
            const auto fit = factor_all_custom_model(ids, states, std::array<double, 3>{0.7, -0.2, 0.3});
            ASSERT_TRUE(fit.has_value());
            for (const bool with_factor : {false, true})
            {
                for (const auto& target : {dir.path, fresh})
                {
                    const auto saved = with_factor ? cxxgpr::persist::save_with_factor(*fit, target)
                                                   : cxxgpr::persist::save(*fit, target);
                    ASSERT_FALSE(saved.has_value());
                    EXPECT_EQ(saved.error().code(), cxxgpr::GprErrorCode::PersistFailed);
                    EXPECT_EQ(saved.error().persist_error_kind(), expected_kind);
                }
            }
            EXPECT_EQ(list_dir(dir.path), (std::vector<std::string>{"config.json", "model.safetensors"}));
            EXPECT_EQ(read_file_bytes(dir.path / "config.json"), config_before);
            EXPECT_EQ(read_file_bytes(dir.path / "model.safetensors"), tensors_before);
            EXPECT_FALSE(std::filesystem::exists(fresh));
        };

        const std::array<std::string ComponentTexts::*, 5> sites{
            &ComponentTexts::kernel, &ComponentTexts::x_unfitted, &ComponentTexts::x_fitted,
            &ComponentTexts::y_unfitted, &ComponentTexts::y_fitted
        };
        // Bytes that are not UTF-8: a stray 0xFF 0xFE, a truncated three-byte sequence, an overlong encoding,
        // an encoded surrogate, and an invalid byte inside what looks like a JSON string literal.
        const std::array<std::string, 5> bad_texts{"\xff\xfe", "abc\xe3\x81", "\xc0\xaf", "\xed\xa0\x80", "\"\xff\""};
        for (std::size_t s = 0; s < sites.size(); ++s)
        {
            for (std::size_t b = 0; b < bad_texts.size(); ++b)
            {
                SCOPED_TRACE("state: site " + std::to_string(s) + ", text " + std::to_string(b));
                ComponentTexts states = good_states;
                states.*sites[s] = bad_texts[b];
                expect_rejected(default_component_ids(), states, cxxgpr::PersistErrorKind::NotPersistable);
            }
            SCOPED_TRACE("identifier: site " + std::to_string(s));
            ComponentTexts ids = default_component_ids();
            ids.*sites[s] = "user.\xff";
            expect_rejected(ids, good_states, cxxgpr::PersistErrorKind::InvalidPersistId);
        }

        // The same identifier rule applies at registration time.
        const auto direct = cxxgpr::persist::validate_persist_id("user.\xff");
        ASSERT_FALSE(direct.has_value());
        EXPECT_EQ(direct.error().persist_error_kind(), cxxgpr::PersistErrorKind::InvalidPersistId);
        EXPECT_TRUE(cxxgpr::persist::validate_persist_id("user.\xE7\x8A\xB6").has_value());
        cxxgpr::persist::PersistRegistry reg;
        const std::array<std::expected<void, cxxgpr::GprError>, 5> registrations{
            reg.register_kernel(
                "user.\xff", [](std::string_view) -> std::expected<cxxgpr::CustomKernel, cxxgpr::GprError>
        { return std::unexpected(cxxgpr::GprError::empty_input()); }
            ),
            reg.register_unfitted_input(
                "user.\xff",
                [](std::string_view)
                    -> std::expected<std::unique_ptr<cxxgpr::transform::UnfittedInputTransform>, cxxgpr::GprError>
        { return std::unexpected(cxxgpr::GprError::empty_input()); }
            ),
            reg.register_fitted_input(
                "user.\xff",
                [](std::string_view)
                    -> std::expected<std::unique_ptr<cxxgpr::transform::FittedInputTransform>, cxxgpr::GprError>
        { return std::unexpected(cxxgpr::GprError::empty_input()); }
            ),
            reg.register_unfitted_target(
                "user.\xff",
                [](std::string_view)
                    -> std::expected<std::unique_ptr<cxxgpr::transform::UnfittedTargetTransform>, cxxgpr::GprError>
        { return std::unexpected(cxxgpr::GprError::empty_input()); }
            ),
            reg.register_fitted_target(
                "user.\xff",
                [](std::string_view)
                    -> std::expected<std::unique_ptr<cxxgpr::transform::FittedTargetTransform>, cxxgpr::GprError>
        { return std::unexpected(cxxgpr::GprError::empty_input()); }
            ),
        };
        for (const auto& registration : registrations)
        {
            ASSERT_FALSE(registration.has_value());
            EXPECT_EQ(registration.error().persist_error_kind(), cxxgpr::PersistErrorKind::InvalidPersistId);
        }
    }

    /// @brief Negative control: an optional top-level string field of the wrong JSON type is a Config error.
    /// @details `precision`, `residual`, `math`, and `distance_cache` may be omitted, but when present they must be
    /// strings. A number, boolean, array, or null there used to raise the JSON library's type error out of load().
    TEST(PersistModelsTest, LoadRejectsOptionalStringFieldsOfTheWrongTypeWithConfig)
    {
        // Spec: FMT-03, FMT-08
        const std::array<double, 2> x_train{0.0, 1.0};
        const std::array<double, 2> y_train{0.5, 1.5};
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto fit = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).factor(x_train, 2U, 1U, y_train);
        ASSERT_TRUE(fit.has_value());
        const TempDirGuard dir("optional_field_type");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir.path).has_value());
        const std::string good = read_file_bytes(dir.path / "config.json");

        struct Case
        {
            /// @brief Text present in the saved config.json.
            std::string from;
            /// @brief Replacement giving one field a non-string value.
            std::string to;
        };

        const std::array<Case, 4> cases{
            Case{     .from = R"("precision": "double")",                          .to = R"("precision": 1)"},
            Case{     .from = R"("precision": "double")", .to = R"("precision": "double", "residual": null)"},
            Case{        .from = R"("math": "accurate")",                            .to = R"("math": true)"},
            Case{.from = R"("distance_cache": "always")",            .to = R"("distance_cache": ["always"])"},
        };
        for (const auto& c : cases)
        {
            SCOPED_TRACE(c.to);
            const auto pos = good.find(c.from);
            ASSERT_NE(pos, std::string::npos);
            std::string bad = good;
            bad.replace(pos, c.from.size(), c.to);
            {
                std::ofstream ofs(dir.path / "config.json", std::ios::binary | std::ios::trunc);
                ofs << bad;
            }
            const auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path);
            ASSERT_FALSE(loaded.has_value());
            EXPECT_EQ(loaded.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(loaded.error().persist_error_kind(), cxxgpr::PersistErrorKind::Config);
        }
    }

    /// @brief Factors a four-point double-precision RBF model with fixed hyperparameters.
    /// @param[in] length_scale RBF length scale.
    /// @param[in] x_train Four training inputs (one feature).
    /// @param[in] y_train Four training targets.
    /// @return The factored model.
    [[nodiscard]] auto factor_rbf_model(
        double length_scale, const std::array<double, 4>& x_train, const std::array<double, 4>& y_train
    )
    {
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(length_scale).value());
        return cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).factor(x_train, 4U, 1U, y_train);
    }

    /// @brief Verifies saving over a directory whose factor a live LoadedGpr has mapped never corrupts that model.
    /// @details save replaces files by renaming, never by rewriting in place. Where the platform lets a mapped file
    /// be renamed over, the save succeeds, the live model keeps answering from the old bytes, and a new load sees
    /// the new model. Windows refuses the rename: the save fails with Io and the directory keeps the old model.
    TEST(PersistModelsTest, SaveOverAMappedFactorLeavesTheLoadedModelIntact)
    {
        // Spec: FMT-02, FMT-05
        const auto fit_old = factor_rbf_model(1.0, {0.0, 0.5, 1.0, 1.5}, {1.0, 1.2, 0.9, 0.5});
        const auto fit_new = factor_rbf_model(0.4, {0.1, 0.7, 1.1, 1.9}, {-0.3, 0.8, 0.2, 1.4});
        ASSERT_TRUE(fit_old.has_value());
        ASSERT_TRUE(fit_new.has_value());
        const std::array<double, 2> xq{0.75, 1.3};
        const auto xq_ref = cxxgpr::MatrixRef<double>(xq.data(), 2U, 1U, 2U);
        const auto pred_old = fit_old->predict(xq_ref);
        const auto pred_new = fit_new->predict(xq_ref);
        const auto loo_old = fit_old->loo_predict();
        ASSERT_TRUE(pred_old.has_value());
        ASSERT_TRUE(pred_new.has_value());
        ASSERT_TRUE(loo_old.has_value());
        ASSERT_NE(pred_old->mean, pred_new->mean);
        ASSERT_NE(pred_old->variance, pred_new->variance);

        const TempDirGuard dir("save_over_mapped");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_old, dir.path).has_value());
        {
            auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path);
            ASSERT_TRUE(loaded.has_value());
            ASSERT_TRUE(loaded->has_mmap_factor());

            const auto resaved = cxxgpr::persist::save_with_factor(*fit_new, dir.path);
#ifdef _WIN32
            ASSERT_FALSE(resaved.has_value());
            EXPECT_EQ(resaved.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(resaved.error().persist_error_kind(), cxxgpr::PersistErrorKind::Io);
            const auto& pred_on_disk = pred_old;
#else
            ASSERT_TRUE(resaved.has_value());
            const auto& pred_on_disk = pred_new;
#endif
            EXPECT_EQ(list_dir(dir.path), (std::vector<std::string>{"config.json", "model.safetensors"}));

            // The live model still answers from the factor it mapped (the variance and LOO read L).
            const auto pred_live = loaded->predict(xq_ref);
            const auto loo_live = loaded->loo_predict();
            ASSERT_TRUE(pred_live.has_value());
            ASSERT_TRUE(loo_live.has_value());
            EXPECT_EQ(pred_live->mean, pred_old->mean);
            EXPECT_EQ(pred_live->variance, pred_old->variance);
            EXPECT_EQ(loo_live->mean, loo_old->mean);
            EXPECT_EQ(loo_live->variance, loo_old->variance);

            // A new load reads what the directory now holds.
            auto reloaded = cxxgpr::persist::LoadedGpr::load(dir.path);
            ASSERT_TRUE(reloaded.has_value());
            const auto pred_reloaded = reloaded->predict(xq_ref);
            ASSERT_TRUE(pred_reloaded.has_value());
            EXPECT_EQ(pred_reloaded->mean, pred_on_disk->mean);
            EXPECT_EQ(pred_reloaded->variance, pred_on_disk->variance);
        }
    }

    /// @brief Negative control: when config.json cannot be replaced, save reports Io and leaves no temporary file.
    /// @details The two files are replaced one after the other, model.safetensors first. This test makes the second
    /// replacement fail and pins down what the format specification states about that case: the error is Io, the
    /// temporary files are gone, config.json is untouched, and model.safetensors is already the new one.
    TEST(PersistModelsTest, SaveReportsIoWhenConfigJsonCannotBeReplaced)
    {
        // Spec: FMT-02, FMT-08, FMT-09
        const auto fit_old = factor_rbf_model(1.0, {0.0, 0.5, 1.0, 1.5}, {1.0, 1.2, 0.9, 0.5});
        const auto fit_new = factor_rbf_model(0.4, {0.1, 0.7, 1.1, 1.9}, {-0.3, 0.8, 0.2, 1.4});
        ASSERT_TRUE(fit_old.has_value());
        ASSERT_TRUE(fit_new.has_value());
        const TempDirGuard dir("config_not_replaceable");
        const TempDirGuard reference("config_not_replaceable_ref");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_old, dir.path).has_value());
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_new, reference.path).has_value());
        const std::string cfg_old = read_file_bytes(dir.path / "config.json");
        const std::string tensors_old = read_file_bytes(dir.path / "model.safetensors");
        const std::string tensors_new = read_file_bytes(reference.path / "model.safetensors");
        ASSERT_NE(tensors_old, tensors_new);

        // A file cannot be renamed over a directory, so a directory named config.json blocks the second rename.
        std::error_code ec;
        ASSERT_TRUE(std::filesystem::remove(dir.path / "config.json", ec));
        ASSERT_TRUE(std::filesystem::create_directory(dir.path / "config.json", ec));

        const auto saved = cxxgpr::persist::save_with_factor(*fit_new, dir.path);
        ASSERT_FALSE(saved.has_value());
        EXPECT_EQ(saved.error().code(), cxxgpr::GprErrorCode::PersistFailed);
        EXPECT_EQ(saved.error().persist_error_kind(), cxxgpr::PersistErrorKind::Io);
        EXPECT_EQ(list_dir(dir.path), (std::vector<std::string>{"config.json", "model.safetensors"}));
        EXPECT_TRUE(std::filesystem::is_directory(dir.path / "config.json"));
        EXPECT_EQ(read_file_bytes(dir.path / "model.safetensors"), tensors_new);

        // Restoring the untouched old config.json beside the newly replaced model.safetensors models the
        // partial-rename failure state; FMT-09 requires load() to reject the mismatched pair as Tensor.
        ASSERT_TRUE(std::filesystem::remove(dir.path / "config.json", ec));
        {
            std::ofstream ofs(dir.path / "config.json", std::ios::binary | std::ios::trunc);
            ofs << cfg_old;
        }
        const auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path);
        ASSERT_FALSE(loaded.has_value());
        EXPECT_EQ(loaded.error().code(), cxxgpr::GprErrorCode::PersistFailed);
        EXPECT_EQ(loaded.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
    }

    /// @brief Negative control: save refuses a model whose config.json would be nested deeper than load accepts.
    /// @details The loader rejects a config.json nested more than 128 levels deep. save() must apply the same
    /// limit to the document it is about to write, so that it never writes a directory that cannot be loaded, and
    /// must bound the nesting of custom state before handing it to the recursive JSON serializer. Each case checks
    /// the deepest model that still round-trips and the shallowest one that is refused.
    TEST(PersistModelsTest, SaveRejectsAConfigNestedDeeperThanLoadAccepts)
    {
        // Spec: FMT-02, FMT-08
        const std::array<double, 3> x_train{0.0, 1.0, 2.0};
        const std::array<double, 3> y_train{0.1, 0.9, 0.4};
        const TempDirGuard parent("save_nesting_limit");
        const std::filesystem::path dir = parent.path / "model";

        // Saves into a fresh directory and checks either a loadable result or a Config error that wrote nothing.
        auto expect_outcome = [&](const auto& fit, const cxxgpr::persist::PersistRegistry& reg, bool accepted)
        {
            ASSERT_TRUE(fit.has_value());
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            const auto saved = cxxgpr::persist::save_with_factor(*fit, dir, reg);
            if (accepted)
            {
                ASSERT_TRUE(saved.has_value());
                EXPECT_TRUE(cxxgpr::persist::LoadedGpr::load(dir, reg).has_value());
                return;
            }
            ASSERT_FALSE(saved.has_value());
            EXPECT_EQ(saved.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(saved.error().persist_error_kind(), cxxgpr::PersistErrorKind::Config);
            EXPECT_FALSE(std::filesystem::exists(dir));
        };
        const cxxgpr::persist::PersistRegistry no_registry;
        const auto rbf = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto white = cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(0.01).value());
        const auto constant = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.1).value());

        // Below the root object, a composite kernel node adds two levels ({"sum": {"left": ...}}) and the leaf adds
        // three ({"rbf": {"length_scale": {"value": ...}}}): a left-deep chain of m composites reaches depth
        // 2m + 4, so m = 62 gives 128 and m = 63 gives 130.
        for (const bool product : {false, true})
        {
            for (const std::size_t m : {std::size_t{62}, std::size_t{63}})
            {
                SCOPED_TRACE(std::string(product ? "product" : "sum") + " chain of " + std::to_string(m));
                auto spec = rbf;
                for (std::size_t i = 0; i < m; ++i)
                {
                    spec = product ? spec * constant : spec + white;
                }
                expect_outcome(
                    cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).factor(x_train, 3U, 1U, y_train), no_registry, m == 62U
                );
            }
        }

        // A pipeline adds three levels ({"pipeline": {"steps": [...]}}) below the root object: m nested pipelines
        // reach depth 3m + 1, so m = 42 gives 127 and m = 43 gives 130.
        for (const std::size_t m : {std::size_t{42}, std::size_t{43}})
        {
            SCOPED_TRACE("pipelines nested " + std::to_string(m));
            cxxgpr::transform::Pipeline input_pipeline;
            cxxgpr::transform::TargetPipeline target_pipeline;
            for (std::size_t i = 1; i < m; ++i)
            {
                input_pipeline = cxxgpr::transform::Pipeline().then(input_pipeline);
                target_pipeline = cxxgpr::transform::TargetPipeline().then(target_pipeline);
            }
            const cxxgpr::Gpr<cxxgpr::optimizer::Fixed> base(rbf);
            expect_outcome(
                base.with_input_transform(input_pipeline).factor(x_train, 3U, 1U, y_train), no_registry, m == 42U
            );
            expect_outcome(
                base.with_target_transform(target_pipeline).factor(x_train, 3U, 1U, y_train), no_registry, m == 42U
            );
        }

        // Custom state sits three levels below the root ({"kernel": {"custom": {"state": ...}}}, and likewise for
        // each transform): state nested k levels reaches depth k + 3, so k = 125 gives 128 and k = 126 gives 129.
        // The last depth would overflow the stack inside the JSON serializer if it were not refused beforehand.
        const std::array<std::string ComponentTexts::*, 5> sites{
            &ComponentTexts::kernel, &ComponentTexts::x_unfitted, &ComponentTexts::x_fitted,
            &ComponentTexts::y_unfitted, &ComponentTexts::y_fitted
        };
        ComponentTexts received;
        cxxgpr::persist::PersistRegistry reg;
        register_recording_factories(reg, received);
        for (std::size_t s = 0; s < sites.size(); ++s)
        {
            for (const std::size_t k : {std::size_t{125}, std::size_t{126}, std::size_t{1'000'000}})
            {
                SCOPED_TRACE("site " + std::to_string(s) + ", state nested " + std::to_string(k));
                ComponentTexts states{
                    .kernel = "1", .x_unfitted = "1", .x_fitted = "1", .y_unfitted = "1", .y_fitted = "1"
                };
                states.*sites[s] = std::string(k, '[') + std::string(k, ']');
                expect_outcome(factor_all_custom_model(default_component_ids(), states, y_train), reg, k == 125U);
            }
        }
    }

    /// @brief Property: save and load of the deepest accepted models, and save of models refused for nesting, run on
    /// a thread with a small stack.
    /// @details The config.json codec recurses once per kernel composite and per transform pipeline level. The
    /// models are fitted on the main thread; every save, load, and destruction of a loaded model runs on the small
    /// stack. The deepest accepted chains are the ones of SaveRejectsAConfigNestedDeeperThanLoadAccepts. Of the
    /// refused models, the kernel chain drives the kernel encoder to its own recursion limit of 128 levels, and the
    /// pipelines are the shallowest ones the document check refuses. Deeper pipelines are not fitted here, since
    /// fitting them recurses through the transforms on the main thread.
    TEST(PersistModelsTest, SaveAndLoadOfTheDeepestAcceptedModelsFitInASmallStack)
    {
        // Spec: FMT-02, FMT-08
        const std::array<double, 3> x_train{0.0, 1.0, 2.0};
        const std::array<double, 3> y_train{0.1, 0.9, 0.4};
        const TempDirGuard parent("deep_model_small_stack");
        const cxxgpr::persist::PersistRegistry no_registry;
        const auto rbf = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto white = cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(0.01).value());
        const auto constant = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.1).value());
        const cxxgpr::Gpr<cxxgpr::optimizer::Fixed> base(rbf);

        // Left-deep chains of m composites reach depth 2m + 4: 62 is accepted, while 129 composites exceed the
        // kernel encoder's own recursion limit of 128.
        auto chain = [&](std::size_t m, bool product)
        {
            auto spec = rbf;
            for (std::size_t i = 0; i < m; ++i)
            {
                spec = product ? spec * constant : spec + white;
            }
            return cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).factor(x_train, 3U, 1U, y_train);
        };
        // m nested pipelines reach depth 3m + 1: 42 is accepted and 43 is refused.
        auto pipelines = [](std::size_t m)
        {
            cxxgpr::transform::Pipeline input;
            cxxgpr::transform::TargetPipeline target;
            for (std::size_t i = 1; i < m; ++i)
            {
                input = cxxgpr::transform::Pipeline().then(input);
                target = cxxgpr::transform::TargetPipeline().then(target);
            }
            return std::pair{std::move(input), std::move(target)};
        };
        const auto [input42, target42] = pipelines(42U);
        const auto [input43, target43] = pipelines(43U);
        const auto sum62 = chain(62U, false);
        const auto product62 = chain(62U, true);
        const auto sum129 = chain(129U, false);
        const auto input_deep = base.with_input_transform(input42).factor(x_train, 3U, 1U, y_train);
        const auto target_deep = base.with_target_transform(target42).factor(x_train, 3U, 1U, y_train);
        const auto input_refused = base.with_input_transform(input43).factor(x_train, 3U, 1U, y_train);
        const auto target_refused = base.with_target_transform(target43).factor(x_train, 3U, 1U, y_train);
        for (const auto* fit :
            {&sum62, &product62, &sum129, &input_deep, &target_deep, &input_refused, &target_refused})
        {
            ASSERT_TRUE(fit->has_value());
        }

        // Outcomes are recorded on the small stack and checked on the main thread.
        std::array<bool, 4> saved{};
        std::array<bool, 4> loaded{};
        std::array<std::optional<cxxgpr::GprError>, 3> refused;
        const bool ran = cxxgpr::test_support::run_with_stack_size(
            cxxgpr::test_support::deep_model_stack_bytes(), [&]
        {
            const std::array accepted{&*sum62, &*product62, &*input_deep, &*target_deep};
            for (std::size_t i = 0; i < accepted.size(); ++i)
            {
                const auto dir = parent.path / ("accepted_" + std::to_string(i));
                saved.at(i) = cxxgpr::persist::save_with_factor(*accepted.at(i), dir, no_registry).has_value();
                loaded.at(i) = cxxgpr::persist::LoadedGpr::load(dir, no_registry).has_value();
            }
            const std::array too_deep{&*sum129, &*input_refused, &*target_refused};
            for (std::size_t i = 0; i < too_deep.size(); ++i)
            {
                auto result =
                    cxxgpr::persist::save_with_factor(*too_deep.at(i), parent.path / ("refused_" + std::to_string(i)));
                if (!result.has_value())
                {
                    refused.at(i) = std::move(result).error();
                }
            }
        }
        );
        ASSERT_TRUE(ran);
        for (std::size_t i = 0; i < saved.size(); ++i)
        {
            SCOPED_TRACE("accepted model " + std::to_string(i));
            EXPECT_TRUE(saved.at(i));
            EXPECT_TRUE(loaded.at(i));
        }
        for (std::size_t i = 0; i < refused.size(); ++i)
        {
            SCOPED_TRACE("refused model " + std::to_string(i));
            const auto& error = refused.at(i);
            if (!error.has_value())
            {
                ADD_FAILURE() << "save accepted a model nested deeper than load accepts";
                continue;
            }
            EXPECT_EQ(error->code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(error->persist_error_kind(), cxxgpr::PersistErrorKind::Config);
        }
    }

    /// @brief Verifies the raw-span overload of LoadedGpr::predict against the span shape contract.
    /// @details Runs the shared shape cases (short span, long span, overflowing dimensions, empty span with a null
    /// or non-null pointer, zero dimension) on a loaded model, checks that a wrong length is reported before a
    /// wrong feature count, and that the loaded model predicts bitwise identically afterwards.
    TEST(PersistModelsTest, LoadedGprSpanPredictRejectsLengthsThatDisagreeWithDimensions)
    {
        // Spec: REQ-03, DES-02
        using cxxgpr::test_support::error_code_of;
        const std::vector<double> x_train{0.0, 1.0};
        const std::vector<double> y_train{0.5, 1.5};
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto fit = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).factor(x_train, 2U, 1U, y_train);
        ASSERT_TRUE(fit.has_value());
        const TempDirGuard dir("span_shape_contract");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir.path).has_value());
        auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path);
        ASSERT_TRUE(loaded.has_value());

        const std::vector<double> query{0.5, 1.5};
        const auto before = loaded->predict(query, 2U, 1U);
        ASSERT_TRUE(before.has_value());

        cxxgpr::test_support::expect_span_shape_contract(
            [&](std::span<const double> xs, std::size_t n_rows, std::size_t n_cols)
        { return error_code_of(loaded->predict(xs, n_rows, n_cols)); }, query, 2U, 1U
        );

        // Three values declared as 2 x 2: the length is reported before the feature count.
        const std::vector<double> q3{0.5, 1.5, 2.5};
        EXPECT_EQ(error_code_of(loaded->predict(q3, 2U, 2U)), std::optional{cxxgpr::GprErrorCode::LengthMismatch});

        const auto after = loaded->predict(query, 2U, 1U);
        ASSERT_TRUE(after.has_value());
        EXPECT_EQ(*after, *before);
    }

    /// @brief Returns the byte offset of element (row, col) of the stored column-major `l` tensor in a model file.
    /// @param[in] file Path of a `model.safetensors` file written by save_with_factor().
    /// @param[in] n Training sample count (the factor is n x n).
    /// @param[in] element_size Size in bytes of one stored factor element (8 for F64, 4 for F32).
    /// @param[in] row Row index of the element.
    /// @param[in] col Column index of the element.
    /// @return Absolute byte offset of the element, or 0 when the header cannot be parsed.
    std::size_t stored_factor_offset(
        const std::filesystem::path& file, std::size_t n, std::size_t element_size, std::size_t row, std::size_t col
    )
    {
        std::ifstream in(file, std::ios::binary);
        std::uint64_t header_len = 0;
        in.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
        std::string header(static_cast<std::size_t>(header_len), '\0');
        in.read(header.data(), static_cast<std::streamsize>(header.size()));
        const auto key = header.find("\"l\":");
        const auto offsets = (key == std::string::npos) ? key : header.find("\"data_offsets\":[", key);
        if (!in || offsets == std::string::npos || row < col || row >= n)
        {
            return 0U;
        }
        std::vector<std::size_t> idxs(cxxgpr::rfp_size(n));
        for (std::size_t idx = 0U; idx < idxs.size(); ++idx)
        {
            idxs[idx] = idx;
        }
        const std::size_t flat_idx = cxxgpr::RfpRef<std::size_t>(idxs.data(), n)(row, col);
        const auto begin = static_cast<std::size_t>(std::stoull(header.substr(offsets + 16U)));
        return sizeof(header_len) + static_cast<std::size_t>(header_len) + begin + (flat_idx * element_size);
    }

    /// @brief Overwrites element (row, col) of the stored `l` tensor in place with value in storage precision.
    /// @tparam Storage Stored factor scalar type (double for F64, float for F32).
    /// @param[in] file Path of a `model.safetensors` file written by save_with_factor().
    /// @param[in] n Training sample count (the factor is n x n).
    /// @param[in] row Row index of the element.
    /// @param[in] col Column index of the element.
    /// @param[in] value Replacement value.
    /// @return True when the element was located and rewritten.
    template <typename Storage>
    bool overwrite_stored_factor(
        const std::filesystem::path& file, std::size_t n, std::size_t row, std::size_t col, Storage value
    )
    {
        const std::size_t position = stored_factor_offset(file, n, sizeof(Storage), row, col);
        if (position == 0U || position + sizeof(Storage) > std::filesystem::file_size(file))
        {
            return false;
        }
        // Rewrite in place (no truncation) so an existing memory map of the file observes the change.
        std::fstream io(file, std::ios::binary | std::ios::in | std::ios::out);
        io.seekp(static_cast<std::streamoff>(position));
        io.write(reinterpret_cast<const char*>(&value), sizeof(Storage));
        io.flush();
        return static_cast<bool>(io);
    }

    /// @brief Verifies a corrupt Cholesky factor is rejected at load, because predictions no longer rescan it.
    /// @details LoadedGpr predictions skip the per-call factor validation and rely on load having checked every
    /// element for finiteness and the diagonal for positivity. A NaN below the diagonal and a zero diagonal entry
    /// in the stored `l` tensor must therefore fail `LoadedGpr::load` instead of reaching a prediction, for the
    /// memory-mapped F64 factor of DoublePrecision and the copied F32 factors of SinglePrecision and both
    /// MixedPrecision policies.
    TEST(PersistModelsTest, LoadRejectsCorruptCholeskyFactorBecausePredictionsDoNotRescanIt)
    {
        // Spec: FMT-02, FMT-05, DES-16
        const std::vector<double> x_train{0.0, 1.0, 2.0, 3.0};
        const std::vector<double> y_train{0.1, 0.9, 0.4, 0.7};
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());

        const auto check_policy = [&]<typename P>(const std::string& tag)
        {
            using Storage = P::Storage;
            const auto fit = cxxgpr::Gpr<cxxgpr::optimizer::Fixed, P>(spec).factor(x_train, 4U, 1U, y_train);
            ASSERT_TRUE(fit.has_value()) << tag;

            const auto corrupt = [&](const std::string& name, std::size_t row, std::size_t col, Storage value)
            {
                const TempDirGuard dir(name + "_" + tag);
                ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir.path).has_value());
                ASSERT_TRUE(overwrite_stored_factor<Storage>(dir.path / "model.safetensors", 4U, row, col, value));
                const auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path);
                EXPECT_FALSE(loaded.has_value()) << name << " " << tag;
            };
            corrupt("corrupt_l_nan_below_diagonal", 2U, 1U, std::numeric_limits<Storage>::quiet_NaN());
            corrupt("corrupt_l_zero_diagonal", 1U, 1U, Storage{0});

            // The unmodified model still loads and predicts.
            const TempDirGuard clean("clean_factor_for_rescan_test_" + tag);
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, clean.path).has_value());
            const auto loaded = cxxgpr::persist::LoadedGpr::load(clean.path);
            ASSERT_TRUE(loaded.has_value()) << tag;
            EXPECT_EQ(loaded->has_mmap_factor(), (std::same_as<Storage, double>)) << tag;
            const std::vector<double> query{0.5, 1.5};
            EXPECT_TRUE(loaded->predict(query, 2U, 1U).has_value()) << tag;
        };
        check_policy.template operator()<cxxgpr::DoublePrecision>("double");
        check_policy.template operator()<cxxgpr::SinglePrecision>("single");
        check_policy.template operator()<cxxgpr::MixedPrecision<cxxgpr::PromoteStorage>>("mixed_promote");
        check_policy.template operator()<cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>("mixed_reevaluate");
    }

    /// @brief Verifies a factor rewritten in place after load makes predictions fail instead of collapsing variance.
    /// @details Rewriting the memory-mapped `model.safetensors` while a LoadedGpr maps it violates the mmap contract,
    /// and predictions do not re-check the factor. A NaN or zero written onto the diagonal after load must not be
    /// turned into a clamped zero latent variance (which would report only the noise variance); the non-finite
    /// latent variance is reported as NonFiniteKernelValue. Runs only where the map observes in-place writes (Linux).
    TEST(PersistModelsTest, FactorRewrittenAfterLoadFailsPredictionInsteadOfCollapsingVariance)
    {
        // Spec: FMT-05, DES-16
#ifndef __linux__
        GTEST_SKIP() << "an in-place write is observed through a private file mapping only on Linux";
#else
        const std::vector<double> x_train{0.0, 1.0, 2.0, 3.0};
        const std::vector<double> y_train{0.1, 0.9, 0.4, 0.7};
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto fit = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).factor(x_train, 4U, 1U, y_train);
        ASSERT_TRUE(fit.has_value());
        const std::vector<double> query{0.5, 1.5};

        for (const double value : {std::numeric_limits<double>::quiet_NaN(), 0.0})
        {
            const TempDirGuard dir(std::isnan(value) ? "rewrite_after_load_nan" : "rewrite_after_load_zero");
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir.path).has_value());
            const auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path);
            ASSERT_TRUE(loaded.has_value());
            ASSERT_TRUE(loaded->has_mmap_factor());
            ASSERT_TRUE(loaded->predict(query, 2U, 1U).has_value());

            ASSERT_TRUE(overwrite_stored_factor<double>(dir.path / "model.safetensors", 4U, 1U, 1U, value));
            const auto pred = loaded->predict(query, 2U, 1U);
            ASSERT_FALSE(pred.has_value()) << value;
            EXPECT_EQ(pred.error().code(), cxxgpr::GprErrorCode::NonFiniteKernelValue) << value;
        }
#endif
    }

    /// @brief Negative controls verifying persistence load rejects missing, corrupt, and foreign artifacts.
    /// @details Checks Io errors on missing directories, Config errors on malformed or deeply nested
    /// JSON, UnsupportedPersistVersion, WrongModel rejections for sgpr/ldlt/distance configs, and
    /// Tensor errors on truncated or deeply nested safetensors headers.
    TEST(PersistModelsTest, NegativeControlsRejectCorruptAndUnsupportedFiles)
    {
        // Spec: FMT-01, FMT-02, FMT-08
        // Ensure loading from a non-existent directory fails with PersistErrorKind::Io.
        const TempDirGuard missing_dir("does_not_exist");
        std::error_code ec;
        std::filesystem::remove_all(missing_dir.path, ec);
        auto err_io = cxxgpr::persist::LoadedGpr::load(missing_dir.path);
        ASSERT_FALSE(err_io.has_value());
        EXPECT_EQ(err_io.error().persist_error_kind(), cxxgpr::PersistErrorKind::Io);

        const std::vector<double> x_train{0.0, 1.0};
        const std::vector<double> y_train{0.5, 1.5};
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto fit = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).factor(x_train, 2U, 1U, y_train);
        ASSERT_TRUE(fit.has_value());

        // Helper lambda to mutate config.json and expect specific error.
        auto check_bad_config = [&](const std::string& name, const std::string& json_text,
                                    cxxgpr::GprErrorCode expected_code,
                                    std::optional<cxxgpr::PersistErrorKind> expected_pk)
        {
            const TempDirGuard dir("bad_" + name);
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir.path).has_value());
            {
                std::ofstream ofs(dir.path / "config.json", std::ios::binary | std::ios::trunc);
                ofs << json_text;
            }
            auto res = cxxgpr::persist::LoadedGpr::load(dir.path);
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error().code(), expected_code);
            if (expected_pk.has_value())
            {
                EXPECT_EQ(res.error().persist_error_kind(), *expected_pk);
            }
        };

        check_bad_config(
            "syntax", "{not valid json", cxxgpr::GprErrorCode::PersistFailed, cxxgpr::PersistErrorKind::Config
        );
        {
            std::string deep_json;
            for (std::size_t i = 0; i < 130U; ++i)
            {
                deep_json += "{\"a\":";
            }
            deep_json += "1";
            for (std::size_t i = 0; i < 130U; ++i)
            {
                deep_json += "}";
            }
            check_bad_config(
                "deep_nesting", deep_json, cxxgpr::GprErrorCode::PersistFailed, cxxgpr::PersistErrorKind::Config
            );
        }
        check_bad_config(
            "version", R"({"format_version": 99, "factor_kind": "llt"})",
            cxxgpr::GprErrorCode::UnsupportedPersistVersion, std::nullopt
        );
        check_bad_config(
            "wrong_model", R"({"format_version": 1, "model": "sgpr", "factor_kind": "llt"})",
            cxxgpr::GprErrorCode::PersistFailed, cxxgpr::PersistErrorKind::WrongModel
        );
        check_bad_config(
            "ldlt", R"({"format_version": 1, "factor_kind": "ldlt"})", cxxgpr::GprErrorCode::PersistFailed,
            cxxgpr::PersistErrorKind::WrongModel
        );
        check_bad_config(
            "distance", R"({"format_version": 1, "distance": {}, "factor_kind": "llt"})",
            cxxgpr::GprErrorCode::PersistFailed, cxxgpr::PersistErrorKind::WrongModel
        );

        // Corrupt safetensors header -> PersistFailed(Tensor).
        const TempDirGuard dir_st("bad_safetensors");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir_st.path).has_value());
        {
            std::ofstream ofs(dir_st.path / "model.safetensors", std::ios::binary | std::ios::trunc);
            const std::uint64_t bad_len = 999999ULL;
            ofs.write(reinterpret_cast<const char*>(&bad_len), sizeof(bad_len));
        }
        auto err_st = cxxgpr::persist::LoadedGpr::load(dir_st.path);
        ASSERT_FALSE(err_st.has_value());
        EXPECT_EQ(err_st.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);

        // Deeply nested JSON in safetensors header -> PersistFailed(Tensor).
        const TempDirGuard dir_st_deep("bad_safetensors_deep");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir_st_deep.path).has_value());
        {
            std::string deep_hdr;
            for (std::size_t i = 0; i < 130U; ++i)
            {
                deep_hdr += "{\"a\":";
            }
            deep_hdr += "1";
            for (std::size_t i = 0; i < 130U; ++i)
            {
                deep_hdr += "}";
            }
            while ((deep_hdr.size() % 8U) != 0U)
            {
                deep_hdr.push_back(' ');
            }
            const std::uint64_t hdr_len = deep_hdr.size();
            std::ofstream ofs(dir_st_deep.path / "model.safetensors", std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
            ofs.write(deep_hdr.data(), static_cast<std::streamsize>(deep_hdr.size()));
        }
        auto err_st_deep = cxxgpr::persist::LoadedGpr::load(dir_st_deep.path);
        ASSERT_FALSE(err_st_deep.has_value());
        EXPECT_EQ(err_st_deep.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
    }

    /// @brief Checks that query batch sizes may shrink and grow in any order on one LoadedGpr.
    /// @details Fits a 2-feature model under precision policy P with fitted input and target transforms,
    /// saves it, and loads it several times. One loaded model sees an 8-point batch first; the following
    /// 3-point batch must match bitwise a loaded model that never saw the larger batch, for predict,
    /// predict_covariance, and sample, and returning to 8 points must match a model that never saw the
    /// smaller batch. Finally audits that predict_into() allocates nothing for a smaller batch after a larger one.
    /// @tparam P Precision policy of the saved model.
    /// @param[in] dir_name Unique temporary directory suffix for this policy.
    /// @param[in] with_factor Whether the factor is stored (save_with_factor) or rebuilt on load (save).
    template <cxxgpr::PrecisionPolicyConcept P>
    void verify_loaded_query_batch_may_shrink(const std::string& dir_name, bool with_factor)
    {
        const std::size_t n = 20;
        const std::size_t d = 2;
        std::vector<double> x(n * d);
        std::vector<double> y(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            x[i] = 0.3 * static_cast<double>(i);
            x[n + i] = 0.25 * static_cast<double>((i * 5U) % 7U);
            y[i] = 4.0 + std::sin(x[i]) + (0.5 * x[n + i]);
        }
        const std::vector<double> big{0.1, 0.5, 0.9, 1.3, 1.7, 2.1, 2.5, 2.9, 0.2, 1.4, 0.6, 1.0, 0.3, 1.2, 0.8, 0.4};
        const std::vector<double> small{0.2, 1.1, 2.3, 0.7, 0.1, 1.3};
        const auto big_ref = cxxgpr::MatrixRef<double>(big.data(), 8U, d, 8U);
        const auto small_ref = cxxgpr::MatrixRef<double>(small.data(), 3U, d, 3U);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(std::array<double, 2>{1.0, 1.5}).value());
        const auto trainer = cxxgpr::Gpr<cxxgpr::optimizer::Fixed, P>(spec)
                                 .with_input_transform(cxxgpr::transform::StandardizeInput())
                                 .with_target_transform(cxxgpr::transform::StandardizeTarget())
                                 .with_noise_variance(1e-3);
        ASSERT_TRUE(trainer.has_value());
        const auto fitted = trainer->factor(x, n, d, y);
        ASSERT_TRUE(fitted.has_value());

        const TempDirGuard dir(dir_name);
        if (with_factor)
        {
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fitted, dir.path).has_value());
        }
        else
        {
            ASSERT_TRUE(cxxgpr::persist::save(*fitted, dir.path).has_value());
        }
        // Every load() yields an independent model with an empty query workspace.
        const auto load = [&]
        {
            return cxxgpr::persist::LoadedGpr::load(dir.path);
        };

        // predict: large -> small -> large on one loaded model.
        {
            auto used = load();
            auto never_big = load();
            auto never_small = load();
            ASSERT_TRUE(used.has_value());
            ASSERT_TRUE(never_big.has_value());
            ASSERT_TRUE(never_small.has_value());
            ASSERT_TRUE(used->predict(big_ref).has_value());
            auto shrunk = used->predict(small_ref);
            auto shrunk_expected = never_big->predict(small_ref);
            ASSERT_TRUE(shrunk.has_value()) << shrunk.error().message();
            ASSERT_TRUE(shrunk_expected.has_value());
            EXPECT_EQ(shrunk->mean, shrunk_expected->mean);
            EXPECT_EQ(shrunk->variance, shrunk_expected->variance);

            auto regrown = used->predict(big_ref);
            auto regrown_expected = never_small->predict(big_ref);
            ASSERT_TRUE(regrown.has_value()) << regrown.error().message();
            ASSERT_TRUE(regrown_expected.has_value());
            EXPECT_EQ(regrown->mean, regrown_expected->mean);
            EXPECT_EQ(regrown->variance, regrown_expected->variance);
        }

        // predict_covariance: large -> small -> large.
        {
            auto used = load();
            auto never_big = load();
            auto never_small = load();
            ASSERT_TRUE(used.has_value());
            ASSERT_TRUE(never_big.has_value());
            ASSERT_TRUE(never_small.has_value());
            ASSERT_TRUE(used->predict_covariance(big_ref).has_value());
            auto shrunk = used->predict_covariance(small_ref);
            auto shrunk_expected = never_big->predict_covariance(small_ref);
            ASSERT_TRUE(shrunk.has_value()) << shrunk.error().message();
            ASSERT_TRUE(shrunk_expected.has_value());
            EXPECT_EQ(shrunk->mean, shrunk_expected->mean);
            EXPECT_EQ(shrunk->covariance, shrunk_expected->covariance);

            auto regrown = used->predict_covariance(big_ref);
            auto regrown_expected = never_small->predict_covariance(big_ref);
            ASSERT_TRUE(regrown.has_value()) << regrown.error().message();
            ASSERT_TRUE(regrown_expected.has_value());
            EXPECT_EQ(regrown->mean, regrown_expected->mean);
            EXPECT_EQ(regrown->covariance, regrown_expected->covariance);
        }

        // sample with a fixed seed: large -> small -> large.
        {
            auto used = load();
            auto never_big = load();
            auto never_small = load();
            ASSERT_TRUE(used.has_value());
            ASSERT_TRUE(never_big.has_value());
            ASSERT_TRUE(never_small.has_value());
            ASSERT_TRUE(used->sample(big_ref, 2U, 7U).has_value());
            auto shrunk = used->sample(small_ref, 2U, 7U);
            auto shrunk_expected = never_big->sample(small_ref, 2U, 7U);
            ASSERT_TRUE(shrunk.has_value()) << shrunk.error().message();
            ASSERT_TRUE(shrunk_expected.has_value());
            EXPECT_EQ(*shrunk, *shrunk_expected);

            auto regrown = used->sample(big_ref, 2U, 7U);
            auto regrown_expected = never_small->sample(big_ref, 2U, 7U);
            ASSERT_TRUE(regrown.has_value()) << regrown.error().message();
            ASSERT_TRUE(regrown_expected.has_value());
            EXPECT_EQ(*regrown, *regrown_expected);
        }

        // predict_into: after the larger batch sized the workspace and the output, a smaller batch and a
        // return to the larger batch perform no heap allocation.
        {
            auto used = load();
            auto never_big = load();
            ASSERT_TRUE(used.has_value());
            ASSERT_TRUE(never_big.has_value());
            cxxgpr::Prediction<double> out;
            ASSERT_TRUE(used->predict_into(big_ref, out).has_value());
            {
                const cxxgpr::test_support::NoAllocationScope no_alloc;
                const auto res = used->predict_into(small_ref, out);
                const std::size_t allocations = no_alloc.delta_allocations();
                ASSERT_TRUE(res.has_value());
                EXPECT_EQ(allocations, 0U);
            }
            auto shrunk_expected = never_big->predict(small_ref);
            ASSERT_TRUE(shrunk_expected.has_value());
            EXPECT_EQ(out.mean, shrunk_expected->mean);
            EXPECT_EQ(out.variance, shrunk_expected->variance);
            {
                const cxxgpr::test_support::NoAllocationScope no_alloc;
                const auto res = used->predict_into(big_ref, out);
                const std::size_t allocations = no_alloc.delta_allocations();
                ASSERT_TRUE(res.has_value());
                EXPECT_EQ(allocations, 0U);
            }
        }
    }

    /// @brief Verifies a LoadedGpr accepts a smaller query batch after a larger one.
    /// @details Covers all four precision policies with a stored factor, plus the rebuild-on-load path,
    /// for predict, predict_covariance, sample, and allocation-free predict_into.
    TEST(PersistModelsTest, LoadedQueryBatchSizeMayShrinkAfterLargerBatch)
    {
        // Spec: REQ-07, REQ-10, REQ-11, REQ-12, DES-05, DES-16, DES-17, DES-18, FMT-05
        {
            SCOPED_TRACE("DoublePrecision, stored factor");
            verify_loaded_query_batch_may_shrink<cxxgpr::DoublePrecision>("shrink_f64", true);
        }
        {
            SCOPED_TRACE("DoublePrecision, factor rebuilt on load");
            verify_loaded_query_batch_may_shrink<cxxgpr::DoublePrecision>("shrink_f64_refactor", false);
        }
        {
            SCOPED_TRACE("SinglePrecision");
            verify_loaded_query_batch_may_shrink<cxxgpr::SinglePrecision>("shrink_f32", true);
        }
        {
            SCOPED_TRACE("MixedPrecision<PromoteStorage>");
            verify_loaded_query_batch_may_shrink<cxxgpr::MixedPrecision<cxxgpr::PromoteStorage>>(
                "shrink_mixed_promote", true
            );
        }
        {
            SCOPED_TRACE("MixedPrecision<ReevaluateKernel>");
            verify_loaded_query_batch_may_shrink<cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>(
                "shrink_mixed_reevaluate", true
            );
        }
    }

    namespace
    {

        /// @brief Extracts the string value of `save_id` from serialized config.json text.
        /// @param[in] json_text Serialized config.json contents.
        /// @return Extracted 32-character value if found, or empty string otherwise.
        [[nodiscard]] std::string extract_json_save_id(const std::string& json_text)
        {
            const std::string needle = R"("save_id": ")";
            const std::size_t pos = json_text.find(needle);
            if (pos == std::string::npos)
            {
                return {};
            }
            const std::size_t start = pos + needle.size();
            const std::size_t end = json_text.find('"', start);
            if (end == std::string::npos)
            {
                return {};
            }
            return json_text.substr(start, end - start);
        }

        /// @brief Replaces or removes the `"save_id": "..."` line in pretty-printed config.json text.
        /// @param[in] json_text Serialized config.json contents.
        /// @param[in] replacement Replacement JSON value token (e.g. `123` or `"bad"`), or empty to erase the key.
        /// @return Modified config.json text.
        [[nodiscard]] std::string mutate_config_save_id(const std::string& json_text, const std::string& replacement)
        {
            const std::size_t key_pos = json_text.find("\"save_id\":");
            if (key_pos == std::string::npos)
            {
                return json_text;
            }
            const std::size_t line_start = json_text.rfind('\n', key_pos);
            const std::size_t line_end = json_text.find('\n', key_pos);
            if (replacement.empty())
            {
                const bool has_trailing_comma =
                    (line_end != std::string::npos && key_pos < line_end && json_text[line_end - 1U] == ',');
                std::string out = json_text;
                if (line_end != std::string::npos)
                {
                    out.erase(line_start, line_end - line_start);
                }
                if (!has_trailing_comma && line_start != std::string::npos && line_start > 0U
                    && out[line_start - 1U] == ',')
                {
                    out.erase(line_start - 1U, 1U);
                }
                return out;
            }
            const std::size_t val_start = json_text.find(':', key_pos) + 2U;
            const std::size_t comma_or_nl = json_text.find_first_of(",\r\n", val_start);
            std::string out = json_text;
            out.replace(val_start, comma_or_nl - val_start, replacement);
            return out;
        }

        /// @brief Reads and mutates the raw JSON header string of a model.safetensors file, preserving 8-byte padding.
        /// @param[in] path Filesystem path to model.safetensors.
        /// @param[in] mutate Callback transforming the unpadded safetensors header JSON string.
        void rewrite_safetensors_header_str(
            const std::filesystem::path& path, const std::function<std::string(std::string)>& mutate
        )
        {
            const std::string raw = read_file_bytes(path);
            ASSERT_GE(raw.size(), 8U);
            std::uint64_t hlen = 0U;
            std::memcpy(&hlen, raw.data(), sizeof(hlen));
            ASSERT_LE(8U + hlen, raw.size());
            std::string hstr = mutate(raw.substr(8U, static_cast<std::size_t>(hlen)));
            while (!hstr.empty() && hstr.back() == ' ')
            {
                hstr.pop_back();
            }
            const std::size_t padded = (hstr.size() + 7U) & ~std::size_t{7U};
            hstr.append(padded - hstr.size(), ' ');
            const auto new_hlen = static_cast<std::uint64_t>(hstr.size());
            std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(ofs.good());
            ofs.write(reinterpret_cast<const char*>(&new_hlen), sizeof(new_hlen));
            ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
            ofs.write(raw.data() + 8U + hlen, static_cast<std::streamsize>(raw.size() - (8U + hlen)));
            ofs.flush();
            ASSERT_TRUE(ofs.good());
        }

        /// @brief Reads the raw JSON header string from a model.safetensors file.
        /// @param[in] path Filesystem path to model.safetensors.
        /// @return Raw header JSON text.
        [[nodiscard]] std::string read_safetensors_header_str(const std::filesystem::path& path)
        {
            const std::string raw = read_file_bytes(path);
            std::uint64_t hlen = 0U;
            std::memcpy(&hlen, raw.data(), sizeof(hlen));
            return raw.substr(8U, static_cast<std::size_t>(hlen));
        }

        /// @brief Returns true if s is exactly 32 lowercase hexadecimal digits.
        /// @param[in] s Candidate identifier string.
        /// @return True when s has length 32 and all characters match `[0-9a-f]`.
        [[nodiscard]] bool is_hex32_lower(const std::string& s) noexcept
        {
            return s.size() == 32U && std::ranges::all_of(s, [](unsigned char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            });
        }

    }  // namespace

    /// @brief Verifies FMT-09 save_id determinism, format, and agreement between config.json and model.safetensors.
    TEST(PersistModelsTest, SaveAndLoadEmitDeterministicMatchingSaveId)
    {
        // Spec: FMT-02, FMT-03, FMT-04, FMT-09
        const auto fit_a1 = factor_rbf_model(1.0, {0.0, 0.5, 1.0, 1.5}, {1.0, 1.2, 0.9, 0.5});
        const auto fit_a2 = factor_rbf_model(1.0, {0.0, 0.5, 1.0, 1.5}, {1.0, 1.2, 0.9, 0.5});
        const auto fit_b = factor_rbf_model(0.6, {0.0, 0.5, 1.0, 1.5}, {1.0, 1.2, 0.9, 0.5});
        ASSERT_TRUE(fit_a1.has_value());
        ASSERT_TRUE(fit_a2.has_value());
        ASSERT_TRUE(fit_b.has_value());

        const TempDirGuard dir_a1("save_id_det_a1");
        const TempDirGuard dir_a2("save_id_det_a2");
        const TempDirGuard dir_b("save_id_det_b");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_a1, dir_a1.path).has_value());
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_a2, dir_a2.path).has_value());
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_b, dir_b.path).has_value());

        const std::string cfg_a1_text = read_file_bytes(dir_a1.path / "config.json");
        EXPECT_EQ(cfg_a1_text, read_file_bytes(dir_a2.path / "config.json"));
        EXPECT_EQ(
            read_file_bytes(dir_a1.path / "model.safetensors"), read_file_bytes(dir_a2.path / "model.safetensors")
        );

        const std::string id_a = extract_json_save_id(cfg_a1_text);
        EXPECT_TRUE(is_hex32_lower(id_a));

        const std::string hdr_a = read_safetensors_header_str(dir_a1.path / "model.safetensors");
        EXPECT_NE(hdr_a.find("\"__metadata__\":{\"cxxgpr.save_id\":\"" + id_a + "\"}"), std::string::npos);

        const std::string id_b = extract_json_save_id(read_file_bytes(dir_b.path / "config.json"));
        EXPECT_TRUE(is_hex32_lower(id_b));
        EXPECT_NE(id_b, id_a);

        const auto loaded = cxxgpr::persist::LoadedGpr::load(dir_a1.path);
        ASSERT_TRUE(loaded.has_value());
    }

    /// @brief Negative controls for FMT-09 pairing identifier mismatch, one-sided presence, legacy load, and syntax.
    TEST(PersistModelsTest, RejectsMismatchedOneSidedLegacyAndMalformedSaveIds)
    {
        // Spec: FMT-02, FMT-03, FMT-04, FMT-08, FMT-09
        const auto fit_old = factor_rbf_model(1.0, {0.0, 0.5, 1.0, 1.5}, {1.0, 1.2, 0.9, 0.5});
        const auto fit_new = factor_rbf_model(0.4, {0.1, 0.7, 1.1, 1.9}, {-0.3, 0.8, 0.2, 1.4});
        const auto fit_other_n = factor_rbf_model(0.4, {0.1, 0.7, 1.1}, {-0.3, 0.8, 0.2});
        ASSERT_TRUE(fit_old.has_value());
        ASSERT_TRUE(fit_new.has_value());
        ASSERT_TRUE(fit_other_n.has_value());

        const TempDirGuard dir_old("save_id_old");
        const TempDirGuard dir_new("save_id_new");
        const TempDirGuard dir_other("save_id_other_n");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_old, dir_old.path).has_value());
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_new, dir_new.path).has_value());
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_other_n, dir_other.path).has_value());

        const std::string cfg_old = read_file_bytes(dir_old.path / "config.json");
        const std::string id_old = extract_json_save_id(cfg_old);
        ASSERT_TRUE(is_hex32_lower(id_old));

        // Mismatched pair (same shapes/dtypes, e.g., interrupted save or failed 2nd rename) -> PersistFailed(Tensor).
        {
            const TempDirGuard mix("save_id_mix_same");
            std::filesystem::copy_file(dir_old.path / "config.json", mix.path / "config.json");
            std::filesystem::copy_file(dir_new.path / "model.safetensors", mix.path / "model.safetensors");
            const auto res = cxxgpr::persist::LoadedGpr::load(mix.path);
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(res.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
        }

        // Pairing check runs before tensor shape check even when shapes also differ.
        {
            const TempDirGuard mix("save_id_mix_diff_n");
            std::filesystem::copy_file(dir_old.path / "config.json", mix.path / "config.json");
            std::filesystem::copy_file(dir_other.path / "model.safetensors", mix.path / "model.safetensors");
            const auto res = cxxgpr::persist::LoadedGpr::load(mix.path);
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(res.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
            EXPECT_NE(res.error().message().find("different saves"), std::string_view::npos);
        }

        auto strip_metadata = [](std::string hdr)
        {
            const std::size_t pos = hdr.find("\"__metadata__\":{");
            if (pos != std::string::npos)
            {
                const std::size_t end = hdr.find("},", pos);
                if (end != std::string::npos)
                {
                    hdr.erase(pos, (end + 2U) - pos);
                }
            }
            return hdr;
        };

        // Legacy pair (neither carries an identifier) loads cleanly.
        {
            const TempDirGuard leg("save_id_legacy");
            std::filesystem::copy_file(dir_old.path / "config.json", leg.path / "config.json");
            std::filesystem::copy_file(dir_old.path / "model.safetensors", leg.path / "model.safetensors");
            {
                std::ofstream ofs(leg.path / "config.json", std::ios::binary | std::ios::trunc);
                ofs << mutate_config_save_id(cfg_old, "");
            }
            rewrite_safetensors_header_str(leg.path / "model.safetensors", strip_metadata);
            EXPECT_TRUE(cxxgpr::persist::LoadedGpr::load(leg.path).has_value());
        }

        // One-sided pairs (only config.json or only model.safetensors carries an identifier) are rejected.
        {
            const TempDirGuard only_cfg("save_id_only_cfg");
            std::filesystem::copy_file(dir_old.path / "config.json", only_cfg.path / "config.json");
            std::filesystem::copy_file(dir_old.path / "model.safetensors", only_cfg.path / "model.safetensors");
            rewrite_safetensors_header_str(only_cfg.path / "model.safetensors", strip_metadata);
            const auto res = cxxgpr::persist::LoadedGpr::load(only_cfg.path);
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(res.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
        }
        {
            const TempDirGuard only_st("save_id_only_st");
            std::filesystem::copy_file(dir_old.path / "config.json", only_st.path / "config.json");
            std::filesystem::copy_file(dir_old.path / "model.safetensors", only_st.path / "model.safetensors");
            {
                std::ofstream ofs(only_st.path / "config.json", std::ios::binary | std::ios::trunc);
                ofs << mutate_config_save_id(cfg_old, "");
            }
            const auto res = cxxgpr::persist::LoadedGpr::load(only_st.path);
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(res.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
        }

        // Malformed config.json save_id -> PersistFailed(Config).
        for (const std::string& bad_val : {
                 std::string("123"),
                 std::string("\"0123456789abcdef0123456789abcde\""),
                 std::string("\"0123456789ABCDEF0123456789ABCDEF\""),
                 std::string("\"0123456789abcdef0123456789abcdeg\""),
             })
        {
            const TempDirGuard bad_cfg("save_id_bad_cfg");
            std::filesystem::copy_file(dir_old.path / "config.json", bad_cfg.path / "config.json");
            std::filesystem::copy_file(dir_old.path / "model.safetensors", bad_cfg.path / "model.safetensors");
            {
                std::ofstream ofs(bad_cfg.path / "config.json", std::ios::binary | std::ios::trunc);
                ofs << mutate_config_save_id(cfg_old, bad_val);
            }
            const auto res = cxxgpr::persist::LoadedGpr::load(bad_cfg.path);
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(res.error().persist_error_kind(), cxxgpr::PersistErrorKind::Config);
        }

        // Malformed __metadata__ / cxxgpr.save_id -> PersistFailed(Tensor), while extra metadata keys are ignored.
        {
            const TempDirGuard extra_meta("save_id_extra_meta");
            std::filesystem::copy_file(dir_old.path / "config.json", extra_meta.path / "config.json");
            std::filesystem::copy_file(dir_old.path / "model.safetensors", extra_meta.path / "model.safetensors");
            const std::string meta_orig = R"("__metadata__":{"cxxgpr.save_id":")" + id_old + R"("})";
            rewrite_safetensors_header_str(
                extra_meta.path / "model.safetensors", [&](std::string hdr)
            {
                const std::size_t pos = hdr.find(meta_orig);
                hdr.replace(
                    pos, meta_orig.size(),
                    R"("__metadata__":{"cxxgpr.save_id":")" + id_old + R"(","other_tool":"ignored"})"
                );
                return hdr;
            }
            );
            EXPECT_TRUE(cxxgpr::persist::LoadedGpr::load(extra_meta.path).has_value());

            rewrite_safetensors_header_str(
                extra_meta.path / "model.safetensors", [&](std::string hdr)
            {
                const std::string target = R"("other_tool":"ignored")";
                hdr.replace(hdr.find(target), target.size(), R"("other_tool":42)");
                return hdr;
            }
            );
            const auto non_str = cxxgpr::persist::LoadedGpr::load(extra_meta.path);
            ASSERT_FALSE(non_str.has_value());
            EXPECT_EQ(non_str.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);

            rewrite_safetensors_header_str(
                extra_meta.path / "model.safetensors", [&](std::string hdr)
            {
                hdr.replace(hdr.find(id_old), id_old.size(), "0123456789ABCDEF0123456789ABCDEF");
                return hdr;
            }
            );
            const auto upper = cxxgpr::persist::LoadedGpr::load(extra_meta.path);
            ASSERT_FALSE(upper.has_value());
            EXPECT_EQ(upper.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
        }
    }

    /// @brief Verifies FMT-09 save_id against an independent Python hashlib SHA-256 reference and config-only changes.
    /// @details Saves two factorless checkpoints sharing identical binary-exact (x, y) tensors but different
    /// hyperparameters (simulating refit + save), verifies that save_id matches the independently computed FIPS 180-4
    /// SHA-256 digest of the FMT-09 message M (catching SHA-256 constant, config-omission, and tensor-omission
    /// mutations), and confirms that mixing config.json and model.safetensors across the two saves is rejected.
    TEST(PersistModelsTest, PairingIdMatchesIndependentSha256ReferenceAndDetectsConfigOnlyChange)
    {
        // Spec: FMT-09
        const auto fit_a = factor_rbf_model(1.0, {0.0, 0.5, 1.0, 1.5}, {1.0, 1.25, 0.75, 0.5});
        const auto fit_b = factor_rbf_model(2.0, {0.0, 0.5, 1.0, 1.5}, {1.0, 1.25, 0.75, 0.5});
        ASSERT_TRUE(fit_a.has_value());
        ASSERT_TRUE(fit_b.has_value());

        const TempDirGuard dir_a("save_id_ref_a");
        const TempDirGuard dir_b("save_id_ref_b");
        ASSERT_TRUE(cxxgpr::persist::save(*fit_a, dir_a.path).has_value());
        ASSERT_TRUE(cxxgpr::persist::save(*fit_b, dir_b.path).has_value());

        const std::string cfg_a = read_file_bytes(dir_a.path / "config.json");
        const std::string cfg_b = read_file_bytes(dir_b.path / "config.json");
        const std::string id_a = extract_json_save_id(cfg_a);
        const std::string id_b = extract_json_save_id(cfg_b);

        // Expected values independently computed with Python hashlib.sha256 over FMT-09 message M
        // (domain tag "cxxgpr.save_id.v1\0" || le64(|C|) || C || le64(2) || x_desc || x_bytes || y_desc || y_bytes).
        EXPECT_EQ(id_a, "0c88b9d3f75d3c82c3890dcb4cf4b8c1");
        EXPECT_EQ(id_b, "9029423d763d530b0b24354625e0b6e2");
        EXPECT_NE(id_a, id_b);

        // Mixing config.json from save A with model.safetensors from save B (identical tensor payloads,
        // different hyperparameters) must be rejected with PersistFailed(Tensor).
        const TempDirGuard mixed("save_id_ref_mixed");
        std::filesystem::copy_file(dir_a.path / "config.json", mixed.path / "config.json");
        std::filesystem::copy_file(dir_b.path / "model.safetensors", mixed.path / "model.safetensors");
        const auto res = cxxgpr::persist::LoadedGpr::load(mixed.path);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code(), cxxgpr::GprErrorCode::PersistFailed);
        EXPECT_EQ(res.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
    }

    /// @brief Verifies save() and save_with_factor() invoke custom persist_state_json() only once per save.
    /// @details Guards against double config.json serialization when computing and attaching FMT-09 save_id.
    TEST(PersistModelsTest, SaveInvokesCustomPersistStateJsonOnce)
    {
        // Spec: FMT-09, REQ-12
        auto calls = std::make_shared<int>(0);
        auto ck = cxxgpr::CustomKernel::create(
            std::make_unique<CustomScaleKernel>(1.5, std::nullopt, "user.custom_scale", calls),
            std::make_unique<CustomScaleKernelFloat>(1.5F)
        );
        ASSERT_TRUE(ck.has_value());

        const std::vector<double> x_train{0.0, 0.5, 1.0};
        const std::vector<double> y_train{1.0, 0.8, 0.4};
        const auto fit =
            cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(cxxgpr::KernelSpec(*ck)).factor(x_train, 3U, 1U, y_train);
        ASSERT_TRUE(fit.has_value());

        const TempDirGuard dir_no_factor("persist_once_no_factor");
        *calls = 0;
        ASSERT_TRUE(cxxgpr::persist::save(*fit, dir_no_factor.path).has_value());
        EXPECT_EQ(*calls, 1);

        const TempDirGuard dir_with_factor("persist_once_with_factor");
        *calls = 0;
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir_with_factor.path).has_value());
        EXPECT_EQ(*calls, 1);

        cxxgpr::persist::PersistRegistry reg;
        ASSERT_TRUE(
            reg.register_kernel(
                   "user.custom_scale",
                   [](std::string_view state) -> std::expected<cxxgpr::CustomKernel, cxxgpr::GprError>
        {
            const double s = std::stod(std::string(state));
            return cxxgpr::CustomKernel::create(
                std::make_unique<CustomScaleKernel>(s), std::make_unique<CustomScaleKernelFloat>(static_cast<float>(s))
            );
        }
            ).has_value()
        );
        EXPECT_TRUE(cxxgpr::persist::LoadedGpr::load(dir_no_factor.path, reg).has_value());
        EXPECT_TRUE(cxxgpr::persist::LoadedGpr::load(dir_with_factor.path, reg).has_value());
    }

    /// @brief Verifies LoadedGpr single-precision query overloads match widened double queries and allocate zero bytes.
    /// @details Confirms predict(), predict_into(), predict_covariance(), and sample() across MatrixRef<float> and
    /// checked float spans produce results bit-identical to double-widened inputs and pass NoAllocationScope.
    TEST(PersistModelsTest, LoadedGprFloatQueriesMatchDoubleAndAllocateZeroOnPredictInto)
    {
        // Spec: FMT-08, DES-16
        const std::vector<double> x_train{0.0, 0.3, 0.7, 1.1, 1.5, 1.9, 0.2, 0.8, 0.4, 1.2, 0.6, 1.4};
        const std::vector<double> y_train{1.0, 1.2, 0.85, 0.4, 0.1, 0.25};
        constexpr std::size_t n = 6U;
        constexpr std::size_t d = 2U;

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.1).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.9).value());
        const auto fitted = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(0.03).value().factor(
            x_train, n, d, y_train
        );
        ASSERT_TRUE(fitted.has_value());

        const TempDirGuard dir("loaded_float_queries");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fitted, dir.path).has_value());
        const auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path);
        ASSERT_TRUE(loaded.has_value());

        const std::vector<float> xq_f{0.15F, 0.85F, 1.65F, 0.35F, 0.95F, 1.25F};
        const std::vector<double> xq_d(xq_f.begin(), xq_f.end());
        constexpr std::size_t m = 3U;

        const cxxgpr::MatrixRef<float> xq_ref_f(xq_f.data(), m, d);
        const cxxgpr::MatrixRef<double> xq_ref_d(xq_d.data(), m, d);
        const cxxgpr::PredictOptions opts{cxxgpr::VarianceKind::Latent};

        const auto pred_d = loaded->predict(xq_ref_d, opts);
        const auto pred_f_mat = loaded->predict(xq_ref_f, opts);
        const auto pred_f_span = loaded->predict(std::span<const float>(xq_f), m, d, opts);
        ASSERT_TRUE(pred_d.has_value());
        ASSERT_TRUE(pred_f_mat.has_value());
        ASSERT_TRUE(pred_f_span.has_value());
        EXPECT_EQ(*pred_d, *pred_f_mat);
        EXPECT_EQ(*pred_d, *pred_f_span);

        cxxgpr::Prediction<double> pred_out;
        ASSERT_TRUE(loaded->predict_into(xq_ref_f, pred_out, opts).has_value());
        {
            const cxxgpr::test_support::NoAllocationScope no_alloc;
            ASSERT_TRUE(loaded->predict_into(xq_ref_f, pred_out, opts).has_value());
        }
        EXPECT_EQ(pred_out, *pred_d);

        const auto cov_d = loaded->predict_covariance(xq_ref_d, opts);
        const auto cov_d_span = loaded->predict_covariance(std::span<const double>(xq_d), m, d, opts);
        const auto cov_f_mat = loaded->predict_covariance(xq_ref_f, opts);
        const auto cov_f_span = loaded->predict_covariance(std::span<const float>(xq_f), m, d, opts);
        ASSERT_TRUE(cov_d.has_value());
        ASSERT_TRUE(cov_d_span.has_value());
        ASSERT_TRUE(cov_f_mat.has_value());
        ASSERT_TRUE(cov_f_span.has_value());
        EXPECT_EQ(*cov_d, *cov_d_span);
        EXPECT_EQ(*cov_d, *cov_f_mat);
        EXPECT_EQ(*cov_d, *cov_f_span);

        const auto samp_d = loaded->sample(xq_ref_d, 3U, 42U, opts);
        const auto samp_d_span = loaded->sample(std::span<const double>(xq_d), m, d, 3U, 42U, opts);
        const auto samp_f_mat = loaded->sample(xq_ref_f, 3U, 42U, opts);
        const auto samp_f_span = loaded->sample(std::span<const float>(xq_f), m, d, 3U, 42U, opts);
        ASSERT_TRUE(samp_d.has_value());
        ASSERT_TRUE(samp_d_span.has_value());
        ASSERT_TRUE(samp_f_mat.has_value());
        ASSERT_TRUE(samp_f_span.has_value());
        EXPECT_EQ(*samp_d, *samp_d_span);
        EXPECT_EQ(*samp_d, *samp_f_mat);
        EXPECT_EQ(*samp_d, *samp_f_span);

        const auto bad_cov = loaded->predict_covariance(std::span<const double>(xq_d), m + 1U, d, opts);
        ASSERT_FALSE(bad_cov.has_value());
        EXPECT_EQ(bad_cov.error().code(), cxxgpr::GprErrorCode::LengthMismatch);
        const auto bad_samp = loaded->sample(std::span<const double>(xq_d), m + 1U, d, 3U, 42U, opts);
        ASSERT_FALSE(bad_samp.has_value());
        EXPECT_EQ(bad_samp.error().code(), cxxgpr::GprErrorCode::LengthMismatch);
    }

    /// @brief Verifies small-noise MixedPrecision<ReevaluateKernel> persistence roundtrip preserves double mean and
    /// zero-alloc predict_into.
    /// @details Confirms save_with_factor() and save() restore small-noise Krylov-refined models matching
    /// DoublePrecision predictions within 1e-10 while maintaining bit identity and post-warmup zero heap allocation on
    /// LoadedGpr.
    TEST(PersistModelsTest, MixedPrecisionReevaluateSmallNoiseRoundTripPreservesDoubleMeanAndZeroAllocPredict)
    {
        // Spec: FMT-05, DES-05, DES-16
        constexpr std::size_t n = 128U;
        constexpr std::size_t d = 1U;
        constexpr std::size_t m = 40U;
        std::vector<double> x_train(n);
        std::vector<double> y_train(n);
        for (std::size_t i = 0U; i < n; ++i)
        {
            const double xi = static_cast<double>(i) / static_cast<double>(n - 1U);
            x_train[i] = xi;
            y_train[i] = std::sin(6.283185307179586 * xi) + (0.3 * std::cos(12.566370614359172 * xi));
        }
        std::vector<double> xq(m);
        for (std::size_t j = 0U; j < m; ++j)
        {
            xq[j] = (static_cast<double>(j) + 0.35) / static_cast<double>(m);
        }
        const cxxgpr::MatrixRef<double> x_ref(x_train.data(), n, d, n);
        const cxxgpr::MatrixRef<double> xq_ref(xq.data(), m, d, m);

        auto lik = cxxgpr::GaussianLikelihood::create(1e-4)
                       .value()
                       .with_bounds(cxxgpr::Interval::create(1e-20, 1e5).value())
                       .value();
        ASSERT_TRUE(lik.set_params(std::array<double, 1>{std::log(1e-10)}).has_value());
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.25).value());

        const auto ref_f64 =
            cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::DoublePrecision>(spec).with_likelihood(lik).factor(
                x_ref, y_train
            );
        const auto mp = cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>(spec)
                            .with_likelihood(lik)
                            .factor(x_ref, y_train);
        ASSERT_TRUE(ref_f64.has_value()) << ref_f64.error().message();
        ASSERT_TRUE(mp.has_value()) << mp.error().message();
        const auto summary = mp->refinement_summary();
        if (!summary.has_value())
        {
            FAIL() << "mixed-precision refinement summary is missing";
            return;
        }
        EXPECT_EQ(summary->status, cxxgpr::RefinementStatus::FloatFactorFailed);
        EXPECT_TRUE(summary->used_fallback());

        const auto ref_pred = ref_f64->predict(xq_ref);
        const auto orig_pred = mp->predict(xq_ref);
        ASSERT_TRUE(ref_pred.has_value());
        ASSERT_TRUE(orig_pred.has_value());

        const TempDirGuard dir_wf("mp_small_noise_wf");
        const TempDirGuard dir_nf("mp_small_noise_nf");
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*mp, dir_wf.path).has_value());
        ASSERT_TRUE(cxxgpr::persist::save(*mp, dir_nf.path).has_value());

        const auto loaded_wf = cxxgpr::persist::LoadedGpr::load(dir_wf.path);
        const auto loaded_nf = cxxgpr::persist::LoadedGpr::load(dir_nf.path);
        ASSERT_TRUE(loaded_wf.has_value()) << loaded_wf.error().message();
        ASSERT_TRUE(loaded_nf.has_value()) << loaded_nf.error().message();

        cxxgpr::Prediction<double> out_wf;
        ASSERT_TRUE(loaded_wf->predict_into(xq_ref, out_wf).has_value());
        {
            const cxxgpr::test_support::NoAllocationScope no_alloc;
            ASSERT_TRUE(loaded_wf->predict_into(xq_ref, out_wf).has_value());
        }
        EXPECT_EQ(out_wf, *orig_pred);

        const auto out_nf = loaded_nf->predict(xq_ref);
        ASSERT_TRUE(out_nf.has_value());
        double max_nf_diff = 0.0;
        for (std::size_t j = 0U; j < m; ++j)
        {
            max_nf_diff = std::max(max_nf_diff, std::abs(out_nf->mean[j] - ref_pred->mean[j]));
        }
        EXPECT_LT(max_nf_diff, 1e-10);
        EXPECT_EQ(loaded_nf->factor_jitter(), 0.0);
    }

    /// @brief Verifies factorless save/load preserves positive factor_jitter and saved fitted transforms for
    /// MixedPrecision<ReevaluateKernel>.
    TEST(PersistModelsTest, MixedReevaluateSaveWithoutFactorPreservesPositiveFactorJitterAndSavedTransforms)
    {
        // Spec: DES-04, FMT-03, FMT-05
        {
            cxxgpr::persist::PersistRegistry reg;
            ASSERT_TRUE(
                reg.register_kernel(
                       "user.indef_2x2", [](std::string_view)
            {
                return cxxgpr::CustomKernel::create(
                    std::make_unique<PersistIndefiniteKernel<double>>(),
                    std::make_unique<PersistIndefiniteKernel<float>>()
                );
            }
                ).has_value()
            );

            auto custom = cxxgpr::CustomKernel::create(
                std::make_unique<PersistIndefiniteKernel<double>>(), std::make_unique<PersistIndefiniteKernel<float>>()
            );
            ASSERT_TRUE(custom.has_value());
            const std::array<double, 2> x_train{0.0, 2.0};
            const std::array<double, 2> y_train{1.0, 3.0};
            const auto lik = cxxgpr::GaussianLikelihood::create(1e-4).value();
            const auto jit = cxxgpr::JitterPolicy::fixed(0.05).value();

            const auto model = cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>(
                cxxgpr::KernelSpec(*custom)
            )
                                   .with_input_transform(cxxgpr::transform::StandardizeInput{})
                                   .with_target_transform(cxxgpr::transform::StandardizeTarget{})
                                   .with_likelihood(lik)
                                   .with_jitter(jit)
                                   .factor(x_train, 2U, 1U, y_train);
            ASSERT_TRUE(model.has_value()) << model.error().message();
            EXPECT_EQ(model->factor_jitter(), 0.05);

            const TempDirGuard dir("mp_reeval_pos_jitter_nf");
            ASSERT_TRUE(cxxgpr::persist::save(*model, dir.path, reg).has_value());

            const auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path, reg);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().message();
            EXPECT_EQ(loaded->factor_jitter(), 0.05);

            const std::array<double, 2> xq{0.4, 1.6};
            const auto orig_pred = model->predict(xq, 2U, 1U);
            const auto load_pred = loaded->predict(xq, 2U, 1U);
            ASSERT_TRUE(orig_pred.has_value());
            ASSERT_TRUE(load_pred.has_value());
            for (std::size_t j = 0U; j < xq.size(); ++j)
            {
                EXPECT_NEAR(load_pred->mean[j], orig_pred->mean[j], 1e-10);
                EXPECT_NEAR(load_pred->variance[j], orig_pred->variance[j], 1e-6);
            }

            auto extracted =
                loaded->into_fitted<cxxgpr::optimizer::Fixed, cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>();
            ASSERT_TRUE(extracted.has_value()) << extracted.error().message();
            EXPECT_EQ(extracted->factor_jitter(), 0.05);
            const auto ext_pred = extracted->predict(xq, 2U, 1U);
            ASSERT_TRUE(ext_pred.has_value());
            for (std::size_t j = 0U; j < xq.size(); ++j)
            {
                EXPECT_NEAR(ext_pred->mean[j], orig_pred->mean[j], 1e-10);
            }
        }

        // Verify independent saved x_transform / y_transform and positive factor_jitter are both honored without
        // re-fitting unfitted transforms or dropping back to j = 0.0.
        {
            const std::array<double, 4> x_a{0.0, 1.0, 2.0, 3.0};
            const std::array<double, 4> y_a{1.0, 2.0, 1.5, 3.5};
            const std::array<double, 4> x_b{100.0, 120.0, 140.0, 160.0};
            const std::array<double, 4> y_b{-50.0, 50.0, 150.0, 250.0};

            const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
            const auto lik = cxxgpr::GaussianLikelihood::create(1e-4).value();
            const auto trainer =
                cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>(spec)
                    .with_input_transform(cxxgpr::transform::StandardizeInput{})
                    .with_target_transform(cxxgpr::transform::StandardizeTarget{})
                    .with_likelihood(lik)
                    .with_jitter(cxxgpr::JitterPolicy::fixed(0.0).value());

            const auto model_a = trainer.factor(x_a, 4U, 1U, y_a);
            const auto model_b = trainer.factor(x_b, 4U, 1U, y_b);
            ASSERT_TRUE(model_a.has_value()) << model_a.error().message();
            ASSERT_TRUE(model_b.has_value()) << model_b.error().message();

            const TempDirGuard dir_a("mp_reeval_saved_tf_a");
            const TempDirGuard dir_b("mp_reeval_saved_tf_b");
            ASSERT_TRUE(cxxgpr::persist::save(*model_a, dir_a.path).has_value());
            ASSERT_TRUE(cxxgpr::persist::save(*model_b, dir_b.path).has_value());

            const auto extract_json_object_field = [](const std::string& json_text,
                                                       const std::string& key) -> std::string
            {
                const std::string needle = "\"" + key + "\":";
                const std::size_t kpos = json_text.find(needle);
                if (kpos == std::string::npos)
                {
                    return {};
                }
                const std::size_t open_brace = json_text.find('{', kpos + needle.size());
                if (open_brace == std::string::npos)
                {
                    return {};
                }
                int depth = 0;
                bool in_str = false;
                bool escape = false;
                for (std::size_t idx = open_brace; idx < json_text.size(); ++idx)
                {
                    const char ch = json_text[idx];
                    if (in_str)
                    {
                        if (escape)
                        {
                            escape = false;
                        }
                        else if (ch == '\\')
                        {
                            escape = true;
                        }
                        else if (ch == '"')
                        {
                            in_str = false;
                        }
                        continue;
                    }
                    if (ch == '"')
                    {
                        in_str = true;
                    }
                    else if (ch == '{')
                    {
                        ++depth;
                    }
                    else if (ch == '}')
                    {
                        --depth;
                        if (depth == 0)
                        {
                            return json_text.substr(open_brace, (idx - open_brace) + 1U);
                        }
                    }
                }
                return {};
            };

            const std::string cfg_a = read_file_bytes(dir_a.path / "config.json");
            const std::string cfg_b = read_file_bytes(dir_b.path / "config.json");
            const std::string x_tf_b = extract_json_object_field(cfg_b, "x_transform");
            const std::string y_tf_b = extract_json_object_field(cfg_b, "y_transform");
            const std::string x_tf_a = extract_json_object_field(cfg_a, "x_transform");
            const std::string y_tf_a = extract_json_object_field(cfg_a, "y_transform");
            ASSERT_FALSE(x_tf_b.empty());
            ASSERT_FALSE(y_tf_b.empty());
            ASSERT_FALSE(x_tf_a.empty());
            ASSERT_FALSE(y_tf_a.empty());

            std::string mutated_cfg = mutate_config_save_id(cfg_a, "");
            const std::size_t fj_pos = mutated_cfg.find("\"factor_jitter\": 0.0");
            ASSERT_NE(fj_pos, std::string::npos);
            mutated_cfg.replace(fj_pos, std::string("\"factor_jitter\": 0.0").size(), "\"factor_jitter\": 0.05");

            const std::size_t x_pos = mutated_cfg.find(x_tf_a);
            ASSERT_NE(x_pos, std::string::npos);
            mutated_cfg.replace(x_pos, x_tf_a.size(), x_tf_b);

            const std::size_t y_pos = mutated_cfg.find(y_tf_a);
            ASSERT_NE(y_pos, std::string::npos);
            mutated_cfg.replace(y_pos, y_tf_a.size(), y_tf_b);

            {
                std::ofstream ofs(dir_a.path / "config.json", std::ios::binary | std::ios::trunc);
                ASSERT_TRUE(ofs.good());
                ofs << mutated_cfg;
            }
            rewrite_safetensors_header_str(
                dir_a.path / "model.safetensors", [](std::string hdr)
            {
                const std::size_t pos = hdr.find("\"__metadata__\":");
                if (pos != std::string::npos)
                {
                    const std::size_t end = hdr.find("},", pos);
                    if (end != std::string::npos)
                    {
                        hdr.erase(pos, (end + 2U) - pos);
                    }
                }
                return hdr;
            }
            );

            const auto loaded = cxxgpr::persist::LoadedGpr::load(dir_a.path);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().message();
            EXPECT_EQ(loaded->factor_jitter(), 0.05);

            // Compute exact double reference using model_b's fitted transforms and noise + factor_jitter = 0.05.
            std::vector<double> xb_work(x_b.begin(), x_b.end());
            std::vector<double> yb_work(y_b.begin(), y_b.end());
            const auto tf_x_b = cxxgpr::transform::StandardizeInput{}.fit(xb_work, 4U, 1U);
            const auto tf_y_b = cxxgpr::transform::StandardizeTarget{}.fit(yb_work);
            ASSERT_TRUE(tf_x_b.has_value());
            ASSERT_TRUE(tf_y_b.has_value());

            std::vector<double> xa_scaled(x_a.begin(), x_a.end());
            std::vector<double> ya_scaled(y_a.begin(), y_a.end());
            ASSERT_TRUE((*tf_x_b)->apply(xa_scaled, 4U, 1U).has_value());
            ASSERT_TRUE((*tf_y_b)->transform(ya_scaled).has_value());

            const auto ref_lik = cxxgpr::GaussianLikelihood::create(1e-4 + 0.05).value();
            const auto ref_f64 = cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::DoublePrecision>(spec)
                                     .with_likelihood(ref_lik)
                                     .with_jitter(cxxgpr::JitterPolicy::fixed(0.0).value())
                                     .factor(xa_scaled, 4U, 1U, ya_scaled);
            ASSERT_TRUE(ref_f64.has_value()) << ref_f64.error().message();

            const std::array<double, 2> xq{0.5, 2.5};
            std::vector<double> xq_scaled(xq.begin(), xq.end());
            ASSERT_TRUE((*tf_x_b)->apply(xq_scaled, 2U, 1U).has_value());
            const cxxgpr::PredictOptions latent_opts{.variance_kind = cxxgpr::VarianceKind::Latent};
            auto ref_pred = ref_f64->predict(xq_scaled, 2U, 1U, latent_opts);
            ASSERT_TRUE(ref_pred.has_value());
            ASSERT_TRUE((*tf_y_b)->inverse_transform_mean(ref_pred->mean).has_value());
            ASSERT_TRUE((*tf_y_b)->inverse_transform_variance(ref_pred->variance).has_value());

            const auto load_pred = loaded->predict(xq, 2U, 1U, latent_opts);
            const auto load_obs_pred = loaded->predict(xq, 2U, 1U);
            const auto orig_a_pred = model_a->predict(xq, 2U, 1U);
            ASSERT_TRUE(load_pred.has_value());
            ASSERT_TRUE(load_obs_pred.has_value());
            ASSERT_TRUE(orig_a_pred.has_value());
            for (std::size_t j = 0U; j < xq.size(); ++j)
            {
                EXPECT_NEAR(load_pred->mean[j], ref_pred->mean[j], 1e-10);
                EXPECT_NEAR(load_pred->variance[j], ref_pred->variance[j], 1e-2);
                EXPECT_NEAR(load_obs_pred->variance[j] - load_pred->variance[j], 1e-4 * 12500.0, 1e-2);
                EXPECT_GT(std::abs(load_pred->mean[j] - orig_a_pred->mean[j]), 1.0);
            }
        }
    }

    /// @brief Rewrites `config.json` and converts the 1D RFP `l` tensor in `model.safetensors` into legacy 2D `[n, n]`
    /// dense format.
    /// @tparam Storage Scalar storage type (`double` or `float`).
    /// @param[in] dir Checkpoint directory to modify in place.
    /// @param[in] n Matrix order of the training Gram factor.
    /// @param[in] l_rfp Read-only view of the factor in normal lower RFP order.
    /// @param[in] omit_factor_layout True to delete `factor_layout` from `config.json`, false to write `"dense"`.
    /// @param[in] strip_save_id True to strip `save_id` and `__metadata__` as in pre-pairing legacy checkpoints.
    template <typename Storage>
    void rewrite_checkpoint_l_to_dense(
        const std::filesystem::path& dir,
        std::size_t n,
        cxxgpr::RfpRef<Storage> l_rfp,
        bool omit_factor_layout,
        bool strip_save_id
    )
    {
        // Mutate config.json (`factor_layout` and optional `save_id`).
        std::string cfg = read_file_bytes(dir / "config.json");
        if (omit_factor_layout)
        {
            const std::size_t key_pos = cfg.find("\"factor_layout\":");
            ASSERT_NE(key_pos, std::string::npos);
            const std::size_t line_start = cfg.rfind('\n', key_pos);
            const std::size_t line_end = cfg.find('\n', key_pos);
            const bool has_comma = (line_end != std::string::npos && cfg[line_end - 1U] == ',');
            if (line_end != std::string::npos)
            {
                cfg.erase(line_start, line_end - line_start);
            }
            if (!has_comma && line_start != std::string::npos && line_start > 0U && cfg[line_start - 1U] == ',')
            {
                cfg.erase(line_start - 1U, 1U);
            }
        }
        else
        {
            const std::size_t pos = cfg.find(R"("factor_layout": "rfp")");
            ASSERT_NE(pos, std::string::npos);
            cfg.replace(pos, std::string_view(R"("factor_layout": "rfp")").size(), R"("factor_layout": "dense")");
        }
        if (strip_save_id)
        {
            cfg = mutate_config_save_id(cfg, "");
        }
        {
            std::ofstream ofs(dir / "config.json", std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(ofs.good());
            ofs.write(cfg.data(), static_cast<std::streamsize>(cfg.size()));
            ASSERT_TRUE(ofs.good());
        }

        // Parse safetensors header top-level entries cleanly and rewrite with dense lower-triangular [n, n] `l`.
        const std::string raw = read_file_bytes(dir / "model.safetensors");
        ASSERT_GE(raw.size(), 8U);
        std::uint64_t hlen = 0U;
        std::memcpy(&hlen, raw.data(), sizeof(hlen));
        const std::string hdr = raw.substr(8U, static_cast<std::size_t>(hlen));
        const char* const data_base = raw.data() + 8U + hlen;

        struct Entry
        {
            std::string name;
            std::string dtype;
            std::string shape_json;
            std::string bytes;
        };

        std::optional<std::string> meta_json;
        std::vector<Entry> entries;

        auto skip_ws = [&](std::size_t& p)
        {
            while (p < hdr.size() && (hdr[p] == ' ' || hdr[p] == '\t' || hdr[p] == '\r' || hdr[p] == '\n'))
            {
                ++p;
            }
        };
        auto read_json_string = [&](std::size_t& p) -> std::string
        {
            EXPECT_LT(p, hdr.size());
            EXPECT_EQ(hdr[p], '"');
            ++p;
            std::string out;
            while (p < hdr.size() && hdr[p] != '"')
            {
                if (hdr[p] == '\\' && p + 1U < hdr.size())
                {
                    out.push_back(hdr[p]);
                    out.push_back(hdr[p + 1U]);
                    p += 2U;
                }
                else
                {
                    out.push_back(hdr[p]);
                    ++p;
                }
            }
            if (p < hdr.size())
            {
                ++p;
            }
            return out;
        };

        std::size_t p = hdr.find('{');
        ASSERT_NE(p, std::string::npos);
        ++p;
        while (p < hdr.size())
        {
            skip_ws(p);
            if (p < hdr.size() && hdr[p] == ',')
            {
                ++p;
                skip_ws(p);
            }
            if (p >= hdr.size() || hdr[p] == '}')
            {
                break;
            }
            const std::string key = read_json_string(p);
            skip_ws(p);
            ASSERT_LT(p, hdr.size());
            ASSERT_EQ(hdr[p], ':');
            ++p;
            skip_ws(p);
            const std::size_t val_start = p;
            ASSERT_EQ(hdr[p], '{');
            int depth = 0;
            bool in_str = false;
            while (p < hdr.size())
            {
                const char ch = hdr[p];
                if (in_str)
                {
                    if (ch == '\\' && p + 1U < hdr.size())
                    {
                        p += 2U;
                        continue;
                    }
                    if (ch == '"')
                    {
                        in_str = false;
                    }
                }
                else
                {
                    if (ch == '"')
                    {
                        in_str = true;
                    }
                    else if (ch == '{')
                    {
                        ++depth;
                    }
                    else if (ch == '}')
                    {
                        --depth;
                        if (depth == 0)
                        {
                            ++p;
                            break;
                        }
                    }
                }
                ++p;
            }
            const std::string val = hdr.substr(val_start, p - val_start);
            if (key == "__metadata__")
            {
                if (!strip_save_id)
                {
                    meta_json = val;
                }
                continue;
            }
            const std::size_t dt_pos = val.find(R"("dtype":")");
            ASSERT_NE(dt_pos, std::string::npos);
            const std::size_t dt_end = val.find('"', dt_pos + 9U);
            const std::string dtype = val.substr(dt_pos + 9U, dt_end - (dt_pos + 9U));

            const std::size_t sh_pos = val.find("\"shape\":[");
            ASSERT_NE(sh_pos, std::string::npos);
            const std::size_t sh_end = val.find(']', sh_pos + 8U);
            const std::string shape_json = val.substr(sh_pos + 8U, sh_end - (sh_pos + 8U) + 1U);

            const std::size_t off_pos = val.find("\"data_offsets\":[");
            ASSERT_NE(off_pos, std::string::npos);
            const std::size_t comma = val.find(',', off_pos + 16U);
            const std::size_t off_end = val.find(']', comma);
            const std::size_t b_off = std::stoull(val.substr(off_pos + 16U, comma - (off_pos + 16U)));
            const std::size_t e_off = std::stoull(val.substr(comma + 1U, off_end - (comma + 1U)));

            if (key == "l")
            {
                std::vector<Storage> dense(n * n, Storage{0});
                for (std::size_t col = 0U; col < n; ++col)
                {
                    for (std::size_t row = col; row < n; ++row)
                    {
                        dense[(col * n) + row] = l_rfp(row, col);
                    }
                }
                std::string dense_bytes(dense.size() * sizeof(Storage), '\0');
                std::memcpy(dense_bytes.data(), dense.data(), dense_bytes.size());
                entries.push_back(
                    Entry{
                        .name = "l",
                        .dtype = std::same_as<Storage, double> ? "F64" : "F32",
                        .shape_json = "[" + std::to_string(n) + "," + std::to_string(n) + "]",
                        .bytes = std::move(dense_bytes),
                    }
                );
            }
            else
            {
                entries.push_back(
                    Entry{
                        .name = key,
                        .dtype = dtype,
                        .shape_json = shape_json,
                        .bytes = std::string(data_base + b_off, data_base + e_off),
                    }
                );
            }
        }

        std::string new_hdr = "{";
        bool first = true;
        if (meta_json.has_value())
        {
            new_hdr += "\"__metadata__\":" + *meta_json;
            first = false;
        }
        std::string new_data;
        for (const auto& e : entries)
        {
            while ((new_data.size() % 8U) != 0U)
            {
                new_data.push_back('\0');
            }
            const std::size_t b = new_data.size();
            new_data.append(e.bytes);
            const std::size_t end = new_data.size();
            if (!first)
            {
                new_hdr.push_back(',');
            }
            first = false;
            new_hdr += "\"" + e.name + R"(":{"data_offsets":[)" + std::to_string(b) + "," + std::to_string(end)
                + R"(],"dtype":")" + e.dtype + R"(","shape":)" + e.shape_json + "}";
        }
        new_hdr.push_back('}');
        while ((new_hdr.size() % 8U) != 0U)
        {
            new_hdr.push_back(' ');
        }
        const auto new_hlen = static_cast<std::uint64_t>(new_hdr.size());
        std::ofstream ofs(dir / "model.safetensors", std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(&new_hlen), sizeof(new_hlen));
        ofs.write(new_hdr.data(), static_cast<std::streamsize>(new_hdr.size()));
        ofs.write(new_data.data(), static_cast<std::streamsize>(new_data.size()));
        ASSERT_TRUE(ofs.good());
    }

    /// @brief Verifies factor_layout RFP emission, legacy dense fallback, and invalid factor_layout rejection.
    TEST(PersistTest, FactorLayoutRfpEmissionLegacyDenseFallbackAndNegativeValidation)
    {
        // Spec: FMT-03, FMT-04, FMT-05, FMT-08
        const std::vector<double> x{0.0, 0.2, 0.5, 0.9, 1.3, 1.8, 2.2};
        const std::vector<double> y{1.0, 0.8, 0.2, -0.4, -0.7, -0.2, 0.5};
        const std::vector<double> xq{0.1, 0.7, 1.6, 2.0};
        const std::size_t n = x.size();
        const std::size_t m = xq.size();
        const std::size_t rfp_len = (n * (n + 1U)) / 2U;

        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.75).value());
        const auto fit_d = cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::DoublePrecision>(spec).factor(x, n, 1U, y);
        const auto fit_s = cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::SinglePrecision>(spec).factor(x, n, 1U, y);
        const auto fit_m =
            cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>(spec).factor(
                x, n, 1U, y
            );
        ASSERT_TRUE(fit_d.has_value() && fit_s.has_value() && fit_m.has_value());

        // 1. save_with_factor writes factor_layout = "rfp" and 1D [rfp_size(n)] `l`; save omits factor_layout.
        const TempDirGuard dir_nf("factor_layout_nf");
        const TempDirGuard dir_wf("factor_layout_wf");
        ASSERT_TRUE(cxxgpr::persist::save(*fit_d, dir_nf.path).has_value());
        ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_d, dir_wf.path).has_value());
        const std::string cfg_nf = read_file_bytes(dir_nf.path / "config.json");
        const std::string cfg_wf = read_file_bytes(dir_wf.path / "config.json");
        EXPECT_EQ(cfg_nf.find("\"factor_layout\""), std::string::npos);
        EXPECT_NE(cfg_wf.find("\"factor_layout\": \"rfp\""), std::string::npos);
        const std::string hdr_wf = read_safetensors_header_str(dir_wf.path / "model.safetensors");
        EXPECT_NE(hdr_wf.find("\"shape\":[" + std::to_string(rfp_len) + "]"), std::string::npos);
        const auto loaded_rfp = cxxgpr::persist::LoadedGpr::load(dir_wf.path);
        ASSERT_TRUE(loaded_rfp.has_value()) << loaded_rfp.error().message();
        EXPECT_TRUE(loaded_rfp->has_factor());
        EXPECT_TRUE(loaded_rfp->has_mmap_factor());

        // 2. Legacy dense [n, n] checkpoints (both omitted factor_layout w/o save_id and explicit "dense").
        const auto ref_d = fit_d->predict(xq, m, 1U);
        const auto ref_s = fit_s->predict(xq, m, 1U);
        const auto ref_m = fit_m->predict(xq, m, 1U);
        ASSERT_TRUE(ref_d.has_value() && ref_s.has_value() && ref_m.has_value());

        for (const bool omit_key : {true, false})
        {
            const TempDirGuard dir_d(omit_key ? "legacy_dense_d_omit" : "legacy_dense_d_explicit");
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_d, dir_d.path).has_value());
            rewrite_checkpoint_l_to_dense(dir_d.path, n, fit_d->l_factor(), omit_key, omit_key);
            const auto ld = cxxgpr::persist::LoadedGpr::load(dir_d.path);
            ASSERT_TRUE(ld.has_value()) << ld.error().message();
            EXPECT_TRUE(ld->has_factor());
            EXPECT_FALSE(ld->has_mmap_factor());
            const auto p = ld->predict(xq, m, 1U);
            ASSERT_TRUE(p.has_value());
            EXPECT_EQ(*p, *ref_d);
            const auto extracted = ld->into_fitted<cxxgpr::optimizer::Fixed, cxxgpr::DoublePrecision>();
            ASSERT_TRUE(extracted.has_value());
            EXPECT_TRUE(extracted->predict(xq, m, 1U).has_value());
        }
        {
            const TempDirGuard dir_s("legacy_dense_s");
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_s, dir_s.path).has_value());
            rewrite_checkpoint_l_to_dense(dir_s.path, n, fit_s->l_factor(), true, true);
            const auto ls = cxxgpr::persist::LoadedGpr::load(dir_s.path);
            ASSERT_TRUE(ls.has_value()) << ls.error().message();
            EXPECT_TRUE(ls->has_factor());
            EXPECT_FALSE(ls->has_mmap_factor());
            const auto p = ls->predict(xq, m, 1U);
            ASSERT_TRUE(p.has_value());
            for (std::size_t j = 0U; j < m; ++j)
            {
                EXPECT_DOUBLE_EQ(p->mean[j], static_cast<double>(ref_s->mean[j]));
                EXPECT_DOUBLE_EQ(p->variance[j], static_cast<double>(ref_s->variance[j]));
            }
        }
        {
            const TempDirGuard dir_m("legacy_dense_m");
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_m, dir_m.path).has_value());
            rewrite_checkpoint_l_to_dense(dir_m.path, n, fit_m->l_factor(), false, false);
            const auto lm = cxxgpr::persist::LoadedGpr::load(dir_m.path);
            ASSERT_TRUE(lm.has_value()) << lm.error().message();
            EXPECT_TRUE(lm->has_factor());
            EXPECT_FALSE(lm->has_mmap_factor());
            const auto p = lm->predict(xq, m, 1U);
            ASSERT_TRUE(p.has_value());
            EXPECT_EQ(*p, *ref_m);
        }

        // 3. Negative checks: invalid factor_layout -> Config; layout/shape mismatch -> Tensor.
        for (const std::string_view bad_val : {std::string_view(R"("csr")"), std::string_view("123")})
        {
            const TempDirGuard dir_bad("bad_factor_layout_cfg");
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_d, dir_bad.path).has_value());
            std::string cfg = read_file_bytes(dir_bad.path / "config.json");
            const std::size_t pos = cfg.find(R"("factor_layout": "rfp")");
            ASSERT_NE(pos, std::string::npos);
            cfg.replace(pos + std::string_view(R"("factor_layout": )").size(), 5U, std::string(bad_val));
            {
                std::ofstream ofs(dir_bad.path / "config.json", std::ios::binary | std::ios::trunc);
                ofs << cfg;
            }
            const auto err = cxxgpr::persist::LoadedGpr::load(dir_bad.path);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(err.error().persist_error_kind(), cxxgpr::PersistErrorKind::Config);
        }
        {
            // Claim "dense" while `l` is 1D RFP -> PersistFailed(Tensor).
            const TempDirGuard dir_mis1("factor_layout_mismatch_dense_1d");
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_d, dir_mis1.path).has_value());
            std::string cfg = read_file_bytes(dir_mis1.path / "config.json");
            const std::size_t pos = cfg.find(R"("factor_layout": "rfp")");
            ASSERT_NE(pos, std::string::npos);
            cfg.replace(pos, std::string_view(R"("factor_layout": "rfp")").size(), R"("factor_layout": "dense")");
            {
                std::ofstream ofs(dir_mis1.path / "config.json", std::ios::binary | std::ios::trunc);
                ofs << cfg;
            }
            const auto err = cxxgpr::persist::LoadedGpr::load(dir_mis1.path);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(err.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
        }
        {
            // Claim "rfp" while `l` is 2D dense -> PersistFailed(Tensor).
            const TempDirGuard dir_mis2("factor_layout_mismatch_rfp_2d");
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit_d, dir_mis2.path).has_value());
            rewrite_checkpoint_l_to_dense(dir_mis2.path, n, fit_d->l_factor(), false, true);
            std::string cfg = read_file_bytes(dir_mis2.path / "config.json");
            const std::size_t pos = cfg.find(R"("factor_layout": "dense")");
            ASSERT_NE(pos, std::string::npos);
            cfg.replace(pos, std::string_view(R"("factor_layout": "dense")").size(), R"("factor_layout": "rfp")");
            {
                std::ofstream ofs(dir_mis2.path / "config.json", std::ios::binary | std::ios::trunc);
                ofs << cfg;
            }
            const auto err = cxxgpr::persist::LoadedGpr::load(dir_mis2.path);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(err.error().persist_error_kind(), cxxgpr::PersistErrorKind::Tensor);
        }
    }

    /// @brief Verifies MixedPrecision F64 fallback checkpoints emit F64 l tensor, mmap directly on load, and
    /// preserve exact inference and into_fitted() detachment.
    TEST(PersistModelsTest, MixedPrecisionF64FallbackRoundTripMmapAndIntoFitted)
    {
        // Spec: FMT-04, FMT-05, FMT-07, DES-05, DES-21
        constexpr std::size_t n = 64U;
        constexpr std::size_t m = 12U;
        std::vector<double> x(n);
        std::vector<double> y(n);
        for (std::size_t i = 0U; i < n; ++i)
        {
            const double xi = static_cast<double>(i) / static_cast<double>(n - 1U);
            x[i] = xi;
            y[i] = std::sin(6.283185307179586 * xi) + (0.25 * std::cos(12.566370614359172 * xi));
        }
        std::vector<double> xq(m);
        for (std::size_t j = 0U; j < m; ++j)
        {
            xq[j] = (static_cast<double>(j) + 0.35) / static_cast<double>(m);
        }
        const cxxgpr::MatrixRef<double> x_ref(x.data(), n, 1U, n);
        const cxxgpr::MatrixRef<double> xq_ref(xq.data(), m, 1U, m);

        auto lik = cxxgpr::GaussianLikelihood::create(1e-4)
                       .value()
                       .with_bounds(cxxgpr::Interval::create(1e-20, 1e5).value())
                       .value();
        ASSERT_TRUE(lik.set_params(std::array<double, 1>{std::log(1e-10)}).has_value());
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.25).value());
        const auto zero_jitter = cxxgpr::JitterPolicy::fixed(0.0).value();

        const auto check_roundtrip =
            [&](const auto& fit, auto tag_type, const std::string& tag, cxxgpr::MatrixRef<double> q_ref)
        {
            using P = std::decay_t<decltype(tag_type)>;
            const std::size_t order = fit.n_train();
            ASSERT_TRUE(fit.uses_f64_factor()) << tag;

            const auto orig_pred = fit.predict(q_ref);
            const auto orig_cov = fit.predict_covariance(q_ref);
            const auto orig_draws = fit.sample(q_ref, 3U, 42U);
            const auto orig_loo = fit.loo_predict();
            ASSERT_TRUE(orig_pred.has_value());
            ASSERT_TRUE(orig_cov.has_value());
            ASSERT_TRUE(orig_draws.has_value());
            ASSERT_TRUE(orig_loo.has_value());

            const TempDirGuard dir("mp_f64_fallback_" + tag);
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(fit, dir.path).has_value());

            const std::string st = read_file_bytes(dir.path / "model.safetensors");
            const std::size_t l_pos = st.find(R"("l":{)");
            ASSERT_NE(l_pos, std::string::npos);
            const std::size_t close_brace = st.find('}', l_pos);
            ASSERT_NE(close_brace, std::string::npos);
            EXPECT_NE(st.substr(l_pos, close_brace - l_pos).find(R"("dtype":"F64")"), std::string::npos) << tag;

            std::optional<cxxgpr::persist::LoadedGpr> loaded_opt;
            {
                auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path);
                ASSERT_TRUE(loaded.has_value()) << tag << ": " << loaded.error().message();
                EXPECT_TRUE(loaded->has_factor()) << tag;
                EXPECT_TRUE(loaded->has_mmap_factor()) << tag;

                const auto ld_pred = loaded->predict(q_ref);
                const auto ld_cov = loaded->predict_covariance(q_ref);
                const auto ld_draws = loaded->sample(q_ref, 3U, 42U);
                const auto ld_loo = loaded->loo_predict();
                ASSERT_TRUE(ld_pred.has_value());
                ASSERT_TRUE(ld_cov.has_value());
                ASSERT_TRUE(ld_draws.has_value());
                ASSERT_TRUE(ld_loo.has_value());
                EXPECT_EQ(*ld_pred, *orig_pred);
                EXPECT_EQ(*ld_cov, *orig_cov);
                EXPECT_EQ(*ld_draws, *orig_draws);
                EXPECT_EQ(*ld_loo, *orig_loo);

                loaded_opt.emplace(std::move(*loaded));
            }

            const auto extracted = loaded_opt->template into_fitted<cxxgpr::optimizer::Fixed, P>();
            ASSERT_TRUE(extracted.has_value()) << tag << ": " << extracted.error().message();
            EXPECT_TRUE(extracted->uses_f64_factor()) << tag;
            EXPECT_EQ(extracted->l_factor().order(), 0U);
            EXPECT_EQ(extracted->l_factor_f64().order(), order);

            // Detach mmap handle and verify standalone FittedGpr survives directory deletion.
            loaded_opt.reset();
            std::error_code ec;
            std::filesystem::remove_all(dir.path, ec);
            EXPECT_FALSE(ec);

            const auto ext_pred = extracted->predict(q_ref);
            ASSERT_TRUE(ext_pred.has_value());
            EXPECT_EQ(*ext_pred, *orig_pred);
        };

        const auto fit_reev =
            cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>(spec)
                .with_likelihood(lik)
                .with_jitter(zero_jitter)
                .factor(x_ref, y);
        ASSERT_TRUE(fit_reev.has_value()) << fit_reev.error().message();
        check_roundtrip(*fit_reev, cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>{}, "reeval", xq_ref);

        // PromoteStorage triggers fallback via RejectedByAccept when float input quantization misses exact kernel.
        {
            constexpr std::size_t n_ps = 64U;
            constexpr std::size_t d_ps = 2U;
            constexpr std::size_t m_ps = 10U;
            std::vector<double> x_ps(n_ps * d_ps);
            std::vector<double> y_ps(n_ps);
            std::vector<double> xq_ps(m_ps * d_ps);
            cxxgpr::Xoshiro256PlusPlus rng(23);
            for (double& v : x_ps)
            {
                v = 1000.0 + rng.unit();
            }
            for (std::size_t i = 0U; i < n_ps; ++i)
            {
                y_ps[i] = std::sin(3.0 * (x_ps[i] - 1000.0)) + (x_ps[n_ps + i] - 1000.0) + (0.05 * rng.unit_normal());
            }
            for (double& v : xq_ps)
            {
                v = 1000.0 + rng.unit();
            }
            const auto ps_kernel = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
                * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.05).value());
            const cxxgpr::MatrixRef<double> x_ps_ref(x_ps.data(), n_ps, d_ps, n_ps);
            const cxxgpr::MatrixRef<double> xq_ps_ref(xq_ps.data(), m_ps, d_ps, m_ps);

            const auto fit_ps =
                cxxgpr::Gpr<cxxgpr::optimizer::Fixed, cxxgpr::MixedPrecision<cxxgpr::PromoteStorage>>(ps_kernel)
                    .with_noise_variance(1e-2)
                    ->factor(x_ps_ref, y_ps);
            ASSERT_TRUE(fit_ps.has_value()) << fit_ps.error().message();
            check_roundtrip(*fit_ps, cxxgpr::MixedPrecision<cxxgpr::PromoteStorage>{}, "promote", xq_ps_ref);
        }
    }

    namespace
    {

        /// @brief Custom optimizer without persistence hooks used as a negative control.
        struct NonPersistableCustomOptimizer
        {
            /// @brief No-op optimization hook.
            /// @return Trivial converged result.
            [[nodiscard]] std::expected<cxxgpr::optimizer::OptimizerResult, cxxgpr::GprError> optimize(
                cxxgpr::optimizer::TwiceDifferentiable& /*obj*/, std::span<const double> /*initial_params*/
            ) const
            {
                return cxxgpr::optimizer::OptimizerResult{
                    .params = {}, .value = 0.0, .iterations = 0U, .converged = true
                };
            }
        };

        /// @brief Custom optimizer implementing persist_id() and persist_state_json().
        struct PersistableCustomOptimizer
        {
            /// @brief Sample user-configured iteration budget.
            std::size_t step_budget{17U};

            /// @brief Returns the extension identifier.
            /// @return Extension identifier string view.
            [[nodiscard]] std::string_view persist_id() const noexcept { return "test.custom_opt"; }

            /// @brief Serializes step_budget as JSON.
            /// @return JSON state string.
            [[nodiscard]] std::expected<std::string, cxxgpr::GprError> persist_state_json() const
            {
                return std::string(R"({"step_budget":)") + std::to_string(step_budget) + "}";
            }

            /// @brief No-op optimization hook.
            /// @return Trivial converged result.
            [[nodiscard]] std::expected<cxxgpr::optimizer::OptimizerResult, cxxgpr::GprError> optimize(
                cxxgpr::optimizer::TwiceDifferentiable& /*obj*/, std::span<const double> /*initial_params*/
            ) const
            {
                return cxxgpr::optimizer::OptimizerResult{
                    .params = {}, .value = 0.0, .iterations = 0U, .converged = true
                };
            }
        };

    }  // namespace

    /// @brief Verifies all five built-in optimizers round-trip through config.json and into_fitted_saved().
    TEST(PersistTest, BuiltinOptimizersRoundTripAndRestore)
    {
        const TempDirGuard tmp("opt_roundtrip");
        const std::vector<double> x{0.0, 1.0, 2.0, 3.0};
        const std::vector<double> y{0.1, 0.9, 0.2, -0.3};
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());

        auto check_builtin =
            [&]<typename O>(const O& opt, cxxgpr::persist::PersistOptimizerKind kind, const std::string& sub)
        {
            const auto fit = cxxgpr::Gpr<O>(spec, opt).factor(x, 4U, 1U, y);
            ASSERT_TRUE(fit.has_value()) << fit.error().message();
            EXPECT_EQ(fit->optimizer(), opt);

            const auto dir = tmp.path / sub;
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir).has_value());

            const auto loaded = cxxgpr::persist::LoadedGpr::load(dir);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().message();
            EXPECT_TRUE(loaded->has_optimizer());
            EXPECT_EQ(loaded->optimizer_kind(), kind);
            EXPECT_TRUE(loaded->optimizer_config_json().has_value());
            EXPECT_FALSE(loaded->custom_optimizer_persist_id().has_value());
            EXPECT_FALSE(loaded->custom_optimizer_state_json().has_value());

            const auto restored = loaded->restore_optimizer<O>();
            ASSERT_TRUE(restored.has_value()) << restored.error().message();
            EXPECT_EQ(*restored, opt);

            const auto typed = loaded->into_fitted_saved<O, cxxgpr::DoublePrecision>();
            ASSERT_TRUE(typed.has_value()) << typed.error().message();
            EXPECT_EQ(typed->optimizer(), opt);
        };

        check_builtin(
            cxxgpr::optimizer::Lbfgs{}
                .with_max_iterations(77U)
                .with_tolerance(1e-7)
                .with_history_size(8U)
                .with_restarts(3U, 42U),
            cxxgpr::persist::PersistOptimizerKind::Lbfgs, "lbfgs"
        );
        check_builtin(
            cxxgpr::optimizer::NelderMead{}.with_max_iterations(120U).with_tolerance(1e-5).with_restarts(2U, 99U),
            cxxgpr::persist::PersistOptimizerKind::NelderMead, "nm"
        );
        check_builtin(
            cxxgpr::optimizer::TrustRegion{}
                .with_max_iterations(55U)
                .with_tolerance(1e-8)
                .with_initial_radius(0.5)
                .with_max_radius(12.0)
                .with_restarts(1U, 7U),
            cxxgpr::persist::PersistOptimizerKind::TrustRegion, "tr"
        );
        check_builtin(
            cxxgpr::optimizer::FastSimulatedAnnealing{}
                .with_max_iterations(250U)
                .with_initial_temperature(2.5)
                .with_cooling_rate(0.85)
                .with_seed(1234U)
                .with_boundary_policy(cxxgpr::optimizer::BoundaryPolicy::Reflect)
                .with_restarts(2U, 55U),
            cxxgpr::persist::PersistOptimizerKind::FastSimulatedAnnealing, "fsa"
        );
        check_builtin(cxxgpr::optimizer::Fixed{}, cxxgpr::persist::PersistOptimizerKind::Fixed, "fixed");

        // Mismatched optimizer type in into_fitted_saved fails with WrongModel.
        const auto loaded_fixed = cxxgpr::persist::LoadedGpr::load(tmp.path / "fixed");
        ASSERT_TRUE(loaded_fixed.has_value());
        const auto mismatch = loaded_fixed->into_fitted_saved<cxxgpr::optimizer::Lbfgs, cxxgpr::DoublePrecision>();
        ASSERT_FALSE(mismatch.has_value());
        EXPECT_EQ(mismatch.error().code(), cxxgpr::GprErrorCode::PersistFailed);
        EXPECT_EQ(mismatch.error().persist_error_kind(), cxxgpr::PersistErrorKind::WrongModel);
    }

    /// @brief Verifies custom optimizer persistence, non-persistable rejection, and malformed JSON rejection.
    TEST(PersistTest, CustomOptimizerPersistAndLegacyWithoutOptimizer)
    {
        const TempDirGuard tmp("opt_custom_legacy");
        const std::vector<double> x{0.0, 1.0, 2.0};
        const std::vector<double> y{0.5, 1.0, 0.2};
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());

        // Non-persistable custom optimizer fails before creating target directory.
        {
            const auto fit = cxxgpr::Gpr<NonPersistableCustomOptimizer>(spec).factor(x, 3U, 1U, y);
            ASSERT_TRUE(fit.has_value());
            const auto bad_dir = tmp.path / "non_persistable";
            const auto sr = cxxgpr::persist::save(*fit, bad_dir);
            ASSERT_FALSE(sr.has_value());
            EXPECT_EQ(sr.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(sr.error().persist_error_kind(), cxxgpr::PersistErrorKind::NotPersistable);
            EXPECT_FALSE(std::filesystem::exists(bad_dir));
        }

        // Persistable custom optimizer saves cleanly and loads without requiring any registry entry for inference.
        {
            const auto fit =
                cxxgpr::Gpr<PersistableCustomOptimizer>(spec, PersistableCustomOptimizer{.step_budget = 42U})
                    .factor(x, 3U, 1U, y);
            ASSERT_TRUE(fit.has_value());
            const auto dir = tmp.path / "custom_ok";
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir).has_value());

            const auto loaded = cxxgpr::persist::LoadedGpr::load(dir);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().message();
            EXPECT_TRUE(loaded->has_optimizer());
            EXPECT_EQ(loaded->optimizer_kind(), cxxgpr::persist::PersistOptimizerKind::Custom);
            EXPECT_EQ(loaded->custom_optimizer_persist_id(), "test.custom_opt");
            EXPECT_EQ(loaded->custom_optimizer_state_json(), R"({"step_budget":42})");
        }

        // Malformed optimizer JSON is rejected with Config.
        {
            const auto fit = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).factor(x, 3U, 1U, y);
            ASSERT_TRUE(fit.has_value());
            const auto dir = tmp.path / "malformed";
            ASSERT_TRUE(cxxgpr::persist::save(*fit, dir).has_value());

            std::string cfg_text = read_file_bytes(dir / "config.json");
            const std::size_t pos = cfg_text.find(R"("fixed": {})");
            ASSERT_NE(pos, std::string::npos);
            cfg_text.replace(pos, 11U, R"("unknown_opt": {})");
            {
                std::ofstream ofs(dir / "config.json", std::ios::binary | std::ios::trunc);
                ofs.write(cfg_text.data(), static_cast<std::streamsize>(cfg_text.size()));
            }
            const auto bad_load = cxxgpr::persist::LoadedGpr::load(dir);
            ASSERT_FALSE(bad_load.has_value());
            EXPECT_EQ(bad_load.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(bad_load.error().persist_error_kind(), cxxgpr::PersistErrorKind::Config);
        }
    }

    /// @brief Verifies type-erased LoadedGpr::refit() and save_with_factor(LoadedGpr) for built-in and custom
    /// optimizers.
    TEST(PersistTest, LoadedGprRefitAndSaveRoundTrip)
    {
        const TempDirGuard tmp("loaded_refit");
        const std::vector<double> x1{0.0, 1.0, 2.0, 3.0};
        const std::vector<double> y1{0.1, 0.8, 0.3, -0.2};
        const std::vector<double> x2{0.0, 0.5, 1.5, 2.5, 3.5};
        const std::vector<double> y2{0.2, 0.7, 0.5, -0.1, -0.4};
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());

        // Built-in Lbfgs automated pipeline: load -> refit -> save_with_factor -> load.
        {
            const auto opt = cxxgpr::optimizer::Lbfgs{}.with_max_iterations(25U).with_restarts(1U, 7U);
            const auto fit = cxxgpr::Gpr<cxxgpr::optimizer::Lbfgs>(spec, opt).fit(x1, 4U, 1U, y1);
            ASSERT_TRUE(fit.has_value()) << fit.error().message();
            const auto dir1 = tmp.path / "v1";
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir1).has_value());

            const auto loaded = cxxgpr::persist::LoadedGpr::load(dir1);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().message();

            const auto refitted = loaded->refit(x2, 5U, 1U, y2);
            ASSERT_TRUE(refitted.has_value()) << refitted.error().message();
            EXPECT_EQ(refitted->n(), 5U);
            EXPECT_EQ(loaded->n(), 4U);
            EXPECT_EQ(refitted->optimizer_kind(), cxxgpr::persist::PersistOptimizerKind::Lbfgs);

            const auto dir2 = tmp.path / "v2";
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*refitted, dir2).has_value());
            const auto reloaded = cxxgpr::persist::LoadedGpr::load(dir2);
            ASSERT_TRUE(reloaded.has_value()) << reloaded.error().message();
            EXPECT_EQ(reloaded->n(), 5U);
            const auto restored_opt = reloaded->restore_optimizer<cxxgpr::optimizer::Lbfgs>();
            ASSERT_TRUE(restored_opt.has_value());
            EXPECT_EQ(*restored_opt, opt);
        }

        // Custom optimizer lazy resolution: load succeeds without registry, refit requires registered factory.
        {
            const auto fit =
                cxxgpr::Gpr<PersistableCustomOptimizer>(spec, PersistableCustomOptimizer{.step_budget = 9U})
                    .factor(x1, 4U, 1U, y1);
            ASSERT_TRUE(fit.has_value());
            const auto dir = tmp.path / "custom_refit";
            ASSERT_TRUE(cxxgpr::persist::save_with_factor(*fit, dir).has_value());

            const auto loaded = cxxgpr::persist::LoadedGpr::load(dir);
            ASSERT_TRUE(loaded.has_value());

            const auto missing = loaded->refit(x2, 5U, 1U, y2);
            ASSERT_FALSE(missing.has_value());
            EXPECT_EQ(missing.error().code(), cxxgpr::GprErrorCode::PersistFailed);
            EXPECT_EQ(missing.error().persist_error_kind(), cxxgpr::PersistErrorKind::UnregisteredId);

            cxxgpr::persist::PersistRegistry reg;
            bool called = false;
            ASSERT_TRUE(
                reg.register_optimizer(
                       "test.custom_opt",
                       [&called](std::string_view state_json)
                           -> std::expected<cxxgpr::persist::CustomOptimizerHandle, cxxgpr::GprError>
            {
                if (state_json != R"({"step_budget":9})")
                {
                    return std::unexpected(
                        cxxgpr::GprError::persist_failed(
                            cxxgpr::PersistErrorKind::Config, "unexpected custom optimizer state"
                        )
                    );
                }
                return cxxgpr::persist::CustomOptimizerHandle{
                    .optimize = [&called](
                                    cxxgpr::optimizer::TwiceDifferentiable& /*obj*/, std::span<const double> init
                                ) -> std::expected<cxxgpr::optimizer::OptimizerResult, cxxgpr::GprError>
                {
                    called = true;
                    return cxxgpr::optimizer::OptimizerResult{
                        .params = std::vector<double>(init.begin(), init.end()),
                        .value = 0.0,
                        .iterations = 1U,
                        .converged = true
                    };
                },
                };
            }
                ).has_value()
            );

            const auto refitted = loaded->refit(x2, 5U, 1U, y2, reg);
            ASSERT_TRUE(refitted.has_value()) << refitted.error().message();
            EXPECT_TRUE(called);
            EXPECT_EQ(refitted->n(), 5U);
            EXPECT_EQ(refitted->custom_optimizer_persist_id(), "test.custom_opt");
        }
    }

}  // namespace
