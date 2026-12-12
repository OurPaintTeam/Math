#ifndef OURPAINT_MATH_CORE_JET_H
#define OURPAINT_MATH_CORE_JET_H

#include "ErrorFunction.h"
#include <algorithm>
#include <array>
#include <limits>

namespace Math::detail {
constexpr double undefined = std::numeric_limits<double>::infinity();

inline long double euclideanNorm(std::span<const long double> coordinates) {
    long double scale = 0;
    for (long double coordinate : coordinates) {
        const long double magnitude = std::abs(coordinate);
        if (!std::isfinite(magnitude)) return magnitude;
        scale = std::max(scale,magnitude);
    }
    if (scale == 0) return 0;
    // Scaling also keeps intermediates finite when long double has double's range.
    long double sumSquares = 0;
    for (long double coordinate : coordinates) {
        const long double scaled = coordinate/scale;
        sumSquares += scaled*scaled;
    }
    return scale*std::sqrt(sumSquares);
}

inline long double squareRoot(long double x) { return std::sqrt(x); }

// Second-order forward differentiation of the same expression used for values.
// Seeds are coordinate identities, so repeated arguments sum automatically.
template<std::size_t N, class Scalar = long double>
struct Jet {
    Scalar value;
    std::array<Scalar, N> g{};
    std::array<Scalar, N * N> h{};
    Jet(Scalar v = 0) : value(v) {}

    static Jet variable(Scalar value, std::size_t index = 0, Scalar rate = 1) {
        Jet result(value);
        result.g[index] = rate;
        return result;
    }

    friend Jet operator+(const Jet& a, const Jet& b) {
        Jet r(a.value + b.value);
        for (std::size_t i = 0; i < N; ++i) r.g[i] = a.g[i] + b.g[i];
        for (std::size_t i = 0; i < N*N; ++i) r.h[i] = a.h[i] + b.h[i];
        return r;
    }
    friend Jet operator-(const Jet& a, const Jet& b) {
        Jet r(a.value - b.value);
        for (std::size_t i = 0; i < N; ++i) r.g[i] = a.g[i] - b.g[i];
        for (std::size_t i = 0; i < N*N; ++i) r.h[i] = a.h[i] - b.h[i];
        return r;
    }
    friend Jet operator*(const Jet& a, const Jet& b) {
        Jet r(a.value * b.value);
        for (std::size_t i = 0; i < N; ++i) {
            r.g[i] = a.g[i]*b.value + a.value*b.g[i];
            for (std::size_t j = 0; j < N; ++j)
                r.h[i*N+j] = a.h[i*N+j]*b.value + a.g[i]*b.g[j] +
                             a.g[j]*b.g[i] + a.value*b.h[i*N+j];
        }
        return r;
    }
    friend Jet operator/(const Jet& a, const Jet& b) {
        Jet r(a.value / b.value);
        for (std::size_t i = 0; i < N; ++i) r.g[i] = (a.g[i] - r.value*b.g[i])/b.value;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j)
                r.h[i*N+j] = (a.h[i*N+j] - r.g[i]*b.g[j] - r.g[j]*b.g[i] -
                             r.value*b.h[i*N+j])/b.value;
        return r;
    }
    friend Jet norm(const Jet& x, const Jet& y) {
        const std::array<long double,2> coordinates{x.value,y.value};
        const long double length = euclideanNorm(coordinates);
        if (length == 0) return Jet(0); // Selected zero subgradient at the norm cusp.
        Jet r(length);
        const long double ux = x.value/length, uy = y.value/length;
        for (std::size_t i = 0; i < N; ++i) r.g[i] = ux*x.g[i] + uy*y.g[i];
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j)
                r.h[i*N+j] = ux*x.h[i*N+j] + uy*y.h[i*N+j] +
                    ((uy*x.g[i] - ux*y.g[i])*(uy*x.g[j] - ux*y.g[j]))/length;
        return r;
    }

    friend Jet arcTangent2(const Jet& y, const Jet& x) {
        const long double length = std::hypot(x.value, y.value);
        if (length == 0) return Jet(undefined);
        const long double ux = x.value / length, uy = y.value / length;
        Jet r(std::atan2(y.value, x.value));
        for (std::size_t i = 0; i < N; ++i)
            r.g[i] = (ux * y.g[i] - uy * x.g[i]) / length;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j)
                r.h[i*N+j] = (ux * y.h[i*N+j] - uy * x.h[i*N+j]
                    - (ux * x.g[i] + uy * y.g[i]) * r.g[j]
                    - (ux * x.g[j] + uy * y.g[j]) * r.g[i]) / length;
        return r;
    }

    friend Jet squareRoot(const Jet& x) {
        Jet r(squareRoot(x.value));
        for (std::size_t i = 0; i < N; ++i) r.g[i] = x.g[i] / (2 * r.value);
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j)
                r.h[i*N+j] = (x.h[i*N+j] - 2*r.g[i]*r.g[j]) / (2 * r.value);
        return r;
    }
};

// Two requested coordinates and an independent direction for the contact normal.
using Residual = Jet<3>;

class JetError : public ErrorFunction {
public:
    template<class Expression>
    static Evaluator evaluator(Expression expression) {
        return [expression = std::move(expression)](std::span<double* const> diff) {
            const auto result = expression([&](double* coordinate) {
                Residual x(*coordinate);
                for (std::size_t i = 0; i < diff.size(); ++i)
                    x.g[i] = coordinate == diff[i];
                return x;
            });
            if (!std::isfinite(result.value)) return static_cast<long double>(undefined);
            return diff.empty() ? result.value : diff.size() == 1 ? result.g[0] : result.h[1];
        };
    }

    template<class Expression>
    JetError(std::vector<double*> variables, Expression expression)
        : ErrorFunction(std::move(variables), evaluator(std::move(expression))) {}
};
} // namespace Math::detail
#endif
