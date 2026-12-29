#ifndef OURPAINT_MATH_CORE_BSPLINEBASIS_H
#define OURPAINT_MATH_CORE_BSPLINEBASIS_H

#include "Jet.h"

namespace Math::detail {

// Knots and weights are validated by the caller. Only the active span contributes.
template<class Basis, class Emit>
void forEachBasisTerm(unsigned degree, std::span<const double> knots, std::span<const double> weights,
                      double parameter, const Basis& u, Emit emit) {
    using Scalar = decltype(u.value);
    if (!std::isfinite(parameter)) throw std::invalid_argument("B-spline argument must be finite");
    const std::size_t count = weights.size(), end = count;
    const double first = knots[degree], last = knots[count];
    if (parameter < first || parameter > last) throw std::out_of_range("B-spline argument outside its interval");
    const std::size_t span = parameter == last ?
        std::lower_bound(knots.begin() + degree, knots.begin() + end + 1, parameter) - knots.begin() - 1 :
        std::upper_bound(knots.begin() + degree, knots.begin() + end + 1, parameter) - knots.begin() - 1;
    std::vector<Basis> values(degree + 1);
    values[0] = Scalar(1);
    for (std::size_t j = 1; j <= degree; ++j) {
        Basis saved;
        for (std::size_t r = 0; r < j; ++r) {
            const Scalar left = knots[span + 1 + r - j], right = knots[span + 1 + r];
            const auto term = values[r] / (right - left);
            values[r] = saved + (right - u) * term;
            saved = (u - left) * term;
        }
        values[j] = saved;
    }

    const auto local = weights.subspan(span - degree, degree + 1);
    const auto maxWeight = *std::max_element(local.begin(), local.end());
    Basis denominator;
    for (std::size_t j = 0; j <= degree; ++j) {
        values[j] = values[j] * Scalar(static_cast<long double>(local[j]) / maxWeight);
        denominator = denominator + values[j];
    }
    for (std::size_t j = 0; j <= degree; ++j)
        emit(span - degree + j, values[j] / denominator);
}

} // namespace Math::detail
#endif
