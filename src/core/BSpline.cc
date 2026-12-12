#include "BSpline.h"
#include "Jet.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

void validateRationalBSpline(unsigned degree, std::span<const double> knots, std::span<const double> weights) {
    const auto count = weights.size();
    if (count <= degree || knots.size() != count + std::size_t(degree) + 1)
        throw std::invalid_argument("Invalid B-spline coefficient dimensions");
    for (double weight : weights)
        if (!std::isfinite(weight) || weight <= 0) throw std::invalid_argument("Rational weights must be finite and positive");
    for (double knot : knots)
        if (!std::isfinite(knot)) throw std::invalid_argument("Knots must be finite");
    if (!std::is_sorted(knots.begin(), knots.end()))
        throw std::invalid_argument("Knots must be non-decreasing");
    if (!std::isfinite(knots.back() - knots.front()))
        throw std::invalid_argument("Knot range must be finite");
    if (knots[count] <= knots[degree]) throw std::invalid_argument("B-spline argument interval must be non-empty");
    std::size_t multiplicity = 0;
    for (std::size_t i = 0; i < knots.size(); ++i) {
        multiplicity = i && knots[i] == knots[i - 1] ? multiplicity + 1 : 1;
        if (multiplicity > std::size_t(degree) + 1)
            throw std::invalid_argument("Knot multiplicity exceeds degree plus one");
    }
}

std::vector<RationalBSplineTerm> rationalBSplineBasis(unsigned degree,
    std::span<const double> knots, std::span<const double> weights, double parameter) {
    validateRationalBSpline(degree, knots, weights);
    if (!std::isfinite(parameter)) throw std::invalid_argument("B-spline argument must be finite");
    const std::size_t count = weights.size(), end = count;
    const double first = knots[degree], last = knots[count];
    if (parameter < first || parameter > last) throw std::out_of_range("B-spline argument outside its interval");
    const std::size_t span = parameter == last ?
        std::lower_bound(knots.begin() + degree, knots.begin() + end + 1, parameter) - knots.begin() - 1 :
        std::upper_bound(knots.begin() + degree, knots.begin() + end + 1, parameter) - knots.begin() - 1;
    // Differentiate the same basis recurrence three times by seeding the
    // parameter at both levels. The outer gradient of the inner Hessian is B'''.
    using Scalar = Math::detail::Jet<1>;
    using Basis = Math::detail::Jet<1, Scalar>;
    const auto u = Basis::variable(Scalar::variable(parameter));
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
    std::vector<RationalBSplineTerm> result;
    result.reserve(degree + 1);
    for (std::size_t j = 0; j <= degree; ++j) {
        const auto term = values[j] / denominator;
        result.push_back({span - degree + j, term.value.value, term.value.g[0], term.value.h[0], term.g[0].h[0]});
    }
    return result;
}
