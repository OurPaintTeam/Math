#include "BSpline.h"
#include "BSplineBasis.h"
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
    // Differentiate the same basis recurrence three times by seeding the
    // parameter at both levels. The outer gradient of the inner Hessian is B'''.
    using Scalar = Math::detail::Jet<1>;
    using Basis = Math::detail::Jet<1, Scalar>;
    const auto u = Basis::variable(Scalar::variable(parameter));
    std::vector<RationalBSplineTerm> result;
    result.reserve(degree + 1);
    Math::detail::forEachBasisTerm(degree, knots, weights, parameter, u, [&](std::size_t i, const Basis& term) {
        result.push_back({i, term.value.value, term.value.g[0], term.value.h[0], term.g[0].h[0]});
    });
    return result;
}
