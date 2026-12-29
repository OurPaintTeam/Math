#ifndef OURPAINT_MATH_CORE_BSPLINE_H
#define OURPAINT_MATH_CORE_BSPLINE_H

#include <cstddef>
#include <span>
#include <vector>

struct RationalBSplineTerm {
    std::size_t index;
    long double coefficient;
    long double firstDerivative;
    long double secondDerivative;
    long double thirdDerivative;
};

void validateRationalBSpline(unsigned degree, std::span<const double> knots, std::span<const double> weights);
// Numerical basis and its first three derivatives; no cyclic storage or geometric conventions.
std::vector<RationalBSplineTerm> rationalBSplineBasis(unsigned degree,
    std::span<const double> knots, std::span<const double> weights, double argument);

#endif
