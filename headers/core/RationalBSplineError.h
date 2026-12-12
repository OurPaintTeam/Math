#ifndef OURPAINT_MATH_CORE_RATIONALBSPLINEERROR_H
#define OURPAINT_MATH_CORE_RATIONALBSPLINEERROR_H

#include "ErrorFunction.h"

// x0 - sum(R_i(u(t))*x_(i+1)), with fixed rational B-spline coefficients.
// Variables: x0, x1...xn, t. All pointers are borrowed; t must be distinct.
// t is in [0,1], or wrapped and divided by argumentPeriod when that period is positive.
class RationalBSplineError : public ErrorFunction {
public:
    RationalBSplineError(std::vector<double*> variables, unsigned degree,
        std::vector<double> knots, std::vector<double> weights, double argumentPeriod = 0);
    RationalBSplineError* clone() const override { return new RationalBSplineError(*this); }
};

#endif
