#ifndef OURPAINT_MATH_CORE_CURVECONTINUITY_H
#define OURPAINT_MATH_CORE_CURVECONTINUITY_H

#include "BSpline.h"
#include "ErrorFunction.h"
#include <array>

namespace Math {
struct CurveEndpoint {
    std::vector<std::array<double*, 2>> controls;
    std::vector<RationalBSplineTerm> basis;
    bool reverse;
};

std::vector<std::shared_ptr<ErrorFunction>> curveContinuityErrors(
    unsigned order, const CurveEndpoint& first, const CurveEndpoint& second);
}
#endif
