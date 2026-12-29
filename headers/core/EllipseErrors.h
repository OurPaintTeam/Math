#ifndef OURPAINT_MATH_CORE_ELLIPSEERRORS_H
#define OURPAINT_MATH_CORE_ELLIPSEERRORS_H

#include "ErrorFunction.h"
#include <array>

namespace Math {
using PointCoordinates = std::array<double*, 2>;
struct EllipseCoordinates {
    PointCoordinates center;
    double *radiusX, *radiusY, *angle;
    std::vector<double*> variables() const { return {center[0], center[1], radiusX, radiusY, angle}; }
};

enum class LineEllipseRelation { Distance, Normal, Tangent };

std::shared_ptr<ErrorFunction> ellipseAngleError(double* angle, double radians);
std::shared_ptr<ErrorFunction> pointEllipseError(PointCoordinates point, EllipseCoordinates ellipse,
                                                 double distance = 0, bool inside = false);
std::shared_ptr<ErrorFunction> lineEllipseError(PointCoordinates a, PointCoordinates b, EllipseCoordinates ellipse,
                                                LineEllipseRelation relation, double target = 0);
// Same ordered branches as CircleCircleTangentError (0 external, 1 or 2 containing).
std::shared_ptr<ErrorFunction> ellipseEllipseTangentError(EllipseCoordinates a, EllipseCoordinates b, double kind);
std::shared_ptr<ErrorFunction> ellipseCircleTangentError(EllipseCoordinates e, PointCoordinates center,
                                                        double* radius, double kind);
std::shared_ptr<ErrorFunction> ellipseArcTangentError(EllipseCoordinates e, PointCoordinates center,
                                                     PointCoordinates endpoint, double kind);
}
#endif
