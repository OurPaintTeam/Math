#include <gtest/gtest.h>
#include "ErrorFunction.h"
#include <cmath>
#include <array>
#include <memory>
#include <unordered_map>
#include <vector>


using VAR = double*;

#define EQ(a, b) EXPECT_NEAR((a), (b), 1e-6)

namespace {

std::unordered_map<VAR, double> finiteDifferenceGradient(
    ErrorFunction& function,
    const std::vector<VAR>& vars,
    double eps = 1e-6) {
    std::unordered_map<VAR, double> grad;
    for (VAR var : vars) {
        const double original = *var;
        *var = original + eps;
        const double forward = function.evaluate();
        *var = original - eps;
        const double backward = function.evaluate();
        *var = original;
        grad[var] = (forward - backward) / (2.0 * eps);
    }
    return grad;
}

void expectGradientsNear(const std::unordered_map<VAR, double>& actual,
                         const std::unordered_map<VAR, double>& expected,
                         const std::vector<VAR>& vars,
                         double tolerance = 1e-5) {
    for (VAR var : vars) {
        const auto actualIt = actual.find(var);
        ASSERT_NE(actualIt, actual.end());
        const auto expectedIt = expected.find(var);
        ASSERT_NE(expectedIt, expected.end());
        EXPECT_NEAR(actualIt->second, expectedIt->second, tolerance);
    }
}

} // namespace

// ======== PointPointDistanceFunction ========
TEST(PointPointDistanceFunctionTest, EvaluateAndGradient) {
    double x1 = 0, y1 = 0, x2 = 3, y2 = 4;
    std::vector<VAR> vars = {&x1, &y1, &x2, &y2};

    PointPointDistanceError f(vars, 5.0);
    double val = f.evaluate();
    EQ(val, 0.0);

    auto grad = f.gradient();
    EQ(grad[&x1], -0.6);
    EQ(grad[&y1], -0.8);
    EQ(grad[&x2], 0.6);
    EQ(grad[&y2], 0.8);
}

// ======== PointOnPointFunction ========
TEST(PointOnPointFunctionTest, EvaluateAndGradient) {
    double x1 = 0, y1 = 0, x2 = 3, y2 = 4;
    std::vector<VAR> vars = {&x1, &y1, &x2, &y2};

    PointOnPointError f(vars);
    EQ(f.evaluate(), 5.0);
    auto grad = f.gradient();
    EQ(grad[&x1], -0.6);
    EQ(grad[&y1], -0.8);
    EQ(grad[&x2], 0.6);
    EQ(grad[&y2], 0.8);
}

// ======== PointLineDistanceFunction ========
TEST(PointLineDistanceFunctionTest, EvaluateSimple) {
    double px = 0, py = 1;
    double x1 = 1, y1 = 0, x2 = -1, y2 = 0;
    std::vector<VAR> vars = {&px, &py, &x1, &y1, &x2, &y2};

    PointSectionDistanceError f(vars, 1);
    EQ(f.evaluate(), 0.0);
}

TEST(PointOnLineFunctionTest, EvaluateAndGradientNonAxisAligned) {
    double px = 2, py = 3;
    double x1 = 1, y1 = 1, x2 = 3, y2 = 5;
    std::vector<VAR> vars = {&px, &py, &x1, &y1, &x2, &y2};

    PointOnSectionError f(vars);
    EQ(f.evaluate(), 0.0);
    expectGradientsNear(f.gradient(), finiteDifferenceGradient(f, vars), vars);
}

// ======== LineLineParallelFunction ========
TEST(LineCircleDistanceFunctionTest, UsesTargetAndClampsClosestPointToSegment) {
    double x1 = 4, y1 = 3, x2 = 10, y2 = 6, cx = 0, cy = 0, r = 2;
    const std::vector<VAR> vars = {&x1, &y1, &x2, &y2, &cx, &cy, &r};
    SectionCircleDistanceError f(vars, 3.0);
    EQ(f.evaluate(), 0.0); // Closest point is the first endpoint, five units from center.
    expectGradientsNear(f.gradient(), finiteDifferenceGradient(f, vars), vars);

    cx = 14; cy = 9; // Closest point is the second endpoint.
    EQ(f.evaluate(), 0.0);
    expectGradientsNear(f.gradient(), finiteDifferenceGradient(f, vars), vars);

    cx = 5; cy = 7; // Interior projection on a non-axis-aligned segment.
    EQ(f.evaluate(), std::abs(6.0 * 4.0 - 3.0 * 1.0) / std::hypot(6.0, 3.0) - 5.0);
    expectGradientsNear(f.gradient(), finiteDifferenceGradient(f, vars), vars);
}

TEST(LineCircleDistanceFunctionTest, DegenerateSegmentAndCenterOnSegmentKeepRadiusDerivative) {
    double x1 = 4, y1 = 6, x2 = 4, y2 = 6, cx = 1, cy = 2, r = 2;
    const std::vector<VAR> vars = {&x1, &y1, &x2, &y2, &cx, &cy, &r};
    SectionCircleDistanceError f(vars, 3.0);
    EQ(f.evaluate(), 0.0);
    auto gradient = f.gradient();
    EQ(gradient[&x1], 0.6);
    EQ(gradient[&y1], 0.8);
    EQ(gradient[&x2], 0.0);
    EQ(gradient[&y2], 0.0);
    EQ(gradient[&r], -1.0);

    x1 = 0; y1 = 2; x2 = 3; y2 = 2;
    EQ(f.evaluate(), -5.0);
    gradient = f.gradient();
    EQ(gradient[&r], -1.0);
    for (const auto& [variable, derivative] : gradient) {
        EXPECT_TRUE(std::isfinite(derivative));
    }
}

TEST(LineOnCircleFunctionTest, OppositeEndpointErrorsCannotCancel) {
    double x1 = 6, y1 = 7, x2 = 10, y2 = 7, cx = 3, cy = 7, r = 5;
    const std::vector<VAR> vars = {&x1, &y1, &x2, &y2, &cx, &cy, &r};
    SectionOnCircleError f(vars);
    EQ(f.evaluate(), std::sqrt(8.0));
    expectGradientsNear(f.gradient(), finiteDifferenceGradient(f, vars), vars);
    x1 = -2; x2 = 8;
    EQ(f.evaluate(), 0.0);
}

TEST(LineCircleDistanceFunctionTest, SharedCenterCoordinatesAccumulateGradient) {
    double ax = 3, ay = 7, bx = 9, by = 11, radius = 2;
    const std::vector<VAR> vars = {&ax, &ay, &bx, &by, &ax, &ay, &radius};
    SectionCircleDistanceError f(vars, 1.0);
    EQ(f.evaluate(), -3.0);
    expectGradientsNear(f.gradient(), finiteDifferenceGradient(f, vars), vars);
    SectionOnCircleError onCircle(vars);
    expectGradientsNear(onCircle.gradient(), finiteDifferenceGradient(onCircle, vars), vars);
}

TEST(PointOnCircleFunctionTest, CenterRadiusAndSharedCoordinatesMatchFiniteDifferences) {
    double px = 6, py = 11, cx = 3, cy = 7, radius = 5;
    const std::vector<VAR> vars = {&px, &py, &cx, &cy, &radius};
    PointOnCircleError f(vars);
    EQ(f.evaluate(), 0.0);
    expectGradientsNear(f.gradient(), finiteDifferenceGradient(f, vars), vars);
    radius = 4;
    EQ(f.evaluate(), 1.0);
    const std::vector<VAR> sharedVars = {&cx, &cy, &cx, &cy, &radius};
    PointOnCircleError shared(sharedVars);
    expectGradientsNear(shared.gradient(), finiteDifferenceGradient(shared, sharedVars), sharedVars);
}

TEST(LineLineParallelFunctionTest, Evaluate) {
    double x1 = 0, y1 = 0, x2 = 1, y2 = 0;
    double x3 = 0, y3 = 1, x4 = 1, y4 = 1;
    std::vector<VAR> vars = {&x1, &y1, &x2, &y2, &x3, &y3, &x4, &y4};
    SectionSectionParallelError f(vars);
    EQ(f.evaluate(), 0.0);
}

// ======== LineLinePerpendicularFunction ========
TEST(LineLinePerpendicularFunctionTest, Evaluate) {
    double x1 = 0, y1 = 0, x2 = 1, y2 = 0;
    double x3 = 0, y3 = 0, x4 = 0, y4 = 1;
    std::vector<VAR> vars = {&x1, &y1, &x2, &y2, &x3, &y3, &x4, &y4};
    SectionSectionPerpendicularError f(vars);
    EQ(f.evaluate(), 0.0);
}

TEST(LineLineAngleFunctionTest, GradientMatchesFiniteDifference) {
    double x1 = 1, y1 = 2, x2 = 4, y2 = 3;
    double x3 = -2, y3 = 1, x4 = 0, y4 = 5;
    std::vector<VAR> vars = {&x1, &y1, &x2, &y2, &x3, &y3, &x4, &y4};

    SectionSectionAngleError f(vars, 0.75);
    expectGradientsNear(f.gradient(), finiteDifferenceGradient(f, vars), vars, 2e-5);
}

TEST(LineLineAngleFunctionTest, CollinearStartsGiveAOneSidedAngularDerivative) {
    double ax = 0, ay = 0, bx = 2, by = 0, cx = 0, cy = 3, dx = 0, dy = 3;
    const std::vector<VAR> vars{&ax, &ay, &bx, &by, &cx, &cy, &dx, &dy};
    const double pi = std::acos(-1.0);
    SectionSectionPerpendicularError perpendicular(vars);
    SectionSectionAngleError angle(vars, pi / 3);
    for (double direction : {-1.0, 1.0}) {
        dx = direction * 2;
        SectionSectionAngleError aligned(vars, direction > 0 ? 0 : pi);
        EXPECT_TRUE(aligned.satisfied(0));
        for (ErrorFunction* constraint : std::array<ErrorFunction*, 2>{&perpendicular, &angle}) {
            const double target = constraint == &angle ? pi / 3 : pi / 2;
            const double value = constraint->evaluate();
            EXPECT_NEAR(value, target - (direction > 0 ? 0 : pi), 1e-14);
            const double derivative = constraint->gradient().at(&dy);
            EXPECT_NEAR(derivative, -direction / 2, 1e-14);
            constexpr double h = 1e-6;
            dy = 3 + h;
            EXPECT_NEAR((constraint->evaluate() - value) / h, derivative, 1e-8);
            const double above = constraint->evaluate();
            dy = 3 - h;
            EXPECT_NEAR(constraint->evaluate(), above, 1e-14);
            dy = 3;
        }
    }
    dx = 0;
    dy = 5;
    angle.setTarget(pi / 2);
    EXPECT_TRUE(angle.satisfied(0));
    EXPECT_TRUE(perpendicular.satisfied(0));
}

TEST(SharedPointGradientTest, LineConstraintsAccumulateBothContributions) {
    double ax = 1, ay = 2, bx = 4, by = 3, cx = 6, cy = 7;
    const std::vector<VAR> vars = {&ax, &ay, &bx, &by, &bx, &by, &cx, &cy};

    SectionSectionParallelError parallel(vars);
    SectionSectionPerpendicularError perpendicular(vars);
    SectionSectionAngleError angle(vars, 0.75);
    expectGradientsNear(parallel.gradient(), finiteDifferenceGradient(parallel, vars), vars);
    expectGradientsNear(perpendicular.gradient(), finiteDifferenceGradient(perpendicular, vars), vars);
    expectGradientsNear(angle.gradient(), finiteDifferenceGradient(angle, vars), vars, 2e-5);
}

TEST(SharedPointGradientTest, PointOnLineAccumulatesEndpointContribution) {
    double ax = 1, ay = 2, bx = 4, by = 3;
    const std::vector<VAR> vars = {&ax, &ay, &ax, &ay, &bx, &by};
    PointOnSectionError onLine(vars);
    expectGradientsNear(onLine.gradient(), finiteDifferenceGradient(onLine, vars), vars);
}

TEST(SharedPointGradientTest, ArcCenterAccumulatesEndpointContribution) {
    double ax = 1, ay = 2, bx = 4, by = 3;
    const std::vector<VAR> vars = {&ax, &ay, &bx, &by, &ax, &ay};
    ArcCenterOnPerpendicularError center(vars);
    expectGradientsNear(center.gradient(), finiteDifferenceGradient(center, vars), vars);
}

// ======== VerticalFunction ========
TEST(VerticalFunctionTest, EvaluateVerticalLine) {
    double x1 = 2, y1 = 0, x2 = 2, y2 = 5;
    std::vector<VAR> vars = {&x1, &y1, &x2, &y2};
    VerticalError f(vars);
    EQ(f.evaluate(), 0.0); // dx = 0
}

// ======== HorizontalFunction ========
TEST(HorizontalFunctionTest, EvaluateHorizontalLine) {
    double x1 = 0, y1 = 0, x2 = 5, y2 = 0;
    std::vector<VAR> vars = {&x1, &y1, &x2, &y2};
    HorizontalError f(vars);
    EQ(f.evaluate(), 0.0); // dy = 0
}

// ======== ArcCenterOnPerpendicularFunction ========
TEST(ArcCenterOnPerpendicularFunctionTest, Evaluate) {
    double Ax = 0, Ay = 0, Bx = 2, By = 0, Cx = 1, Cy = 1;
    std::vector<VAR> vars = {&Ax, &Ay, &Bx, &By, &Cx, &Cy};
    ArcCenterOnPerpendicularError f(vars);
    EQ(f.evaluate(), 0.0); // центр лежит на перпендикуляре
}

TEST(DegenerateRequirementFunctionTest, PointLineUsesDistanceToCollapsedEndpoint) {
    double px = 100, py = 100, ax = 0, ay = 0, bx = 0, by = 0;
    const std::vector<VAR> vars = {&px, &py, &ax, &ay, &bx, &by};
    PointOnSectionError onLine(vars);
    PointSectionDistanceError distance(vars, 5);
    EQ(onLine.evaluate(), std::hypot(100.0, 100.0));
    EQ(distance.evaluate(), std::hypot(100.0, 100.0) - 5);
    const auto gradient = onLine.gradient();
    EQ(gradient.at(&px), 1 / std::sqrt(2.0));
    EQ(gradient.at(&py), 1 / std::sqrt(2.0));
    EQ(gradient.at(&ax), -1 / std::sqrt(2.0));
    EQ(gradient.at(&bx), 0);

    px = 3; py = 4;
    EQ(distance.evaluate(), 0);
    px = 0; py = 0;
    EQ(onLine.evaluate(), 0);
    EQ(distance.evaluate(), -5);
    for (const auto& [variable, derivative] : onLine.gradient()) EQ(derivative, 0);

    // Shared endpoint pointers must accumulate the point and endpoint contributions.
    PointOnSectionError shared({&ax, &ay, &ax, &ay, &ax, &ay});
    EQ(shared.evaluate(), 0);
    for (const auto& [variable, derivative] : shared.gradient()) EQ(derivative, 0);
}

TEST(DegenerateRequirementFunctionTest, DirectionAndArcChordAreUndefinedAtEitherCollapsedLine) {
    for (double length : {0.0}) {
        for (int collapsed : {0, 1, 2}) {
            SCOPED_TRACE(length);
            SCOPED_TRACE(collapsed);
            std::array<double, 8> coordinates{0, 0, 2, 0, 0, 0, 0, 2};
            if (collapsed != 1) coordinates[2] = length;
            if (collapsed != 0) coordinates[7] = length;
            std::vector<VAR> vars;
            for (auto& coordinate : coordinates) vars.push_back(&coordinate);
            SectionSectionParallelError parallel(vars);
            SectionSectionPerpendicularError perpendicular(vars);
            SectionSectionAngleError angle(vars, 1);
            for (const ErrorFunction* function :
                 std::array<const ErrorFunction*, 3>{&parallel, &perpendicular, &angle}) {
                EXPECT_FALSE(std::isfinite(function->evaluate()));
                for (const auto& [variable, derivative] : function->gradient()) EQ(derivative, 0);
            }
        }
        double ax = 0, ay = 0, bx = length, by = 0, cx = 0, cy = 2;
        const std::vector<VAR> vars = {&ax, &ay, &bx, &by};
        VerticalError vertical(vars);
        HorizontalError horizontal(vars);
        ArcCenterOnPerpendicularError arc({&ax, &ay, &bx, &by, &cx, &cy});
        for (const ErrorFunction* function :
             std::array<const ErrorFunction*, 3>{&vertical, &horizontal, &arc}) {
            EXPECT_FALSE(std::isfinite(function->evaluate()));
            for (const auto& [variable, derivative] : function->gradient()) EQ(derivative, 0);
        }
    }
}

TEST(DegenerateRequirementFunctionTest, ShortNonzeroLinesCannotHideOrientationErrors) {
    double ax = 0, ay = 0, bx = 5e-11, by = 0;
    double cx = 0, cy = 0, dx = 0, dy = 5e-11;
    const std::vector<VAR> vars = {&ax, &ay, &bx, &by, &cx, &cy, &dx, &dy};
    SectionSectionParallelError parallel(vars);
    SectionSectionPerpendicularError perpendicular(vars);
    EQ(parallel.evaluate(), 1);
    EQ(perpendicular.evaluate(), 0);
    dx = dy; dy = 0;
    EQ(parallel.evaluate(), 0);
    EQ(perpendicular.evaluate(), std::acos(-1.0) / 2);
    SectionSectionAngleError angle(vars, 1);
    EQ(angle.evaluate(), 1);
}

TEST(ArcCenterOnPerpendicularFunctionTest, CenterAtMidpointOfNonzeroChordIsDefined) {
    double ax = -2, ay = 0, bx = 2, by = 0, cx = 0, cy = 0;
    ArcCenterOnPerpendicularError arc({&ax, &ay, &bx, &by, &cx, &cy});
    EQ(arc.evaluate(), 0);
    EXPECT_TRUE(std::isfinite(arc.gradient().at(&cx)));
}

TEST(ArcCenterOnPerpendicularFunctionTest, ShortChordCannotHideOffBisectorCenter) {
    double ax = 0, ay = 0, bx = 5e-11, by = 0, cx = 100, cy = 100;
    ArcCenterOnPerpendicularError arc({&ax, &ay, &bx, &by, &cx, &cy});
    EQ(arc.evaluate(), cx - 0.5 * bx);
    cx = 0.5 * bx;
    EQ(arc.evaluate(), 0);
}

TEST(DegenerateRequirementFunctionTest, CollapsedSegmentCanLieOnCircleAndCoincidentPointsCanSatisfyZeroDistance) {
    double ax = 3, ay = 4, bx = 3, by = 4, cx = 0, cy = 0, radius = 5;
    SectionOnCircleError onCircle({&ax, &ay, &bx, &by, &cx, &cy, &radius});
    EQ(onCircle.evaluate(), 0);
    ax = 0; ay = 0; bx = 0; by = 0;
    EXPECT_GT(onCircle.evaluate(), 0);
    PointOnPointError coincidence({&ax, &ay, &bx, &by});
    PointPointDistanceError zeroDistance({&ax, &ay, &bx, &by}, 0);
    PointPointDistanceError positiveDistance({&ax, &ay, &bx, &by}, 1);
    EQ(coincidence.evaluate(), 0);
    EQ(zeroDistance.evaluate(), 0);
    EQ(positiveDistance.evaluate(), -1);
}
