#include "gtest/gtest.h"

#include "RationalBSplineError.h"
#include "SparseLSMTask.h"
#include "sparse/SparseNewtonGaussSolver.h"

#include <memory>
#include <vector>

namespace {

struct SparseLinearProblem {
    double xValue = 0.0;
    double yValue = 0.0;
    double zValue = 0.0;
    Variable x;
    Variable y;
    Variable z;
    std::unique_ptr<SparseLSMTask> task;

    SparseLinearProblem()
        : x(&xValue), y(&yValue), z(&zValue)
    {
        std::vector<Function*> residuals;
        residuals.push_back(new Subtraction(x.clone(), new Constant(2.0)));
        residuals.push_back(new Addition(y.clone(), new Constant(3.0)));
        residuals.push_back(new Subtraction(z.clone(), new Constant(4.0)));
        residuals.push_back(new Subtraction(
            new Addition(x.clone(), z.clone()),
            new Constant(6.0)));

        task = std::make_unique<SparseLSMTask>(
            residuals,
            std::vector<Variable*>{&x, &y, &z});
    }
};

void ExpectSolved(const std::vector<double>& result, double error) {
    ASSERT_EQ(result.size(), 3u);
    EXPECT_NEAR(result[0], 2.0, 1e-6);
    EXPECT_NEAR(result[1], -3.0, 1e-6);
    EXPECT_NEAR(result[2], 4.0, 1e-6);
    EXPECT_NEAR(error, 0.0, 1e-8);
}

} // namespace

TEST(SparseNewtonGaussSolverTest, ConvergesOnSparseLinearLeastSquaresSystem) {
    SparseLinearProblem problem;
    SparseNewtonGaussSolver optimizer(20, 1e-10, 1e-10, 1e-12);

    optimizer.setTask(problem.task.get());
    optimizer.optimize();

    EXPECT_TRUE(optimizer.isConverged());
    ExpectSolved(optimizer.getResult(), optimizer.getCurrentError());
}

TEST(SparseNewtonGaussSolverTest, ReusesOptimizerAcrossChangingValues) {
    SparseLinearProblem problem;
    SparseNewtonGaussSolver optimizer(20, 1e-10, 1e-10, 1e-12);

    for (int iteration = 0; iteration < 50; ++iteration) {
        problem.xValue = 10.0;
        problem.yValue = -10.0;
        problem.zValue = 1.0;

        optimizer.setTask(problem.task.get());
        optimizer.optimize();

        EXPECT_TRUE(optimizer.isConverged());
        ExpectSolved(optimizer.getResult(), optimizer.getCurrentError());
    }
}

TEST(SparseNewtonGaussSolverTest, TakesMinimumNormStepForDependentResiduals) {
    double xValue = 0.0, yValue = 0.0;
    Variable x(&xValue), y(&yValue);
    auto residual = [&] {
        return new Subtraction(new Addition(x.clone(), new Multiplication(new Constant(2), y.clone())),
                               new Constant(5));
    };
    SparseLSMTask task({residual(), new Multiplication(new Constant(1e8), residual())}, {&x, &y});
    SparseNewtonGaussSolver optimizer(1, 1e-12, 1e-12, 1e-12);
    optimizer.setTask(&task);
    ASSERT_NO_THROW(optimizer.optimize());
    EXPECT_TRUE(optimizer.isConverged());
    EXPECT_NEAR(xValue, 1.0, 1e-12);
    EXPECT_NEAR(yValue, 2.0, 1e-12);
}

TEST(SparseNewtonGaussSolverTest, ResolvesIndependentDirectionLostInNormalEquations) {
    double xValue = 0.0, yValue = 0.0;
    Variable x(&xValue), y(&yValue);
    SparseLSMTask task({new Addition(x.clone(), y.clone()),
                        new Multiplication(new Constant(1e-8), new Subtraction(y.clone(), new Constant(1)))},
                       {&x, &y});
    SparseNewtonGaussSolver optimizer(1, 1e-20, 1e-12, 1e-26);
    optimizer.setTask(&task);
    optimizer.optimize();
    EXPECT_TRUE(optimizer.isConverged());
    EXPECT_NEAR(xValue, -1.0, 1e-8);
    EXPECT_NEAR(yValue, 1.0, 1e-8);
}

TEST(SparseNewtonGaussSolverTest, RejectedLineSearchRestoresLastAcceptedCoordinates) {
    double xValue = 1e-10;
    Variable x(&xValue);
    SparseLSMTask task({new Addition(new Multiplication(x.clone(), x.clone()), new Constant(1))}, {&x});
    SparseNewtonGaussSolver optimizer(10, 1e-14, 1e-14, 1e-20);
    optimizer.setTask(&task);
    optimizer.optimize();
    EXPECT_FALSE(optimizer.isConverged());
    EXPECT_EQ(optimizer.getIterationCount(), 0);
    EXPECT_DOUBLE_EQ(xValue, 1e-10);
    EXPECT_DOUBLE_EQ(optimizer.getResult()[0], xValue);
}

TEST(SparseNewtonGaussSolverTest, ReducedFactorRankLossDoesNotThrow) {
    double xValue = 0.0, yValue = 0.0;
    Variable x(&xValue), y(&yValue);
    auto residual = [&](double a, double b) {
        return new Subtraction(new Addition(new Multiplication(new Constant(a), x.clone()),
                                            new Multiplication(new Constant(b), y.clone())), new Constant(1));
    };
    SparseLSMTask task({residual(0.04, -6e-9), residual(-3e-12, 0), residual(-2e-5, 3e-12)}, {&x, &y});
    SparseNewtonGaussSolver optimizer;
    optimizer.setTask(&task);
    ASSERT_NO_THROW(optimizer.optimize());
    EXPECT_FALSE(optimizer.isConverged());  // The first and last targets are inconsistent.
    EXPECT_LE(optimizer.getCurrentError(), 3.0);
    EXPECT_EQ(optimizer.getResult(), task.getValues());
}

TEST(SparseNewtonGaussSolverTest, RejectsSplineTrialsOutsideDomain) {
    double x0 = 0, x1 = 1.1, x2 = 2.2, x3 = 3;
    double y0 = 0, y1 = 1.3, y2 = -0.6, y3 = 0.4;
    double targetX = 3, targetY = 0.4, t = 0.95;
    const std::vector<double> knots{0, 0, 0, 0, 1, 1, 1, 1};
    const std::vector<double> weights{1, 0.65, 1.6, 1};
    Variable argument(&t);
    SparseLSMTask task({
        new RationalBSplineError({&targetX, &x0, &x1, &x2, &x3, &t}, 3, knots, weights),
        new RationalBSplineError({&targetY, &y0, &y1, &y2, &y3, &t}, 3, knots, weights)},
        {&argument});
    SparseNewtonGaussSolver optimizer(100, 1e-12, 1e-12, 1e-14);
    optimizer.setTask(&task);
    ASSERT_NO_THROW(optimizer.optimize());
    EXPECT_TRUE(optimizer.isConverged());
    EXPECT_NEAR(t, 1, 1e-6);
    EXPECT_LE(t, 1);

    targetX = 4;
    t = 0.95;
    optimizer.setTask(&task);
    ASSERT_NO_THROW(optimizer.optimize());
    EXPECT_FALSE(optimizer.isConverged());
    EXPECT_GE(t, 0);
    EXPECT_LE(t, 1);
    EXPECT_EQ(optimizer.getResult(), task.getValues());
}
