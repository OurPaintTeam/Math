#include "gtest/gtest.h"

#include "SparseSystemTask.h"
#include "sparse/SparseNewtonSolver.h"

#include <cmath>
#include <memory>
#include <vector>

namespace {

struct SparseNonlinearSystem {
    double xValue = 3.0;
    double yValue = 0.0;
    double zValue = 1.0;
    Variable x;
    Variable y;
    Variable z;
    std::unique_ptr<SparseSystemTask> task;

    SparseNonlinearSystem()
        : x(&xValue), y(&yValue), z(&zValue)
    {
        std::vector<Function*> functions;
        functions.push_back(new Subtraction(
            new Multiplication(x.clone(), x.clone()),
            new Constant(4.0)));
        functions.push_back(new Addition(y.clone(), new Constant(3.0)));
        functions.push_back(new Subtraction(z.clone(), new Constant(4.0)));

        task = std::make_unique<SparseSystemTask>(
            functions,
            std::vector<Variable*>{&x, &y, &z});
    }
};

} // namespace

TEST(SparseNewtonSolverTest, ConvergesOnSparseNonlinearSystem) {
    SparseNonlinearSystem problem;
    SparseNewtonSolver optimizer(20, 1e-10, 1e-10, 1e-12, 1e-12);

    optimizer.setTask(problem.task.get());
    optimizer.optimize();

    const std::vector<double> result = optimizer.getResult();
    EXPECT_TRUE(optimizer.isConverged());
    ASSERT_EQ(result.size(), 3u);
    EXPECT_NEAR(result[0], 2.0, 1e-6);
    EXPECT_NEAR(result[1], -3.0, 1e-6);
    EXPECT_NEAR(result[2], 4.0, 1e-6);
    EXPECT_NEAR(optimizer.getCurrentError(), 0.0, 1e-8);
}

TEST(SparseNewtonSolverTest, RankDeficientSystemWithLargeCoefficients) {
    double xValue = 0, yValue = 0;
    Variable x(&xValue), y(&yValue);
    SparseSystemTask task({new Subtraction(
        new Multiplication(new Constant(1e8), new Addition(x.clone(), y.clone())),
        new Constant(2e8))}, {&x, &y});
    SparseNewtonSolver optimizer(30, 1e-10, 1e-12, 1e-8);
    optimizer.setTask(&task);
    EXPECT_NO_THROW(optimizer.optimize());
    EXPECT_TRUE(optimizer.isConverged());
    EXPECT_TRUE(std::isfinite(xValue));
    EXPECT_TRUE(std::isfinite(yValue));
    EXPECT_NEAR(xValue + yValue, 2, 1e-12);
}

TEST(SparseNewtonSolverTest, ConstantNonzeroResidualFailsWithoutMovingVariables) {
    double xValue = 4;
    Variable x(&xValue);
    SparseSystemTask task({new Constant(1)}, {&x});
    SparseNewtonSolver optimizer;
    optimizer.setTask(&task);
    EXPECT_NO_THROW(optimizer.optimize());
    EXPECT_FALSE(optimizer.isConverged());
    EXPECT_DOUBLE_EQ(xValue, 4);
    EXPECT_DOUBLE_EQ(optimizer.getCurrentError(), 1);
}
