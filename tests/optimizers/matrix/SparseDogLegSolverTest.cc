#include "gtest/gtest.h"

#include "SparseLSMTask.h"
#include "sparse/SparseDogLegSolver.h"

#include <memory>
#include <cmath>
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

} // namespace

TEST(SparseDogLegSolverTest, ConvergesOnSparseLinearLeastSquaresSystem) {
    SparseLinearProblem problem;
    SparseDogLegSolver optimizer(50, 10.0, 100.0, 1e-4, 1e-10, 1e-10, 1e-12);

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

TEST(SparseDogLegSolverTest, ConvergesOnRosenbrockWithRejectedSteps) {
    double xv = -1.2, yv = 1;
    Variable x(&xv), y(&yv);
    SparseLSMTask task({new Multiplication(new Constant(10), new Subtraction(y.clone(),
        new Power(x.clone(), new Constant(2)))), new Subtraction(new Constant(1), x.clone())}, {&x, &y});
    SparseDogLegSolver solver(100, 1, 1e16, 1e-4, 1e-10, 1e-10, 1e-14);
    solver.setTask(&task);
    solver.optimize();
    ASSERT_TRUE(solver.isConverged());
    EXPECT_NEAR(xv, 1, 1e-6);
    EXPECT_NEAR(yv, 1, 1e-6);
}

TEST(SparseDogLegSolverTest, SmallNonzeroGradientDoesNotStopFlatAngleResidual) {
    double value = 0.01;
    Variable x(&value);
    SparseLSMTask task({new Subtraction(new Cos(x.clone()), new Constant(1))}, {&x});
    SparseDogLegSolver solver(100, 1, 1e16, 1e-4, 1e-8, 1e-8, 1e-14);
    solver.setTask(&task);
    solver.optimize();
    EXPECT_TRUE(solver.isConverged());
    EXPECT_LE(task.getError(), 1e-14);
}

TEST(SparseDogLegSolverTest, RejectsDomainExceptionsAndNaNsThenConvergesWhenReused) {
    for (bool logarithm : {false, true}) {
        double value = 0.5;
        Variable x(&value);
        Function* residual = logarithm
            ? static_cast<Function*>(new Addition(new Ln(x.clone()), new Constant(5)))
            : static_cast<Function*>(new Subtraction(new Sqrt(x.clone()), new Constant(0.1)));
        SparseLSMTask task({residual}, {&x});
        SparseDogLegSolver solver(100, 1, 1e16, 1e-4, 1e-10, 1e-10, 1e-14);
        for (int attempt = 0; attempt < 2; ++attempt) {
            value = 0.5;
            solver.setTask(&task);
            ASSERT_NO_THROW(solver.optimize());
            ASSERT_TRUE(solver.isConverged());
            EXPECT_NEAR(value, logarithm ? std::exp(-5.0) : 0.01, 1e-7);
            EXPECT_DOUBLE_EQ(task.getError(), solver.getCurrentError());
            EXPECT_DOUBLE_EQ(solver.getResult()[0], value);
        }
    }
}

TEST(SparseDogLegSolverTest, RankDeficiencyAndResidualScalingDoNotRequireAnInverse) {
    for (double scale : {1e-6, 1.0, 1e4, 1e8}) {
        double xv = 0, yv = 0;
        Variable x(&xv), y(&yv);
        SparseLSMTask task({new Multiplication(new Constant(scale), new Subtraction(
            new Addition(x.clone(), y.clone()), new Constant(2)))}, {&x, &y});
        SparseDogLegSolver solver(100, 1, 1e16, 1e-4, 1e-10, 1e-10, 1e-14);
        solver.setTask(&task);
        ASSERT_NO_THROW(solver.optimize());
        EXPECT_TRUE(solver.isConverged()) << scale;
        EXPECT_NEAR(xv, 1, 1e-7);
        EXPECT_NEAR(yv, 1, 1e-7);
    }
}

TEST(SparseDogLegSolverTest, IllConditionedFullRankJacobianKeepsItsIndependentDirection) {
    double xv = 0, yv = 0;
    Variable x(&xv), y(&yv);
    SparseLSMTask task({new Multiplication(new Constant(1e7), new Subtraction(
        new Addition(x.clone(), y.clone()), new Constant(2))),
        new Subtraction(y.clone(), new Constant(1))}, {&x, &y});
    SparseDogLegSolver solver(100, 1, 1e16, 1e-4, 1e-10, 1e-10, 1e-14);
    solver.setTask(&task);
    solver.optimize();
    EXPECT_TRUE(solver.isConverged());
    EXPECT_NEAR(xv, 1, 1e-6);
    EXPECT_NEAR(yv, 1, 1e-6);
}

TEST(SparseDogLegSolverTest, LargeResidualScaleDoesNotHideUnusedCoordinatesDuringRegularization) {
    double xv = 0, yv = 3;
    Variable x(&xv), y(&yv);
    SparseLSMTask task({new Multiplication(new Constant(1e14),
        new Subtraction(x.clone(), new Constant(2)))}, {&x, &y});
    SparseDogLegSolver solver;
    solver.setTask(&task);
    ASSERT_NO_THROW(solver.optimize());
    EXPECT_TRUE(solver.isConverged());
    EXPECT_DOUBLE_EQ(xv, 2);
    EXPECT_DOUBLE_EQ(yv, 3);
}

TEST(SparseDogLegSolverTest, CoordinateUnitsAndLargeDistancesDoNotLimitProgress) {
    for (double scale : {1e-9, 1.0, 1e9}) {
        for (double target : {2.0, 20000.0}) {
            double value = 0;
            Variable x(&value);
            SparseLSMTask task({new Subtraction(new Division(x.clone(), new Constant(scale)), new Constant(target))}, {&x});
            SparseDogLegSolver solver;
            solver.setTask(&task);
            solver.optimize();
            EXPECT_TRUE(solver.isConverged());
            EXPECT_NEAR(value / scale, target, 1e-6);
        }
    }
}

namespace {
class CountingFunction : public Unary {
    int* evaluations;
    bool counted;
public:
    CountingFunction(Function* function, int* evaluations, bool counted = false)
        : Unary(function), evaluations(evaluations), counted(counted) {}
    double evaluate() const override { if (counted) ++*evaluations; return operand->evaluate(); }
    Function* derivative(Variable* variable) const override {
        return new CountingFunction(operand->derivative(variable), evaluations, true);
    }
    Function* clone() const override { return new CountingFunction(operand->clone(), evaluations, counted); }
    std::string to_string() const override { return operand->to_string(); }
};
}

TEST(SparseDogLegSolverTest, RejectedStepsReuseTheLinearizationAndCountAgainstTheBudget) {
    for (int budget : {1, 2}) {
        double value = 0.1;
        int derivativeEvaluations = 0;
        Variable x(&value);
        SparseLSMTask task({new CountingFunction(new Subtraction(new Power(x.clone(), new Constant(2)),
            new Constant(1)), &derivativeEvaluations)}, {&x});
        SparseDogLegSolver solver(budget, 2.0);
        solver.setTask(&task);
        solver.optimize();
        EXPECT_EQ(solver.getIterationCount(), budget);
        EXPECT_EQ(derivativeEvaluations, 1);
        EXPECT_FALSE(solver.isConverged());
        if (budget == 1) EXPECT_DOUBLE_EQ(value, 0.1);
        else EXPECT_LT(task.getError(), 0.9801);
        EXPECT_DOUBLE_EQ(task.getError(), solver.getCurrentError());
    }
}

TEST(SparseDogLegSolverTest, DoesNotReportAnUnsatisfiedStationaryPointAsSuccess) {
    double value = 0;
    Variable x(&value);
    SparseLSMTask task({new Addition(new Power(x.clone(), new Constant(2)), new Constant(1))}, {&x});
    SparseDogLegSolver solver;
    solver.setTask(&task);
    solver.optimize();
    EXPECT_FALSE(solver.isConverged());
    EXPECT_DOUBLE_EQ(value, 0);
    EXPECT_DOUBLE_EQ(solver.getCurrentError(), 1);
}
