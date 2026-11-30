#include "SparseQR.h"
#include <gtest/gtest.h>
#include <cmath>

namespace {

Matrix<> bandWithDependencies(size_t basis) {
    Matrix<> input(2 * basis + 2, basis + 6);
    for (size_t column = 0; column < basis; ++column) {
        const double first = 0.7 + 0.2 * std::sin(0.31 * column);
        const double second = 0.5 + 0.3 * std::cos(0.23 * column);
        input(2 * column, column) = -first;
        input(2 * column + 1, column) = -second;
        input(2 * column + 2, column) = first;
        input(2 * column + 3, column) = second;
    }
    for (size_t column = 0; column < 5; ++column)
        for (size_t row = 0; row < input.rows_size(); ++row)
            input(row, basis + column) = (column + 1) * input(row, 7 * column);
    return input;
}

void expectFactorsAndDependencies(const SparseQR& factor, const Matrix<>& input, size_t rank) {
    ASSERT_EQ(factor.rank(), rank);
    const auto& order = factor.colsPermutation();
    const auto product = factor.Q() * factor.R();
    for (size_t row = 0; row < input.rows_size(); ++row)
        for (size_t column = 0; column < input.cols_size(); ++column)
            EXPECT_NEAR(product(row, column), input(row, order[column]), 2e-11);
    for (size_t column = rank; column < input.cols_size(); ++column) {
        const auto coefficients = factor.columnDependency(column);
        ASSERT_EQ(coefficients.size(), rank);
        for (size_t row = 0; row < input.rows_size(); ++row) {
            double value = 0;
            for (size_t index = 0; index < rank; ++index)
                value += coefficients[index] * input(row, order[index]);
            EXPECT_NEAR(value, input(row, order[column]), 2e-11);
        }
    }
    Matrix<> probe(input.rows_size(), 2);
    for (size_t row = 0; row < probe.rows_size(); ++row) {
        probe(row, 0) = std::sin(0.17 * row);
        probe(row, 1) = std::cos(0.31 * row);
    }
    const auto inverse = factor.applyQt(factor.applyQ(probe));
    for (size_t row = 0; row < probe.rows_size(); ++row)
        for (size_t column = 0; column < probe.cols_size(); ++column)
            EXPECT_NEAR(inverse(row, column), probe(row, column), 2e-12);
}

TEST(SparseQRNumericReach, DeferredColumnsKeepTheSparseBasisAndDependencies) {
    auto input = bandWithDependencies(128);
    SparseQR factor{SparseMatrix<>(input)};
    for (double scale : {1.0, -2.0}) {
        const auto updated = input * scale;
        factor.setMatrix(SparseMatrix<>(updated));
        factor.setPivotThreshold(1e-9);
        factor.qrRankRevealing();
        expectFactorsAndDependencies(factor, updated, 128);
        const SparseQR copy(factor);
        expectFactorsAndDependencies(copy, updated, 128);
    }
}

TEST(SparseQRNumericReach, AcceptedForestIsRebuiltWhenNumericalRankChanges) {
    auto input = bandWithDependencies(40);
    SparseMatrix<> sparse(input);
    SparseQR factor(sparse);
    factor.setPivotThreshold(1e-9);
    for (double scale : {0.0, 1.0, -3.0}) {
        const auto original = bandWithDependencies(40);
        for (size_t row = 70; row < 74; ++row) {
            input(row, 35) = scale * original(row, 35);
            sparse.coeffRef(row, 35) = input(row, 35);
        }
        factor.setMatrix(sparse);
        factor.qrRankRevealing();
        expectFactorsAndDependencies(factor, input, scale == 0 ? 39 : 40);
    }
}

} // namespace
