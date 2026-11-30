#include "SparseQR.h"
#include <gtest/gtest.h>
#include <cmath>
#include <limits>

namespace {

SparseMatrix<> privateRows(size_t columns) {
    std::vector<Triplet<double>> values;
    for (size_t column = 0; column < columns; ++column) {
        values.emplace_back(0, column, 1 + 0.1 * (column % 7));
        values.emplace_back(1, column, 0.5 + 0.1 * (column % 3));
        values.emplace_back(2 * column + 2, column, 2 + 0.05 * (column % 5));
        values.emplace_back(2 * column + 3, column, -0.3);
    }
    SparseMatrix<> result(2 * columns + 2, columns);
    result.setFromTriplets(values.begin(), values.end());
    return result;
}

Matrix<> dense(const SparseMatrix<>& input) {
    Matrix<> result(input.rows_size(), input.cols_size());
    for (size_t column = 0; column < input.cols_size(); ++column)
        for (SparseMatrix<>::InnerIterator entry(input, column); entry; ++entry)
            result(entry.row(), column) = entry.value();
    return result;
}

void expectRowOperators(const SparseQR& factor, size_t rows) {
    Matrix<> identity(rows, rows);
    for (size_t row = 0; row < rows; ++row) identity(row, row) = 1;
    const auto inverse = factor.applyQt(factor.applyQ(identity));
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < rows; ++column)
            EXPECT_NEAR(inverse(row, column), row == column ? 1 : 0, 3e-12);
}

void expectOriginalFactors(const SparseQR& factor, const SparseMatrix<>& input) {
    ASSERT_EQ(factor.rank(), input.cols_size());
    const auto matrix = dense(input);
    const auto product = factor.Q() * factor.R();
    const auto& order = factor.colsPermutation();
    for (size_t row = 0; row < input.rows_size(); ++row)
        for (size_t column = 0; column < input.cols_size(); ++column)
            EXPECT_NEAR(product(row, column), matrix(row, order[column]), 2e-10);
    Matrix<> expected(input.cols_size(), 2);
    for (size_t row = 0; row < expected.rows_size(); ++row) {
        expected(row, 0) = 0.01 * std::sin(0.17 * row);
        expected(row, 1) = 0.01 * std::cos(0.31 * row);
    }
    const auto solution = factor.solve(matrix * expected, 0);
    for (size_t row = 0; row < expected.rows_size(); ++row)
        for (size_t column = 0; column < expected.cols_size(); ++column)
            EXPECT_NEAR(solution(row, column), expected(row, column), 2e-11);
    expectRowOperators(factor, input.rows_size());
}

TEST(SparseQRPrivateRows, FactorStorageStaysWithinTheTriangularStorageBudget) {
    const auto input = privateRows(64);
    SparseQR factor(input);
    const size_t triangularBytes = 64 * 65 / 2 * (sizeof(size_t) + sizeof(double));
    const size_t budget = 3 * triangularBytes + 64 * 256;
    factor.qrRankRevealingWithStorageLimit(budget);
    EXPECT_LE(factor.factorStorageBytes(), budget);
    expectOriginalFactors(factor, input);
}

TEST(SparseQRPrivateRows, RepeatedUpdatesAndCopiesKeepOriginalRowCoordinates) {
    auto input = privateRows(24);
    SparseQR factor(input);
    factor.qrRankRevealing();
    factor.qrRankRevealing();
    SparseQR copied(factor), moved(std::move(copied));
    expectOriginalFactors(moved, input);
    for (size_t column = 0; column < input.cols_size(); ++column) {
        input.coeffRef(2 * column + 2, column) *= -0.5;
        input.coeffRef(2 * column + 3, column) *= 3;
    }
    factor.factorize(input);
    expectOriginalFactors(factor, input);
    copied = factor;
    moved = std::move(copied);
    expectOriginalFactors(moved, input);
}

TEST(SparseQRPrivateRows, ExplicitZerosKeepTheCachedPatternAndValidRowOperators) {
    auto input = privateRows(24);
    const auto pattern = input.innerIndexData();
    SparseQR factor(input);
    factor.qrRankRevealing();
    input.coeffRef(8, 3) = 0;
    input.coeffRef(9, 3) = 0;
    ASSERT_EQ(input.innerIndexData(), pattern);
    factor.factorize(input);
    expectOriginalFactors(factor, input);
    factor.qrRankRevealing();
    expectOriginalFactors(factor, input);
}

TEST(SparseQRPrivateRows, SubnormalValuesPreserveOrthogonalRowTransforms) {
    constexpr size_t columns = 16;
    const double tiny = std::numeric_limits<double>::denorm_min();
    std::vector<Triplet<double>> values;
    for (size_t column = 0; column < columns; ++column) {
        values.emplace_back(2 * column, column, tiny);
        values.emplace_back(2 * column + 1, column, tiny);
    }
    SparseMatrix<> input(2 * columns, columns);
    input.setFromTriplets(values.begin(), values.end());
    SparseQR factor(input);
    factor.setPivotThreshold(0);
    factor.qrRankRevealing();
    EXPECT_EQ(factor.rank(), columns);
    expectRowOperators(factor, input.rows_size());
}

} // namespace
