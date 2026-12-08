#include "SparseQR.h"
#include <gtest/gtest.h>
#include <cmath>

namespace {

SparseMatrix<> permutedTriangular(size_t rows, size_t columns) {
    std::vector<Triplet<double>> entries;
    for (size_t column = 0; column < columns; ++column) {
        const size_t original = columns - 1 - column;
        entries.emplace_back(rows - 1 - column, original, 2 + 0.03 * (column % 5));
        if (column > 0) entries.emplace_back(rows - column, original, -0.1);
        if (column > 2) entries.emplace_back(rows + 2 - column, original, 0.08);
    }
    SparseMatrix<> result(rows, columns);
    result.setFromTriplets(entries.begin(), entries.end());
    return result;
}

Matrix<> dense(const SparseMatrix<>& input) {
    Matrix<> result(input.rows_size(), input.cols_size());
    for (size_t column = 0; column < input.cols_size(); ++column)
        for (SparseMatrix<>::InnerIterator entry(input, column); entry; ++entry)
            result(entry.row(), column) = entry.value();
    return result;
}

Matrix<> probes(size_t rows) {
    Matrix<> result(rows, 2);
    for (size_t row = 0; row < rows; ++row) {
        result(row, 0) = std::sin(0.23 * row);
        result(row, 1) = std::cos(0.31 * row);
    }
    return result;
}

void expectNear(const Matrix<>& actual, const Matrix<>& expected) {
    ASSERT_EQ(actual.rows_size(), expected.rows_size());
    ASSERT_EQ(actual.cols_size(), expected.cols_size());
    for (size_t row = 0; row < actual.rows_size(); ++row)
        for (size_t column = 0; column < actual.cols_size(); ++column)
            EXPECT_NEAR(actual(row, column), expected(row, column), 3e-11);
}

void expectOriginalCoordinates(const SparseMatrix<>& input, const SparseQR& factor) {
    const auto matrix = dense(input);
    Matrix<> permuted(input.rows_size(), input.cols_size());
    for (size_t row = 0; row < input.rows_size(); ++row)
        for (size_t column = 0; column < input.cols_size(); ++column)
            permuted(row, column) = matrix(row, factor.colsPermutation()[column]);
    expectNear(factor.Q() * factor.R(), permuted);
    const auto rhs = probes(input.rows_size());
    expectNear(factor.applyQt(factor.applyQ(rhs)), rhs);
    expectNear(factor.applyQ(factor.applyQt(rhs)), rhs);
    if (factor.rank() == input.cols_size()) {
        const auto expected = probes(input.cols_size());
        expectNear(factor.solve(matrix * expected, 0), expected);
    }
}

TEST(SparseQRSingleton, PermutedTallAndSquareFactorsKeepCoordinatesAcrossUpdatesAndCopies) {
    for (size_t rows : {24U, 29U}) {
        auto input = permutedTriangular(rows, 24);
        SparseQR factor(input);
        factor.qrRankRevealing();
        ASSERT_EQ(factor.rank(), 24U);
        expectOriginalCoordinates(input, factor);
        factor.qrRankRevealing();
        SparseQR copied(factor), moved(std::move(copied));
        expectOriginalCoordinates(input, moved);
        for (size_t column = 0; column < 24; ++column)
            input.coeffRef(rows - 24 + column, column) *= -0.7;
        factor.factorize(input);
        ASSERT_EQ(factor.rank(), 24U);
        copied = factor;
        moved = std::move(copied);
        expectOriginalCoordinates(input, moved);
        factor.qrRankRevealing();
        expectOriginalCoordinates(input, factor);
    }
}

TEST(SparseQRSingleton, ZeroPivotFallsBackWithTheSamePatternAndRecovers) {
    auto input = permutedTriangular(29, 24);
    const auto pattern = input.innerIndexData();
    SparseQR factor(input);
    factor.qrRankRevealing();
    input.coeffRef(19, 14) = 0;
    ASSERT_EQ(input.innerIndexData(), pattern);
    factor.setMatrix(input);
    factor.qrRankRevealing();
    ASSERT_EQ(factor.rank(), 23U);
    expectOriginalCoordinates(input, factor);
    const auto coefficients = factor.columnDependency(23);
    ASSERT_EQ(coefficients.size(), 23U);
    const auto matrix = dense(input);
    const auto& order = factor.colsPermutation();
    for (size_t row = 0; row < input.rows_size(); ++row) {
        double value = 0;
        for (size_t column = 0; column < coefficients.size(); ++column)
            value += matrix(row, order[column]) * coefficients[column];
        EXPECT_NEAR(value, matrix(row, order[23]), 3e-11);
    }
    factor.qrRankRevealing();
    expectOriginalCoordinates(input, factor);
    input.coeffRef(19, 14) = 3;
    factor.setMatrix(input);
    factor.qrRankRevealing();
    ASSERT_EQ(factor.rank(), 24U);
    expectOriginalCoordinates(input, factor);
}

TEST(SparseQRSingleton, OrdinaryQrKeepsWeakPivotsForRankOverrides) {
    auto input = permutedTriangular(24, 24);
    input.coeffRef(23, 23) = 1e-9;
    SparseQR factor(input);
    factor.setPivotThreshold(1e-5);
    factor.qr();
    EXPECT_EQ(factor.rank(), 23U);
    EXPECT_EQ(factor.rank(1e-12), 24U);
    expectOriginalCoordinates(input, factor);
}

TEST(SparseQRSingleton, TriangularFactorsNeedNoReflectorStorageAndCanRetryALimitedFailure) {
    constexpr size_t columns = 64;
    std::vector<Triplet<double>> entries;
    for (size_t column = 0; column < columns; ++column)
        entries.emplace_back(columns - 1 - column, column, 2 + 0.01 * column);
    SparseMatrix<> input(columns, columns);
    input.setFromTriplets(entries.begin(), entries.end());
    SparseQR factor(input);
    constexpr size_t factorBytes = columns * (sizeof(size_t) + sizeof(double));
    constexpr size_t budget = 2 * factorBytes;
    EXPECT_THROW(factor.qrRankRevealingWithStorageLimit(0), SparseQR::StorageLimitExceeded);
    EXPECT_EQ(factor.factorNonZeros(), 0U);
    EXPECT_THROW(factor.rank(), std::runtime_error);
    factor.qrRankRevealingWithStorageLimit(budget);
    ASSERT_EQ(factor.rank(), columns);
    EXPECT_EQ(factor.factorNonZeros(), columns);
    EXPECT_LE(factor.factorStorageBytes(), factorBytes);
    expectOriginalCoordinates(input, factor);
}

TEST(SparseQRSingleton, PartialPeelingKeepsTheGeneralFactorization) {
    Matrix<> matrix(24, 24);
    for (size_t row = 0; row < 24; ++row) matrix(row, row) = 2;
    matrix(23, 22) = 0.25;
    matrix(22, 23) = -0.1;
    const SparseMatrix<> input(matrix);
    SparseQR factor(input);
    factor.qrRankRevealing();
    ASSERT_EQ(factor.rank(), 24U);
    expectOriginalCoordinates(input, factor);
}

} // namespace
