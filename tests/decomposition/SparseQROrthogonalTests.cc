#include "SparseQR.h"
#include <gtest/gtest.h>
#include <cmath>
#include <limits>

namespace {

Matrix<> rightHandSides(size_t rows, size_t columns = 4) {
    Matrix<> result(rows, columns);
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column)
            result(row, column) = std::sin(static_cast<double>(2 * row + column)) + 0.1 * row;
    return result;
}

void expectNear(const Matrix<>& actual, const Matrix<>& expected, double tolerance = 2e-10) {
    ASSERT_EQ(actual.rows_size(), expected.rows_size());
    ASSERT_EQ(actual.cols_size(), expected.cols_size());
    for (size_t row = 0; row < actual.rows_size(); ++row)
        for (size_t column = 0; column < actual.cols_size(); ++column) {
            ASSERT_TRUE(std::isfinite(actual(row, column)));
            EXPECT_NEAR(actual(row, column), expected(row, column), tolerance);
        }
}

void expectOperator(const Matrix<>& input, const SparseQR& factor) {
    const auto rhs = rightHandSides(input.rows_size());
    const auto original = rhs;
    expectNear(factor.applyQt(factor.applyQ(rhs)), rhs);
    expectNear(factor.applyQ(factor.applyQt(rhs)), rhs);
    EXPECT_EQ(rhs, original);
    Matrix<> permuted(input.rows_size(), input.cols_size());
    for (size_t row = 0; row < input.rows_size(); ++row)
        for (size_t column = 0; column < input.cols_size(); ++column)
            permuted(row, column) = input(row, factor.colsPermutation()[column]);
    const auto transformed = factor.applyQt(permuted);
    const auto r = factor.R();
    for (size_t row = 0; row < input.rows_size(); ++row)
        for (size_t column = 0; column < input.cols_size(); ++column)
            EXPECT_NEAR(transformed(row, column), row < r.rows_size() ? r(row, column) : 0, 2e-10);
}

TEST(SparseQROrthogonal, FullRowSpaceOperatorsApplyToTallAndWideRightHandSides) {
    for (const auto& input : {
             Matrix<>{{1, 2, 0}, {2, 0, 1}, {0, 3, 1}, {1, 1, 1}, {2, -1, 0}, {0, 1, 2}},
             Matrix<>{{1, 2, 0, 3, 0}, {1, 2, 0, 4, 0}, {0, 0, 0, 0, 0}}}) {
        SparseQR factor{SparseMatrix<>(input)};
        factor.qrRankRevealing();
        expectOperator(input, factor);
        const auto identity = Matrix<>::identity(input.rows_size(), input.rows_size());
        const auto fullQ = factor.applyQ(identity);
        expectNear(fullQ.transpose() * fullQ, identity);
        expectNear(factor.applyQt(identity), fullQ.transpose());
        const auto rhs = rightHandSides(input.rows_size(), input.rows_size() + 3);
        expectNear(factor.applyQ(rhs), fullQ * rhs);
        expectNear(factor.applyQt(rhs), fullQ.transpose() * rhs);
    }
}

TEST(SparseQROrthogonal, ZeroRankFactorizationActsAsIdentityWithoutThinQTruncation) {
    SparseQR factor{SparseMatrix<>(7, 3)};
    factor.qrRankRevealing();
    ASSERT_EQ(factor.rank(), 0U);
    const auto rhs = rightHandSides(7);
    EXPECT_EQ(factor.applyQ(rhs), rhs);
    EXPECT_EQ(factor.applyQt(rhs), rhs);
    EXPECT_EQ(factor.applyQ(Matrix<>(7, 0)).rows_size(), 7U);
    EXPECT_EQ(factor.applyQt(Matrix<>(7, 0)).cols_size(), 0U);
}

TEST(SparseQROrthogonal, RankDeferralsKeepTheOriginalRowTransformation) {
    Matrix<> input(64, 96);
    for (size_t column = 0; column < 48; ++column)
        for (size_t row = 0; row < input.rows_size(); ++row) {
            const double value = row < 48 ? 1 + (row == column ? 48 : 0)
                : 2 + 0.25 * std::sin(static_cast<double>(row + 3 * column));
            input(row, 2 * column) = value;
            input(row, 2 * column + 1) = value * 2;
        }
    SparseQR factor{SparseMatrix<>(input)};
    factor.qrRankRevealing();
    ASSERT_EQ(factor.rank(), 48U);
    expectOperator(input, factor);
}

TEST(SparseQROrthogonal, OperatorsRejectMissingInvalidatedOrMismatchedFactors) {
    const SparseMatrix<> input{Matrix<>{{1, 2}, {0, 1}, {2, 0}}};
    SparseQR factor(input);
    const auto rhs = rightHandSides(3);
    EXPECT_THROW(factor.applyQ(rhs), std::runtime_error);
    EXPECT_THROW(factor.applyQt(rhs), std::runtime_error);
    factor.qrRankRevealing();
    EXPECT_THROW(factor.applyQ(Matrix<>(2, 1)), std::invalid_argument);
    EXPECT_THROW(factor.applyQt(Matrix<>(4, 1)), std::invalid_argument);
    factor.setMatrix(input);
    EXPECT_THROW(factor.applyQ(rhs), std::runtime_error);
    EXPECT_THROW(factor.applyQt(rhs), std::runtime_error);
}

TEST(SparseQROrthogonal, CopyMoveAndNumericalRefactorizationOwnTheirTransformations) {
    Matrix<> input{{1, 2}, {0, 1}, {2, 0}};
    SparseQR original{SparseMatrix<>(input)};
    original.qrRankRevealing();
    SparseQR copy(original);
    SparseQR moved(std::move(copy));
    input(2, 0) = -3;
    original.factorize(SparseMatrix<>(input));
    expectOperator(input, original);
    expectOperator(Matrix<>{{1, 2}, {0, 1}, {2, 0}}, moved);
}

TEST(SparseQROrthogonal, StorageFailureCannotExposePartialOrthogonalFactors) {
    SparseMatrix<> input(65, 64);
    std::vector<Triplet<double>> entries;
    for (size_t column = 0; column < input.cols_size(); ++column) {
        entries.emplace_back(0, column, 1);
        entries.emplace_back(column + 1, column, -1);
    }
    input.setFromTriplets(entries.begin(), entries.end());
    SparseQR factor(input);
    const auto rhs = rightHandSides(input.rows_size());
    EXPECT_THROW(factor.qrRankRevealingWithStorageLimit(8192), SparseQR::StorageLimitExceeded);
    EXPECT_THROW(factor.applyQ(rhs), std::runtime_error);
    EXPECT_THROW(factor.applyQt(rhs), std::runtime_error);
    factor.qrRankRevealingWithStorageLimit(1024 * 1024);
    expectNear(factor.applyQt(factor.applyQ(rhs)), rhs);
}

TEST(SparseQROrthogonal, NearMaximumRightHandSidesAvoidOverflowingIntermediateUpdates) {
    SparseQR factor{SparseMatrix<>(Matrix<>{{1e308, 1e308}})};
    factor.qrRankRevealing();
    const Matrix<> rhs{{1e308, -1e308}};
    const auto restored = factor.applyQ(factor.applyQt(rhs));
    for (size_t column = 0; column < rhs.cols_size(); ++column) {
        ASSERT_TRUE(std::isfinite(restored(0, column)));
        EXPECT_NEAR(restored(0, column) / 1e308, rhs(0, column) / 1e308, 2e-15);
    }
}

TEST(SparseQROrthogonal, UnrepresentableNormCannotExposePartialOrthogonalFactors) {
    Matrix<> input(2, 1);
    input(0, 0) = input(1, 0) = std::numeric_limits<double>::max();
    SparseQR factor{SparseMatrix<>(input)};
    EXPECT_THROW(factor.qrRankRevealing(), std::overflow_error);
    const auto rhs = rightHandSides(2);
    EXPECT_THROW(factor.applyQ(rhs), std::runtime_error);
    EXPECT_THROW(factor.applyQt(rhs), std::runtime_error);
}

} // namespace
