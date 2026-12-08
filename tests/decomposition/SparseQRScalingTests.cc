#include "SparseQR.h"
#include <gtest/gtest.h>
#include <cmath>
#include <limits>

namespace {

void expectScaledFactorization(const Matrix<>& base, double scale, bool explicitThreshold) {
    const auto input = base * scale;
    SparseQR factor{SparseMatrix<>(input)};
    if (explicitThreshold) factor.setPivotThreshold(0);
    factor.qrRankRevealing();
    ASSERT_EQ(factor.rank(), base.cols_size());
    const auto q = factor.Q();
    const auto r = factor.R();
    const auto reconstructed = q * r;
    const auto& order = factor.colsPermutation();
    for (size_t row = 0; row < input.rows_size(); ++row) {
        for (size_t column = 0; column < input.cols_size(); ++column) {
            ASSERT_TRUE(std::isfinite(reconstructed(row, column)));
            EXPECT_NEAR(static_cast<double>(static_cast<long double>(reconstructed(row, column)) / scale),
                base(row, order[column]), 4e-12);
        }
    }
    const auto identity = q.transpose() * q;
    for (size_t row = 0; row < identity.rows_size(); ++row)
        for (size_t column = 0; column < identity.cols_size(); ++column)
            EXPECT_NEAR(identity(row, column), row == column ? 1 : 0, 2e-12);
    Matrix<> solution(base.cols_size(), 2);
    for (size_t row = 0; row < solution.rows_size(); ++row) {
        solution(row, 0) = 1 + row;
        solution(row, 1) = -0.5 * (1 + row);
    }
    const auto actual = factor.solve(input * solution, 0);
    for (size_t row = 0; row < solution.rows_size(); ++row)
        for (size_t column = 0; column < solution.cols_size(); ++column) {
            ASSERT_TRUE(std::isfinite(actual(row, column)));
            EXPECT_NEAR(actual(row, column), solution(row, column), 2e-11);
        }
}

TEST(SparseQRScaling, ExtremeFiniteDiagonalScalesDoNotOverflowOrUnderflowReflectors) {
    const Matrix<> base{{3, 0}, {0, -4}};
    for (double scale : {1e-200, 1e200})
        for (bool explicitThreshold : {false, true})
            expectScaledFactorization(base, scale, explicitThreshold);
}

TEST(SparseQRScaling, ExtremeFiniteTallScalesPreserveNonorthogonalColumnsAndSolutions) {
    const Matrix<> base{{3, 1, 0}, {4, -2, 0}, {0, 2, 5}, {0, 0, 12}};
    for (double scale : {1e-200, 1e200})
        for (bool explicitThreshold : {false, true})
            expectScaledFactorization(base, scale, explicitThreshold);
}

TEST(SparseQRScaling, NearMaximumDeferredColumnKeepsARepresentableDependency) {
    const Matrix<> input{{1e308, 1e308}};
    SparseQR factor{SparseMatrix<>(input)};
    factor.qrRankRevealing();
    ASSERT_EQ(factor.rank(), 1U);
    ASSERT_EQ(factor.columnDependency(1).size(), 1U);
    EXPECT_NEAR(factor.columnDependency(1).front(), 1, 2e-15);
    const auto r = factor.R();
    for (size_t column = 0; column < r.cols_size(); ++column) EXPECT_TRUE(std::isfinite(r(0, column)));
    const auto reconstructed = factor.Q() * r;
    for (size_t column = 0; column < input.cols_size(); ++column)
        EXPECT_NEAR(reconstructed(0, column) / 1e308, 1, 2e-15);
}

TEST(SparseQRScaling, NearMaximumMixedColumnsKeepFiniteFactorsAndSolutions) {
    const Matrix<> base{{0.8, 0.8}, {0.6, -0.6}};
    const auto input = base * 1e308;
    SparseQR factor{SparseMatrix<>(input)};
    factor.qrRankRevealing();
    ASSERT_EQ(factor.rank(), 2U);
    const auto reconstructed = factor.Q() * factor.R();
    for (size_t row = 0; row < input.rows_size(); ++row)
        for (size_t column = 0; column < input.cols_size(); ++column) {
            ASSERT_TRUE(std::isfinite(reconstructed(row, column)));
            EXPECT_NEAR(reconstructed(row, column) / 1e308,
                base(row, factor.colsPermutation()[column]), 3e-15);
        }
    Matrix<> solution(2, 1);
    solution(0, 0) = 0.25;
    solution(1, 0) = -0.125;
    const auto actual = factor.solve(input * solution, 0);
    for (size_t row = 0; row < solution.rows_size(); ++row) {
        ASSERT_TRUE(std::isfinite(actual(row, 0)));
        EXPECT_NEAR(actual(row, 0), solution(row, 0), 3e-15);
    }
}

TEST(SparseQRScaling, UnrepresentableColumnNormRejectsPartialFactorsAndAllowsRetry) {
    Matrix<> input(2, 1);
    input(0, 0) = input(1, 0) = std::numeric_limits<double>::max();
    SparseQR factor{SparseMatrix<>(input)};
    EXPECT_THROW(factor.qrRankRevealing(), std::overflow_error);
    EXPECT_EQ(factor.factorNonZeros(), 0U);
    EXPECT_THROW(factor.rank(), std::runtime_error);
    input(0, 0) = 3;
    input(1, 0) = 4;
    factor.setMatrix(SparseMatrix<>(input));
    factor.qrRankRevealing();
    EXPECT_EQ(factor.rank(), 1U);
    EXPECT_NEAR(std::abs(factor.R()(0, 0)), 5, 1e-14);
}

TEST(SparseQRScaling, NonfiniteUpperEntriesCannotBeSilentlyDropped) {
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        for (bool explicitThreshold : {false, true}) {
            SparseQR factor{SparseMatrix<>(Matrix<>{{1, value}, {0, 1}})};
            if (explicitThreshold) factor.setPivotThreshold(0);
            EXPECT_THROW(factor.qrRankRevealing(), std::invalid_argument);
            EXPECT_EQ(factor.factorNonZeros(), 0U);
            EXPECT_THROW(factor.rank(), std::runtime_error);
            factor.setMatrix(SparseMatrix<>(Matrix<>{{1, 2}, {0, 1}}));
            factor.qr();
            EXPECT_EQ(factor.rank(), 2U);
        }
    }
}

TEST(SparseQRScaling, FiniteThresholdDoesNotRequireARepresentableWholeInputColumnNorm) {
    const double largest = std::numeric_limits<double>::max();
    const Matrix<> input{{1, largest}, {0, largest}};
    for (bool revealing : {false, true}) {
        SparseQR factor{SparseMatrix<>(input)};
        if (revealing) {
            factor.setPivotThreshold(0);
            factor.qrRankRevealing();
        } else factor.qr();
        const auto reconstructed = factor.Q() * factor.R();
        for (size_t column = 0; column < input.cols_size(); ++column)
            for (size_t row = 0; row < input.rows_size(); ++row) {
                ASSERT_TRUE(std::isfinite(reconstructed(row, column)));
                const double expected = input(row, factor.colsPermutation()[column]);
                EXPECT_NEAR(reconstructed(row, column) / largest, expected / largest, 3e-15);
            }
    }
}

} // namespace
