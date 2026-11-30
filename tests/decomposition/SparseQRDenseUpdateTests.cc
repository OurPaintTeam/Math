#include "SparseQR.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>

namespace {

Matrix<> arrowMatrix(size_t columns) {
    Matrix<> result(2 * columns + 2, columns);
    for (size_t column = 0; column < columns; ++column) {
        result(0, column) = 1 + 0.1 * (column % 7);
        result(1, column) = 0.5 + 0.2 * (column % 3);
        result(2 * column + 2, column) = 2 + 0.05 * (column % 5);
        result(2 * column + 3, column) = -0.3;
    }
    return result;
}

Matrix<> blockArrowMatrix(size_t blocks) {
    Matrix<> result(2 * blocks + 4, 2 * blocks);
    for (size_t block = 0; block < blocks; ++block) {
        const auto column = 2 * block;
        for (size_t row = 0; row < 4; ++row) {
            result(row, column) = 0.5 + 0.1 * ((block + row) % 7);
            result(row, column + 1) = -0.25 - 0.1 * ((2 * block + row) % 5);
        }
        result(column + 4, column) = 2;
        result(column + 4, column + 1) = 0.25;
        result(column + 5, column) = -0.5;
        result(column + 5, column + 1) = 1.5;
    }
    return result;
}

void expectFactorization(const Matrix<>& input, const SparseQR& factor, size_t rank,
    double tolerance = 2e-10, double scale = 1) {
    ASSERT_EQ(factor.rank(), rank);
    const auto q = factor.Q();
    const auto r = factor.R() / scale;
    const auto product = q * r;
    const auto& order = factor.colsPermutation();
    auto sorted = order;
    std::ranges::sort(sorted);
    ASSERT_EQ(sorted.size(), input.cols_size());
    for (size_t column = 0; column < input.cols_size(); ++column) {
        ASSERT_EQ(sorted[column], column);
        for (size_t row = 0; row < input.rows_size(); ++row) {
            const double expected = input(row, order[column]) / scale;
            ASSERT_TRUE(std::isfinite(product(row, column)));
            EXPECT_NEAR(product(row, column), expected, tolerance * (1 + std::abs(expected)));
        }
    }
    const auto identity = q.transpose() * q;
    for (size_t row = 0; row < identity.rows_size(); ++row)
        for (size_t column = 0; column < identity.cols_size(); ++column)
            EXPECT_NEAR(identity(row, column), row == column ? 1 : 0, tolerance);
    for (size_t row = 0; row < r.rows_size(); ++row)
        for (size_t column = 0; column < std::min(row, r.cols_size()); ++column)
            EXPECT_NEAR(r(row, column), 0, tolerance);
}

void expectDependencies(const Matrix<>& input, const SparseQR& factor) {
    const auto& order = factor.colsPermutation();
    for (size_t column = factor.rank(); column < input.cols_size(); ++column) {
        const auto coefficients = factor.columnDependency(column);
        ASSERT_EQ(coefficients.size(), factor.rank());
        for (size_t row = 0; row < input.rows_size(); ++row) {
            long double reconstructed = 0;
            const long double expected = input(row, order[column]);
            long double magnitude = std::abs(expected);
            for (size_t basis = 0; basis < coefficients.size(); ++basis) {
                const auto contribution = static_cast<long double>(coefficients[basis]) * input(row, order[basis]);
                reconstructed += contribution;
                magnitude += std::abs(contribution);
            }
            EXPECT_LE(std::abs(reconstructed - expected), 2e-10L * (1 + magnitude));
        }
    }
}

TEST(SparseQRDenseUpdate, ArrowAndBlockArrowRetainTheirOriginalFactors) {
    for (const auto& input : {arrowMatrix(64), blockArrowMatrix(48)}) {
        SparseQR factor{SparseMatrix<>(input)};
        factor.setPivotThreshold(1e-10);
        factor.qrRankRevealing();
        expectFactorization(input, factor, input.cols_size());
        factor.qr();
        expectFactorization(input, factor, input.cols_size());
    }
}

TEST(SparseQRDenseUpdate, EqualSupportDependentColumnsPreserveACompleteWideBasis) {
    constexpr size_t rank = 48;
    Matrix<> input(rank + 8, 2 * rank + 3);
    for (size_t basis = 0; basis < rank; ++basis) {
        for (size_t row = 0; row < input.rows_size(); ++row) {
            const double value = row < rank ? 1 + (row == basis ? rank : 0)
                : 2 + 0.25 * std::sin(static_cast<double>(row + 3 * basis));
            input(row, 2 * basis) = value;
            input(row, 2 * basis + 1) = value * 2;
        }
    }
    SparseQR factor{SparseMatrix<>(input)};
    factor.setPivotThreshold(1e-9);
    factor.qrRankRevealing();
    expectFactorization(input, factor, rank);
    expectDependencies(input, factor);
}

TEST(SparseQRDenseUpdate, SamePatternNumericalUpdatesRefreshDenseFillAndCachedPermutations) {
    auto input = blockArrowMatrix(32);
    SparseQR factor{SparseMatrix<>(input)};
    factor.setPivotThreshold(1e-10);
    factor.analyze();
    factor.factorize();
    expectFactorization(input, factor, input.cols_size());
    const auto order = factor.colsPermutation();
    for (double scale : {-2.5, 0.5, 3.0}) {
        auto changed = input;
        for (size_t row = 0; row < changed.rows_size(); ++row)
            for (size_t column = 0; column < changed.cols_size(); ++column)
                changed(row, column) *= scale * (1 + 0.01 * (column % 3));
        factor.factorize(SparseMatrix<>(changed));
        EXPECT_EQ(factor.colsPermutation(), order);
        expectFactorization(changed, factor, changed.cols_size());
    }
}

TEST(SparseQRDenseUpdate, ExtremeScalesPreserveDenseFactorsAndKnownSolutionsOnReuse) {
    for (const auto& base : {arrowMatrix(64), blockArrowMatrix(32)}) {
        Matrix<> expected(base.cols_size(), 2);
        const double amplitude = 1.0 / (4 * base.cols_size());
        for (size_t row = 0; row < expected.rows_size(); ++row) {
            expected(row, 0) = (row % 2 ? 1 : -1) * amplitude;
            expected(row, 1) = std::sin(0.17 * row) * amplitude;
        }
        for (bool rankRevealing : {false, true}) {
            SparseQR factor{SparseMatrix<>(base)};
            factor.analyze();
            for (double scale : {1e-200, 1e200, -4e307}) {
                SCOPED_TRACE(scale);
                SCOPED_TRACE(rankRevealing);
                const auto input = base * scale;
                if (rankRevealing) {
                    factor.setMatrix(SparseMatrix<>(input));
                    factor.qrRankRevealing();
                } else factor.factorize(SparseMatrix<>(input));
                expectFactorization(input, factor, base.cols_size(), 2e-10, scale);
                const auto actual = factor.solve(input * expected, 0);
                for (size_t row = 0; row < expected.rows_size(); ++row)
                    for (size_t column = 0; column < expected.cols_size(); ++column) {
                        ASSERT_TRUE(std::isfinite(actual(row, column)));
                        EXPECT_NEAR(actual(row, column), expected(row, column), 2e-11);
                    }
            }
        }
    }
}

TEST(SparseQRDenseUpdate, BoundedDenseFillAndRetryRemainEquivalentToTheOrdinaryRequest) {
    const auto input = arrowMatrix(64);
    SparseQR ordinary{SparseMatrix<>(input)}, bounded{SparseMatrix<>(input)};
    ordinary.setPivotThreshold(1e-10);
    bounded.setPivotThreshold(1e-10);
    ordinary.qrRankRevealing();
    const size_t minimumRBytes = ordinary.factorNonZeros() * (sizeof(size_t) + sizeof(double));
    ASSERT_GT(minimumRBytes, 8192U);
    for (size_t limit : {size_t{8192}, minimumRBytes - 1}) {
        SCOPED_TRACE(limit);
        EXPECT_THROW(bounded.qrRankRevealingWithStorageLimit(limit), SparseQR::StorageLimitExceeded);
        EXPECT_EQ(bounded.factorNonZeros(), 0U);
        EXPECT_THROW(bounded.rank(), std::runtime_error);
    }
    bounded.qrRankRevealingWithStorageLimit(4 * 1024 * 1024);
    EXPECT_LE(bounded.factorStorageBytes(), 4U * 1024 * 1024);
    EXPECT_EQ(bounded.colsPermutation(), ordinary.colsPermutation());
    EXPECT_EQ(bounded.factorNonZeros(), ordinary.factorNonZeros());
    expectFactorization(input, bounded, input.cols_size());
}

TEST(SparseQRDenseUpdate, MultiRightHandSidesAndCopiesUseTheCurrentDenseFactors) {
    const auto input = blockArrowMatrix(32);
    Matrix<> solution(input.cols_size(), 3);
    for (size_t row = 0; row < solution.rows_size(); ++row)
        for (size_t column = 0; column < solution.cols_size(); ++column)
            solution(row, column) = 0.25 * static_cast<double>(row % 11) - column;
    const auto rhs = input * solution;
    SparseQR original{SparseMatrix<>(input)};
    original.qrRankRevealing();
    SparseQR copied(original);
    SparseQR moved(std::move(copied));
    original.setMatrix(SparseMatrix<>(input.rows_size(), input.cols_size()));
    original.qrRankRevealing();
    EXPECT_EQ(original.rank(), 0U);
    const auto actual = moved.solve(rhs, 0);
    for (size_t row = 0; row < solution.rows_size(); ++row)
        for (size_t column = 0; column < solution.cols_size(); ++column)
            EXPECT_NEAR(actual(row, column), solution(row, column), 2e-9);
}

TEST(SparseQRDenseUpdate, DeferredTinyPivotCanBeAcceptedAfterChangingTheThreshold) {
    constexpr size_t rank = 48;
    Matrix<> input(rank + 2, rank + 2);
    for (size_t row = 0; row < rank; ++row)
        for (size_t column = 0; column < rank; ++column)
            input(row, column) = 1 + (row == column ? rank : 0);
    input(rank, rank) = 1e-10;
    SparseQR factor{SparseMatrix<>(input)};
    factor.setPivotThreshold(1e-8);
    factor.qrRankRevealing();
    expectFactorization(input, factor, rank, 2e-9);
    factor.setPivotThreshold(1e-12);
    factor.qrRankRevealing();
    expectFactorization(input, factor, rank + 1);
    expectDependencies(input, factor);
}

} // namespace
