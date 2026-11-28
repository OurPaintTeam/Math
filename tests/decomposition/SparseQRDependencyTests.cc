#include "SparseQR.h"
#include <gtest/gtest.h>
#include <algorithm>

namespace {

void expectDependencies(const SparseQR& qr, const Matrix<>& input) {
    const auto& permutation = qr.colsPermutation();
    for (size_t column = qr.rank(); column < input.cols_size(); ++column) {
        const auto coefficients = qr.columnDependency(column);
        ASSERT_EQ(coefficients.size(), qr.rank());
        for (size_t row = 0; row < input.rows_size(); ++row) {
            double reconstructed = 0;
            for (size_t basis = 0; basis < coefficients.size(); ++basis)
                reconstructed += coefficients[basis] * input(row, permutation[basis]);
            EXPECT_NEAR(reconstructed, input(row, permutation[column]), 1e-10);
        }
    }
}

TEST(SparseQRDependency, ReconstructsPermutedColumnsWithLateIndependentAndZeroColumns) {
    const Matrix<> input{{1, 2, 0, 1, 0, -3}, {1, 2, 0, 2, 0, -4}, {0, 0, 0, 0, 0, 0}};
    SparseQR qr{SparseMatrix<>(input)};
    qr.qrRankRevealing();
    ASSERT_EQ(qr.rank(), 2U);
    expectDependencies(qr, input);
}

TEST(SparseQRDependency, ZeroRankHasEmptyDependencies) {
    SparseQR qr{SparseMatrix<>(3, 4)};
    qr.qrRankRevealing();
    ASSERT_EQ(qr.rank(), 0U);
    for (size_t column = 0; column < 4; ++column) EXPECT_TRUE(qr.columnDependency(column).empty());
}

TEST(SparseQRDependency, CopyAndNumericalUpdateUseTheirOwnFactors) {
    Matrix<> input{{1, 2, 0}, {0, 0, 1}};
    SparseQR qr{SparseMatrix<>(input)};
    qr.qrRankRevealing();
    const SparseQR copy(qr);
    input(0, 1) = -3;
    qr.setMatrix(SparseMatrix<>(input));
    EXPECT_THROW(qr.columnDependency(2), std::runtime_error);
    qr.qrRankRevealing();
    expectDependencies(qr, input);
    expectDependencies(copy, {{1, 2, 0}, {0, 0, 1}});
}

TEST(SparseQRDependency, RejectsMissingFactorsAndNonDependentColumnIndices) {
    SparseQR qr{SparseMatrix<>(Matrix<>{{1, 2}, {0, 0}})};
    EXPECT_THROW(qr.columnDependency(1), std::runtime_error);
    qr.qrRankRevealing();
    EXPECT_THROW(qr.columnDependency(0), std::out_of_range);
    EXPECT_THROW(qr.columnDependency(2), std::out_of_range);
}

}
