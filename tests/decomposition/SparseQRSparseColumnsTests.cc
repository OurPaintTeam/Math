#include "SparseQR.h"
#include <gtest/gtest.h>
#include <cmath>

namespace {

TEST(SparseQRSparseColumns, BandedColumnsPreserveTriangularEntriesAndRepeatedSolutions) {
    constexpr size_t columns = 128;
    Matrix<> input(columns + 4, columns), expected(columns, 2);
    for (size_t column = 0; column < columns; ++column) {
        input(column, column) = 2 + 0.01 * (column % 7);
        input(column + 1, column) = -0.25;
        input(column + 4, column) = 0.125;
        expected(column, 0) = std::sin(static_cast<double>(column));
        expected(column, 1) = 0.5 * static_cast<double>(column % 5) - 1;
    }
    SparseQR factor{SparseMatrix<>(input)};
    factor.analyze();
    for (double scale : {1.0, -2.0}) {
        const auto changed = input * scale;
        factor.factorize(SparseMatrix<>(changed));
        ASSERT_EQ(factor.rank(), columns);
        const auto solution = factor.solve(changed * expected, 0);
        for (size_t row = 0; row < columns; ++row)
            for (size_t rhs = 0; rhs < expected.cols_size(); ++rhs)
                EXPECT_NEAR(solution(row, rhs), expected(row, rhs), 2e-11);
    }
}

} // namespace
