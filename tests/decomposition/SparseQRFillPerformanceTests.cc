#include "SparseQR.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

namespace {

struct Case {
    std::string shape;
    size_t columns;
};

SparseMatrix<> matrixFor(const Case& configuration) {
    const auto columns = configuration.columns;
    const auto rows = configuration.shape == "arrow" || configuration.shape == "paired_band" ? 2 * columns + 2
        : configuration.shape == "block" ? columns + 4 : columns + 1;
    std::vector<Triplet<double>> entries;
    for (size_t column = 0; column < columns; ++column) {
        if (configuration.shape == "chain") {
            entries.emplace_back(column, column, -1);
            entries.emplace_back(column + 1, column, 1);
        } else if (configuration.shape == "paired_band") {
            const double a = 0.7 + 0.2 * std::sin(0.31 * column);
            const double b = 0.5 + 0.3 * std::cos(0.23 * column);
            entries.emplace_back(2 * column, column, -a);
            entries.emplace_back(2 * column + 1, column, -b);
            entries.emplace_back(2 * column + 2, column, a);
            entries.emplace_back(2 * column + 3, column, b);
        } else if (configuration.shape == "arrow") {
            const double a = 0.7 + 0.2 * std::sin(0.31 * column);
            const double b = 0.5 + 0.3 * std::cos(0.23 * column);
            entries.emplace_back(0, column, -a);
            entries.emplace_back(1, column, -b);
            entries.emplace_back(2 * column + 2, column, a);
            entries.emplace_back(2 * column + 3, column, b);
        } else {
            const auto block = column / 2, offset = column % 2;
            const double a = offset ? 0.3 + 0.1 * std::sin(0.37 * block) : 0.9;
            const double b = offset ? 0.9 : 0.2 + 0.1 * std::cos(0.41 * block);
            entries.emplace_back(2 * offset, column, -a);
            entries.emplace_back(2 * offset + 1, column, -b);
            entries.emplace_back(2 * block + 4, column, a);
            entries.emplace_back(2 * block + 5, column, b);
        }
    }
    SparseMatrix<> result(rows, columns);
    result.setFromTriplets(entries.begin(), entries.end());
    return result;
}

template<class Operation>
double milliseconds(Operation operation) {
    const auto start = std::chrono::steady_clock::now();
    operation();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

class SparseQRFillPerformance : public ::testing::TestWithParam<Case> {};

TEST_P(SparseQRFillPerformance, FactorizationAndReusePreserveKnownSolutions) {
    const auto configuration = GetParam();
    const auto input = matrixFor(configuration);
    SparseQR factor(input);
    factor.setPivotThreshold(1e-8);
    const double analysis = milliseconds([&] { factor.analyze(); });
    std::array<double, 3> timings{};
    for (auto& elapsed : timings) {
        elapsed = milliseconds([&] { factor.qrRankRevealing(); });
        ASSERT_EQ(factor.rank(), input.cols_size());
    }
    std::ranges::sort(timings);
    Matrix<> expected(input.cols_size(), 1), rhs(input.rows_size(), 1);
    for (size_t column = 0; column < input.cols_size(); ++column) {
        expected(column, 0) = std::sin(0.17 * column);
        for (SparseMatrix<>::InnerIterator it(input, column); it; ++it)
            rhs(it.row(), 0) += it.value() * expected(column, 0);
    }
    const auto solution = factor.solve(rhs, 0);
    for (size_t row = 0; row < solution.rows_size(); ++row)
        EXPECT_NEAR(solution(row, 0), expected(row, 0), 1e-8);
    std::cout << "sparse_qr_fill shape=" << configuration.shape << " columns=" << configuration.columns
        << " rank=" << factor.rank() << " nnz_r=" << factor.factorNonZeros()
        << " factor_bytes=" << factor.factorStorageBytes() << " analyze_ms=" << analysis
        << " numeric_median_ms=" << timings[1] << '\n';
}

std::vector<Case> cases() {
    std::vector<Case> result;
    for (const auto* shape : {"arrow", "block", "chain", "paired_band"})
        for (size_t columns : {128, 512, 1024, 2048}) result.push_back({shape, columns});
    return result;
}

INSTANTIATE_TEST_SUITE_P(Cases, SparseQRFillPerformance, ::testing::ValuesIn(cases()),
    [](const ::testing::TestParamInfo<Case>& info) { return info.param.shape + std::to_string(info.param.columns); });

} // namespace
