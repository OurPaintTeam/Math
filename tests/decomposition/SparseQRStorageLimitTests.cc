#include "SparseQR.h"
#include <gtest/gtest.h>
#include <concepts>

namespace {

static_assert(std::same_as<decltype(&SparseQR::qrRankRevealing), void (SparseQR::*)()>);

constexpr size_t entryBytes = sizeof(size_t) + sizeof(double);

TEST(SparseQRStorageLimit, ExactSingleEntryBudgetIncludesTheReorderingCopy) {
    Matrix<> input(1, 1);
    input(0, 0) = 1;
    SparseQR qr{SparseMatrix<>(input)};
    EXPECT_THROW(qr.qrRankRevealingWithStorageLimit(3 * entryBytes - 1), SparseQR::StorageLimitExceeded);
    EXPECT_EQ(qr.factorNonZeros(), 0U);
    EXPECT_THROW(qr.rank(), std::runtime_error);
    qr.qrRankRevealingWithStorageLimit(3 * entryBytes);
    EXPECT_EQ(qr.rank(), 1U);
    EXPECT_EQ(qr.factorNonZeros(), 1U);
    EXPECT_LE(qr.factorStorageBytes(), 3 * entryBytes);
}

TEST(SparseQRStorageLimit, GrowingReflectorsAreCheckedBeforeStoringTheirEntries) {
    std::vector<Triplet<double>> entries;
    for (size_t row = 0; row < 64; ++row) entries.emplace_back(row, 0, 1);
    SparseMatrix<> input(64, 1);
    input.setFromTriplets(entries.begin(), entries.end());
    SparseQR qr(input);
    EXPECT_THROW(qr.qrRankRevealingWithStorageLimit(2 * entryBytes), SparseQR::StorageLimitExceeded);
    EXPECT_LE(qr.factorStorageBytes(), 2 * entryBytes);
    EXPECT_THROW(qr.leadingBlockReciprocalConditionBound(), std::runtime_error);
    qr.qrRankRevealingWithStorageLimit(128 * entryBytes);
    EXPECT_EQ(qr.rank(), 1U);
}

TEST(SparseQRStorageLimit, SparseInputWithDenseFillStopsAndCanBeRetried) {
    std::vector<Triplet<double>> entries;
    for (size_t column = 0; column < 64; ++column) {
        entries.emplace_back(0, column, -1);
        entries.emplace_back(column + 1, column, 1);
    }
    SparseMatrix<> input(65, 64);
    input.setFromTriplets(entries.begin(), entries.end());
    SparseQR qr(input);
    EXPECT_THROW(qr.qrRankRevealingWithStorageLimit(8192), SparseQR::StorageLimitExceeded);
    EXPECT_LE(qr.factorStorageBytes(), 8192U);
    EXPECT_EQ(qr.factorNonZeros(), 0U);
    EXPECT_THROW(qr.columnDependency(63), std::runtime_error);
    qr.qrRankRevealingWithStorageLimit(1024 * 1024);
    EXPECT_EQ(qr.rank(), 64U);
    EXPECT_EQ(qr.factorNonZeros(), 64 * 65 / 2);
}

TEST(SparseQRStorageLimit, NumericalFactorsAndDependenciesMatchTheUnlimitedPath) {
    const SparseMatrix<> input{Matrix<>{{1, 2, 0, 1, 0}, {1, 2, 0, 2, 0}, {0, 0, 0, 0, 0}}};
    SparseQR plain(input), bounded(input);
    plain.qrRankRevealing();
    bounded.qrRankRevealingWithStorageLimit(4096);
    EXPECT_EQ(bounded.rank(), plain.rank());
    EXPECT_EQ(bounded.colsPermutation(), plain.colsPermutation());
    EXPECT_EQ(bounded.R(), plain.R());
    EXPECT_EQ(bounded.Q(), plain.Q());
    EXPECT_DOUBLE_EQ(bounded.leadingBlockReciprocalConditionBound(), plain.leadingBlockReciprocalConditionBound());
    for (size_t column = bounded.rank(); column < input.cols_size(); ++column)
        EXPECT_EQ(bounded.columnDependency(column), plain.columnDependency(column));
}

TEST(SparseQRStorageLimit, ZeroFactorsNeedNoEntryStorage) {
    SparseQR qr{SparseMatrix<>(3, 4)};
    qr.qrRankRevealingWithStorageLimit(0);
    EXPECT_EQ(qr.rank(), 0U);
    EXPECT_EQ(qr.factorStorageBytes(), 0U);
    for (size_t column = 0; column < 4; ++column) EXPECT_TRUE(qr.columnDependency(column).empty());
}

TEST(SparseQRStorageLimit, ExistingCapacityIsCheckedWithoutInvalidatingACompletedFactorization) {
    SparseQR qr{SparseMatrix<>(Matrix<>{{1, 2}, {0, 0}})};
    qr.qrRankRevealing();
    const auto permutation = qr.colsPermutation();
    EXPECT_THROW(qr.qrRankRevealingWithStorageLimit(0), SparseQR::StorageLimitExceeded);
    EXPECT_EQ(qr.rank(), 1U);
    EXPECT_EQ(qr.colsPermutation(), permutation);
    EXPECT_EQ(qr.columnDependency(1).size(), 1U);
}

TEST(SparseQRStorageLimit, OrdinaryCallsRemainUsableAfterALimitedFailureAndCopiesOwnTheirFactors) {
    SparseQR qr{SparseMatrix<>(Matrix<>{{1, 2}, {0, 0}})};
    EXPECT_THROW(qr.qrRankRevealingWithStorageLimit(0), SparseQR::StorageLimitExceeded);
    qr.qrRankRevealing();
    EXPECT_EQ(qr.rank(), 1U);
    SparseQR copied(qr);
    SparseQR moved(std::move(copied));
    EXPECT_EQ(moved.columnDependency(1), qr.columnDependency(1));
    qr.setMatrix(SparseMatrix<>(Matrix<>{{1, 2}, {0, 1}}));
    qr.qrRankRevealingWithStorageLimit(4096);
    EXPECT_EQ(qr.rank(), 2U);
    EXPECT_EQ(moved.rank(), 1U);
}

} // namespace
