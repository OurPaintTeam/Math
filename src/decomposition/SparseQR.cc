#include "SparseQR.h"
#include "SparseQrColamd.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr size_t minimumContiguousReflectorSize = 16;
constexpr size_t minimumRowPlanningSize = 16;

struct ScaledNorm {
    double scale = 0;
    double normalized = 0;
};

ScaledNorm measureNorm(std::span<const double> values) {
    ScaledNorm result;
    for (double value : values) {
        if (!std::isfinite(value)) return {std::abs(value), 1};
        result.scale = std::max(result.scale, std::abs(value));
    }
    if (result.scale == 0) return result;
    double squares = 0;
    for (double value : values) {
        const double normalized = value / result.scale;
        squares += normalized * normalized;
    }
    result.normalized = std::sqrt(squares);
    return result;
}

template<class Read, class Write>
void applyScaledReflector(std::span<const size_t> rows, std::span<const double> values,
    double beta, Read read, Write write) {
    double inputScale = 0;
    for (size_t row : rows) inputScale = std::max(inputScale, std::abs(read(row)));
    if (inputScale == 0) return;
    double scale = 0;
    for (size_t index = 0; index < rows.size(); ++index)
        scale += values[index] * (read(rows[index]) / inputScale);
    scale *= beta;
    for (size_t index = 0; index < rows.size(); ++index)
        write(rows[index], inputScale * (read(rows[index]) / inputScale - scale * values[index]));
}

template<class Read, class Write>
void applyReflectorToColumn(std::span<const size_t> rows, std::span<const double> values,
    double beta, Read read, Write write) {
    double dot = 0;
    for (size_t index = 0; index < rows.size(); ++index) dot += values[index] * read(rows[index]);
    if (dot == 0) return;
    const double scale = beta * dot;
    if (!std::isfinite(scale)) {
        applyScaledReflector(rows, values, beta, read, write);
        return;
    }
    for (size_t index = 0; index < rows.size(); ++index)
        write(rows[index], read(rows[index]) - scale * values[index]);
}

bool useDenseAccumulator(std::span<const size_t> reach, std::span<const size_t> reflectorOffsets,
    size_t rows, size_t reflectorLimit) {
    if (reach.size() < 8 || rows > std::numeric_limits<size_t>::max() / 4) return false;
    size_t remaining = 4 * rows;
    if (reflectorOffsets[reflectorLimit] < remaining) return false;
    for (size_t previous : reach) {
        const size_t length = reflectorOffsets[previous + 1] - reflectorOffsets[previous];
        if (length >= remaining) return true;
        remaining -= length;
    }
    return false;
}

class FactorColumn {
    std::span<double> accumulator;
    std::vector<size_t>& touched;
    std::span<size_t> marks;
    size_t stamp;
    bool dense;

    void touch(size_t row) {
        if (marks[row] == stamp) return;
        marks[row] = stamp;
        touched.push_back(row);
        accumulator[row] = 0;
    }

    template<bool Dense>
    void applyReflector(std::span<const size_t> rows, std::span<const double> values,
        double beta, double dropTolerance) {
        if (beta == 0) return;
        const bool contiguous = Dense && rows.size() >= minimumContiguousReflectorSize
            && rows.back() - rows.front() + 1 == rows.size();
        double dot = 0;
        if (contiguous) {
            const auto input = accumulator.subspan(rows.front(), rows.size());
            for (size_t index = 0; index < rows.size(); ++index) dot += values[index] * input[index];
        } else {
            for (size_t index = 0; index < rows.size(); ++index) dot += values[index] * accumulator[rows[index]];
        }
        if (std::abs(dot) <= dropTolerance) return;
        const double scale = beta * dot;
        if (!std::isfinite(scale)) {
            if constexpr (!Dense) for (size_t row : rows) touch(row);
            applyScaledReflector(rows, values, beta,
                [&](size_t row) { return accumulator[row]; },
                [&](size_t row, double value) { accumulator[row] = value; });
        } else if (contiguous) {
            const auto output = accumulator.subspan(rows.front(), rows.size());
            for (size_t index = 0; index < rows.size(); ++index) output[index] -= scale * values[index];
        } else if constexpr (Dense) {
            for (size_t index = 0; index < rows.size(); ++index) accumulator[rows[index]] -= scale * values[index];
        } else {
            for (size_t index = 0; index < rows.size(); ++index) {
                const size_t row = rows[index];
                touch(row);
                accumulator[row] -= scale * values[index];
            }
        }
    }

public:
    FactorColumn(std::span<double> accumulator, std::vector<size_t>& touched,
        std::span<size_t> marks, size_t stamp, bool dense)
        : accumulator(accumulator), touched(touched), marks(marks), stamp(stamp), dense(dense) {
        if (!dense) return;
        touched.resize(accumulator.size());
        std::iota(touched.begin(), touched.end(), size_t{0});
        std::ranges::fill(marks, stamp);
    }

    void applyReflectors(std::span<const size_t> reach, std::span<const size_t> offsets,
        std::span<const size_t> rows, std::span<const double> values,
        std::span<const double> betas, double dropTolerance) {
        const auto apply = [&]<bool Dense>() {
            for (size_t index = reach.size(); index > 0; --index) {
                const size_t previous = reach[index - 1];
                const size_t begin = offsets[previous];
                const size_t length = offsets[previous + 1] - begin;
                applyReflector<Dense>(rows.subspan(begin, length), values.subspan(begin, length),
                    betas[previous], dropTolerance);
            }
        };
        if (dense) apply.operator()<true>();
        else apply.operator()<false>();
    }
};

void sortReflectorRows(std::vector<size_t>& rows, std::vector<double>& values,
    std::span<const double> accumulator) {
    if (rows.size() < minimumContiguousReflectorSize || std::ranges::is_sorted(rows)) return;
    std::ranges::sort(rows);
    for (size_t index = 0; index < rows.size(); ++index) values[index] = accumulator[rows[index]];
}

struct SingletonOrdering {
    std::vector<size_t> columns;
    std::vector<size_t> rows;
};

SingletonOrdering peelSingletonColumns(const SparseMatrix<>& matrix,
    std::span<const size_t> columnCounts) {
    const size_t rows = matrix.rows_size(), columns = matrix.cols_size();
    if (columns < minimumRowPlanningSize || columns > rows
        || std::ranges::find(columnCounts, size_t{1}) == columnCounts.end()) return {};
    const auto& offsets = matrix.outerIndexData();
    const auto& indices = matrix.innerIndexData();
    std::vector<size_t> degrees(columnCounts.begin(), columnCounts.end()), remainingRows(columns, 0);
    std::vector<size_t> rowOffsets(rows + 1, 0), rowColumns(indices.size()), queue;
    for (size_t row : indices) ++rowOffsets[row + 1];
    std::partial_sum(rowOffsets.begin(), rowOffsets.end(), rowOffsets.begin());
    auto next = rowOffsets;
    for (size_t column = 0; column < columns; ++column) {
        if (degrees[column] == 1) queue.push_back(column);
        for (size_t index = offsets[column]; index < offsets[column + 1]; ++index) {
            const size_t row = indices[index];
            rowColumns[next[row]++] = column;
            remainingRows[column] ^= row;
        }
    }
    SingletonOrdering result;
    result.columns.reserve(columns);
    result.rows.reserve(rows);
    std::vector<bool> removed(rows, false);
    for (size_t position = 0; position < queue.size(); ++position) {
        const size_t column = queue[position];
        if (degrees[column] != 1) continue;
        const size_t row = remainingRows[column];
        result.columns.push_back(column);
        result.rows.push_back(row);
        removed[row] = true;
        for (size_t index = rowOffsets[row]; index < rowOffsets[row + 1]; ++index) {
            const size_t neighbor = rowColumns[index];
            if (degrees[neighbor] == 0) continue;
            remainingRows[neighbor] ^= row;
            if (--degrees[neighbor] == 1) queue.push_back(neighbor);
        }
    }
    if (result.columns.size() != columns) return {};
    for (size_t row = 0; row < rows; ++row)
        if (!removed[row]) result.rows.push_back(row);
    return result;
}

std::vector<size_t> makeRowSwaps(std::span<const size_t> ordered,
    std::vector<std::pair<size_t, size_t>>& swaps) {
    const size_t rows = ordered.size();
    std::vector<size_t> current(rows), positions(rows);
    std::iota(current.begin(), current.end(), size_t{0});
    std::iota(positions.begin(), positions.end(), size_t{0});
    swaps.clear();
    for (size_t row = 0; row < rows; ++row) {
        const size_t next = positions[ordered[row]];
        if (next == row) continue;
        swaps.emplace_back(row, next);
        std::swap(current[row], current[next]);
        positions[current[row]] = row;
        positions[current[next]] = next;
    }
    return positions;
}

bool hasCompleteDiagonal(std::span<const size_t> offsets, std::span<const size_t> indices,
    std::span<const size_t> columnOrder, size_t rows) {
    if (rows != columnOrder.size()) return false;
    for (size_t column = 0; column < columnOrder.size(); ++column) {
        const auto rowsInColumn = indices.subspan(offsets[column], offsets[column + 1] - offsets[column]);
        if (std::ranges::find(rowsInColumn, columnOrder[column]) == rowsInColumn.end()) return false;
    }
    return true;
}

std::vector<size_t> matchRowsToColumns(std::span<const size_t> offsets,
    std::span<const size_t> indices, std::span<const size_t> degrees, std::span<const size_t> columnOrder, size_t pivots,
    std::vector<std::pair<size_t, size_t>>& swaps, std::span<const unsigned char> deferred) {
    const size_t rows = degrees.size();
    const bool diagonal = hasCompleteDiagonal(offsets, indices, columnOrder, rows);
    std::vector<size_t> ordered(rows, rows);
    std::vector<bool> used(rows, false);
    for (size_t column = 0; column < pivots; ++column) {
        size_t selected = diagonal ? columnOrder[column] : rows;
        for (size_t index = offsets[column]; !diagonal && index < offsets[column + 1]; ++index) {
            const size_t row = indices[index];
            if (!used[row] && (selected == rows || degrees[row] < degrees[selected]
                || (degrees[row] == degrees[selected] && row < selected))) selected = row;
        }
        if (selected == rows) continue;
        ordered[column] = selected;
        used[selected] = true;
    }
    size_t unused = 0;
    unsigned char pass = 0;
    for (size_t& row : ordered) {
        if (row != rows) continue;
        while (unused < rows && (used[unused] || deferred[unused] != pass)) ++unused;
        if (unused == rows) {
            pass = 1;
            unused = 0;
            while (used[unused] || deferred[unused] != pass) ++unused;
        }
        row = unused;
        used[unused] = true;
    }
    return makeRowSwaps(ordered, swaps);
}

template<class Swap>
void permuteRows(std::span<const std::pair<size_t, size_t>> swaps, bool reverse, Swap swap) {
    if (reverse) {
        for (size_t index = swaps.size(); index > 0; --index) {
            const auto [first, second] = swaps[index - 1];
            swap(first, second);
        }
    } else {
        for (const auto& [first, second] : swaps) swap(first, second);
    }
}

struct PlaneRotation {
    double cosine = 1;
    double sine = 0;
    double norm = 0;
};

PlaneRotation makePlaneRotation(double first, double second) {
    const double scale = std::max(std::abs(first), std::abs(second));
    if (scale == 0) return {};
    first /= scale;
    second /= scale;
    const double norm = std::hypot(first, second);
    return {first / norm, second / norm, scale * norm};
}

template<class Pair, class Access>
void applyPrivateRows(std::span<const Pair> pairs, std::span<const double> values,
    size_t columns, bool inverse, Access access) {
    for (const auto& pair : pairs) {
        const auto rotation = makePlaneRotation(values[pair.firstValue], values[pair.secondValue]);
        if (rotation.norm == 0) continue;
        const double cosine = rotation.cosine;
        const double sine = inverse ? -rotation.sine : rotation.sine;
        for (size_t column = 0; column < columns; ++column) {
            const double first = access(pair.firstRow, column);
            const double second = access(pair.secondRow, column);
            access(pair.firstRow, column) = cosine * first + sine * second;
            access(pair.secondRow, column) = cosine * second - sine * first;
        }
    }
}

size_t findRoot(size_t index, std::vector<size_t>& parent) {
    size_t p = parent[index];
    size_t gp = parent[p];
    while (gp != p) {
        parent[index] = gp;
        index = gp;
        p = parent[index];
        gp = parent[p];
    }
    return p;
}

void appendReachPath(
    size_t start,
    size_t column,
    size_t reflector_limit,
    const std::vector<size_t>& etree,
    std::vector<size_t>& marks,
    size_t stamp,
    std::vector<size_t>& reach)
{
    const size_t begin = reach.size();
    while (start < reflector_limit && start < marks.size() && start < column && marks[start] != stamp) {
        reach.push_back(start);
        marks[start] = stamp;
        start = etree[start];
    }
    std::reverse(
        reach.begin() + static_cast<std::ptrdiff_t>(begin),
        reach.end());
}

class NumericReach {
    size_t limit;
    std::vector<size_t> firstRows;
    std::vector<size_t> parents;
    std::vector<size_t> representatives;

    void join(size_t row, size_t column) {
        const size_t first = firstRows[row];
        if (first == limit) {
            firstRows[row] = column;
            return;
        }
        const size_t root = findRoot(first, representatives);
        if (root == column) return;
        parents[root] = column;
        representatives[root] = column;
    }

public:
    NumericReach(std::span<const size_t> originalFirstRows, std::span<const size_t> originalParents,
        size_t rank, size_t limit)
        : limit(limit), firstRows(originalFirstRows.size(), limit), parents(limit, limit), representatives(limit) {
        std::iota(representatives.begin(), representatives.end(), size_t{0});
        for (size_t row = 0; row < firstRows.size(); ++row)
            if (originalFirstRows[row] < rank) firstRows[row] = originalFirstRows[row];
        for (size_t column = 0; column < rank; ++column) {
            if (originalParents[column] < rank) {
                parents[column] = originalParents[column];
                representatives[column] = originalParents[column];
            }
        }
    }

    void collect(std::span<const size_t> rows, size_t pivot, std::vector<size_t>& marks,
        size_t stamp, std::vector<size_t>& reach) const {
        reach.clear();
        const auto visit = [&](size_t row) {
            appendReachPath(firstRows[row], pivot, limit, parents, marks, stamp, reach);
        };
        for (size_t row : rows) visit(row);
        if (!std::ranges::is_sorted(reach, std::greater{}))
            std::ranges::sort(reach, std::greater{});
    }

    void append(std::span<const size_t> rows, size_t pivot) {
        for (size_t row : rows) join(row, pivot);
        join(pivot, pivot);
    }
};

std::vector<size_t> buildFallbackOrdering(
    const std::vector<size_t>& zero_cols,
    const std::vector<size_t>& active_cols,
    const std::vector<size_t>& col_counts)
{
    std::vector<size_t> perm;
    perm.reserve(zero_cols.size() + active_cols.size());
    perm.insert(perm.end(), zero_cols.begin(), zero_cols.end());

    std::vector<size_t> ordered_active(active_cols);
    std::sort(ordered_active.begin(), ordered_active.end(), [&col_counts](size_t a, size_t b) {
        if (col_counts[a] != col_counts[b]) {
            return col_counts[a] < col_counts[b];
        }
        return a < b;
    });
    perm.insert(perm.end(), ordered_active.begin(), ordered_active.end());
    return perm;
}

} // namespace

class SparseQR::FactorStorageBudget {
    SparseQR& factor;
    size_t limit;

    size_t remainingBytes() const {
        size_t remaining = limit;
        const auto subtract = [&](size_t count, size_t width) {
            if (count > remaining / width) throw StorageLimitExceeded{};
            remaining -= count * width;
        };
        subtract(factor._r_csc_inner.capacity(), sizeof(size_t));
        subtract(factor._r_csc_val.capacity(), sizeof(double));
        subtract(factor._ref_idx.capacity(), sizeof(size_t));
        subtract(factor._ref_val.capacity(), sizeof(double));
        return remaining;
    }

    template<class T>
    void reserveAdditional(std::vector<T>& values, size_t additional) {
        if (additional > values.max_size() - values.size()) throw StorageLimitExceeded{};
        const size_t required = values.size() + additional;
        if (required <= values.capacity()) return;
        const size_t available = remainingBytes() / sizeof(T);
        if (required > available) throw StorageLimitExceeded{};
        const size_t doubled = values.capacity() <= available / 2 ? values.capacity() * 2 : available;
        values.reserve(std::max(required, doubled));
    }

public:
    FactorStorageBudget(SparseQR& factor, size_t maximumBytes) : factor(factor), limit(maximumBytes) {
        remainingBytes();
    }

    void appendR() {
        reserveAdditional(factor._r_csc_inner, 1);
        reserveAdditional(factor._r_csc_val, 1);
    }

    void appendReflector(size_t entries) {
        reserveAdditional(factor._ref_idx, entries);
        reserveAdditional(factor._ref_val, entries);
    }

    void reorder() const {
        if (factor._r_csc_val.size() > remainingBytes() / (sizeof(size_t) + sizeof(double)))
            throw StorageLimitExceeded{};
    }
};

SparseQR::SparseQR(const SparseMatrix<>& A) {
    setMatrix(A);
}

SparseQR::SparseQR(const SparseQR& other)
    : _A(other._A), _R_sparse(other._R_sparse), _m(other._m), _n(other._n), _min_mn(other._min_mn),
      _pivot_threshold(other._pivot_threshold), _factorization_threshold(other._factorization_threshold),
      _numerical_rank(other._numerical_rank), _leading_numerical_rank(other._leading_numerical_rank),
      _ref_ptr(other._ref_ptr), _ref_idx(other._ref_idx), _ref_val(other._ref_val),
      _ref_beta(other._ref_beta), _col_counts(other._col_counts), _zero_cols(other._zero_cols),
      _active_cols(other._active_cols), _perm(other._perm), _perm_inv(other._perm_inv), _row_swaps(other._row_swaps),
      _private_row_pairs(other._private_row_pairs),
      _workspace_outer(other._workspace_outer), _workspace_inner(other._workspace_inner),
      _workspace_val(other._workspace_val), _etree(other._etree), _first_row_elt(other._first_row_elt),
      _r_csc_outer(other._r_csc_outer), _r_csc_inner(other._r_csc_inner),
      _r_csc_val(other._r_csc_val), _r_diag(other._r_diag),
      _r_csr_outer_scratch(other._r_csr_outer_scratch),
      _r_csr_inner_scratch(other._r_csr_inner_scratch),
      _r_csr_values_scratch(other._r_csr_values_scratch),
      _r_csr_next_scratch(other._r_csr_next_scratch),
      _col_norms(other._col_norms), _col_map(other._col_map),
      _qt_workspace(other._qt_workspace), _factor_accumulator(other._factor_accumulator),
      _factor_touched_rows(other._factor_touched_rows),
      _factor_touched_marks(other._factor_touched_marks),
      _factor_marks(other._factor_marks), _factor_reach(other._factor_reach),
      _factor_reflector_rows(other._factor_reflector_rows),
      _factor_reflector_values(other._factor_reflector_values),
      _enable_numeric_pivoting(other._enable_numeric_pivoting),
      _use_default_threshold(other._use_default_threshold), _preprocessed(other._preprocessed),
      _analyzed(other._analyzed), _triangular_pattern(other._triangular_pattern) {}

SparseQR::SparseQR(SparseQR&& other) noexcept
    : _A(std::move(other._A)), _R_sparse(std::move(other._R_sparse)), _m(other._m), _n(other._n),
      _min_mn(other._min_mn), _pivot_threshold(other._pivot_threshold),
      _factorization_threshold(other._factorization_threshold), _numerical_rank(other._numerical_rank),
      _leading_numerical_rank(other._leading_numerical_rank), _ref_ptr(std::move(other._ref_ptr)),
      _ref_idx(std::move(other._ref_idx)), _ref_val(std::move(other._ref_val)),
      _ref_beta(std::move(other._ref_beta)), _col_counts(std::move(other._col_counts)),
      _zero_cols(std::move(other._zero_cols)), _active_cols(std::move(other._active_cols)),
      _perm(std::move(other._perm)), _perm_inv(std::move(other._perm_inv)), _row_swaps(std::move(other._row_swaps)),
      _private_row_pairs(std::move(other._private_row_pairs)),
      _workspace_outer(std::move(other._workspace_outer)), _workspace_inner(std::move(other._workspace_inner)),
      _workspace_val(std::move(other._workspace_val)), _etree(std::move(other._etree)),
      _first_row_elt(std::move(other._first_row_elt)),
      _r_csc_outer(std::move(other._r_csc_outer)), _r_csc_inner(std::move(other._r_csc_inner)),
      _r_csc_val(std::move(other._r_csc_val)), _r_diag(std::move(other._r_diag)),
      _r_csr_outer_scratch(std::move(other._r_csr_outer_scratch)),
      _r_csr_inner_scratch(std::move(other._r_csr_inner_scratch)),
      _r_csr_values_scratch(std::move(other._r_csr_values_scratch)),
      _r_csr_next_scratch(std::move(other._r_csr_next_scratch)),
      _col_norms(std::move(other._col_norms)), _col_map(std::move(other._col_map)),
      _qt_workspace(std::move(other._qt_workspace)),
      _factor_accumulator(std::move(other._factor_accumulator)),
      _factor_touched_rows(std::move(other._factor_touched_rows)),
      _factor_touched_marks(std::move(other._factor_touched_marks)),
      _factor_marks(std::move(other._factor_marks)), _factor_reach(std::move(other._factor_reach)),
      _factor_reflector_rows(std::move(other._factor_reflector_rows)),
      _factor_reflector_values(std::move(other._factor_reflector_values)),
      _enable_numeric_pivoting(other._enable_numeric_pivoting),
      _use_default_threshold(other._use_default_threshold), _preprocessed(other._preprocessed),
      _analyzed(other._analyzed), _triangular_pattern(other._triangular_pattern) {}

SparseQR& SparseQR::operator=(const SparseQR& other) {
    SparseQR temp(other);
    std::swap(_A, temp._A);
    std::swap(_R_sparse, temp._R_sparse);
    std::swap(_m, temp._m);
    std::swap(_n, temp._n);
    std::swap(_min_mn, temp._min_mn);
    std::swap(_pivot_threshold, temp._pivot_threshold);
    std::swap(_factorization_threshold, temp._factorization_threshold);
    std::swap(_numerical_rank, temp._numerical_rank);
    std::swap(_leading_numerical_rank, temp._leading_numerical_rank);
    std::swap(_ref_ptr, temp._ref_ptr);
    std::swap(_ref_idx, temp._ref_idx);
    std::swap(_ref_val, temp._ref_val);
    std::swap(_ref_beta, temp._ref_beta);
    std::swap(_col_counts, temp._col_counts);
    std::swap(_zero_cols, temp._zero_cols);
    std::swap(_active_cols, temp._active_cols);
    std::swap(_perm, temp._perm);
    std::swap(_perm_inv, temp._perm_inv);
    std::swap(_row_swaps, temp._row_swaps);
    std::swap(_private_row_pairs, temp._private_row_pairs);
    std::swap(_workspace_outer, temp._workspace_outer);
    std::swap(_workspace_inner, temp._workspace_inner);
    std::swap(_workspace_val, temp._workspace_val);
    std::swap(_etree, temp._etree);
    std::swap(_first_row_elt, temp._first_row_elt);
    std::swap(_r_csc_outer, temp._r_csc_outer);
    std::swap(_r_csc_inner, temp._r_csc_inner);
    std::swap(_r_csc_val, temp._r_csc_val);
    std::swap(_r_diag, temp._r_diag);
    std::swap(_r_csr_outer_scratch, temp._r_csr_outer_scratch);
    std::swap(_r_csr_inner_scratch, temp._r_csr_inner_scratch);
    std::swap(_r_csr_values_scratch, temp._r_csr_values_scratch);
    std::swap(_r_csr_next_scratch, temp._r_csr_next_scratch);
    std::swap(_col_norms, temp._col_norms);
    std::swap(_col_map, temp._col_map);
    std::swap(_qt_workspace, temp._qt_workspace);
    std::swap(_factor_accumulator, temp._factor_accumulator);
    std::swap(_factor_touched_rows, temp._factor_touched_rows);
    std::swap(_factor_touched_marks, temp._factor_touched_marks);
    std::swap(_factor_marks, temp._factor_marks);
    std::swap(_factor_reach, temp._factor_reach);
    std::swap(_factor_reflector_rows, temp._factor_reflector_rows);
    std::swap(_factor_reflector_values, temp._factor_reflector_values);
    std::swap(_enable_numeric_pivoting, temp._enable_numeric_pivoting);
    std::swap(_use_default_threshold, temp._use_default_threshold);
    std::swap(_preprocessed, temp._preprocessed);
    std::swap(_analyzed, temp._analyzed);
    std::swap(_triangular_pattern, temp._triangular_pattern);
    return *this;
}

SparseQR& SparseQR::operator=(SparseQR&& other) noexcept {
    SparseQR temp(std::move(other));
    std::swap(_A, temp._A);
    std::swap(_R_sparse, temp._R_sparse);
    std::swap(_m, temp._m);
    std::swap(_n, temp._n);
    std::swap(_min_mn, temp._min_mn);
    std::swap(_pivot_threshold, temp._pivot_threshold);
    std::swap(_factorization_threshold, temp._factorization_threshold);
    std::swap(_numerical_rank, temp._numerical_rank);
    std::swap(_leading_numerical_rank, temp._leading_numerical_rank);
    std::swap(_ref_ptr, temp._ref_ptr);
    std::swap(_ref_idx, temp._ref_idx);
    std::swap(_ref_val, temp._ref_val);
    std::swap(_ref_beta, temp._ref_beta);
    std::swap(_col_counts, temp._col_counts);
    std::swap(_zero_cols, temp._zero_cols);
    std::swap(_active_cols, temp._active_cols);
    std::swap(_perm, temp._perm);
    std::swap(_perm_inv, temp._perm_inv);
    std::swap(_row_swaps, temp._row_swaps);
    std::swap(_private_row_pairs, temp._private_row_pairs);
    std::swap(_workspace_outer, temp._workspace_outer);
    std::swap(_workspace_inner, temp._workspace_inner);
    std::swap(_workspace_val, temp._workspace_val);
    std::swap(_etree, temp._etree);
    std::swap(_first_row_elt, temp._first_row_elt);
    std::swap(_r_csc_outer, temp._r_csc_outer);
    std::swap(_r_csc_inner, temp._r_csc_inner);
    std::swap(_r_csc_val, temp._r_csc_val);
    std::swap(_r_diag, temp._r_diag);
    std::swap(_r_csr_outer_scratch, temp._r_csr_outer_scratch);
    std::swap(_r_csr_inner_scratch, temp._r_csr_inner_scratch);
    std::swap(_r_csr_values_scratch, temp._r_csr_values_scratch);
    std::swap(_r_csr_next_scratch, temp._r_csr_next_scratch);
    std::swap(_col_norms, temp._col_norms);
    std::swap(_col_map, temp._col_map);
    std::swap(_qt_workspace, temp._qt_workspace);
    std::swap(_factor_accumulator, temp._factor_accumulator);
    std::swap(_factor_touched_rows, temp._factor_touched_rows);
    std::swap(_factor_touched_marks, temp._factor_touched_marks);
    std::swap(_factor_marks, temp._factor_marks);
    std::swap(_factor_reach, temp._factor_reach);
    std::swap(_factor_reflector_rows, temp._factor_reflector_rows);
    std::swap(_factor_reflector_values, temp._factor_reflector_values);
    std::swap(_enable_numeric_pivoting, temp._enable_numeric_pivoting);
    std::swap(_use_default_threshold, temp._use_default_threshold);
    std::swap(_preprocessed, temp._preprocessed);
    std::swap(_analyzed, temp._analyzed);
    std::swap(_triangular_pattern, temp._triangular_pattern);
    return *this;
}

bool operator==(const SparseQR& A, const SparseQR& B) {
    return A.A() == B.A() && A.Q() == B.Q() && A.R() == B.R();
}

bool operator!=(const SparseQR& A, const SparseQR& B) {
    return !(A == B);
}

double SparseQR::computeDefaultThreshold() const {
    const double eps = std::numeric_limits<double>::epsilon();
    const double relative = 20.0 * static_cast<double>(_m + _n) * eps;
    double threshold = 0.0;
    bool nonzero = false;
    const auto& outer = _A.outerIndexData();
    const auto& values = _A.valueData();
    for (size_t col = 0; col < _n; ++col) {
        const auto norm = measureNorm(std::span<const double>(values).subspan(outer[col], outer[col + 1] - outer[col]));
        nonzero |= norm.scale != 0;
        threshold = std::max(threshold, (relative * norm.normalized) * norm.scale);
    }
    return nonzero ? threshold : relative;
}

double SparseQR::resolvePivotThreshold() const {
    return _use_default_threshold ? computeDefaultThreshold() : _pivot_threshold;
}

void SparseQR::clearFactorization() {
    _R_sparse = SparseMatrix<>();
    _ref_ptr.clear();
    _ref_idx.clear();
    _ref_val.clear();
    _ref_beta.clear();
    _r_csc_outer.clear();
    _r_csc_inner.clear();
    _r_csc_val.clear();
    _r_diag.clear();
    _qt_workspace.clear();
    _col_map.clear();
    _numerical_rank = 0;
    _leading_numerical_rank = 0;
    _factorization_threshold = 0.0;
}

void SparseQR::resetAnalysis() {
    clearFactorization();
    _m = 0;
    _n = 0;
    _min_mn = 0;
    _col_counts.clear();
    _zero_cols.clear();
    _active_cols.clear();
    _perm.clear();
    _perm_inv.clear();
    _row_swaps.clear();
    _private_row_pairs.clear();
    _triangular_pattern = false;
    _workspace_outer.clear();
    _workspace_inner.clear();
    _workspace_val.clear();
    _etree.clear();
    _first_row_elt.clear();
    _r_csr_outer_scratch.clear();
    _r_csr_inner_scratch.clear();
    _r_csr_values_scratch.clear();
    _r_csr_next_scratch.clear();
    _col_norms.clear();
    _col_map.clear();
    _factor_accumulator.clear();
    _factor_touched_rows.clear();
    _factor_touched_marks.clear();
    _factor_marks.clear();
    _factor_reach.clear();
    _factor_reflector_rows.clear();
    _factor_reflector_values.clear();
    _preprocessed = false;
    _analyzed = false;
}

bool SparseQR::hasSameStructure(const SparseMatrix<>& A) const {
    return _A.rows_size() == A.rows_size()
        && _A.cols_size() == A.cols_size()
        && _A.outerIndexData() == A.outerIndexData()
        && _A.innerIndexData() == A.innerIndexData();
}

void SparseQR::updatePermutedWorkspaceValues() {
    if (!_analyzed) {
        return;
    }

    const auto& a_outer = _A.outerIndexData();
    const auto& a_values = _A.valueData();

    for (size_t permuted_col = 0; permuted_col < _n; ++permuted_col) {
        const size_t original_col = _perm[permuted_col];
        const size_t src_begin = a_outer[original_col];
        const size_t src_end = a_outer[original_col + 1];
        const size_t dst_begin = _workspace_outer[permuted_col];
        std::copy(
            a_values.begin() + static_cast<std::ptrdiff_t>(src_begin),
            a_values.begin() + static_cast<std::ptrdiff_t>(src_end),
            _workspace_val.begin() + static_cast<std::ptrdiff_t>(dst_begin));
    }
}

void SparseQR::setMatrix(const SparseMatrix<>& A) {
    if (A.rows_size() < 1 || A.cols_size() < 1) {
        throw std::runtime_error("Matrix should be: rows > 0 && cols > 0");
    }

    SparseMatrix<> compressed = A.rowMutableMode() ? A.compressed() : A;
    const bool can_reuse_analysis = _analyzed && hasSameStructure(compressed);
    _A = std::move(compressed);

    if (can_reuse_analysis) {
        clearFactorization();
        updatePermutedWorkspaceValues();
    } else {
        resetAnalysis();
    }
}

void SparseQR::preprocessProblem() {
    if (_preprocessed) {
        return;
    }
    _m = _A.rows_size();
    _n = _A.cols_size();
    _min_mn = std::min(_m, _n);
    _col_counts.assign(_n, 0);
    _zero_cols.clear();
    _active_cols.clear();
    const auto& outer = _A.outerIndexData();
    for (size_t col = 0; col < _n; ++col) {
        _col_counts[col] = outer[col + 1] - outer[col];
    }
    for (size_t j = 0; j < _n; ++j) {
        if (_col_counts[j] == 0) {
            _zero_cols.push_back(j);
        } else {
            _active_cols.push_back(j);
        }
    }
    _preprocessed = true;
}

std::vector<unsigned char> SparseQR::findPrivateRowPairs(const std::vector<size_t>& degrees) {
    std::vector<unsigned char> deferred(_m, 0);
    _private_row_pairs.clear();
    for (size_t column = 0; column < _n; ++column) {
        size_t first = 0, second = 0, count = 0;
        const size_t begin = _workspace_outer[column];
        for (size_t index = begin; index < _workspace_outer[column + 1]; ++index) {
            if (degrees[_workspace_inner[index]] != 1) continue;
            if (count == 0) first = index;
            else if (count == 1) second = index;
            ++count;
        }
        if (count != 2) continue;
        if (_workspace_inner[first] > _workspace_inner[second]) std::swap(first, second);
        const size_t original = _perm[column];
        const size_t originalBegin = _A.outerIndexData()[original];
        _private_row_pairs.push_back({original, originalBegin + first - begin,
            originalBegin + second - begin, _workspace_inner[first], _workspace_inner[second]});
        deferred[_workspace_inner[second]] = 1;
    }
    return deferred;
}

void SparseQR::compressPrivateRows() {
    const auto& values = _A.valueData();
    const auto& offsets = _A.outerIndexData();
    for (const auto& pair : _private_row_pairs) {
        const double norm = makePlaneRotation(values[pair.firstValue], values[pair.secondValue]).norm;
        if (!std::isfinite(norm)) {
            clearFactorization();
            throw std::overflow_error("Sparse QR private row norm is not representable.");
        }
        const size_t begin = _workspace_outer[_perm_inv[pair.column]];
        _workspace_val[begin + pair.firstValue - offsets[pair.column]] = norm;
        _workspace_val[begin + pair.secondValue - offsets[pair.column]] = 0;
    }
}

void SparseQR::buildPermutedWorkspace(const std::vector<size_t>& rowOrder) {
    _workspace_outer.assign(_n + 1, 0);

    const auto& a_outer = _A.outerIndexData();
    const auto& a_inner = _A.innerIndexData();
    const auto& a_values = _A.valueData();

    for (size_t permuted_col = 0; permuted_col < _n; ++permuted_col) {
        const size_t original_col = _perm[permuted_col];
        _workspace_outer[permuted_col + 1] =
            _workspace_outer[permuted_col] + (a_outer[original_col + 1] - a_outer[original_col]);
    }

    _workspace_inner.resize(_workspace_outer.back());
    _workspace_val.resize(_workspace_outer.back());

    for (size_t permuted_col = 0; permuted_col < _n; ++permuted_col) {
        const size_t original_col = _perm[permuted_col];
        const size_t src_begin = a_outer[original_col];
        const size_t src_end = a_outer[original_col + 1];
        const size_t dst_begin = _workspace_outer[permuted_col];
        std::copy(
            a_inner.begin() + static_cast<std::ptrdiff_t>(src_begin),
            a_inner.begin() + static_cast<std::ptrdiff_t>(src_end),
            _workspace_inner.begin() + static_cast<std::ptrdiff_t>(dst_begin));
        std::copy(
            a_values.begin() + static_cast<std::ptrdiff_t>(src_begin),
            a_values.begin() + static_cast<std::ptrdiff_t>(src_end),
            _workspace_val.begin() + static_cast<std::ptrdiff_t>(dst_begin));
    }
    if (!rowOrder.empty()) {
        const auto positions = makeRowSwaps(rowOrder, _row_swaps);
        for (size_t& row : _workspace_inner) row = positions[row];
        return;
    }
    if (_min_mn < minimumRowPlanningSize) return;
    std::vector<size_t> degrees(_m, 0);
    for (size_t row : _workspace_inner) ++degrees[row];
    const auto deferred = findPrivateRowPairs(degrees);
    const auto positions = matchRowsToColumns(_workspace_outer, _workspace_inner, degrees, _perm, _min_mn, _row_swaps, deferred);
    for (auto& pair : _private_row_pairs) {
        pair.firstRow = positions[pair.firstRow];
        pair.secondRow = positions[pair.secondRow];
    }
    for (size_t& row : _workspace_inner) row = positions[row];
}

void SparseQR::buildColumnEliminationTree() {
    _first_row_elt.assign(_m, _n);
    for (size_t row = 0; row < _min_mn; ++row) {
        _first_row_elt[row] = row;
    }
    for (size_t col = 0; col < _n; ++col) {
        for (size_t p = _workspace_outer[col]; p < _workspace_outer[col + 1]; ++p) {
            const size_t row = _workspace_inner[p];
            _first_row_elt[row] = std::min(_first_row_elt[row], col);
        }
    }

    _etree.assign(_n, _n);
    std::vector<size_t> root(_n, 0);
    std::vector<size_t> parent(_n, 0);
    for (size_t col = 0; col < _n; ++col) {
        bool found_diag = col >= _m;
        parent[col] = col;
        size_t cset = col;
        root[cset] = col;
        _etree[col] = _n;

        size_t p = _workspace_outer[col];
        while (p < _workspace_outer[col + 1] || !found_diag) {
            size_t row = col;
            if (p < _workspace_outer[col + 1]) {
                row = _workspace_inner[p];
                ++p;
            } else {
                found_diag = true;
            }
            if (row == col) {
                found_diag = true;
            }

            const size_t first = _first_row_elt[row];
            if (first >= col) {
                continue;
            }

            const size_t rset = findRoot(first, parent);
            const size_t rroot = root[rset];
            if (rroot != col) {
                _etree[rroot] = col;
                parent[cset] = rset;
                cset = rset;
                root[cset] = col;
            }
        }
    }
}

void SparseQR::analyzeStructure() {
    preprocessProblem();
    if (_analyzed) {
        return;
    }

    auto singleton = peelSingletonColumns(_A, _col_counts);
    _triangular_pattern = !singleton.rows.empty();
    if (_triangular_pattern) {
        _perm = std::move(singleton.columns);
    } else {
        _perm = buildFallbackOrdering(_zero_cols, _active_cols, _col_counts);

        sparse_qr::CscPatternView<size_t> csc_view{
            _m,
            _n,
            std::span<const size_t>(_A.outerIndexData()),
            std::span<const size_t>(_A.innerIndexData())
        };
        sparse_qr::ColamdWorkspace<std::ptrdiff_t> colamd_workspace;
        if (sparse_qr::computeColamdOrdering(csc_view, colamd_workspace)) {
            const auto ordering = colamd_workspace.ordering();
            if (ordering.size() == _n) {
                bool valid = true;
                for (size_t j = 0; j < ordering.size(); ++j) {
                    if (ordering[j] < 0 || static_cast<size_t>(ordering[j]) >= _n) {
                        valid = false;
                        break;
                    }
                }
                if (valid) {
                    _perm.resize(_n);
                    for (size_t j = 0; j < _n; ++j) {
                        _perm[j] = static_cast<size_t>(ordering[j]);
                    }
                }
            }
        }
    }

    _perm_inv.resize(_n);
    for (size_t j = 0; j < _n; ++j) {
        _perm_inv[_perm[j]] = j;
    }

    buildPermutedWorkspace(singleton.rows);
    if (!_triangular_pattern) buildColumnEliminationTree();
    _analyzed = true;
}

SparseMatrix<> SparseQR::buildSparseR(
    const std::vector<std::vector<size_t>>& column_rows,
    const std::vector<std::vector<double>>& column_values) const
{
    if (_min_mn == 0) {
        return SparseMatrix<>(0, _n);
    }

    std::vector<size_t> outer(_n + 1, 0);
    std::vector<size_t> inner;
    std::vector<double> values;
    for (size_t col = 0; col < _n; ++col) {
        outer[col] = inner.size();
        for (size_t pos = 0; pos < column_rows[col].size(); ++pos) {
            const size_t row = column_rows[col][pos];
            if (row >= _min_mn || std::abs(column_values[col][pos]) == 0.0) {
                continue;
            }
            inner.push_back(row);
            values.push_back(column_values[col][pos]);
        }
    }
    outer[_n] = inner.size();

    return SparseMatrix<>::fromCSC(
        _min_mn,
        _n,
        std::move(values),
        std::move(inner),
        std::move(outer));
}

void SparseQR::buildSparseRFromCSC() const {
    if (_R_sparse.rows_size() != 0) return;
    if (_min_mn == 0) {
        _R_sparse = SparseMatrix<>(0, _n);
        return;
    }

    std::vector<size_t> outer(_n + 1, 0);
    std::vector<size_t> inner;
    std::vector<double> values;
    for (size_t col = 0; col < _n; ++col) {
        outer[col] = inner.size();
        for (size_t p = _r_csc_outer[col]; p < _r_csc_outer[col + 1]; ++p) {
            const size_t row = _r_csc_inner[p];
            if (row < _min_mn && _r_csc_val[p] != 0.0) {
                inner.push_back(row);
                values.push_back(_r_csc_val[p]);
            }
        }
    }
    outer[_n] = inner.size();

    _R_sparse = SparseMatrix<>::fromCSC(
        _min_mn,
        _n,
        std::move(values),
        std::move(inner),
        std::move(outer));
}

void SparseQR::reorderFactorColumns(const std::vector<size_t>& columns) {
    std::vector<size_t> outer(_n + 1), inner;
    std::vector<double> values;
    inner.reserve(_r_csc_inner.size());
    values.reserve(_r_csc_val.size());
    _col_map.resize(_n);
    for (size_t column = 0; column < _n; ++column) {
        const size_t source = columns[column];
        _col_map[column] = _perm[source];
        outer[column] = values.size();
        const auto begin = static_cast<std::ptrdiff_t>(_r_csc_outer[source]);
        const auto end = static_cast<std::ptrdiff_t>(_r_csc_outer[source + 1]);
        inner.insert(inner.end(), _r_csc_inner.begin() + begin, _r_csc_inner.begin() + end);
        values.insert(values.end(), _r_csc_val.begin() + begin, _r_csc_val.begin() + end);
    }
    outer[_n] = values.size();
    _r_csc_outer = std::move(outer);
    _r_csc_inner = std::move(inner);
    _r_csc_val = std::move(values);
}

bool SparseQR::tryFactorizeTriangular(bool rankRevealing, FactorStorageBudget* budget) {
    if (!_triangular_pattern) return false;
    for (size_t column = 0; column < _n; ++column) {
        double diagonal = 0;
        for (size_t index = _workspace_outer[column]; index < _workspace_outer[column + 1]; ++index) {
            const size_t row = _workspace_inner[index];
            if (row > column) return false;
            if (row == column) diagonal = _workspace_val[index];
        }
        if (diagonal == 0 || (rankRevealing && std::abs(diagonal) < _factorization_threshold)) return false;
    }
    if (!budget) {
        _r_csc_inner.reserve(_workspace_val.size());
        _r_csc_val.reserve(_workspace_val.size());
    }
    std::vector<size_t> entries;
    const double dropTolerance = _factorization_threshold * std::numeric_limits<double>::epsilon();
    bool leading = true;
    for (size_t column = 0; column < _n; ++column) {
        const size_t begin = _workspace_outer[column], end = _workspace_outer[column + 1];
        entries.resize(end - begin);
        std::iota(entries.begin(), entries.end(), begin);
        std::ranges::sort(entries, [&](size_t first, size_t second) {
            return _workspace_inner[first] < _workspace_inner[second];
        });
        _r_csc_outer[column] = _r_csc_val.size();
        for (size_t index : entries) {
            const size_t row = _workspace_inner[index];
            const double value = _workspace_val[index];
            if (row == column) _r_diag[column] = value;
            if (std::abs(value) <= dropTolerance) continue;
            if (budget) budget->appendR();
            _r_csc_inner.push_back(row);
            _r_csc_val.push_back(value);
        }
        if (std::abs(_r_diag[column]) >= _factorization_threshold) {
            ++_numerical_rank;
            if (leading) ++_leading_numerical_rank;
        } else leading = false;
    }
    _r_csc_outer[_n] = _r_csc_val.size();
    _R_sparse = SparseMatrix<>();
    return true;
}

void SparseQR::factorizeNumeric(bool rankRevealing, FactorStorageBudget* budget) {
    if (!_analyzed) {
        throw std::runtime_error("Call analyze() before factorize().");
    }
    if (!_private_row_pairs.empty()) updatePermutedWorkspaceValues();
    if (std::ranges::any_of(_workspace_val, [](double value) { return !std::isfinite(value); })) {
        clearFactorization();
        throw std::invalid_argument("Sparse QR requires finite matrix entries.");
    }

    compressPrivateRows();

    _ref_ptr.assign(_min_mn + 1, 0);
    _ref_idx.clear();
    _ref_val.clear();
    _ref_beta.assign(_min_mn, 0.0);
    _factorization_threshold = resolvePivotThreshold();
    if (!std::isfinite(_factorization_threshold)) {
        clearFactorization();
        throw std::overflow_error("Sparse QR numerical scale is not representable.");
    }
    _numerical_rank = 0;
    _leading_numerical_rank = 0;
    _col_map.clear();
    std::vector<size_t> independent, dependent;
    if (rankRevealing) {
        independent.reserve(_min_mn);
        dependent.reserve(_n);
    }

    // Production-safe drop policy: tie filtering to factorization scale.
    const double drop_tolerance =
        _factorization_threshold * std::numeric_limits<double>::epsilon();

    _r_csc_outer.assign(_n + 1, 0);
    _r_csc_inner.clear();
    _r_csc_val.clear();
    _r_diag.assign(_min_mn, 0.0);

    if (tryFactorizeTriangular(rankRevealing, budget)) return;
    if (_etree.size() != _n) buildColumnEliminationTree();

    const size_t nnz_est = _workspace_val.size() * 2 + _min_mn;
    if (!budget) {
        _r_csc_inner.reserve(nnz_est);
        _r_csc_val.reserve(nnz_est);
    }

    _factor_accumulator.assign(_m, 0.0);
    _factor_touched_marks.assign(_m, 0);
    _factor_marks.assign(_n, 0);
    _factor_touched_rows.clear();
    _factor_reach.clear();
    _factor_reflector_rows.clear();
    _factor_reflector_values.clear();

    if (!budget) {
        _ref_idx.reserve(_workspace_val.size() + _min_mn);
        _ref_val.reserve(_workspace_val.size() + _min_mn);
    }
    _factor_reach.reserve(_min_mn);
    _factor_touched_rows.reserve(_m);
    _factor_reflector_rows.reserve(_m);
    _factor_reflector_values.reserve(_m);

    const bool allowDenseAccumulator = _min_mn > 8 && _m >= minimumContiguousReflectorSize;
    bool leading_block_is_full_rank = true;
    std::optional<NumericReach> numericReach;
    size_t stamp = 1;

    for (size_t col = 0; col < _n; ++col, ++stamp) {
        const size_t pivot = rankRevealing ? _numerical_rank : col;
        bool accepted = false;
        _r_csc_outer[col] = _r_csc_inner.size();
        _factor_reach.clear();
        _factor_touched_rows.clear();
        const size_t reach_stop = std::min(pivot, _min_mn);
        if (reach_stop < _factor_marks.size()) {
            _factor_marks[reach_stop] = stamp;
        }
        if (pivot < _min_mn) {
            _factor_touched_marks[pivot] = stamp;
            _factor_touched_rows.push_back(pivot);
            _factor_accumulator[pivot] = 0.0;
        }

        const size_t col_begin = _workspace_outer[col];
        const size_t col_end = _workspace_outer[col + 1];
        for (size_t p = col_begin; p < col_end; ++p) {
            const size_t row = _workspace_inner[p];
            const double value = _workspace_val[p];
            if (_factor_touched_marks[row] != stamp) {
                _factor_touched_marks[row] = stamp;
                _factor_touched_rows.push_back(row);
                _factor_accumulator[row] = 0.0;
            }
            _factor_accumulator[row] = value;

            const size_t start = _first_row_elt[row];
            if (!numericReach && start < _min_mn && start < col) {
                appendReachPath(start, col, _min_mn, _etree, _factor_marks, stamp, _factor_reach);
            }
        }

        if (numericReach)
            numericReach->collect(std::span(_workspace_inner).subspan(col_begin, col_end - col_begin),
                pivot, _factor_marks, stamp, _factor_reach);

        const bool denseAccumulator = allowDenseAccumulator
            && useDenseAccumulator(_factor_reach, _ref_ptr, _m, reach_stop);
        FactorColumn columnAccumulator(_factor_accumulator, _factor_touched_rows,
            _factor_touched_marks, stamp, denseAccumulator);
        columnAccumulator.applyReflectors(_factor_reach, _ref_ptr, _ref_idx, _ref_val,
            _ref_beta, drop_tolerance);

        const size_t r_limit = std::min(pivot, _min_mn);
        const auto appendRValue = [&](size_t row) {
            const double value = _factor_accumulator[row];
            if (std::abs(value) > drop_tolerance) {
                if (budget) budget->appendR();
                _r_csc_inner.push_back(row);
                _r_csc_val.push_back(value);
            }
        };
        if (_factor_touched_rows.size() < r_limit / 4) {
            _factor_reach.clear();
            for (size_t row : _factor_touched_rows)
                if (row < r_limit) _factor_reach.push_back(row);
            std::ranges::sort(_factor_reach);
            for (size_t row : _factor_reach) appendRValue(row);
        } else {
            for (size_t row = 0; row < r_limit; ++row)
                if (_factor_touched_marks[row] == stamp) appendRValue(row);
        }

        if (pivot < _min_mn) {
            double leading_value = _factor_accumulator[pivot];
            _factor_reflector_rows.clear();
            _factor_reflector_values.clear();
            _factor_reflector_rows.push_back(pivot);
            _factor_reflector_values.push_back(leading_value);
            for (size_t row : _factor_touched_rows) {
                if (row <= pivot) {
                    continue;
                }
                const double value = _factor_accumulator[row];
                if (std::abs(value) <= drop_tolerance) {
                    continue;
                }
                _factor_reflector_rows.push_back(row);
                _factor_reflector_values.push_back(value);
            }
            if (allowDenseAccumulator)
                sortReflectorRows(_factor_reflector_rows, _factor_reflector_values, _factor_accumulator);
            const auto scaled = measureNorm(_factor_reflector_values);
            const double norm = scaled.scale * scaled.normalized;
            if (!std::isfinite(norm)) {
                clearFactorization();
                throw std::overflow_error("Sparse QR column norm is not representable.");
            }
            if (norm > 0.0 && (!rankRevealing || norm >= _factorization_threshold)) {
                const double alpha = (leading_value >= 0.0) ? -norm : norm;
                const double leading = leading_value / scaled.scale;
                const double denominator = leading_value >= 0.0
                    ? leading + scaled.normalized : leading - scaled.normalized;
                for (double& value : _factor_reflector_values) value = (value / scaled.scale) / denominator;
                _factor_reflector_values[0] = 1.0;
                const double beta = 1.0 + std::abs(leading) / scaled.normalized;
                if (budget) budget->appendReflector(_factor_reflector_rows.size());
                _ref_idx.insert(_ref_idx.end(), _factor_reflector_rows.begin(), _factor_reflector_rows.end());
                _ref_val.insert(_ref_val.end(), _factor_reflector_values.begin(), _factor_reflector_values.end());
                _ref_ptr[pivot + 1] = _ref_idx.size();
                _ref_beta[pivot] = beta;
                _r_diag[pivot] = alpha;
                if (std::abs(alpha) > drop_tolerance) {
                    if (budget) budget->appendR();
                    _r_csc_inner.push_back(pivot);
                    _r_csc_val.push_back(alpha);
                }

                if (norm >= _factorization_threshold) {
                    accepted = true;
                    ++_numerical_rank;
                    if (leading_block_is_full_rank) {
                        ++_leading_numerical_rank;
                    }
                } else {
                    leading_block_is_full_rank = false;
                }
            } else {
                _ref_ptr[pivot + 1] = _ref_ptr[pivot];
                leading_block_is_full_rank = false;
            }
        }

        if (rankRevealing) {
            (accepted ? independent : dependent).push_back(col);
            if (numericReach && accepted)
                numericReach->append(std::span(_workspace_inner).subspan(col_begin, col_end - col_begin), pivot);
            else if (!numericReach && !accepted && col + 1 < _n)
                numericReach.emplace(_first_row_elt, _etree, pivot, _min_mn);
        }
        for (size_t row : _factor_touched_rows) {
            _factor_accumulator[row] = 0.0;
        }
    }

    _r_csc_outer[_n] = _r_csc_inner.size();
    if (rankRevealing) {
        for (size_t index = _numerical_rank + 1; index <= _min_mn; ++index)
            _ref_ptr[index] = _ref_idx.size();
        _leading_numerical_rank = _numerical_rank;
        independent.insert(independent.end(), dependent.begin(), dependent.end());
        if (budget) budget->reorder();
        reorderFactorColumns(independent);
    }
    _R_sparse = SparseMatrix<>();
}

void SparseQR::analyze() {
    preprocessProblem();
    analyzeStructure();
}

void SparseQR::factorize() {
    if (!_analyzed) {
        throw std::runtime_error("Call analyze() before factorize().");
    }
    factorizeNumeric();
}

void SparseQR::qr() {
    preprocessProblem();
    analyzeStructure();
    factorizeNumeric();
}

void SparseQR::qrRankRevealing() {
    preprocessProblem();
    analyzeStructure();
    factorizeNumeric(true);
}

void SparseQR::qrRankRevealingWithStorageLimit(size_t maximumBytes) {
    FactorStorageBudget budget(*this, maximumBytes);
    preprocessProblem();
    analyzeStructure();
    try {
        factorizeNumeric(true, &budget);
    } catch (const StorageLimitExceeded&) {
        clearFactorization();
        throw;
    }
}

size_t SparseQR::factorStorageBytes() const noexcept {
    return (_r_csc_inner.capacity() + _ref_idx.capacity()) * sizeof(size_t)
        + (_r_csc_val.capacity() + _ref_val.capacity()) * sizeof(double);
}

void SparseQR::analyze(const SparseMatrix<>& A) {
    setMatrix(A);
    analyze();
}

void SparseQR::factorize(const SparseMatrix<>& A) {
    setMatrix(A);
    if (!_analyzed) {
        preprocessProblem();
        analyzeStructure();
    }
    factorizeNumeric();
}

void SparseQR::qr(const SparseMatrix<>& A) {
    setMatrix(A);
    qr();
}

void SparseQR::compute(const SparseMatrix<>& A) {
    qr(A);
}

void SparseQR::setPivotThreshold(double threshold) {
    if (!std::isfinite(threshold) || threshold < 0.0) {
        throw std::invalid_argument("pivot threshold must be finite and non-negative.");
    }
    _use_default_threshold = false;
    _pivot_threshold = threshold;
}

void SparseQR::setNumericPivotingEnabled(bool enabled) {
    _enable_numeric_pivoting = enabled;
}

Matrix<> SparseQR::solve(const Matrix<>& b, double damping) const {
    if (_r_diag.empty()) {
        throw std::runtime_error("Call qr() before solve().");
    }
    if (damping < 0.0) {
        throw std::invalid_argument("damping must be non-negative.");
    }
    if (b.rows_size() != _A.rows_size()) {
        throw std::invalid_argument("Right-hand side rows must match A rows.");
    }
    if (_m < _n || _numerical_rank != _n || _leading_numerical_rank != _numerical_rank) {
        Matrix<> coordinates(_A.cols_size(), b.cols_size());

        // A^T P = Q R. The minimum-norm solution has the form Q [y; 0].
        SparseQR transposed(_A.transpose());
        if (!_use_default_threshold) transposed.setPivotThreshold(_pivot_threshold);
        transposed.qrRankRevealing();
        const size_t rank = transposed.checkedLeadingRank();
        if (rank == 0) return coordinates;

        Matrix<> rhs(_A.rows_size(), b.cols_size());
        const auto& permutation = transposed.colsPermutation();
        for (size_t i = 0; i < rhs.rows_size(); ++i)
            for (size_t j = 0; j < rhs.cols_size(); ++j)
                rhs(i, j) = b(permutation[i], j);

        if (rank == rhs.rows_size()) {
            // Full row rank: solve R^T y = P^T b by forward substitution.
            for (size_t i = 0; i < rank; ++i) {
                for (size_t j = 0; j < rhs.cols_size(); ++j) {
                    double value = rhs(i, j);
                    for (size_t p = transposed._r_csc_outer[i]; p < transposed._r_csc_outer[i+1]; ++p) {
                        const size_t row = transposed._r_csc_inner[p];
                        if (row < i) value -= transposed._r_csc_val[p] * coordinates(row, j);
                    }
                    coordinates(i, j) = value / transposed._r_diag[i];
                }
            }
        } else {
            // For dependent/inconsistent rows, solve the reduced least-squares problem.
            transposed.buildSparseRFromCSC();
            const auto reduced = transposed._R_sparse.getSubmatrix(0, 0, rank, rhs.rows_size()).transpose();
            SparseQR reducedQR(reduced);
            if (!_use_default_threshold) reducedQR.setPivotThreshold(_pivot_threshold);
            reducedQR.qr();
            if (reducedQR.rank() != rank)
                throw std::runtime_error("Reduced QR factors lost numerical rank.");
            const Matrix<> y = reducedQR.solve(rhs, 0.0);
            for (size_t i = 0; i < rank; ++i)
                for (size_t j = 0; j < rhs.cols_size(); ++j)
                    coordinates(i, j) = y(i, j);
        }
        return transposed.applyQ(coordinates);
    }

    (void)damping;

    const size_t rank = _numerical_rank;
    const size_t nrhs = b.cols_size();
    const size_t ld = nrhs;

    _qt_workspace.resize(_m * ld);
    for (size_t i = 0; i < _m; ++i) {
        for (size_t j = 0; j < nrhs; ++j) {
            _qt_workspace[i * ld + j] = b(i, j);
        }
    }
    applyQtDense(_qt_workspace.data(), nrhs, ld);

    std::vector<double> zbuf(rank * ld, 0.0);
    backsolveCSC(_qt_workspace.data(), zbuf.data(), rank, nrhs, ld, ld);

    Matrix<> x(_n, b.cols_size());
    for (size_t j = 0; j < _n; ++j) {
        const size_t orig = colsPermutation()[j];
        for (size_t rhs = 0; rhs < b.cols_size(); ++rhs) {
            if (j < _numerical_rank) {
                x(orig, rhs) = zbuf[j * ld + rhs];
            } else {
                x(orig, rhs) = 0.0;
            }
        }
    }
    return x;
}

Matrix<> SparseQR::pseudoInverse(double damping) const {
    if (_r_diag.empty()) {
        throw std::runtime_error("Call qr() before pseudoInverse().");
    }
    if (damping < 0.0) {
        throw std::invalid_argument("damping must be non-negative.");
    }
    if (damping == 0.0 && _m >= _n && _numerical_rank == _n && _leading_numerical_rank == _numerical_rank) {
        Matrix<> identity(_m, _m);
        for (size_t i = 0; i < _m; ++i) {
            identity(i, i) = 1.0;
        }
        return solve(identity, 0.0);
    }
    Matrix<> denseR = R();
    Matrix<> q = Q();
    if (denseR.rows_size() != q.cols_size()) {
        throw std::runtime_error("pseudoInverse: inconsistent Q and R dimensions.");
    }
    Matrix<> Rt = denseR.transpose();
    Matrix<> Qt = q.transpose();
    if (Rt.cols_size() != Qt.rows_size()) {
        throw std::runtime_error("pseudoInverse: internal multiplication dimensions are inconsistent.");
    }
    Matrix<> RtR = Rt * denseR;
    Matrix<> reg = Matrix<>::identity(RtR.rows_size(), RtR.cols_size()) * damping;
    Matrix<> inv = (RtR + reg).inverse();
    Matrix<> pinvPerm = inv * Rt * Qt;
    Matrix<> pinv(_A.cols_size(), pinvPerm.cols_size());
    for (size_t j = 0; j < _A.cols_size(); ++j) {
        const size_t orig = colsPermutation()[j];
        for (size_t col = 0; col < pinvPerm.cols_size(); ++col) {
            pinv(orig, col) = pinvPerm(j, col);
        }
    }
    return pinv;
}

size_t SparseQR::checkedLeadingRank() const {
    if (_r_csc_outer.size() != _n + 1)
        throw std::runtime_error("Call qr() before accessing triangular factors.");
    if (_leading_numerical_rank != _numerical_rank)
        throw std::runtime_error("The numerical basis must occupy the leading block; use qrRankRevealing().");
    return _numerical_rank;
}

std::vector<double> SparseQR::columnDependency(size_t column) const {
    const size_t basisSize = checkedLeadingRank();
    if (column < basisSize || column >= _n)
        throw std::out_of_range("Dependency column must follow the leading numerical basis.");
    std::vector<double> rhs(basisSize, 0.0), coefficients(basisSize, 0.0);
    for (size_t index = _r_csc_outer[column]; index < _r_csc_outer[column + 1]; ++index)
        if (_r_csc_inner[index] < basisSize) rhs[_r_csc_inner[index]] = _r_csc_val[index];
    backsolveCSC(rhs.data(), coefficients.data(), basisSize, 1, 1, 1);
    if (std::ranges::any_of(coefficients, [](double value) { return !std::isfinite(value); }))
        throw std::runtime_error("Non-finite triangular solution.");
    return coefficients;
}

double SparseQR::leadingBlockReciprocalConditionBound() const {
    const size_t basisSize = checkedLeadingRank();
    if (basisSize == 0) return 1;
    std::vector<long double> rowNorms(basisSize, 0), inverseBounds(basisSize, 1);
    for (size_t column = 0; column < basisSize; ++column)
        for (size_t index = _r_csc_outer[column]; index < _r_csc_outer[column + 1]; ++index)
            rowNorms[_r_csc_inner[index]] += std::abs(static_cast<long double>(_r_csc_val[index]));
    for (size_t next = basisSize; next > 0; --next) {
        const size_t column = next - 1;
        const long double diagonal = std::abs(static_cast<long double>(_r_diag[column]));
        if (diagonal == 0 || !std::isfinite(diagonal)) return 0;
        inverseBounds[column] /= diagonal;
        for (size_t index = _r_csc_outer[column]; index < _r_csc_outer[column + 1]; ++index)
            if (_r_csc_inner[index] < column)
                inverseBounds[_r_csc_inner[index]] += std::abs(static_cast<long double>(_r_csc_val[index])) * inverseBounds[column];
    }
    const long double conditionBound = std::ranges::max(rowNorms) * std::ranges::max(inverseBounds);
    if (!std::isfinite(conditionBound) || conditionBound == 0) return 0;
    return static_cast<double>(std::min(1.0L, 1 / conditionBound));
}

size_t SparseQR::rank(double tol) const {
    if (_r_diag.empty()) {
        throw std::runtime_error("Call qr() before rank().");
    }
    if (tol < 0.0) {
        return _numerical_rank;
    }

    buildSparseRFromCSC();
    const size_t min_dim = std::min(_R_sparse.rows_size(), _R_sparse.cols_size());
    size_t r = 0;
    for (size_t i = 0; i < min_dim; ++i) {
        if (std::abs(_R_sparse(i, i)) >= tol) {
            ++r;
        }
    }
    return r;
}

SparseMatrix<> SparseQR::A() const {
    return _A;
}

const std::vector<size_t>& SparseQR::colsPermutation() const {
    return _col_map.empty() ? _perm : _col_map;
}

Matrix<> SparseQR::applyQ(const Matrix<>& B) const {
    if (_r_diag.empty()) throw std::runtime_error("Call qr() before applyQ().");
    if (B.rows_size() != _A.rows_size()) {
        throw std::invalid_argument("applyQ: matrix rows must match A rows.");
    }
    Matrix<> result(B);
    for (size_t kk = _ref_beta.size(); kk > 0; --kk) {
        const size_t k = kk - 1;
        const double beta = _ref_beta[k];
        if (beta == 0.0) {
            continue;
        }
        const size_t rstart = _ref_ptr[k];
        const size_t rend = _ref_ptr[k + 1];
        const size_t* ridx = _ref_idx.data() + rstart;
        const double* rval = _ref_val.data() + rstart;
        const size_t rlen = rend - rstart;
        for (size_t j = 0; j < result.cols_size(); ++j) {
            applyReflectorToColumn(std::span(ridx, rlen), std::span(rval, rlen), beta,
                [&](size_t row) { return result(row, j); },
                [&](size_t row, double value) { result(row, j) = value; });
        }
    }
    applyPrivateRows(std::span(_private_row_pairs), _A.valueData(), result.cols_size(), true,
        [&](size_t row, size_t column) -> double& { return result(row, column); });
    permuteRows(_row_swaps, true, [&](size_t first, size_t second) {
        for (size_t column = 0; column < result.cols_size(); ++column)
            std::swap(result(first, column), result(second, column));
    });
    return result;
}

Matrix<> SparseQR::applyQt(const Matrix<>& B) const {
    if (_r_diag.empty()) throw std::runtime_error("Call qr() before applyQt().");
    if (B.rows_size() != _A.rows_size()) {
        throw std::invalid_argument("applyQt: matrix rows must match A rows.");
    }
    Matrix<> result(B);
    permuteRows(_row_swaps, false, [&](size_t first, size_t second) {
        for (size_t column = 0; column < result.cols_size(); ++column)
            std::swap(result(first, column), result(second, column));
    });
    applyPrivateRows(std::span(_private_row_pairs), _A.valueData(), result.cols_size(), false,
        [&](size_t row, size_t column) -> double& { return result(row, column); });
    for (size_t k = 0; k < _ref_beta.size(); ++k) {
        const double beta = _ref_beta[k];
        if (beta == 0.0) {
            continue;
        }
        const size_t rstart = _ref_ptr[k];
        const size_t rend = _ref_ptr[k + 1];
        const size_t* ridx = _ref_idx.data() + rstart;
        const double* rval = _ref_val.data() + rstart;
        const size_t rlen = rend - rstart;
        for (size_t j = 0; j < result.cols_size(); ++j) {
            applyReflectorToColumn(std::span(ridx, rlen), std::span(rval, rlen), beta,
                [&](size_t row) { return result(row, j); },
                [&](size_t row, double value) { result(row, j) = value; });
        }
    }
    return result;
}

void SparseQR::applyQtDense(double* data, size_t nrhs, size_t ld) const {
    permuteRows(_row_swaps, false, [&](size_t first, size_t second) {
        for (size_t rhs = 0; rhs < nrhs; ++rhs)
            std::swap(data[first * ld + rhs], data[second * ld + rhs]);
    });
    applyPrivateRows(std::span(_private_row_pairs), _A.valueData(), nrhs, false,
        [&](size_t row, size_t column) -> double& { return data[row * ld + column]; });
    for (size_t k = 0; k < _ref_beta.size(); ++k) {
        const double beta = _ref_beta[k];
        if (beta == 0.0) continue;
        const size_t rstart = _ref_ptr[k];
        const size_t rend = _ref_ptr[k + 1];
        const size_t* ridx = _ref_idx.data() + rstart;
        const double* rval = _ref_val.data() + rstart;
        const size_t rlen = rend - rstart;

        for (size_t j = 0; j < nrhs; ++j) {
            applyReflectorToColumn(std::span(ridx, rlen), std::span(rval, rlen), beta,
                [&](size_t row) { return data[row * ld + j]; },
                [&](size_t row, double value) { data[row * ld + j] = value; });
        }
    }
}

void SparseQR::backsolveCSC(
    const double* rhs,
    double* x,
    size_t rank,
    size_t nrhs,
    size_t ld_rhs,
    size_t ld_x) const
{
    for (size_t j = 0; j < nrhs; ++j) {
        for (size_t i = 0; i < rank; ++i) {
            x[i * ld_x + j] = rhs[i * ld_rhs + j];
        }
    }

    for (size_t kk = rank; kk > 0; --kk) {
        const size_t k = kk - 1;
        const double diag = _r_diag[k];
        if (std::abs(diag) < _factorization_threshold) {
            throw std::runtime_error(
                "backsolveCSC: encountered a pivot below the numerical rank threshold.");
        }
        const double inv_diag = 1.0 / diag;
        for (size_t j = 0; j < nrhs; ++j) {
            x[k * ld_x + j] *= inv_diag;
        }
        for (size_t p = _r_csc_outer[k]; p < _r_csc_outer[k + 1]; ++p) {
            const size_t row = _r_csc_inner[p];
            if (row >= k || row >= rank) continue;
            const double val = _r_csc_val[p];
            for (size_t j = 0; j < nrhs; ++j) {
                x[row * ld_x + j] -= val * x[k * ld_x + j];
            }
        }
    }
}

Matrix<> SparseQR::solveUpperTriangular(const Matrix<>& rhs, size_t effective_rank) const {
    if (_r_diag.empty()) {
        throw std::runtime_error("Call qr() before solveUpperTriangular().");
    }
    if (effective_rank > _min_mn) {
        throw std::invalid_argument("solveUpperTriangular: effective rank exceeds the triangular factor size.");
    }
    if (rhs.rows_size() != effective_rank) {
        throw std::invalid_argument("solveUpperTriangular: right-hand side rows must match the effective rank.");
    }

    const size_t ld = rhs.cols_size();
    std::vector<double> rhs_buf(effective_rank * ld, 0.0);
    std::vector<double> x_buf(effective_rank * ld, 0.0);
    for (size_t row = 0; row < effective_rank; ++row) {
        for (size_t col = 0; col < rhs.cols_size(); ++col) {
            rhs_buf[row * ld + col] = rhs(row, col);
        }
    }

    backsolveCSC(rhs_buf.data(), x_buf.data(), effective_rank, rhs.cols_size(), ld, ld);

    Matrix<> x(effective_rank, rhs.cols_size());
    for (size_t row = 0; row < effective_rank; ++row) {
        for (size_t col = 0; col < rhs.cols_size(); ++col) {
            x(row, col) = x_buf[row * ld + col];
        }
    }
    return x;
}

Matrix<> SparseQR::Q() const {
    if (_r_diag.empty()) {
        return Matrix<>();
    }
    const size_t m = _A.rows_size();
    const size_t k = std::min(_A.rows_size(), _A.cols_size());
    Matrix<> identity(m, k);
    for (size_t i = 0; i < k; ++i) {
        identity(i, i) = 1.0;
    }
    return applyQ(identity);
}

Matrix<> SparseQR::R() const {
    if (_r_diag.empty()) return Matrix<>();
    buildSparseRFromCSC();
    return _R_sparse.toDense();
}
