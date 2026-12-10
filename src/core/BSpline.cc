#include "BSpline.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

void validateRationalBSpline(unsigned degree, std::span<const double> knots, std::span<const double> weights) {
    const auto count = weights.size();
    if (count <= degree || knots.size() != count + std::size_t(degree) + 1)
        throw std::invalid_argument("Invalid B-spline coefficient dimensions");
    for (double weight : weights)
        if (!std::isfinite(weight) || weight <= 0) throw std::invalid_argument("Rational weights must be finite and positive");
    for (double knot : knots)
        if (!std::isfinite(knot)) throw std::invalid_argument("Knots must be finite");
    if (!std::is_sorted(knots.begin(), knots.end()))
        throw std::invalid_argument("Knots must be non-decreasing");
    if (!std::isfinite(knots.back() - knots.front()))
        throw std::invalid_argument("Knot range must be finite");
    if (knots[count] <= knots[degree]) throw std::invalid_argument("B-spline argument interval must be non-empty");
    std::size_t multiplicity = 0;
    for (std::size_t i = 0; i < knots.size(); ++i) {
        multiplicity = i && knots[i] == knots[i - 1] ? multiplicity + 1 : 1;
        if (multiplicity > std::size_t(degree) + 1)
            throw std::invalid_argument("Knot multiplicity exceeds degree plus one");
    }
}

std::vector<RationalBSplineTerm> rationalBSplineBasis(unsigned degree,
    std::span<const double> knots, std::span<const double> weights, double parameter) {
    validateRationalBSpline(degree, knots, weights);
    if (!std::isfinite(parameter)) throw std::invalid_argument("B-spline argument must be finite");
    const std::size_t count = weights.size(), end = count;
    const double first = knots[degree], last = knots[count];
    if (parameter < first || parameter > last) throw std::out_of_range("B-spline argument outside its interval");
    const std::size_t span = parameter == last ?
        std::lower_bound(knots.begin() + degree, knots.begin() + end + 1, parameter) - knots.begin() - 1 :
        std::upper_bound(knots.begin() + degree, knots.begin() + end + 1, parameter) - knots.begin() - 1;
    std::vector<long double> values(degree + 1), firsts(degree + 1), seconds(degree + 1);
    std::vector<long double> left(degree + 1), right(degree + 1);
    values[0] = 1;
    for (std::size_t j = 1; j <= degree; ++j) {
        left[j] = static_cast<long double>(parameter) - knots[span + 1 - j];
        right[j] = static_cast<long double>(knots[span + j]) - parameter;
        long double saved = 0, savedFirst = 0, savedSecond = 0;
        for (std::size_t r = 0; r < j; ++r) {
            const long double denominator = right[r + 1] + left[j - r];
            const long double term = values[r] / denominator;
            const long double termFirst = firsts[r] / denominator, termSecond = seconds[r] / denominator;
            values[r] = saved + right[r + 1] * term;
            firsts[r] = savedFirst + right[r + 1] * termFirst - term;
            seconds[r] = savedSecond + right[r + 1] * termSecond - 2 * termFirst;
            saved = left[j - r] * term;
            savedFirst = left[j - r] * termFirst + term;
            savedSecond = left[j - r] * termSecond + 2 * termFirst;
        }
        values[j] = saved;
        firsts[j] = savedFirst;
        seconds[j] = savedSecond;
    }

    double maxWeight = 0;
    for (std::size_t j = 0; j <= degree; ++j)
        maxWeight = std::max(maxWeight, weights[span - degree + j]);
    long double denominator = 0, denominatorFirst = 0, denominatorSecond = 0;
    for (std::size_t j = 0; j <= degree; ++j) {
        const long double weight = static_cast<long double>(weights[span - degree + j]) / maxWeight;
        values[j] *= weight;
        firsts[j] *= weight;
        seconds[j] *= weight;
        denominator += values[j];
        denominatorFirst += firsts[j];
        denominatorSecond += seconds[j];
    }
    std::vector<RationalBSplineTerm> result;
    result.reserve(degree + 1);
    for (std::size_t j = 0; j <= degree; ++j) {
        const auto value = values[j] / denominator;
        const auto first = (firsts[j] - value * denominatorFirst) / denominator;
        const auto second = (seconds[j] - 2 * first * denominatorFirst - value * denominatorSecond) / denominator;
        result.push_back({span - degree + j, value, first, second});
    }
    return result;
}
