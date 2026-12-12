#include "RationalBSplineError.h"
#include "BSpline.h"
#include "BSplineBasis.h"
#include <algorithm>

namespace {

struct SplineEquation {
    unsigned degree;
    std::vector<double> knots, weights;
    std::vector<double*> variables;
    double argumentPeriod;

    SplineEquation(unsigned degree, std::vector<double> knots, std::vector<double> weights,
                   std::vector<double*> variables, double period)
        : degree(degree), knots(std::move(knots)), weights(std::move(weights)),
          variables(std::move(variables)), argumentPeriod(period) {
        validateRationalBSpline(degree, this->knots, this->weights);
        if (this->variables.size() != this->weights.size() + 2)
            throw std::invalid_argument("Spline equation variable count must match its coefficients");
        if (!std::isfinite(period) || period < 0)
            throw std::invalid_argument("Argument period must be finite and non-negative");
        if (std::find(this->variables.begin(), this->variables.end() - 1, this->variables.back()) != this->variables.end() - 1)
            throw std::invalid_argument("Spline argument must have a distinct variable");
    }

    Math::detail::Residual operator()(auto value) const {
        auto t = value(variables.back());
        if (!std::isfinite(t.value) || (argumentPeriod == 0 && (t.value < 0 || t.value > 1)))
            throw FunctionDomainError("Spline equation argument outside its domain");
        if (argumentPeriod > 0) {
            // Wrapping translates the parameter by a constant on each period.
            double wrapped = std::fmod(*variables.back(), argumentPeriod);
            if (wrapped < 0) wrapped += argumentPeriod;
            t.value = wrapped;
            t = t / argumentPeriod;
        }
        const double first = knots[degree], last = knots[weights.size()];
        auto u = first + (static_cast<long double>(last) - first) * t;
        // Match the public basis evaluator at span boundaries.
        u.value = std::lerp(first, last, static_cast<double>(t.value));
        auto result = value(variables.front());
        Math::detail::forEachBasisTerm(degree, knots, weights, u.value, u, [&](std::size_t i, const auto& term) {
            result = result - term * value(variables[i + 1]);
        });
        return result;
    }
};

}

RationalBSplineError::RationalBSplineError(std::vector<double*> variables, unsigned degree,
    std::vector<double> knots, std::vector<double> weights, double argumentPeriod)
    : ErrorFunction(variables, Math::detail::JetError::evaluator(
          SplineEquation(degree, std::move(knots), std::move(weights), variables, argumentPeriod))) {}
