#include "RationalBSplineError.h"
#include "BSpline.h"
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

    long double evaluate(std::span<double* const> derivatives) const {
        auto* argument = variables.back();
        double t = *argument;
        if (!std::isfinite(t) || (argumentPeriod == 0 && (t < 0 || t > 1)))
            throw FunctionDomainError("Spline equation argument outside its domain");
        if (argumentPeriod > 0) {
            t = std::fmod(t, argumentPeriod);
            if (t < 0) t += argumentPeriod;
            t /= argumentPeriod;
        }
        const double first = knots[degree], last = knots[weights.size()];
        const double u = std::lerp(first, last, t);
        const long double scale = (static_cast<long double>(last) - first) /
            (argumentPeriod > 0 ? argumentPeriod : 1);
        const auto isArgument = [argument](double* v) { return v == argument; };
        const auto order = std::count_if(derivatives.begin(), derivatives.end(), isArgument);
        if (derivatives.size() == 2 && order == 0) return 0;
        long double result = derivatives.empty() ? *variables[0]
            : derivatives.size() == 1 && derivatives.front() == variables[0] ? 1 : 0;
        for (const auto& term : rationalBSplineBasis(degree, knots, weights, u)) {
            auto* coefficientVariable = variables[term.index + 1];
            if (derivatives.empty()) result -= term.coefficient * *coefficientVariable;
            else if (derivatives.size() == 1)
                result -= isArgument(derivatives.front()) ? term.firstDerivative * scale * *coefficientVariable
                    : derivatives.front() == coefficientVariable ? term.coefficient : 0;
            else if (order == 2) result -= term.secondDerivative * scale * scale * *coefficientVariable;
            else if (derivatives[isArgument(derivatives[0]) ? 1 : 0] == coefficientVariable)
                result -= term.firstDerivative * scale;
        }
        return result;
    }
};

}

RationalBSplineError::RationalBSplineError(std::vector<double*> variables, unsigned degree,
    std::vector<double> knots, std::vector<double> weights, double argumentPeriod)
    : ErrorFunction(variables,
        [equation = std::make_shared<SplineEquation>(degree, std::move(knots), std::move(weights), variables, argumentPeriod)]
        (std::span<double* const> derivatives) { return equation->evaluate(derivatives); }) {}
