#include "CurveContinuity.h"
#include "Jet.h"
#include <algorithm>

namespace Math {
namespace {
using Scalar = detail::Residual;
using Row = std::shared_ptr<ErrorFunction>;

// With fixed weights and knots every endpoint derivative is linear in its controls.
struct LinearForm {
    std::vector<std::pair<double*, long double>> terms;

    void add(double* variable, long double coefficient) {
        if (coefficient == 0) return;
        for (auto& [v, c] : terms) {
            if (v == variable) {
                c += coefficient;
                return;
            }
        }
        terms.emplace_back(variable, coefficient);
    }
    void appendVariables(std::vector<double*>& variables) const {
        for (auto [v, c] : terms)
            if (c != 0 && std::find(variables.begin(), variables.end(), v) == variables.end())
                variables.push_back(v);
    }
    Scalar evaluate(auto value) const {
        Scalar result;
        for (auto [v, c] : terms) result = result + c * value(v);
        return result;
    }
};

struct Vector {
    Scalar x, y;
};
Scalar cross(Vector a, Vector b) { return a.x * b.y - a.y * b.x; }
Scalar dot(Vector a, Vector b) { return a.x * b.x + a.y * b.y; }

struct EndpointDerivatives {
    std::array<LinearForm, 4> x, y;

    explicit EndpointDerivatives(const CurveEndpoint& endpoint) {
        const int sign = endpoint.reverse ? -1 : 1;
        for (const auto& term : endpoint.basis) {
            const auto [px, py] = endpoint.controls.at(term.index);
            if (!px || !py) throw std::invalid_argument("Null curve control");
            const std::array coefficients{term.coefficient, sign * term.firstDerivative,
                                          term.secondDerivative, sign * term.thirdDerivative};
            for (unsigned i = 0; i < coefficients.size(); ++i) {
                x[i].add(px, coefficients[i]);
                y[i].add(py, coefficients[i]);
            }
        }
    }

    Vector derivative(unsigned order, auto value) const {
        return {x[order].evaluate(value), y[order].evaluate(value)};
    }

    Scalar curvature(unsigned order, auto value) const {
        const auto v = derivative(1, value), a = derivative(2, value);
        const auto speed = norm(v.x, v.y);
        if (speed.value == 0) return Scalar(detail::undefined);
        // Differentiate signed curvature along the curve, then convert to arc length.
        using AlongCurve = detail::Jet<1, Scalar>;
        const auto jerk = order == 3 ? derivative(3, value) : Vector{};
        const auto vx = AlongCurve::variable(v.x, 0, a.x), vy = AlongCurve::variable(v.y, 0, a.y);
        const auto ax = AlongCurve::variable(a.x, 0, jerk.x), ay = AlongCurve::variable(a.y, 0, jerk.y);
        const auto speed2 = vx * vx + vy * vy;
        const auto kappa = (vx * ay - vy * ax) / (speed2 * squareRoot(speed2));
        return order == 2 ? kappa.value : kappa.g[0] / speed;
    }
};

void joinCoordinate(std::vector<Row>& rows, LinearForm a, const LinearForm& b) {
    for (auto [v, c] : b.terms) a.add(v, -c);
    std::vector<double*> vars;
    a.appendVariables(vars);
    if (vars.empty()) return;
    if (a.terms.size() == 2 && a.terms[0].second == 1 && a.terms[1].second == -1) {
        rows.push_back(std::make_shared<CoordinateDifferenceError>(vars));
        return;
    }
    rows.push_back(std::make_shared<detail::JetError>(vars, [a](auto value) { return a.evaluate(value); }));
}
} // namespace

std::vector<std::shared_ptr<ErrorFunction>> curveContinuityErrors(
    unsigned order, const CurveEndpoint& first, const CurveEndpoint& second) {
    if (order < 1 || order > 3) throw std::invalid_argument("Expected continuity order 1, 2 or 3");
    const EndpointDerivatives a(first), b(second);
    std::vector<Row> rows;
    joinCoordinate(rows, a.x[0], b.x[0]);
    joinCoordinate(rows, a.y[0], b.y[0]);
    std::vector<double*> vars;
    for (unsigned i = 1; i <= order; ++i) {
        for (auto* end : {&a, &b}) {
            end->x[i].appendVariables(vars);
            end->y[i].appendVariables(vars);
        }
        auto condition = [a, b, i](auto value) {
            if (i == 1) {
                const auto u = a.derivative(1, value), v = b.derivative(1, value);
                return arcTangent2(cross(u, v), dot(u, v));
            }
            return a.curvature(i, value) - b.curvature(i, value);
        };
        rows.push_back(std::make_shared<detail::JetError>(vars, condition));
    }
    return rows;
}
} // namespace Math
