#include "EllipseErrors.h"
#include "Jet.h"
#include <optional>
#include <numbers>

namespace Math {
namespace {
using D = detail::Residual;
using Ellipse = EllipseCoordinates;

struct Vector {
    D x, y;
    Vector operator-(Vector b) const { return {x - b.x, y - b.y}; }
    Vector left() const { return {0 - y, x}; }
    D dot(Vector b) const { return x * b.x + y * b.y; }
    D length() const { return norm(x, y); }
};

Vector point(PointCoordinates p, auto value) { return {value(p[0]), value(p[1])}; }
Vector unit(D angle) {
    // The normalized tangent (1, t) has angle atan(t), equal to t through order two at zero.
    const auto x = std::cos(angle.value), y = std::sin(angle.value);
    const auto t = angle - angle.value;
    const auto length = norm(1, t);
    return {(x - y * t) / length, (y + x * t) / length};
}

long double norm(long double x, long double y) { return std::hypot(x, y); }
constexpr auto scalar = [](const D& x) { return x.value; };
constexpr auto jet = [](const D& x) { return x; };

// Support distance in a unit direction.
struct Outline {
    Vector axis;
    D rx, ry;

    Vector local(Vector n) const { return {axis.dot(n), axis.left().dot(n)}; }
    D support(Vector n) const {
        const auto p = local(n);
        return norm(rx * p.x, ry * p.y);
    }
    // Project the contact point onto the tangent. The root search only needs values.
    template<class T>
    T contactOffset(T x, T y, auto read) const {
        const auto u = read(axis.x) * x + read(axis.y) * y;
        const auto v = read(axis.x) * y - read(axis.y) * x;
        const auto a = read(rx), b = read(ry);
        return (b * b - a * a) * u * v / norm(a * u, b * v);
    }
};

Outline outline(Ellipse e, auto value) {
    return {unit(value(e.angle)), value(e.radiusX), value(e.radiusY)};
}

// Maximal projected separation is the signed Euclidean clearance. Changing
// the sign of the inner support tests containment instead of external contact.
struct Gap {
    Vector delta;
    Outline first;
    std::optional<Outline> second;
    int sign1 = -1, sign2 = -1;

    D separation(Vector n) const {
        auto result = delta.dot(n) + sign1 * first.support(n);
        if (second) result = result + sign2 * second->support(n);
        return result;
    }

    // At contact, the separation vector has no tangential component.
    template<class T>
    T transverse(T x, T y, auto read) const {
        auto offset = read(delta.y) * x - read(delta.x) * y + sign1 * first.contactOffset(x, y, read);
        if (second) offset = offset + sign2 * second->contactOffset(x, y, read);
        return offset;
    }

    long double transverse(long double t) const {
        return transverse(std::cos(t), std::sin(t), scalar);
    }

    D stationary(long double t) const {
        const auto n = unit(D::variable(t, 2));
        const auto offset = transverse(n.x, n.y, jet);
        // One Newton step at the root keeps the normal coupled to the coordinates.
        const auto angle = offset.g[2] < 0 ? t - offset / offset.g[2] : D(t);
        return separation(unit(angle));
    }

    D maximum(D start = 0, bool half = false) const {
        constexpr long double step = std::numbers::pi_v<long double> / 16;
        const unsigned count = half ? 16 : 32;
        long double left = start.value, previous = transverse(left);
        D best = !half && previous == 0 ? stationary(start.value) : separation(unit(start));
        auto consider = [&](D gap) {
            if (gap.value > best.value) best = gap;
        };
        if (half) consider(separation(unit(start + std::numbers::pi_v<long double>)));

        // Bracket local maxima, including the near and far sides of an eccentric ellipse.
        for (unsigned i = 1; i <= count; ++i) {
            const auto right = start.value + i * step;
            const auto next = transverse(right);
            if (previous > 0 && next <= 0) {
                auto lo = left, hi = right;
                for (int j = 0; j < 56; ++j) {
                    const auto mid = (lo + hi) / 2;
                    if (transverse(mid) > 0) lo = mid;
                    else hi = mid;
                }
                consider(stationary((lo + hi) / 2));
            }
            left = right;
            previous = next;
        }
        return best;
    }
};

std::shared_ptr<ErrorFunction> tangency(Ellipse e, PointCoordinates center, std::vector<double*> other,
                                        double kind, auto secondOutline) {
    if (kind != 0 && kind != 1 && kind != 2) throw std::invalid_argument("Invalid tangency kind");
    auto vars = e.variables();
    vars.insert(vars.end(), other.begin(), other.end());
    return std::make_shared<detail::JetError>(std::move(vars), [=](auto value) {
        const auto first = outline(e, value), second = secondOutline(value);
        if (first.rx.value <= 0 || first.ry.value <= 0 || second.rx.value <= 0 || second.ry.value <= 0)
            return D(detail::undefined);
        const auto area1 = first.rx.value * first.ry.value;
        const auto area2 = second.rx.value * second.ry.value;
        if ((kind == 1 && area1 <= area2) ||
            (kind == 2 && area2 <= area1)) return D(detail::undefined);
        const auto d = point(center, value) - point(e.center, value);
        return Gap{d, first, second, kind == 2 ? 1 : -1,
                                  kind == 1 ? 1 : -1}.maximum();
    });
}
} // namespace

std::shared_ptr<ErrorFunction> ellipseAngleError(double* angle, double radians) {
    if (!std::isfinite(radians)) throw std::invalid_argument("Invalid ellipse angle");
    return std::make_shared<detail::JetError>(std::vector<double*>{angle}, [=](auto value) {
        auto difference = value(angle) - radians;
        difference.value = std::remainder(difference.value, std::numbers::pi_v<long double>);
        return difference;
    });
}

std::shared_ptr<ErrorFunction> pointEllipseError(PointCoordinates p, Ellipse e, double distance, bool inside) {
    if (!std::isfinite(distance)) throw std::invalid_argument("Invalid ellipse distance");
    auto vars = e.variables();
    vars.insert(vars.begin(), {p[0], p[1]});
    return std::make_shared<detail::JetError>(std::move(vars), [=](auto value) {
        const auto shape = outline(e, value);
        if (shape.rx.value <= 0 || shape.ry.value <= 0) return D(detail::undefined);
        const auto delta = point(p, value) - point(e.center, value);
        const auto gap = Gap{delta, shape, {}}.maximum();
        if (inside && gap.value <= 0) return D(0);
        return gap - distance;
    });
}

std::shared_ptr<ErrorFunction> lineEllipseError(PointCoordinates first, PointCoordinates second, Ellipse e,
                                                LineEllipseRelation relation, double target) {
    if (!std::isfinite(target) || (relation == LineEllipseRelation::Distance && target < 0) ||
        (relation == LineEllipseRelation::Tangent && std::abs(target) != 1))
        throw std::invalid_argument("Invalid line-ellipse target");
    auto vars = e.variables();
    vars.insert(vars.begin(), {first[0], first[1], second[0], second[1]});
    return std::make_shared<detail::JetError>(std::move(vars), [=](auto value) {
        const auto shape = outline(e, value);
        if (shape.rx.value <= 0 || shape.ry.value <= 0) return D(detail::undefined);
        const auto a = point(first, value), b = point(second, value), c = point(e.center, value);
        const auto direction = b - a;
        const auto length = direction.length();
        if (relation == LineEllipseRelation::Distance) {
            if (length.value == 0) return Gap{a - c, shape, {}}.maximum() - target;
            // Each endpoint minimizes the segment projection on one semicircle of normals.
            const auto start = arcTangent2(0 - direction.x, direction.y);
            const auto p = Gap{a - c, shape, {}}.maximum(start, true);
            const auto q = Gap{b - c, shape, {}}.maximum(start + std::numbers::pi_v<long double>, true);
            return (p.value >= q.value ? p : q) - target;
        }
        if (length.value == 0) return D(detail::undefined);
        const Vector along{direction.x / length, direction.y / length};
        const auto offset = (c - a).dot(along.left());
        if (relation == LineEllipseRelation::Tangent) return offset - target * shape.support(along.left());
        // The two points with normal parallel to the line have opposite transverse offsets.
        const auto shift = shape.contactOffset(along.x, along.y, jet);
        return std::abs(offset.value - shift.value) < std::abs(offset.value + shift.value)
            ? offset - shift : offset + shift;
    });
}

std::shared_ptr<ErrorFunction> ellipseEllipseTangentError(Ellipse a, Ellipse b, double kind) {
    return tangency(a, b.center, b.variables(), kind, [b](auto value) { return outline(b, value); });
}

std::shared_ptr<ErrorFunction> ellipseCircleTangentError(Ellipse e, PointCoordinates c, double* radius, double kind) {
    return tangency(e, c, {c[0], c[1], radius}, kind,
        [radius](auto value) { return Outline{{1, 0}, value(radius), value(radius)}; });
}

std::shared_ptr<ErrorFunction> ellipseArcTangentError(Ellipse e, PointCoordinates c, PointCoordinates p, double kind) {
    return tangency(e, c, {c[0], c[1], p[0], p[1]}, kind, [c, p](auto value) {
        const auto radius = (point(p, value) - point(c, value)).length();
        return Outline{{1, 0}, radius, radius};
    });
}
} // namespace Math
