#include "sparse/SparseDogLegSolver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {

double vectorNorm(const Matrix<>& vector) {
    double scale = 0;
    for (size_t i = 0; i < vector.rows_size(); ++i) {
        const double value = std::abs(vector(i, 0));
        if (!std::isfinite(value)) return value;
        scale = std::max(scale, value);
    }
    if (scale == 0) return 0;
    double sum = 0;
    for (size_t i = 0; i < vector.rows_size(); ++i) {
        const double value = vector(i, 0) / scale;
        sum += value * value;
    }
    return scale * std::sqrt(sum);
}

Matrix<> steepestDescentStep(const SparseMatrix<>& jacobian, const Matrix<>& gradient) {
    Matrix<> direction(gradient.rows_size(), 1);
    const double norm = vectorNorm(gradient);
    for (size_t i = 0; i < gradient.rows_size(); ++i) direction(i, 0) = -gradient(i, 0) / norm;
    const Matrix<> image = jacobian * direction;
    long double curvature = 0;
    for (size_t i = 0; i < image.rows_size(); ++i)
        curvature += static_cast<long double>(image(i, 0)) * image(i, 0);
    return direction * static_cast<double>(norm / curvature);
}

double evaluateCandidate(SparseLSMTask& task, const std::vector<double>& candidate) {
    if (std::any_of(candidate.begin(), candidate.end(), [](double value) { return !std::isfinite(value); }))
        return std::numeric_limits<double>::infinity();
    try {
        const double error = task.setError(candidate);
        return std::isfinite(error) ? error : std::numeric_limits<double>::infinity();
    } catch (const FunctionDomainError&) {
        return std::numeric_limits<double>::infinity();
    } catch (const std::domain_error&) {
        return std::numeric_limits<double>::infinity();
    }
}

SparseMatrix<> regularizedJacobian(const SparseMatrix<>& jacobian, double damping,
                                  std::vector<double>& scales) {
    std::vector<size_t> outer(jacobian.cols_size() + 1), inner;
    std::vector<double> values;
    values.reserve(jacobian.nonZeros() + jacobian.cols_size());
    inner.reserve(values.capacity());
    scales.resize(jacobian.cols_size());
    const double rootDamping = std::sqrt(damping);
    for (size_t col = 0; col < jacobian.cols_size(); ++col) {
        outer[col] = values.size();
        double norm = 0;
        for (SparseMatrix<>::InnerIterator it(jacobian, col); it; ++it) {
            inner.push_back(it.row());
            values.push_back(it.value());
            norm = std::hypot(norm, it.value());
        }
        scales[col] = norm > 0 ? norm : 1;
        for (size_t p = outer[col]; p < values.size(); ++p) values[p] /= scales[col];
        inner.push_back(jacobian.rows_size() + col);
        values.push_back(rootDamping);
    }
    outer.back() = values.size();
    return SparseMatrix<>::fromCSC(jacobian.rows_size() + jacobian.cols_size(), jacobian.cols_size(),
        std::move(values), std::move(inner), std::move(outer));
}

} // namespace

SparseDogLegSolver::SparseDogLegSolver(int maxIterations,
                                       double initialTrustRegionRadius,
                                       double maxTrustRegionRadius,
                                       double eta,
                                       double epsilon1,
                                       double epsilon2,
                                       double errorTolerance,
                                       double linearSolverDamping)
    : c_task(nullptr),
      m_regularizedSolve(false),
      converged(false),
      currentError(0.0),
      initialTrustRegionRadius(initialTrustRegionRadius),
      trustRegionRadius(initialTrustRegionRadius),
      maxTrustRegionRadius(maxTrustRegionRadius),
      eta(eta),
      epsilon1(epsilon1),
      epsilon2(epsilon2),
      errorTolerance(errorTolerance),
      linearSolverDamping(linearSolverDamping),
      maxIterations(maxIterations),
      performedIterations(0) {}

void SparseDogLegSolver::setTask(TaskMatrix* task) {
    if (task == nullptr) {
        throw std::runtime_error("Task is null");
    }

    c_task = dynamic_cast<SparseLSMTask*>(task);
    if (c_task == nullptr) {
        throw std::runtime_error("Task is not SparseLSMTask");
    }

    m_result = c_task->getValues();
    currentError = c_task->getError();
    trustRegionRadius = initialTrustRegionRadius;
    converged = false;
    performedIterations = 0;
    m_regularizedSolve = false;
}

Matrix<> SparseDogLegSolver::solveGaussNewtonStep(const SparseMatrix<>& jacobian, const Matrix<>& residuals) {
    const auto factorize = [&](const SparseMatrix<>& matrix) {
        if (!m_linearSolver) {
            m_linearSolver = std::make_unique<SparseQR>(matrix);
            m_linearSolver->qr();
        } else {
            m_linearSolver->factorize(matrix);
        }
    };
    m_regularizedSolve = m_regularizedSolve || jacobian.rows_size() < jacobian.cols_size();
    if (!m_regularizedSolve) {
        factorize(jacobian);
        if (m_linearSolver->rank() == jacobian.cols_size())
            return m_linearSolver->solve(residuals * (-1.0), 0.0);
        m_regularizedSolve = true;
    }

    // Scale columns and factor [J D^-1; sqrt(mu) I], without normal equations.
    Matrix<> rhs(jacobian.rows_size() + jacobian.cols_size(), 1);
    for (size_t i = 0; i < residuals.rows_size(); ++i) rhs(i, 0) = -residuals(i, 0);
    double damping = std::max(linearSolverDamping, std::numeric_limits<double>::epsilon());
    std::vector<double> scales;
    for (int attempt = 0; attempt < 8; ++attempt) {
        factorize(regularizedJacobian(jacobian, damping, scales));
        if (m_linearSolver->rank() == jacobian.cols_size()) {
            Matrix<> step = m_linearSolver->solve(rhs, 0.0);
            for (size_t i = 0; i < scales.size(); ++i) step(i, 0) /= scales[i];
            return step;
        }
        damping *= 100;
    }
    throw std::runtime_error("Dogleg could not regularize the Jacobian.");
}

Matrix<> SparseDogLegSolver::buildDogLegStep(
    const Matrix<>& steepestDescentStep,
    const Matrix<>& gaussNewtonStep,
    double gaussNewtonNorm) const
{
    if (gaussNewtonNorm <= trustRegionRadius) {
        return gaussNewtonStep;
    }

    const double steepestDescentNorm = vectorNorm(steepestDescentStep);

    if (steepestDescentNorm >= trustRegionRadius) {
        return steepestDescentStep * (trustRegionRadius / steepestDescentNorm);
    }

    Matrix<> dogLegDirection = gaussNewtonStep - steepestDescentStep;
    long double a = 0.0;
    long double b = 0.0;
    const long double c = (static_cast<long double>(steepestDescentNorm) - trustRegionRadius)
        * (static_cast<long double>(steepestDescentNorm) + trustRegionRadius);
    for (size_t i = 0; i < dogLegDirection.rows_size(); ++i) {
        for (size_t j = 0; j < dogLegDirection.cols_size(); ++j) {
            a += static_cast<long double>(dogLegDirection(i, j)) * dogLegDirection(i, j);
            b += 2.0L * steepestDescentStep(i, j) * dogLegDirection(i, j);
        }
    }

    const long double root = std::sqrt(std::max(0.0L, b * b - 4.0L * a * c));
    const double tau = static_cast<double>(b > 0 ? -2.0L * c / (b + root) : (root - b) / (2.0L * a));
    return steepestDescentStep + dogLegDirection * tau;
}

void SparseDogLegSolver::optimize() {
    if (c_task == nullptr) {
        throw std::runtime_error("Task is not set");
    }

    converged = false;
    performedIterations = 0;
    currentError = c_task->setError(m_result);
    Matrix<> gaussNewtonStep, cauchyStep;
    // Trial evaluations update residuals only; cached J and g remain intact.
    const Matrix<>* gradient = nullptr;
    const SparseMatrix<>* jacobian = nullptr;
    double gaussNewtonNorm = 0;
    bool refreshModel = true;

    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        if (currentError <= errorTolerance) {
            converged = true;
            break;
        }

        if (!std::isfinite(currentError)) break;
        if (refreshModel) {
            const auto view = c_task->linearizationView();
            jacobian = &view.second.get();
            gradient = &c_task->normalGradient();
            const double gradientNorm = vectorNorm(*gradient);
            if (!std::isfinite(gradientNorm)) break;
            if (gradientNorm <= epsilon1) {
                // Angle residuals flatten near 0 and pi: a small nonzero
                // gradient must not stop an otherwise useful Gauss-Newton step.
                if (gradientNorm == 0.0) break;
            }
            gaussNewtonStep = solveGaussNewtonStep(*jacobian, view.first.get());
            gaussNewtonNorm = vectorNorm(gaussNewtonStep);
            if (!std::isfinite(gaussNewtonNorm)) break;
            cauchyStep = Matrix<>();
            refreshModel = false;
        }

        if (cauchyStep.rows_size() == 0 && gaussNewtonNorm > trustRegionRadius)
            cauchyStep = steepestDescentStep(*jacobian, *gradient);
        Matrix<> step = buildDogLegStep(cauchyStep, gaussNewtonStep, gaussNewtonNorm);
        const double stepNorm = vectorNorm(step);
        // A full useful correction must remain possible in small coordinate units.
        const double minimumStep = epsilon2 * std::min(1.0, gaussNewtonNorm);

        if (!std::isfinite(stepNorm) || stepNorm <= minimumStep) {
            converged = currentError <= errorTolerance;
            break;
        }

        const Matrix<> jStep = *jacobian * step;
        long double gradientStep = 0.0;
        long double stepHStep = 0.0;
        for (size_t i = 0; i < step.rows_size(); ++i) {
            for (size_t j = 0; j < step.cols_size(); ++j) {
                gradientStep += static_cast<long double>((*gradient)(i, j)) * step(i, j);
            }
        }
        for (size_t i = 0; i < jStep.rows_size(); ++i)
            stepHStep += static_cast<long double>(jStep(i, 0)) * jStep(i, 0);

        performedIterations = iteration + 1;
        const long double predictedReduction = -(2.0L * gradientStep + stepHStep);
        if (!std::isfinite(predictedReduction) || predictedReduction <= 0.0) {
            trustRegionRadius *= 0.25;
            if (trustRegionRadius <= minimumStep) {
                break;
            }
            continue;
        }

        std::vector<double> candidate = m_result;
        for (size_t i = 0; i < candidate.size(); ++i) {
            candidate[i] += step(i, 0);
        }
        if (candidate == m_result) break;

        const double candidateError = evaluateCandidate(*c_task, candidate);
        const double actualReduction = currentError - candidateError;
        const double rho = static_cast<double>(actualReduction / predictedReduction);
        const bool nearBoundary = stepNorm >= 0.9 * trustRegionRadius;

        if (!std::isfinite(rho) || rho < 0.25) {
            trustRegionRadius *= 0.25;
        } else if (rho > 0.75 && nearBoundary) {
            trustRegionRadius = std::min(2.0 * trustRegionRadius, maxTrustRegionRadius);
        }

        if (rho > eta && std::isfinite(candidateError) && actualReduction > 0.0) {
            m_result = std::move(candidate);
            currentError = candidateError;
            refreshModel = true;

            if (currentError <= errorTolerance) {
                converged = true;
                break;
            }
        } else {
            currentError = c_task->setError(m_result);
            if (trustRegionRadius <= minimumStep) {
                break;
            }
        }
    }

    currentError = c_task->setError(m_result);
}

std::vector<double> SparseDogLegSolver::getResult() const {
    return m_result;
}

double SparseDogLegSolver::getCurrentError() const {
    return currentError;
}

bool SparseDogLegSolver::isConverged() const {
    return converged;
}

int SparseDogLegSolver::getIterationCount() const {
    return performedIterations;
}
