#include "sparse/SparseNewtonGaussSolver.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

SparseNewtonGaussSolver::SparseNewtonGaussSolver(int maxIterations,
                                                 double epsilon1,
                                                 double epsilon2,
                                                 double errorTolerance,
                                                 double /*linearSolverDamping*/)
    : c_task(nullptr),
      converged(false),
      currentError(0.0),
      epsilon1(epsilon1),
      epsilon2(epsilon2),
      errorTolerance(errorTolerance),
      maxIterations(maxIterations),
      performedIterations(0) {}

void SparseNewtonGaussSolver::setTask(TaskMatrix* task) {
    if (task == nullptr) {
        throw std::runtime_error("Task is null");
    }

    c_task = dynamic_cast<SparseLSMTask*>(task);
    if (c_task == nullptr) {
        throw std::runtime_error("Task is not SparseLSMTask");
    }

    m_result = c_task->getValues();
    currentError = c_task->getError();
    converged = false;
    performedIterations = 0;
}

void SparseNewtonGaussSolver::optimize() {
    if (c_task == nullptr) {
        throw std::runtime_error("Task is not set");
    }

    converged = false;
    performedIterations = 0;
    currentError = c_task->setError(m_result);

    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        if (currentError <= errorTolerance) {
            converged = true;
            break;
        }

        const auto [residuals, jacobian] = c_task->linearizationView();
        const Matrix<>& gradient = c_task->normalGradient();
        if (gradient.norm() < epsilon1) {
            converged = currentError <= errorTolerance;
            break;
        }

        if (m_linearSolver == nullptr) {
            m_linearSolver = std::make_unique<SparseQR>(jacobian.get());
            m_linearSolver->qr();
        } else {
            m_linearSolver->factorize(jacobian.get());
        }
        const Matrix<> rhs = residuals.get() * (-1.0);
        Matrix<> step;
        if (m_linearSolver->rank() == jacobian.get().cols_size()) {
            step = m_linearSolver->solve(rhs, 0.0);
        } else {
            try {
                step = m_linearSolver->solve(rhs, 0.0);
            } catch (const std::runtime_error&) {
                // The reduced QR factors can lose numerical rank.
                break;
            }
        }
        const double stepNorm = step.norm();
        if (!std::isfinite(stepNorm) || stepNorm < epsilon2) {
            converged = currentError <= errorTolerance;
            break;
        }

        bool accepted = false;
        double stepScale = 1.0;
        std::vector<double> candidate;
        double candidateError = currentError;
        while (stepScale > 1e-8) {
            candidate = m_result;
            for (size_t i = 0; i < candidate.size(); ++i) {
                candidate[i] += stepScale * step(i, 0);
            }
            if (std::all_of(candidate.begin(), candidate.end(), [](double value) { return std::isfinite(value); })) {
                try {
                    candidateError = c_task->setError(candidate);
                    if (std::isfinite(candidateError) && candidateError < currentError) {
                        accepted = true;
                        break;
                    }
                } catch (const FunctionDomainError&) {
                    // The trial left the function domain; reduce the step.
                } catch (const std::domain_error&) {
                    // The trial left the function domain; reduce the step.
                }
            }
            stepScale *= 0.5;
        }

        if (!accepted) {
            currentError = c_task->setError(m_result);
            break;
        }

        m_result = candidate;
        currentError = candidateError;
        ++performedIterations;

        if (currentError <= errorTolerance || stepNorm * stepScale < epsilon2) {
            converged = currentError <= errorTolerance;
            break;
        }
    }

    currentError = c_task->setError(m_result);
}

std::vector<double> SparseNewtonGaussSolver::getResult() const {
    return m_result;
}

double SparseNewtonGaussSolver::getCurrentError() const {
    return currentError;
}

bool SparseNewtonGaussSolver::isConverged() const {
    return converged;
}

int SparseNewtonGaussSolver::getIterationCount() const {
    return performedIterations;
}
