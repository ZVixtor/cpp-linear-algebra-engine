#include "linalg/Solver.hpp"

#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace linalg {

LUResult Solver::lu_decompose(const Matrix& A) {
    if (!A.is_square()) {
        throw std::invalid_argument("LU decomposition requires a square matrix.");
    }

    const std::size_t n = A.rows();
    Matrix L = Matrix::identity(n);
    Matrix U = A; 
    std::vector<std::size_t> P(n);
    std::iota(P.begin(), P.end(), 0); 
    int swap_count = 0;

    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot_row = k;
        double max_val = std::abs(U(k, k));
        for (std::size_t i = k + 1; i < n; ++i) {
            const double val = std::abs(U(i, k));
            if (val > max_val) {
                max_val = val;
                pivot_row = i;
            }
        }

        if (max_val < kPivotTolerance) {
            throw std::runtime_error("Matrix is singular or nearly singular (zero pivot encountered).");
        }

        if (pivot_row != k) {
            U.swap_rows(k, pivot_row);
            std::swap(P[k], P[pivot_row]);
            for (std::size_t j = 0; j < k; ++j) {
                std::swap(L(k, j), L(pivot_row, j));
            }
            ++swap_count;
        }

        const double pivot = U(k, k);
        for (std::size_t i = k + 1; i < n; ++i) {
            const double factor = U(i, k) / pivot;
            L(i, k) = factor;
            U(i, k) = 0.0;
            for (std::size_t j = k + 1; j < n; ++j) {
                U(i, j) -= factor * U(k, j);
            }
        }
    }

    return LUResult{std::move(L), std::move(U), std::move(P), swap_count};
}

Matrix Solver::gaussian_elimination(const Matrix& A, const Matrix& b) {
    if (!A.is_square()) {
        throw std::invalid_argument("Coefficient matrix A must be square.");
    }
    if (b.rows() != A.rows() || b.cols() != 1) {
        throw std::invalid_argument("Right-hand side vector b must be an n x 1 column matrix.");
    }

    const std::size_t n = A.rows();
    Matrix M = A;
    Matrix rhs = b;

    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot_row = k;
        double max_val = std::abs(M(k, k));
        for (std::size_t i = k + 1; i < n; ++i) {
            const double val = std::abs(M(i, k));
            if (val > max_val) {
                max_val = val;
                pivot_row = i;
            }
        }

        if (max_val < kPivotTolerance) {
            throw std::runtime_error("System matrix is singular; unique solution does not exist.");
        }

        if (pivot_row != k) {
            M.swap_rows(k, pivot_row);
            rhs.swap_rows(k, pivot_row);
        }

        const double pivot = M(k, k);
        for (std::size_t i = k + 1; i < n; ++i) {
            const double factor = M(i, k) / pivot;
            M(i, k) = 0.0;
            for (std::size_t j = k + 1; j < n; ++j) {
                M(i, j) -= factor * M(k, j);
            }
            rhs(i, 0) -= factor * rhs(k, 0);
        }
    }

    Matrix x(n, 1, 0.0);
    for (std::size_t idx = n; idx > 0; --idx) {
        const std::size_t i = idx - 1;
        double sum = rhs(i, 0);
        for (std::size_t j = i + 1; j < n; ++j) {
            sum -= M(i, j) * x(j, 0);
        }
        x(i, 0) = sum / M(i, i);
    }

    return x;
}

Matrix Solver::solve_lu(const Matrix& A, const Matrix& b) {
    if (b.rows() != A.rows() || b.cols() != 1) {
        throw std::invalid_argument("Right-hand side vector b must be an n x 1 column matrix.");
    }

    const std::size_t n = A.rows();
    LUResult lu = lu_decompose(A);

    Matrix pb(n, 1, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        pb(i, 0) = b(lu.P[i], 0);
    }

    Matrix y(n, 1, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double sum = pb(i, 0);
        for (std::size_t j = 0; j < i; ++j) {
            sum -= lu.L(i, j) * y(j, 0);
        }
        y(i, 0) = sum;
    }

    Matrix x(n, 1, 0.0);
    for (std::size_t idx = n; idx > 0; --idx) {
        const std::size_t i = idx - 1;
        double sum = y(i, 0);
        for (std::size_t j = i + 1; j < n; ++j) {
            sum -= lu.U(i, j) * x(j, 0);
        }
        x(i, 0) = sum / lu.U(i, i);
    }

    return x;
}

double Solver::determinant(const Matrix& A) {
    if (!A.is_square()) {
        throw std::invalid_argument("Determinant is only defined for square matrices.");
    }

    try {
        LUResult lu = lu_decompose(A);
        double det = (lu.swap_count % 2 == 0) ? 1.0 : -1.0;
        for (std::size_t i = 0; i < A.rows(); ++i) {
            det *= lu.U(i, i);
        }
        return det;
    } catch (const std::runtime_error&) {
        return 0.0;
    }
}

Matrix Solver::inverse(const Matrix& A) {
    if (!A.is_square()) {
        throw std::invalid_argument("Matrix inverse is only defined for square matrices.");
    }

    const std::size_t n = A.rows();
    LUResult lu = lu_decompose(A);
    Matrix inv(n, n, 0.0);

    for (std::size_t col = 0; col < n; ++col) {
        std::vector<double> y(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            double rhs_val = (lu.P[i] == col) ? 1.0 : 0.0;
            for (std::size_t j = 0; j < i; ++j) {
                rhs_val -= lu.L(i, j) * y[j];
            }
            y[i] = rhs_val;
        }

        for (std::size_t idx = n; idx > 0; --idx) {
            const std::size_t i = idx - 1;
            double sum = y[i];
            for (std::size_t j = i + 1; j < n; ++j) {
                sum -= lu.U(i, j) * inv(j, col);
            }
            inv(i, col) = sum / lu.U(i, i);
        }
    }

    return inv;
}

}