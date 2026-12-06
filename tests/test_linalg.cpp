#include "linalg/Matrix.hpp"
#include "linalg/Solver.hpp"

#include <cmath>
#include <iostream>
#include <cstdlib>
#include <stdexcept>
#include <string>

using linalg::Matrix;
using linalg::Solver;

namespace {

constexpr double kTolerance = 1e-9;

void assert_true(bool condition, const std::string& test_name) {
    if (!condition) {
        std::cerr << "[FAIL] " << test_name << "\n";
        std::exit(1);
    }
    std::cout << "[PASS] " << test_name << "\n";
}

double max_abs_diff(const Matrix& A, const Matrix& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        throw std::invalid_argument("Matrices must have same dimensions for comparison.");
    }
    double max_err = 0.0;
    for (std::size_t i = 0; i < A.rows(); ++i) {
        for (std::size_t j = 0; j < A.cols(); ++j) {
            const double diff = std::abs(A(i, j) - B(i, j));
            if (diff > max_err) {
                max_err = diff;
            }
        }
    }
    return max_err;
}

void test_matrix_inversion_identity() {
    Matrix A = {
        {4.0, 7.0, 2.0, 1.0},
        {3.0, 6.0, 1.0, 2.0},
        {2.0, 5.0, 3.0, 1.0},
        {1.0, 2.0, 1.0, 4.0}
    };

    Matrix A_inv = Solver::inverse(A);
    Matrix product = A * A_inv;
    Matrix I = Matrix::identity(4);

    const double error = max_abs_diff(product, I);
    assert_true(error < kTolerance, "Matrix Inversion (||A * A^-1 - I||_inf < 1e-9)");
}

void test_linear_system_solvers() {
    Matrix A = {
        {0.0, 2.0, 3.0},
        {4.0, 6.0, 7.0},
        {2.0, -3.0, 6.0}
    };
    Matrix b = {
        {8.0},
        {-3.0},
        {5.0}
    };

    Matrix x_gauss = Solver::gaussian_elimination(A, b);
    Matrix x_lu = Solver::solve_lu(A, b);

    const double residual_gauss = max_abs_diff(A * x_gauss, b);
    const double residual_lu = max_abs_diff(A * x_lu, b);
    const double solver_diff = max_abs_diff(x_gauss, x_lu);

    assert_true(residual_gauss < kTolerance, "Gaussian Elimination with Partial Pivoting Residual");
    assert_true(residual_lu < kTolerance, "PA=LU Solver Residual");
    assert_true(solver_diff < kTolerance, "Consistency between Gaussian Elimination and LU Solver");
}

void test_determinant_and_exceptions() {
    Matrix singular = {
        {1.0, 2.0, 3.0},
        {2.0, 4.0, 6.0},
        {7.0, 8.0, 9.0}
    };

    assert_true(std::abs(Solver::determinant(singular)) < kTolerance, "Singular Matrix Determinant == 0");

    bool caught_singular = false;
    try {
        Matrix inv = Solver::inverse(singular);
        (void)inv;
    } catch (const std::runtime_error&) {
        caught_singular = true;
    }
    assert_true(caught_singular, "Singular Matrix Inverse Throws std::runtime_error");

    bool caught_dim_mismatch = false;
    try {
        Matrix M1(2, 3, 1.0);
        Matrix M2(4, 2, 1.0);
        Matrix M3 = M1 * M2;
        (void)M3;
    } catch (const std::invalid_argument&) {
        caught_dim_mismatch = true;
    }
    assert_true(caught_dim_mismatch, "Incompatible Dimensions Throw std::invalid_argument");
}

} // namespace

int main() {
    std::cout << "=== Running Zero-Dependency C++ Linear Algebra Unit Tests ===\n";
    test_matrix_inversion_identity();
    test_linear_system_solvers();
    test_determinant_and_exceptions();
    std::cout << "All unit tests passed successfully.\n";
    return 0;
}