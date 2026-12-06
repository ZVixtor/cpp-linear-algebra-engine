#include "linalg/Matrix.hpp"
#include "linalg/Solver.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using linalg::Matrix;
using linalg::Solver;

namespace {

Matrix generate_random_matrix(std::size_t rows, std::size_t cols, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> dist(-10.0, 10.0);
    Matrix M(rows, cols, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            M(i, j) = dist(rng);
        }
        if (rows == cols) {
            M(i, i) += 25.0;
        }
    }
    return M;
}

double compute_residual_norm(const Matrix& A, const Matrix& x, const Matrix& b) {
    Matrix r = A * x - b;
    double max_err = 0.0;
    for (std::size_t i = 0; i < r.rows(); ++i) {
        const double val = std::abs(r(i, 0));
        if (val > max_err) {
            max_err = val;
        }
    }
    return max_err;
}

} // namespace

int main() {
    std::mt19937_64 rng(42);
    const std::vector<std::size_t> sizes = {100, 250, 500, 750, 1000};

    std::cout << "=== Zero-Dependency C++ Linear Algebra Engine Benchmark ===\n";
    std::cout << std::left
              << std::setw(12) << "Size (N)"
              << std::setw(18) << "MatMul (ms)"
              << std::setw(18) << "PA=LU (ms)"
              << std::setw(18) << "Solve Ax=b (ms)"
              << std::setw(18) << "Max Residual" << "\n";
    std::cout << std::string(84, '-') << "\n";

    for (std::size_t n : sizes) {
        Matrix A = generate_random_matrix(n, n, rng);
        Matrix B = generate_random_matrix(n, n, rng);
        Matrix b = generate_random_matrix(n, 1, rng);

        auto t1 = std::chrono::high_resolution_clock::now();
        Matrix C = A * B;
        auto t2 = std::chrono::high_resolution_clock::now();
        double matmul_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        (void)C;

        auto t3 = std::chrono::high_resolution_clock::now();
        auto lu = Solver::lu_decompose(A);
        auto t4 = std::chrono::high_resolution_clock::now();
        double lu_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
        (void)lu;

        auto t5 = std::chrono::high_resolution_clock::now();
        Matrix x = Solver::solve_lu(A, b);
        auto t6 = std::chrono::high_resolution_clock::now();
        double solve_ms = std::chrono::duration<double, std::milli>(t6 - t5).count();

        double residual = compute_residual_norm(A, x, b);

        std::cout << std::left << std::fixed << std::setprecision(2)
                  << std::setw(12) << (std::to_string(n) + "x" + std::to_string(n))
                  << std::setw(18) << matmul_ms
                  << std::setw(18) << lu_ms
                  << std::setw(18) << solve_ms
                  << std::scientific << std::setprecision(2)
                  << std::setw(18) << residual << "\n";
    }

    return 0;
}