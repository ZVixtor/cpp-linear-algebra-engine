# Zero-Dependency C++ Linear Algebra & Solver Engine

![C++](https://img.shields.io/badge/C%2B%2B-17%2F20-blue)
![Build](https://img.shields.io/badge/CMake-3.16%2B-064F8C)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Unit%20Tests-7%2F7%20Passing-brightgreen)

## Executive Summary
A lightweight, high-performance numerical linear algebra and linear system solver engine built entirely from scratch in modern **C++17** with **zero external dependencies** (no Eigen, Armadillo, or BLAS/LAPACK). Designed for scientific computing and algorithmic verification, the library prioritizes CPU cache locality, strict `const`-correctness, and IEEE-754 floating-point numerical stability.

---

## Memory Architecture & Cache Optimization

1. **Contiguous 1D Row-Major Storage:**
   Instead of jagged 2D arrays (`std::vector<std::vector<double>>`), which fragment heap allocations and trigger frequent L1/L2 cache misses, `linalg::Matrix` manages a single flat `std::vector<double>` buffer of size $m \times n$. Elements at $(i, j)$ are mapped via:
   $$\text{index}(i, j) = i \cdot \text{cols} + j$$
2. **Cache-Friendly Matrix Multiplication (`i-k-j` Loop Ordering):**
   Standard `i-j-k` multiplication strides vertically across columns of the right-hand matrix, invalidating cache lines. By reordering loops to `i-k-j`, the inner loop streams sequentially across contiguous memory rows, maximizing spatial locality and compiler auto-vectorization.
3. **Partial Pivoting for Floating-Point Stability:**
   To prevent division-by-zero and catastrophic round-off amplification ($O(\epsilon_{\text{mach}})$), both Gaussian Elimination and $PA = LU$ factorization dynamically select the row with maximum absolute pivot magnitude $\arg\max_{i \ge k} \vert{}A_{ik}\vert{}$ at every elimination step, bounding lower-triangular multipliers to $\vert{}L_{ik}\vert{} \le 1$.

---

## API Overview & Algorithmic Complexity

| Method | Mathematical Operation | Time Complexity | Space Complexity | Exception Guarantees |
| :--- | :--- | :---: | :---: | :--- |
| `Matrix::operator+` / `-` | Element-wise addition/subtraction | $O(n^2)$ | $O(n^2)$ | `std::invalid_argument` on dimension mismatch |
| `Matrix::operator*` | Cache-optimized matrix product $AB$ | $O(n^3)$ | $O(n^2)$ | `std::invalid_argument` if $A_{\text{cols}} \neq B_{\text{rows}}$ |
| `Solver::lu_decompose` | Factorization with partial pivoting ($PA = LU$) | $O(n^3)$ | $O(n^2)$ | `std::runtime_error` if pivot $< 10^{-12}$ (singular) |
| `Solver::gaussian_elimination` | Direct system solve $Ax = b$ | $O(n^3)$ | $O(n^2)$ | `std::invalid_argument` / `std::runtime_error` |
| `Solver::solve_lu` | Forward & back substitution via $PA = LU$ | $O(n^3)$ | $O(n^2)$ | `std::invalid_argument` / `std::runtime_error` |
| `Solver::determinant` | Determinant via $\det(A) = (-1)^s \prod U_{ii}$ | $O(n^3)$ | $O(n^2)$ | Returns `0.0` for singular matrices |
| `Solver::inverse` | Matrix inversion solving $AX = I$ | $O(n^3)$ | $O(n^2)$ | `std::runtime_error` if non-invertible |

---

## Benchmark Results

Measured on dense, randomly generated $N \times N$ matrices (MSVC `Release` build with `/O2` optimization, fixed seed `42`):

| Matrix Size ($N \times N$) | Matrix Multiplication (ms) | $PA = LU$ Factorization (ms) | Linear Solve $Ax = b$ (ms) | Max Residual $\Vert{}Ax - b\Vert{}_\infty$ |
| :---: | :---: | :---: | :---: | :---: |
| **100 x 100** | 1.45 | 1.48 | 1.57 | $1.75 \times 10^{-13}$ |
| **250 x 250** | 20.64 | 23.01 | 23.67 | $5.77 \times 10^{-13}$ |
| **500 x 500** | 124.78 | 187.13 | 180.42 | $3.22 \times 10^{-11}$ |
| **750 x 750** | 433.76 | 658.16 | 673.72 | $3.21 \times 10^{-12}$ |
| **1000 x 1000** | 1083.67 | 1483.71 | 1482.91 | $1.66 \times 10^{-11}$ |

---

## Repository Structure

```text
cpp-linear-algebra-engine/
├── include/
│   └── linalg/
│       ├── Matrix.hpp          # 1D contiguous Matrix class interface
│       └── Solver.hpp          # Numerical linear solvers & decomposition API
├── src/
│   ├── Matrix.cpp              # Memory layout & cache-friendly arithmetic
│   └── Solver.cpp              # Partial pivoting Gauss, PA=LU, det, inverse
├── tests/
│   └── test_linalg.cpp         # Unit tests verifying ||A * A^-1 - I|| < 1e-9
├── benchmarks/
│   └── bench_solver.cpp        # High-resolution timing suite (100x100 to 1000x1000)
├── CMakeLists.txt              # Cross-platform C++17 CMake build system
├── .gitignore
├── LICENSE
└── README.md