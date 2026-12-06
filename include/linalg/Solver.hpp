#ifndef LINALG_SOLVER_HPP
#define LINALG_SOLVER_HPP

#include "linalg/Matrix.hpp"
#include <cstddef>
#include <vector>

namespace linalg {

struct LUResult {
    Matrix L;                    
    Matrix U;                    
    std::vector<std::size_t> P;  
    int swap_count;              
};

class Solver {
public:
    static constexpr double kPivotTolerance = 1e-12;

    static LUResult lu_decompose(const Matrix& A);

    static Matrix gaussian_elimination(const Matrix& A, const Matrix& b);

    static Matrix solve_lu(const Matrix& A, const Matrix& b);

    static double determinant(const Matrix& A);

    static Matrix inverse(const Matrix& A);
};

} 

#endif