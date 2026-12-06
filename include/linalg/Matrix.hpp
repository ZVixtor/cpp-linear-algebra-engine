#ifndef LINALG_MATRIX_HPP
#define LINALG_MATRIX_HPP

#include <cstddef>
#include <initializer_list>
#include <ostream>
#include <vector>

namespace linalg {

class Matrix {
private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<double> data_; 

public:
    Matrix(std::size_t rows, std::size_t cols, double init_val = 0.0);
    Matrix(std::initializer_list<std::initializer_list<double>> init_list);

    static Matrix identity(std::size_t n);
    static Matrix zeros(std::size_t rows, std::size_t cols);

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    bool is_square() const noexcept { return rows_ == cols_; }

    double& operator()(std::size_t row, std::size_t col);
    double operator()(std::size_t row, std::size_t col) const;

    Matrix transpose() const;
    void swap_rows(std::size_t r1, std::size_t r2);

    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;
    Matrix operator*(double scalar) const;

    friend std::ostream& operator<<(std::ostream& os, const Matrix& mat);
};

Matrix operator*(double scalar, const Matrix& mat);

}

#endif