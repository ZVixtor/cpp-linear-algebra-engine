#include "linalg/Matrix.hpp"

#include <algorithm>
#include <iomanip>
#include <stdexcept>
#include <utility>

namespace linalg {

Matrix::Matrix(std::size_t rows, std::size_t cols, double init_val)
    : rows_(rows), cols_(cols), data_(rows * cols, init_val) {
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("Matrix dimensions must be strictly positive.");
    }
}

Matrix::Matrix(std::initializer_list<std::initializer_list<double>> init_list) {
    rows_ = init_list.size();
    if (rows_ == 0) {
        throw std::invalid_argument("Initializer list cannot be empty.");
    }

    cols_ = init_list.begin()->size();
    if (cols_ == 0) {
        throw std::invalid_argument("Matrix columns cannot be zero.");
    }

    data_.reserve(rows_ * cols_);
    for (const auto& row : init_list) {
        if (row.size() != cols_) {
            throw std::invalid_argument("All rows in initializer list must have equal length.");
        }
        data_.insert(data_.end(), row.begin(), row.end());
    }
}

Matrix Matrix::identity(std::size_t n) {
    Matrix I(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        I(i, i) = 1.0;
    }
    return I;
}

Matrix Matrix::zeros(std::size_t rows, std::size_t cols) {
    return Matrix(rows, cols, 0.0);
}

double& Matrix::operator()(std::size_t row, std::size_t col) {
    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("Matrix index out of bounds.");
    }
    return data_[row * cols_ + col];
}

double Matrix::operator()(std::size_t row, std::size_t col) const {
    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("Matrix index out of bounds.");
    }
    return data_[row * cols_ + col];
}

Matrix Matrix::transpose() const {
    Matrix result(cols_, rows_, 0.0);
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t j = 0; j < cols_; ++j) {
            result(j, i) = (*this)(i, j);
        }
    }
    return result;
}

void Matrix::swap_rows(std::size_t r1, std::size_t r2) {
    if (r1 >= rows_ || r2 >= rows_) {
        throw std::out_of_range("Row index out of bounds in swap_rows.");
    }
    if (r1 == r2) {
        return;
    }
    for (std::size_t j = 0; j < cols_; ++j) {
        std::swap(data_[r1 * cols_ + j], data_[r2 * cols_ + j]);
    }
}

Matrix Matrix::operator+(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument("Dimension mismatch in matrix addition.");
    }
    Matrix result(rows_, cols_, 0.0);
    for (std::size_t idx = 0; idx < data_.size(); ++idx) {
        result.data_[idx] = data_[idx] + other.data_[idx];
    }
    return result;
}

Matrix Matrix::operator-(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument("Dimension mismatch in matrix subtraction.");
    }
    Matrix result(rows_, cols_, 0.0);
    for (std::size_t idx = 0; idx < data_.size(); ++idx) {
        result.data_[idx] = data_[idx] - other.data_[idx];
    }
    return result;
}

Matrix Matrix::operator*(const Matrix& other) const {
    if (cols_ != other.rows_) {
        throw std::invalid_argument("Incompatible dimensions for matrix multiplication.");
    }

    Matrix result(rows_, other.cols_, 0.0);

    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t k = 0; k < cols_; ++k) {
            const double a_ik = data_[i * cols_ + k];
            for (std::size_t j = 0; j < other.cols_; ++j) {
                result.data_[i * other.cols_ + j] += a_ik * other.data_[k * other.cols_ + j];
            }
        }
    }
    return result;
}

Matrix Matrix::operator*(double scalar) const {
    Matrix result(rows_, cols_, 0.0);
    for (std::size_t idx = 0; idx < data_.size(); ++idx) {
        result.data_[idx] = data_[idx] * scalar;
    }
    return result;
}

Matrix operator*(double scalar, const Matrix& mat) {
    return mat * scalar;
}

std::ostream& operator<<(std::ostream& os, const Matrix& mat) {
    os << std::fixed << std::setprecision(4);
    for (std::size_t i = 0; i < mat.rows_; ++i) {
        os << "[ ";
        for (std::size_t j = 0; j < mat.cols_; ++j) {
            os << std::setw(9) << mat(i, j) << " ";
        }
        os << "]\n";
    }
    return os;
}

} 