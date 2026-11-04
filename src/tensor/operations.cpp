#include "tensor/operations.h"

#include <cmath>
#include <iostream>


Tensor operator+(Tensor a, const Tensor& b) { a += b; return a; }
Tensor operator-(Tensor a, const Tensor& b) { a -= b; return a; }
Tensor operator*(Tensor a, const Tensor& b) { a *= b; return a; }
Tensor operator/(Tensor a, const Tensor& b) { a /= b; return a; }
Tensor operator*(float scalar, Tensor a) { a *= scalar; return a; }

static void require_nonempty(const Tensor& t, const char* who) {
    if (t.empty()) {
        std::cerr << "error: " << who << " of empty tensor\n";
        std::abort();
    }
}

bool operator==(const Tensor& a, const Tensor& b) {
    if (!a.same_shape(b)) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

Tensor sum(const Tensor& x) {
    float res_value = 0;
    for (size_t i = 0; i < x.size(); i++) {
        res_value += x[i];
    }
    Tensor res(std::vector<size_t>{});
    res[0] = res_value;
    return res;
}

static MatmulKind get_matmul_kind(const Tensor& a, const Tensor& b) {
    if (a.rank() == 1 && a.shape() == b.shape()) {
        return MatmulKind::VectorVector;
    }
    if (a.rank() == 2 && b.rank() == 1 && a.shape()[1] == b.shape()[0]) {
        return MatmulKind::MatrixVector;
    }
    if (a.rank() == 1 && b.rank() == 2 && a.shape()[0] == b.shape()[0]) {
        return MatmulKind::VectorMatrix;
    }
    if (a.rank() == 2 && b.rank() == 2 && a.shape()[1] == b.shape()[0]) {
        return MatmulKind::MatrixMatrix;
    }
    return MatmulKind::Invalid;
}

static Tensor matmul_vector_vector(const Tensor& a, const Tensor& b) {
    float res_value = 0;
    for (size_t i = 0; i < a.size(); i++) {
        res_value += a(i) * b(i);
    }
    Tensor res(std::vector<size_t>{});
    res[0] = res_value;
    return res;
}

static Tensor matmul_matrix_vector(const Tensor& a, const Tensor& b) {
    Tensor res(std::vector<size_t>{a.shape()[0]});
    for (size_t i = 0; i < a.shape()[0]; i++) {
        float value = 0;
        for (size_t j = 0; j < a.shape()[1]; j++) {
            value += a(i, j) * b(j);
        }
        res(i) = value;
    }
    return res;
}

static Tensor matmul_vector_matrix(const Tensor& a, const Tensor& b) {
    Tensor res({b.shape()[1],});
    for (size_t i = 0; i < b.shape()[1]; i++) {
        float value = 0;
        for (size_t j = 0; j < b.shape()[0]; j++) {
            value += a(j) * b(j, i);
        }
        res(i) = value;
    }
    return res;
}

static Tensor matmul_matrix_matrix(const Tensor& a, const Tensor& b) {
    Tensor res(std::vector<size_t>{a.shape()[0], b.shape()[1]});
    for (size_t i = 0; i < a.shape()[0]; i++) {
        for (size_t j = 0; j < b.shape()[1]; j++) {
            float value = 0;
            for (size_t k = 0; k < a.shape()[1]; k++) {
                value += a(i, k) * b(k, j);   // careful, operator() checks argument length everytime
            }
            res(i, j) = value;
        }
    }
    return res;
}

Tensor matmul(const Tensor& a, const Tensor& b, MatmulKind* kind_out) {
    MatmulKind kind = get_matmul_kind(a, b);
    if (kind_out) *kind_out = kind;
    if (kind == MatmulKind::VectorVector) {
        return matmul_vector_vector(a, b);
    }
    if (kind == MatmulKind::MatrixVector) {
        return matmul_matrix_vector(a, b);
    }
    if (kind == MatmulKind::VectorMatrix) {
        return matmul_vector_matrix(a, b);
    }
    if (kind == MatmulKind::MatrixMatrix) {
        return matmul_matrix_matrix(a, b);
    }
    std::cerr << "error: invalid input shapes\n\n";
    std::abort();
}

Tensor relu(const Tensor& a) {
    Tensor res(a.shape());
    for (size_t i = 0; i < res.size(); i++) {
        res[i] = (a[i] > 0) ? a[i] : 0;
    }
    return res;
}

void tensor_print(const Tensor& v) {  //works only for matrices
    if (v.rank() > 2) {
        std::cerr << "error: tensor_print only implemented for rank <= 2\n";
        std::abort();
    }
    if (v.rank() == 2) {
        std::cout << "tensor address: " << (void*)&v << "\n";
        std::cout << "data address  : " << v.data_address() << "\n";
        std::cout << "data          :\n";
        for (size_t i = 0; i < v.shape()[0]; i++) {
            std::cout << "(";
            for (size_t j = 0; j < v.shape()[1]; j++) {
                std::cout << " " << v(i, j) << " ";
            }
            std::cout << ")\n";
        }
        std::cout << "\n";
    }
    if (v.rank() == 1) {
        std::cout << "tensor address: " << (void*)&v << "\n";
        std::cout << "data address  : " << v.data_address() << "\n";
        std::cout << "data          : ";
        std::cout << "(";
        for (size_t i = 0; i < v.shape()[0]; i++) {
            std::cout << " " << v(i) << " ";
        }
        std::cout << ")\n\n";
    }
    if (v.rank() == 0) {
        std::cout << "tensor address: " << (void*)&v << "\n";
        std::cout << "data address  : " << v.data_address() << "\n";
        std::cout << "data          : " << v.item() << "\n\n";
    }
}

Tensor logsumexp(const Tensor& a) {
    require_nonempty(a, "logsumexp");
    float m = a[0];
    for (size_t i = 1; i < a.size(); i++) {
        if (a[i] > m) m = a[i];
    }
    float s = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        s += std::exp(a[i] - m);
    }
    Tensor res(std::vector<size_t>{});
    res[0] = m + std::log(s);
    return res;
}

Tensor softmax(const Tensor& a) {
    if (a.rank() != 1) {
        std::cerr << "error: softmax expects a rank-1 tensor\n";
        std::abort();
    }
    float lse = logsumexp(a).item();
    Tensor p(a.shape());
    for (size_t i = 0; i < a.size(); i++) {
        p[i] = std::exp(a[i] - lse);
    }
    return p;
}

Tensor softmax_cross_entropy(const Tensor& logits, const Tensor& y) {
    if (logits.rank() != 1) {
        std::cerr << "error: softmax_cross_entropy expects a rank-1 tensor\n";
        std::abort();
    }
    if (!logits.same_shape(y)) {
        std::cerr << "error: softmax_cross_entropy shape mismatch\n";
        std::abort();
    }
    Tensor res = logsumexp(logits);
    for (size_t i = 0; i < logits.size(); i++) {
        res[0] -= logits[i] * y[i];
    }
    return res;
}
