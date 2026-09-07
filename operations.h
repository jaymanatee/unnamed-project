#pragma once

#include "tensor.h"

Tensor operator+(Tensor a, const Tensor& b);
Tensor operator-(Tensor a, const Tensor& b);
Tensor operator*(Tensor a, const Tensor& b);
Tensor operator/(Tensor a, const Tensor& b);
Tensor operator*(float scalar, Tensor a);
bool operator==(const Tensor& a, const Tensor& b);
Tensor sum(const Tensor& x);
enum class MatmulKind { VectorVector, MatrixVector, VectorMatrix, MatrixMatrix, Invalid };
MatmulKind get_matmul_kind(const Tensor& a, const Tensor& b);
Tensor matmul(const Tensor& a, const Tensor& b, MatmulKind* kind_out = nullptr);
Tensor relu(const Tensor& a);
void tensor_print(const Tensor& v);
