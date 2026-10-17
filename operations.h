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
Tensor logsumexp(const Tensor& a);
Tensor softmax(const Tensor& a);
Tensor softmax_cross_entropy(const Tensor& logits, const Tensor& b); //b are required to be probs, equivalent to ce(softmax(logits), y)
void tensor_print(const Tensor& v);
