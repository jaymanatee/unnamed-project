#pragma once

#include "tensor/tensor.h"


Tensor operator+(Tensor a, const Tensor& b);
Tensor operator-(Tensor a, const Tensor& b);
Tensor operator*(Tensor a, const Tensor& b);
Tensor operator/(Tensor a, const Tensor& b);
Tensor operator*(float scalar, Tensor a);
bool operator==(const Tensor& a, const Tensor& b);
Tensor sum(const Tensor& x);
enum class MatmulKind { VectorVector, MatrixVector, VectorMatrix, MatrixMatrix, Invalid };
Tensor matmul(const Tensor& a, const Tensor& b, MatmulKind* kind_out = nullptr);
Tensor relu(const Tensor& a);
Tensor logsumexp(const Tensor& a);
Tensor softmax(const Tensor& a);
Tensor softmax_cross_entropy(const Tensor& logits, const Tensor& y); //y are required to be probs, equivalent to ce(softmax(logits), y)
void tensor_print(const Tensor& v);
