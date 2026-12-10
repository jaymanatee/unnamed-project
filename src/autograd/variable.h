#pragma once

#include "autograd/autograd.h"
#include "autograd/node.h"
#include "tensor/tensor.h"

#include <memory>

struct Variable {
    std::shared_ptr<Node> node_ptr;

    Variable(Tensor value) {
        node_ptr = std::make_shared<Node>();
        node_ptr->value = std::move(value);
        node_ptr->grad = Tensor(node_ptr->value.shape());
        node_ptr->grad.fill(0);
    }

    Variable(std::shared_ptr<Node> node_ptr_) : node_ptr(std::move(node_ptr_)) {}

    void backward() {
        ::backward(node_ptr);
    }

    Tensor& value() { return node_ptr->value; }
    const Tensor& value() const { return node_ptr->value; }
    Tensor& grad() { return node_ptr->grad; }
    const Tensor& grad() const { return node_ptr->grad; }
};

Variable operator+(const Variable& a, const Variable& b);
Variable operator-(const Variable& a, const Variable& b);
Variable operator*(const Variable& a, const Variable& b);
Variable operator*(float c, const Variable& a);
Variable sum(const Variable& a);
Variable matmul(const Variable& a, const Variable& b);
Variable relu(const Variable& a);
Variable softmax_cross_entropy(const Variable& a, const Variable& b); //a are logits, b are probs, equivalent to ce(softmax(a), b), only x is tracked
