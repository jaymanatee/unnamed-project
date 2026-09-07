#include "node.h"

#include "operations.h"

std::shared_ptr<Node> node_add(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    z->value = x->value + y->value;
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    z->backward_fn = [x, y, z] () {
        x->grad += z->grad;
        y->grad += z->grad;
    };
    return z;
}

std::shared_ptr<Node> node_sub(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    z->value = x->value - y->value;
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    z->backward_fn = [x, y, z] () {
        x->grad += z->grad;
        y->grad -= z->grad;
    };
    return z;
}

std::shared_ptr<Node> node_mul(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    z->value = x->value * y->value;
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    z->backward_fn = [x, y, z] () {
        x->grad += z->grad * y->value;
        y->grad += z->grad * x->value;
    };
    return z;
}

std::shared_ptr<Node> node_sum(std::shared_ptr<Node> x) {
    auto z = std::make_shared<Node>();
    z->value = sum(x->value);
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x };
    z->backward_fn = [x, z] () {
        for (size_t i = 0; i < x->grad.size(); i++) {
            x->grad[i] += z->grad.item();
        }
    };
    return z;
}

std::shared_ptr<Node> node_matmul(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    MatmulKind kind;
    z->value = matmul(x->value, y->value, &kind);
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    if (kind == MatmulKind::VectorVector) {
        z->backward_fn = [x, y, z] () {
            x->grad += z->grad.item() * y->value;
            y->grad += z->grad.item() * x->value;
        };
    }
    if (kind == MatmulKind::MatrixVector) {
        z->backward_fn = [x, y, z] () {
            for (size_t i = 0; i < x->grad.shape()[0]; i++) {
                for (size_t j = 0; j < x->grad.shape()[1]; j++) {
                    x->grad(i, j) += z->grad(i) * y->value(j);
                }
            }
            y->grad += matmul(z->grad, x->value);
        };
    }
    if (kind == MatmulKind::VectorMatrix) {
        z->backward_fn = [x, y, z] () {
            x->grad += matmul(y->value, z->grad);
            for (size_t i = 0; i < y->grad.shape()[0]; i++) {
                for (size_t j = 0; j < y->grad.shape()[1]; j++) {
                    y->grad(i, j) += z->grad(j) * x->value(i);
                }
            }
        };
    }
    if (kind == MatmulKind::MatrixMatrix) {
        z->backward_fn = [x, y, z] () {
            for (size_t i = 0; i < x->grad.shape()[0]; i++) {
                for (size_t j = 0; j < x->grad.shape()[1]; j++) {
                    float value = 0;
                    for (size_t k = 0; k < y->value.shape()[1]; k++) {
                        value += y->value(j, k) * z->grad(i, k);
                    }
                    x->grad(i, j) += value;
                }
            }
            for (size_t i = 0; i < y->grad.shape()[1]; i++) {  // o
                for (size_t j = 0; j < y->grad.shape()[0]; j++) {  // m
                    float value = 0;
                    for (size_t k = 0; k < x->value.shape()[0]; k++) { //n
                        value += z->grad(k, i) * x->value(k, j);
                    }
                    y->grad(j, i) += value;
                }
            }
        };
    }
    return z;
}

std::shared_ptr<Node> node_relu(std::shared_ptr<Node> x) {
    auto z = std::make_shared<Node>();
    z->value = relu(x->value);
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x };
    z->backward_fn = [x, z] () {
        for (size_t i = 0; i < z->grad.size(); i++) {
            if (x->value[i] > 0) {
                x->grad[i] += z->grad[i];
            }
        }
    };
    return z;
}
