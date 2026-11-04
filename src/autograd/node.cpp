#include "autograd/node.h"

#include "tensor/operations.h"


std::shared_ptr<Node> node_add(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    z->value = x->value + y->value;
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    z->backward_fn = [x, y] (const Tensor& grad) {
        x->grad += grad;
        y->grad += grad;
    };
    return z;
}

std::shared_ptr<Node> node_sub(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    z->value = x->value - y->value;
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    z->backward_fn = [x, y] (const Tensor& grad) {
        x->grad += grad;
        y->grad -= grad;
    };
    return z;
}

std::shared_ptr<Node> node_mul(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    z->value = x->value * y->value;
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    z->backward_fn = [x, y] (const Tensor& grad) {
        x->grad += grad * y->value;
        y->grad += grad * x->value;
    };
    return z;
}

std::shared_ptr<Node> node_sum(std::shared_ptr<Node> x) {
    auto z = std::make_shared<Node>();
    z->value = sum(x->value);
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x };
    z->backward_fn = [x] (const Tensor& grad) {
        for (size_t i = 0; i < x->grad.size(); i++) {
            x->grad[i] += grad.item();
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
        z->backward_fn = [x, y] (const Tensor& grad) {
            x->grad += grad.item() * y->value;
            y->grad += grad.item() * x->value;
        };
    }
    if (kind == MatmulKind::MatrixVector) {
        z->backward_fn = [x, y] (const Tensor& grad) {
            for (size_t i = 0; i < x->grad.shape()[0]; i++) {
                for (size_t j = 0; j < x->grad.shape()[1]; j++) {
                    x->grad(i, j) += grad(i) * y->value(j);
                }
            }
            y->grad += matmul(grad, x->value);
        };
    }
    if (kind == MatmulKind::VectorMatrix) {
        z->backward_fn = [x, y] (const Tensor& grad) {
            x->grad += matmul(y->value, grad);
            for (size_t i = 0; i < y->grad.shape()[0]; i++) {
                for (size_t j = 0; j < y->grad.shape()[1]; j++) {
                    y->grad(i, j) += grad(j) * x->value(i);
                }
            }
        };
    }
    if (kind == MatmulKind::MatrixMatrix) {
        z->backward_fn = [x, y] (const Tensor& grad) {
            for (size_t i = 0; i < x->grad.shape()[0]; i++) {
                for (size_t j = 0; j < x->grad.shape()[1]; j++) {
                    float value = 0;
                    for (size_t k = 0; k < y->value.shape()[1]; k++) {
                        value += y->value(j, k) * grad(i, k);
                    }
                    x->grad(i, j) += value;
                }
            }
            for (size_t i = 0; i < y->grad.shape()[1]; i++) {  // o
                for (size_t j = 0; j < y->grad.shape()[0]; j++) {  // m
                    float value = 0;
                    for (size_t k = 0; k < x->value.shape()[0]; k++) { //n
                        value += grad(k, i) * x->value(k, j);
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
    z->backward_fn = [x] (const Tensor& grad) {
        for (size_t i = 0; i < x->grad.size(); i++) {
            if (x->value[i] > 0) {
                x->grad[i] += grad[i];
            }
        }
    };
    return z;
}

std::shared_ptr<Node> node_scale(float c, std::shared_ptr<Node> x) {
    auto z = std::make_shared<Node>();
    z->value = c * x->value;
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { x };
    z->backward_fn = [x, c] (const Tensor& grad) {
        x->grad += c * grad;
    };
    return z;
}

std::shared_ptr<Node> node_softmax_cross_entropy(std::shared_ptr<Node> logits, const Tensor& y) {
    auto z = std::make_shared<Node>();
    z->value = softmax_cross_entropy(logits->value, y);
    z->grad = Tensor(z->value.shape());
    z->grad.fill(0);
    z->parents = { logits };
    z->backward_fn = [logits, y] (const Tensor& grad) {
        logits->grad += grad.item() * (softmax(logits->value) - y);
    };
    return z;
}
