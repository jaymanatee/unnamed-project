#include "autograd/variable.h"

#include "tensor/operations.h"

static Variable make_op(Tensor value, std::vector<std::shared_ptr<Node>> parents, std::function<void(const Tensor&)> backward_fn) {
    auto n = std::make_shared<Node>();
    n->value = std::move(value);
    n->grad = Tensor(n->value.shape());
    n->grad.fill(0);
    n->parents = std::move(parents);
    n->backward_fn = std::move(backward_fn);
    return Variable(std::move(n));
}

Variable operator+(const Variable& a, const Variable& b) {
    auto backward_fn = [x = a.node_ptr, y = b.node_ptr] (const Tensor& grad) {
        x->grad += grad;
        y->grad += grad;
    };
    return make_op(a.value() + b.value(), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable operator-(const Variable& a, const Variable& b) {
    auto backward_fn = [x = a.node_ptr, y = b.node_ptr] (const Tensor& grad) {
        x->grad += grad;
        y->grad -= grad;
    };
    return make_op(a.value() - b.value(), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable operator*(const Variable& a, const Variable& b) {
    auto backward_fn = [x = a.node_ptr, y = b.node_ptr] (const Tensor& grad) {
        x->grad += grad * y->value;
        y->grad += grad * x->value;
    };
    return make_op(a.value() * b.value(), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable operator*(float c, const Variable& a) {
    auto backward_fn = [c, x = a.node_ptr] (const Tensor& grad) {
        x->grad += c * grad;
    };
    return make_op(c * a.value(), { a.node_ptr }, std::move(backward_fn));
}

Variable sum(const Variable& a) {
    auto backward_fn = [x = a.node_ptr] (const Tensor& grad) {
        for (size_t i = 0; i < x->grad.size(); i++) {
            x->grad[i] += grad.item();
        }
    };
    return make_op(sum(a.value()), { a.node_ptr }, std::move(backward_fn));
}

Variable matmul(const Variable& a, const Variable& b) {
    MatmulKind kind;
    Tensor value = matmul(a.value(), b.value(), &kind);
    std::function<void(const Tensor&)> backward_fn;
    if (kind == MatmulKind::VectorVector) {
        backward_fn = [x = a.node_ptr, y = b.node_ptr] (const Tensor& grad) {
            x->grad += grad.item() * y->value;
            y->grad += grad.item() * x->value;
        };
    }
    if (kind == MatmulKind::MatrixVector) {
        backward_fn = [x = a.node_ptr, y = b.node_ptr] (const Tensor& grad) {
            for (size_t i = 0; i < x->grad.shape()[0]; i++) {
                for (size_t j = 0; j < x->grad.shape()[1]; j++) {
                    x->grad(i, j) += grad(i) * y->value(j);
                }
            }
            y->grad += matmul(grad, x->value);
        };
    }
    if (kind == MatmulKind::VectorMatrix) {
        backward_fn = [x = a.node_ptr, y = b.node_ptr] (const Tensor& grad) {
            x->grad += matmul(y->value, grad);
            for (size_t i = 0; i < y->grad.shape()[0]; i++) {
                for (size_t j = 0; j < y->grad.shape()[1]; j++) {
                    y->grad(i, j) += grad(j) * x->value(i);
                }
            }
        };
    }
    if (kind == MatmulKind::MatrixMatrix) {
        backward_fn = [x = a.node_ptr, y = b.node_ptr] (const Tensor& grad) {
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
    return make_op(std::move(value), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable relu(const Variable& a) {
    auto backward_fn = [x = a.node_ptr] (const Tensor& grad) {
        for (size_t i = 0; i < x->grad.size(); i++) {
            if (x->value[i] > 0) {
                x->grad[i] += grad[i];
            }
        }
    };
    return make_op(relu(a.value()), { a.node_ptr }, std::move(backward_fn));
}

Variable softmax_cross_entropy(const Variable& a, const Variable& b) {
    auto backward_fn = [logits = a.node_ptr, y = b.value()] (const Tensor& grad) {
        logits->grad += grad.item() * (softmax(logits->value) - y);
    };
    return make_op(softmax_cross_entropy(a.value(), b.value()), { a.node_ptr }, std::move(backward_fn));
}
