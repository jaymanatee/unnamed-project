#include "autograd/variable.h"

#include "tensor/operations.h"

static Variable make_op(Tensor value, std::vector<std::shared_ptr<Node>> parents, BackwardFn backward_fn) {
    auto n = std::make_shared<Node>();
    n->value = std::move(value);
    n->grad = Tensor(n->value.shape());
    n->grad.fill(0);
    n->parents = std::move(parents);
    n->backward_fn = std::move(backward_fn);
    return Variable(std::move(n));
}

Variable operator+(const Variable& a, const Variable& b) {
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
        parents[0]->grad += grad;
        parents[1]->grad += grad;
    };
    return make_op(a.value() + b.value(), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable operator-(const Variable& a, const Variable& b) {
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
        parents[0]->grad += grad;
        parents[1]->grad -= grad;
    };
    return make_op(a.value() - b.value(), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable operator*(const Variable& a, const Variable& b) {
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
        parents[0]->grad += grad * parents[1]->value;
        parents[1]->grad += grad * parents[0]->value;
    };
    return make_op(a.value() * b.value(), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable operator*(float c, const Variable& a) {
    BackwardFn backward_fn = [c] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
        parents[0]->grad += c * grad;
    };
    return make_op(c * a.value(), { a.node_ptr }, std::move(backward_fn));
}

Variable sum(const Variable& a) {
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
        for (size_t i = 0; i < parents[0]->grad.size(); i++) {
            parents[0]->grad[i] += grad.item();
        }
    };
    return make_op(sum(a.value()), { a.node_ptr }, std::move(backward_fn));
}

Variable matmul(const Variable& a, const Variable& b) {
    MatmulKind kind;
    Tensor value = matmul(a.value(), b.value(), &kind);
    BackwardFn backward_fn;
    if (kind == MatmulKind::VectorVector) {
        backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
            parents[0]->grad += grad.item() * parents[1]->value;
            parents[1]->grad += grad.item() * parents[0]->value;
        };
    }
    if (kind == MatmulKind::MatrixVector) {
        backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
            for (size_t i = 0; i < parents[0]->grad.shape()[0]; i++) {
                for (size_t j = 0; j < parents[0]->grad.shape()[1]; j++) {
                    parents[0]->grad(i, j) += grad(i) * parents[1]->value(j);
                }
            }
            parents[1]->grad += matmul(grad, parents[0]->value);
        };
    }
    if (kind == MatmulKind::VectorMatrix) {
        backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
            parents[0]->grad += matmul(parents[1]->value, grad);
            for (size_t i = 0; i < parents[1]->grad.shape()[0]; i++) {
                for (size_t j = 0; j < parents[1]->grad.shape()[1]; j++) {
                    parents[1]->grad(i, j) += grad(j) * parents[0]->value(i);
                }
            }
        };
    }
    if (kind == MatmulKind::MatrixMatrix) {
        backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
            for (size_t i = 0; i < parents[0]->grad.shape()[0]; i++) {
                for (size_t j = 0; j < parents[0]->grad.shape()[1]; j++) {
                    float value = 0;
                    for (size_t k = 0; k < parents[1]->value.shape()[1]; k++) {
                        value += parents[1]->value(j, k) * grad(i, k);
                    }
                    parents[0]->grad(i, j) += value;
                }
            }
            for (size_t i = 0; i < parents[1]->grad.shape()[1]; i++) {  // o
                for (size_t j = 0; j < parents[1]->grad.shape()[0]; j++) {  // m
                    float value = 0;
                    for (size_t k = 0; k < parents[0]->value.shape()[0]; k++) { //n
                        value += grad(k, i) * parents[0]->value(k, j);
                    }
                    parents[1]->grad(j, i) += value;
                }
            }
        };
    }
    return make_op(std::move(value), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable relu(const Variable& a) {
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
        for (size_t i = 0; i < parents[0]->grad.size(); i++) {
            if (parents[0]->value[i] > 0) {
                parents[0]->grad[i] += grad[i];
            }
        }
    };
    return make_op(relu(a.value()), { a.node_ptr }, std::move(backward_fn));
}

Variable softmax_cross_entropy(const Variable& a, const Variable& b) {
    BackwardFn backward_fn = [y = b.value()] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) {
        parents[0]->grad += grad.item() * (softmax(parents[0]->value) - y);
    };
    return make_op(softmax_cross_entropy(a.value(), b.value()), { a.node_ptr }, std::move(backward_fn));
}
