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
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>&) -> std::vector<Tensor> {
        return { grad, grad };
    };
    return make_op(a.value() + b.value(), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable operator-(const Variable& a, const Variable& b) {
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>&) -> std::vector<Tensor> {
        return { grad, -1.0f * grad };
    };
    return make_op(a.value() - b.value(), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable operator*(const Variable& a, const Variable& b) {
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) -> std::vector<Tensor> {
        return { grad * parents[1]->value, grad * parents[0]->value };
    };
    return make_op(a.value() * b.value(), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable operator*(float c, const Variable& a) {
    BackwardFn backward_fn = [c] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>&) -> std::vector<Tensor> {
        return { c * grad };
    };
    return make_op(c * a.value(), { a.node_ptr }, std::move(backward_fn));
}

Variable sum(const Variable& a) {
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) -> std::vector<Tensor> {
        Tensor grad_x(parents[0]->value.shape());
        grad_x.fill(grad.item());
        return { grad_x };
    };
    return make_op(sum(a.value()), { a.node_ptr }, std::move(backward_fn));
}

Variable matmul(const Variable& a, const Variable& b) {
    MatmulKind kind;
    Tensor value = matmul(a.value(), b.value(), &kind);
    BackwardFn backward_fn;
    if (kind == MatmulKind::VectorVector) {
        backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) -> std::vector<Tensor> {
            return { grad.item() * parents[1]->value, grad.item() * parents[0]->value };
        };
    }
    if (kind == MatmulKind::MatrixVector) {
        backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) -> std::vector<Tensor> {
            Tensor grad_x(parents[0]->value.shape());
            for (size_t i = 0; i < grad_x.shape()[0]; i++) {
                for (size_t j = 0; j < grad_x.shape()[1]; j++) {
                    grad_x(i, j) = grad(i) * parents[1]->value(j);
                }
            }
            return { grad_x, matmul(grad, parents[0]->value) };
        };
    }
    if (kind == MatmulKind::VectorMatrix) {
        backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) -> std::vector<Tensor> {
            Tensor grad_y(parents[1]->value.shape());
            for (size_t i = 0; i < grad_y.shape()[0]; i++) {
                for (size_t j = 0; j < grad_y.shape()[1]; j++) {
                    grad_y(i, j) = grad(j) * parents[0]->value(i);
                }
            }
            return { matmul(parents[1]->value, grad), grad_y };
        };
    }
    if (kind == MatmulKind::MatrixMatrix) {
        backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) -> std::vector<Tensor> {
            Tensor grad_x(parents[0]->value.shape());
            for (size_t i = 0; i < grad_x.shape()[0]; i++) {
                for (size_t j = 0; j < grad_x.shape()[1]; j++) {
                    float value = 0;
                    for (size_t k = 0; k < parents[1]->value.shape()[1]; k++) {
                        value += parents[1]->value(j, k) * grad(i, k);
                    }
                    grad_x(i, j) = value;
                }
            }
            Tensor grad_y(parents[1]->value.shape());
            for (size_t i = 0; i < grad_y.shape()[1]; i++) {  // o
                for (size_t j = 0; j < grad_y.shape()[0]; j++) {  // m
                    float value = 0;
                    for (size_t k = 0; k < parents[0]->value.shape()[0]; k++) { //n
                        value += grad(k, i) * parents[0]->value(k, j);
                    }
                    grad_y(j, i) = value;
                }
            }
            return { grad_x, grad_y };
        };
    }
    return make_op(std::move(value), { a.node_ptr, b.node_ptr }, std::move(backward_fn));
}

Variable relu(const Variable& a) {
    BackwardFn backward_fn = [] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) -> std::vector<Tensor> {
        Tensor grad_x(parents[0]->value.shape());
        for (size_t i = 0; i < grad_x.size(); i++) {
            grad_x[i] = 0;
            if (parents[0]->value[i] > 0) {
                grad_x[i] += grad[i];
            }
        }
        return { grad_x };
    };
    return make_op(relu(a.value()), { a.node_ptr }, std::move(backward_fn));
}

Variable softmax_cross_entropy(const Variable& a, const Variable& b) {
    BackwardFn backward_fn = [y = b.value()] (const Tensor& grad, const std::vector<std::shared_ptr<Node>>& parents) -> std::vector<Tensor> {
        return { grad.item() * (softmax(parents[0]->value) - y) };
    };
    return make_op(softmax_cross_entropy(a.value(), b.value()), { a.node_ptr }, std::move(backward_fn));
}
