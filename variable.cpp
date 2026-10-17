#include "variable.h"

#include "node.h"

Variable operator+(const Variable& a, const Variable& b) {
    return Variable(node_add(a.node_ptr, b.node_ptr));
}

Variable operator-(const Variable& a, const Variable& b) {
    return Variable(node_sub(a.node_ptr, b.node_ptr));
}

Variable operator*(const Variable& a, const Variable& b) {
    return Variable(node_mul(a.node_ptr, b.node_ptr));
}

Variable operator*(float c, const Variable& a) {
    return Variable(node_scale(c, a.node_ptr));
}

Variable sum(const Variable& a) {
    return Variable(node_sum(a.node_ptr));
}

Variable matmul(const Variable& a, const Variable& b) {
    return Variable(node_matmul(a.node_ptr, b.node_ptr));
}

Variable relu(const Variable& a) {
    return Variable(node_relu(a.node_ptr));
}

Variable softmax_cross_entropy(const Variable& a, const Variable& b) {
    return node_softmax_cross_entropy(a.node_ptr, b.value());
}
