#pragma once

#include "tensor/tensor.h"

#include <functional>
#include <memory>
#include <vector>


struct Node {
    Tensor value;
    Tensor grad;
    std::vector<std::shared_ptr<Node>> parents;
    std::function<void(const Tensor&)> backward_fn = [](const Tensor&){};
};

std::shared_ptr<Node> node_add(std::shared_ptr<Node> x, std::shared_ptr<Node> y);
std::shared_ptr<Node> node_sub(std::shared_ptr<Node> x, std::shared_ptr<Node> y);
std::shared_ptr<Node> node_mul(std::shared_ptr<Node> x, std::shared_ptr<Node> y);
std::shared_ptr<Node> node_sum(std::shared_ptr<Node> x);
std::shared_ptr<Node> node_matmul(std::shared_ptr<Node> x, std::shared_ptr<Node> y);
std::shared_ptr<Node> node_relu(std::shared_ptr<Node> x);
std::shared_ptr<Node> node_scale(float c, std::shared_ptr<Node> x);
std::shared_ptr<Node> node_softmax_cross_entropy(std::shared_ptr<Node> logits, const Tensor& y); //x are logits, y are probs, equivalent to ce(softmax(x), y), only x is tracked
