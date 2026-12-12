#pragma once

#include "tensor/tensor.h"

#include <functional>
#include <memory>
#include <vector>

struct Node;
using BackwardFn = std::function<std::vector<Tensor>(const Tensor&, const std::vector<std::shared_ptr<Node>>&)>;

struct Node {
    Tensor value;
    Tensor grad;
    std::vector<std::shared_ptr<Node>> parents;
    BackwardFn backward_fn = [](const Tensor&, const std::vector<std::shared_ptr<Node>>&) {
        return std::vector<Tensor>{};
    };
};
