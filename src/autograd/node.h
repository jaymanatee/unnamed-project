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
