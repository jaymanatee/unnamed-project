#pragma once

#include "tensor.h"
#include "variable.h"

#include <memory>
#include <vector>
#include <iostream>

struct Loss {
    virtual Variable forward(const Variable& pred, const Variable& target) = 0;
    Variable operator()(const Variable& pred, const Variable& target) { return forward(pred, target); }
    virtual ~Loss() = default;
};

struct SSE : Loss {
    Variable forward(const Variable& pred, const Variable& target) override {
        return sum(((pred - target) * (pred - target)));
    }
};

struct MSE : Loss {
    Variable forward(const Variable& pred, const Variable& target) override {
        return (1.0f / pred.value().size()) * sum(((pred - target) * (pred - target)));
    }
};

struct CrossEntropy : Loss { 
    Variable forward(const Variable& pred, const Variable& target) override { //pred is logits, target true probs (mainly one hot)
        return softmax_cross_entropy(pred, target);
    }
};
