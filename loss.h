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
