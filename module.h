#pragma once

#include "variable.h"

#include <vector>
#include <iostream>

struct Module {
    virtual Variable forward(const Variable& input) = 0;
    Variable operator()(const Variable& input) { return forward(input); }
    virtual std::vector<Variable> parameters() { return {}; }
    virtual ~Module() = default;
};

struct Linear : Module {
    Variable W, b;

    Linear(size_t in, size_t out) : W(Tensor({out, in})), b(Tensor({out})) {}

    std::vector<Variable> parameters() override { return { W, b }; }

    Variable forward(const Variable& input) override {
        if (input.value().rank() != 1 || input.value().shape()[0] != W.value().shape()[1]) {
            std::cerr << "error: invalid input shape";
            std::abort();
        }
        return matmul(W, input) + b;
    }
};

struct ReLU : Module {
    Variable forward(const Variable& input) override { return relu(input); }
};
