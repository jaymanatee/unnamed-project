#pragma once

#include "autograd/variable.h"
#include "tensor/operations.h"

#include <vector>


struct Optimizer {
    std::vector<Variable> params;
    virtual void step() = 0;
    Optimizer(std::vector<Variable> params_) : params(std::move(params_)) {}
    virtual ~Optimizer() = default;
    void zero_grad() {
        for (auto& param : params) {
            param.grad().fill(0);
        }
    }
};

struct BGD : Optimizer {
    float learning_rate;

    BGD(std::vector<Variable> params_, float learning_rate_) : Optimizer(std::move(params_)) ,learning_rate(learning_rate_) {}

    void step() override {
        for (auto& param : params) {
            param.value() -= learning_rate * param.grad();
        }
    }
};
