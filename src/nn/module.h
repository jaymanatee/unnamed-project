#pragma once

#include "autograd/variable.h"
#include "tensor/init.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>


struct Module {
    virtual Variable forward(const Variable& input) = 0;
    Variable operator()(const Variable& input) { return forward(input); }
    virtual std::vector<Variable> parameters() { return {}; }
    virtual ~Module() = default;
};

struct Linear : Module {
    Variable W, b;

    Linear(size_t in, size_t out, Initializer w_init = [](Tensor& t) { init_normal(t, 0.0f, 0.1f); }, Initializer b_init = init_zero)
        : W(Tensor({out, in})), b(Tensor({out})) {
        w_init(W.value());
        b_init(b.value());
    }

    std::vector<Variable> parameters() override { return { W, b }; }

    Variable forward(const Variable& input) override {
        if (input.value().rank() != 1 || input.value().shape()[0] != W.value().shape()[1]) {
            std::cerr << "error: invalid input shape\n";
            std::abort();
        }
        return matmul(W, input) + b;
    }
};

struct ReLU : Module {
    Variable forward(const Variable& input) override { return relu(input); }
};

struct Sequential : Module {
    std::vector<std::unique_ptr<Module>> layers;

    template <typename... Modules>
    Sequential(Modules&&... modules) {
        (layers.push_back(std::make_unique<std::decay_t<Modules>>(std::forward<Modules>(modules))), ...);
    }

    std::vector<Variable> parameters() override {
        std::vector<Variable> params;
        for (auto& layer : layers) {
            auto layer_params = layer->parameters();
            params.insert(params.end(), layer_params.begin(), layer_params.end());
        }
        return params;
    }

    Variable forward(const Variable& input) override {
        Variable x = input;
        for (auto& layer : layers) {
            x = layer->forward(x);
        }
        return x;
    }
};
