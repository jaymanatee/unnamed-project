#include "tensor.h"
#include "operations.h"
#include "node.h"
#include "autograd.h"
#include "variable.h"
#include "module.h"

#include <iostream>
#include <memory>

int main() {
    Sequential net({
        Linear(3, 4),
        ReLU(),
        Linear(4, 2)
    });

    auto& linear1 = *static_cast<Linear*>(net.layers[0].get());
    auto& linear2 = *static_cast<Linear*>(net.layers[2].get());

    float W1_vals[] = {1,2,3, -4,-5,-6, 7,8,9, -10,-11,-12};
    for (size_t i = 0; i < 4; i++)
        for (size_t j = 0; j < 3; j++)
            linear1.W.value()(i, j) = W1_vals[i*3 + j];
    float b1_vals[] = {1, -1, 1, -1};
    for (size_t i = 0; i < 4; i++) linear1.b.value()(i) = b1_vals[i];

    float W2_vals[] = {1,2,3,4, 5,6,7,8};
    for (size_t i = 0; i < 2; i++)
        for (size_t j = 0; j < 4; j++)
            linear2.W.value()(i, j) = W2_vals[i*4 + j];
    linear2.b.value()(0) = 1; linear2.b.value()(1) = 1;

    Variable x(Tensor({3}));
    x.value()(0) = 1; x.value()(1) = 1; x.value()(2) = 1;

    Variable out = net.forward(x);
    tensor_print(out.value());          // expect [83, 211]

    Variable loss = sum(out);
    tensor_print(loss.value());         // expect 294

    loss.backward();

    tensor_print(linear1.W.grad());     // expect [[6,6,6],[0,0,0],[10,10,10],[0,0,0]]
    tensor_print(linear1.b.grad());     // expect [6,0,10,0]
    tensor_print(linear2.W.grad());     // expect [[7,0,25,0],[7,0,25,0]]
    tensor_print(linear2.b.grad());     // expect [1,1]

    return 0;
}
