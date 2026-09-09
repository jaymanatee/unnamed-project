#include "tensor.h"
#include "operations.h"
#include "node.h"
#include "autograd.h"
#include "variable.h"
#include "module.h"

#include <iostream>
#include <memory>

int main() {
    Tensor x_value({2}); 
    x_value(0) =  4.0f;  x_value(1) = -2.0f;
    Variable x(x_value);

    Tensor y_value({2, 2});
    y_value(0, 0) =  2.0f;  y_value(0, 1) =  1.0f;
    y_value(1, 0) =  0.0f;  y_value(1, 1) =  3.0f;
    Linear linear(2, 2);
    linear.W = Variable(y_value);
    linear.b.value().fill(0);

    ReLU relu;

    Variable z = relu(linear(x));
    z.backward();

    tensor_print(x.value());
    tensor_print(linear.W.value());
    tensor_print(linear.b.value());
    std::cout << "\nz.value():" << std::endl;
    tensor_print(z.value());
    std::cout << "\nx.grad():" << std::endl;
    tensor_print(x.grad());
    std::cout << "\nw.grad():" << std::endl;
    tensor_print(linear.W.grad());
}
