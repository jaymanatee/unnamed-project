#include "tensor/tensor.h"
#include "tensor/operations.h"
#include "autograd/node.h"
#include "autograd/autograd.h"
#include "autograd/variable.h"
#include "nn/module.h"
#include "nn/optimizer.h"
#include "nn/loss.h"

#include <iostream>
#include <memory>

int main() {
    std::unique_ptr<int> x = std::make_unique<int>(4);
    std::unique_ptr<int> y =  x;

    return 0;
}
