#include "tensor.h"
#include "operations.h"
#include "node.h"
#include "autograd.h"
#include "variable.h"
#include "module.h"
#include "optimizer.h"
#include "loss.h"

#include <iostream>
#include <memory>

int main() {
    std::unique_ptr<int> x = std::make_unique<int>(4);
    std::unique_ptr<int> y =  x;

    return 0;
}
