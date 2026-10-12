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
    Tensor tensor;

    std::cout << tensor.size() << "\n";

    return 0;
}
