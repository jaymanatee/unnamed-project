#include "autograd/variable.h"
#include "tensor/operations.h"

int main() {
    Tensor z({3});
    z[0] = 1; z[1] = 2; z[2] = 3;
    Tensor y({3});
    y[0] = 0; y[1] = 0; y[2] = 1;

    Variable logits(z);
    Variable target(y);
    Variable loss = softmax_cross_entropy(logits, target);
    loss.backward();

    tensor_print(loss.value());    // expect about 0.4076
    tensor_print(logits.grad());   // expect 0.0900 0.2447 -0.3348
}
