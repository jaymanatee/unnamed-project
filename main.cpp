#include "tensor.h"
#include "operations.h"
#include "node.h"
#include "autograd.h"

#include <iostream>
#include <memory>

int main() {
    auto x = std::make_shared<Node>();
    x->value = Tensor({2, 2}); 
    x->grad = Tensor({2, 2}); x->grad.fill(0.0f);
    x->value(0, 0) =  45.0f;  x->value(0, 1) = -2.0f;
    x->value(1, 0) =  3.0f;  x->value(1, 1) =  4.0f;

    auto w = std::make_shared<Node>();
    w->value = Tensor({2, 2}); 
    w->grad = Tensor({2, 2}); w->grad.fill(0.0f);
    w->value(0, 0) =  2.0f;  w->value(0, 1) =  1.0f;
    w->value(1, 0) =  0.0f;  w->value(1, 1) =  3.0f;

    tensor_print(x->value);
    tensor_print(w->value);

    auto h = node_matmul(x, w); 
    auto z = node_relu(h); 

    std::cout << "=== [C++] PASO FORWARD ===" << std::endl;
    std::cout << "Matriz H (Antes de ReLU):" << std::endl;
    tensor_print(h->value);

    std::cout << "\nMatriz Z (Después de ReLU):" << std::endl;
    tensor_print(z->value);

    // ---- 3. PASO BACKWARD GLOBAL ----
    backward(z); 

    std::cout << "\n=== [C++] PASO BACKWARD GLOBAL ===" << std::endl;
    std::cout << "Gradiente de X (x->grad):" << std::endl;
    tensor_print(x->grad);

    std::cout << "\nGradiente de W (w->grad):" << std::endl;
    tensor_print(w->grad);
}