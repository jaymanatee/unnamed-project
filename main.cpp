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

    // ==========================================
    // MODEL
    // ==========================================

    Sequential net({
        Linear(3, 4),
        ReLU(),
        Linear(4, 2)
    });

    BGD optimizer(net.parameters(), 0.01);


    // ==========================================
    // TRAINING DATA
    // ==========================================

    Tensor x_data({3});

    x_data(0) = 1;
    x_data(1) = 2;
    x_data(2) = 3;

    Tensor y_data({2});

    // y0 = 1*1 + 2*2 + 3*3 = 14
    // y1 = 3*1 + 1*2 + 1*3 = 8
    y_data(0) = 14;
    y_data(1) = 8;


    // ==========================================
    // TRAINING LOOP
    // ==========================================

    for (int epoch = 0; epoch <= 400; epoch++) {

        // --------------------------------------
        // Create Variables for this iteration
        // --------------------------------------

        Variable x(x_data);
        Variable target(y_data);


        // --------------------------------------
        // Forward
        // --------------------------------------

        Variable out = net(x);


        // --------------------------------------
        // Loss
        // --------------------------------------

        Variable loss = SSE()(out, target);


        // --------------------------------------
        // Backward
        // --------------------------------------

        loss.backward();


        // --------------------------------------
        // Update parameters
        // --------------------------------------

        optimizer.step();


        // --------------------------------------
        // Clear parameter gradients
        // --------------------------------------

        optimizer.zero_grad();


        // --------------------------------------
        // Print progress
        // --------------------------------------

        if (epoch % 100 == 0) {

            std::cout
                << "epoch " << epoch
                << " | loss = ";

            tensor_print(loss.value());
        }
    }


    // ==========================================
    // TEST
    // ==========================================

    Variable x_test(x_data);

    Variable prediction = net(x_test);

    std::cout << "\n====== FINAL PREDICTION ======\n";

    tensor_print(prediction.value());

    std::cout << "\n====== TARGET ======\n";

    tensor_print(y_data);


    return 0;
}
