#include "tensor/init.h"

#include <random>


void init_zero(Tensor& t) {
    t.fill(0);
}

void init_normal(Tensor& t, float mean, float stddev) {
    static std::mt19937 gen(std::random_device{}());
    std::normal_distribution<float> dist(mean, stddev);
    for (size_t i = 0; i < t.size(); i++) t[i] = dist(gen);
}
