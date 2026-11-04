#pragma once

#include "tensor/tensor.h"

#include <functional>

using Initializer = std::function<void(Tensor&)>;


void init_zero(Tensor& t);
void init_normal(Tensor& t, float mean, float stddev);
