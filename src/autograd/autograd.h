#pragma once

#include "autograd/node.h"

#include <memory>


void backward(std::shared_ptr<Node> loss);
