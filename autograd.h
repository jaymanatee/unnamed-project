#pragma once

#include "node.h"

#include <memory>

void backward(std::shared_ptr<Node> loss);
