#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p build
g++ -std=c++20 -Wall -Wextra -g -fsanitize=address,undefined -Isrc examples/testing.cpp src/*/*.cpp -o build/testing && ./build/testing
