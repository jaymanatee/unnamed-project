#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p build
g++ -std=c++20 -Wall -Wextra -g -fsanitize=address,undefined -Isrc examples/main.cpp src/*/*.cpp -o build/main && ./build/main
