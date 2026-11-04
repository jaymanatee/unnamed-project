#!/bin/bash
g++ -std=c++20 -Wall -Wextra -g -fsanitize=address,undefined -Isrc examples/main.cpp src/*/*.cpp -o main && ./main