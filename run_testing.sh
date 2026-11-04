#!/bin/bash
g++ -std=c++20 -Wall -Wextra -g -fsanitize=address,undefined -Isrc scratch/testing.cpp src/*/*.cpp -o testing && ./testing
