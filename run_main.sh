#!/bin/bash
g++ -std=c++20 main.cpp variable.cpp node.cpp autograd.cpp operations.cpp init.cpp -o main && ./main
