# unnamed_project

A small PyTorch-style tensor and autograd library in C++20, written from scratch to learn C++ and how deep-learning frameworks work. It trains a small neural network end to end.

## Layout

```
src/tensor/    tensors and tensor math
src/autograd/  computation graph and backward pass
src/nn/        layers, losses, optimizers
examples/      training example
scratch/       throwaway experiments
scripts/       build-and-run helpers
```

## Run

```
./scripts/run_main.sh
```

Needs GCC 11 or newer. Builds with warnings and sanitizers on, output in `build/`.

## Limitations

Single samples only: no batching, broadcasting or tensor views yet.
