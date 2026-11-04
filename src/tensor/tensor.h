#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>


struct Tensor {
    size_t data_size = 0;
    std::vector<size_t> shape_data;
    std::vector<size_t> stride_data;
    std::unique_ptr<float[]> data;

    //Constructors & Destructor

    // Default-constructed tensors are empty: size() == 0, no data allocated.
    // This is different from a rank-0 scalar, which also has an empty shape
    // but size() == 1. Use empty() or size() to tell them apart, not rank().
    Tensor() = default;

    Tensor(std::vector<size_t> shape_) : shape_data(std::move(shape_)) {
        if (shape_data.empty()) {
            data_size = 1;
            data = std::make_unique_for_overwrite<float[]>(1);
            return;
        }
        if (std::find(shape_data.begin(), shape_data.end(), 0) != shape_data.end()) {
            std::cout << "error: axes must have positive size\n";
            std::abort();
        }
        data_size = 1;
        for (size_t axis_size : shape_data) {
            data_size *= axis_size;
        }
        stride_data.resize(shape_data.size());
        stride_data[stride_data.size() - 1] = 1;
        for (size_t i = stride_data.size() - 1; i > 0; --i) {
            stride_data[i - 1] = stride_data[i] * shape_data[i];
        }
        data = std::make_unique_for_overwrite<float[]>(data_size);
    }

    Tensor(const Tensor& other) 
        : data_size(other.data_size),
          shape_data(other.shape_data), 
          stride_data(other.stride_data) {
        data = std::make_unique_for_overwrite<float[]>(data_size);
        for (size_t i = 0; i < data_size; i++) {
            data[i] = other.data[i];
        }
    }

    Tensor(Tensor&& other) noexcept  
        : data_size(other.data_size),
          shape_data(std::move(other.shape_data)), 
          stride_data(std::move(other.stride_data)), 
          data(std::move(other.data)) {
        other.data_size = 0;
    }

    //Assignment operators
    Tensor& operator=(const Tensor& other) {
        if (this == &other) return *this;
        Tensor tmp(other);
        swap(tmp);
        return *this;
    }

    Tensor& operator=(Tensor&& other) noexcept {
        if (this == &other) return *this;
        Tensor tmp(std::move(other));
        swap(tmp);
        return *this;
    }

    //In-place operators
    Tensor& operator+=(const Tensor& other) { return apply_elementwise(other, [](float a, float b) { return a + b; }); }
    Tensor& operator-=(const Tensor& other) { return apply_elementwise(other, [](float a, float b) { return a - b; }); }
    Tensor& operator*=(const Tensor& other) { return apply_elementwise(other, [](float a, float b) { return a * b; }); }
    Tensor& operator/=(const Tensor& other) { return apply_elementwise(other, [](float a, float b) { return a / b; }); }

    Tensor& operator*=(float scalar) { 
        for (size_t i = 0; i < data_size; i++) {
            data[i] *= scalar;
        }
        return *this;
    }

    template <typename F>
    Tensor& apply_elementwise(const Tensor& other, F op) {
        if (!same_shape(other)) {
            std::cerr << "error: shape mismatch\n\n";
            std::abort();
        }
        for (size_t i = 0; i < data_size; i++) {
            data[i] = op(data[i], other.data[i]);
        }
        return *this;
    }

    //Access operators
    float& operator[](size_t i) { return data[i]; } 
    const float& operator[](size_t i) const { return data[i]; }

    template <typename... Idx>
    float& operator()(Idx... idx) { return data[offset(idx...)]; }

    template <typename... Idx>
    const float& operator()(Idx... idx) const { return data[offset(idx...)]; }

    //getters
    size_t size() const { return data_size; }
    size_t rank() const { return shape_data.size(); }
    const std::vector<size_t>& shape() const { return shape_data; }
    const float* data_address() const { return data.get(); }

    float item() const {
        if (data_size != 1) {
            std::cerr << "error: item() only valid for single-element tensors\n";
            std::abort();
        }
        return data[0];
    }

    //utilities

    // True if the tensor holds no elements (default-constructed or moved-from).
    bool empty() const { return data_size == 0; }

    void swap(Tensor& other) noexcept {
        std::swap(data_size, other.data_size);
        std::swap(shape_data, other.shape_data);
        std::swap(stride_data, other.stride_data);
        std::swap(data, other.data);
    }

    bool same_shape(const Tensor& other) const { return (shape_data == other.shape_data); }

    void fill(float value) {
        for (size_t i = 0; i < data_size; i++) {
            data[i] = value;
        }
    }

    template <typename... Idx>                   // caution: zero-lentgth array possible,
    size_t offset(Idx... idx) const {  // compiles because of extension only
        if (sizeof...(idx) != shape_data.size()) {
            std::cerr << "error: wrong number of indices\n";
            std::abort();
        }
        size_t indices[] = { static_cast<size_t>(idx)... };
        size_t offset = 0;
        for (size_t i = 0; i < shape_data.size(); i++) {
            offset += indices[i] * stride_data[i];
        }
        return offset;
    }
};
