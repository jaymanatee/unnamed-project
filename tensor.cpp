#include <cstddef>
#include <iostream>
#include <memory>
#include <set>
#include <vector>
#include <algorithm>
#include <functional>

struct Tensor {
    size_t data_size;
    std::vector<size_t> shape_data;
    std::vector<size_t> stride_data;
    std::unique_ptr<float[]> data;

    //Constructors & Destructor
    Tensor() : data_size(0) {}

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

    ~Tensor() { return; }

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

    template <typename... Idx>                   // caution: zero-lentgth array possible,
    float& operator()(Idx... idx) {              // compiles because of extension only
        if (sizeof...(idx) != shape_data.size()) {
            std::cerr << "error: wrong number of indices\n";
            std::abort();
        }
        size_t indices[] = { static_cast<size_t>(idx)... };
        size_t offset = 0;
        for (size_t i = 0; i < shape_data.size(); i++) {
            offset += indices[i] * stride_data[i];
        }
        return data[offset];
    }

    template <typename... Idx>                   // caution: zero-lentgth array possible,
    const float& operator()(Idx... idx) const {  // compiles because of extension only
        if (sizeof...(idx) != shape_data.size()) {
            std::cerr << "error: wrong number of indices\n";
            std::abort();
        }
        size_t indices[] = { static_cast<size_t>(idx)... };
        size_t offset = 0;
        for (size_t i = 0; i < shape_data.size(); i++) {
            offset += indices[i] * stride_data[i];
        }
        return data[offset];
    }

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

    Tensor sum() const {
        float res_sum = 0;
        for (size_t i = 0; i < data_size; i++) {
            res_sum += data[i];
        }
        Tensor res(std::vector<size_t>{});
        res.fill(res_sum);
        return res;
    }
};

Tensor operator+(Tensor a, const Tensor& b) { a += b; return a; }
Tensor operator-(Tensor a, const Tensor& b) { a -= b; return a; }
Tensor operator*(Tensor a, const Tensor& b) { a *= b; return a; }
Tensor operator/(Tensor a, const Tensor& b) { a /= b; return a; }
Tensor operator*(float scalar, Tensor a) { a *= scalar; return a; }

bool operator==(const Tensor& a, const Tensor& b) {
    if (!a.same_shape(b)) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2) {
        std::cerr << "error: matmul only implemented for rank 2\n";
        std::abort();
    }
    if (a.shape()[1] != b.shape()[0]) {
        std::cerr << "error: incompatible matmul shapes\n";
        std::abort();
    }
    std::vector<size_t> shape_res(a.rank());
    shape_res[0] = a.shape()[0];
    shape_res[1] = b.shape()[1];
    Tensor res(shape_res);
    for (size_t i = 0; i < a.shape()[0]; i++) {
        for (size_t j = 0; j < b.shape()[1]; j++) {
            float value = 0;
            for (size_t k = 0; k < a.shape()[1]; k++) {
                value += a(i, k) * b(k, j);   // careful, operator() checks argumet length everytime
            }
            res(i, j) = value;
        }
    }
    return res;
}

void tensor_print(const Tensor& v) {  //works only for matrices
    if (v.rank() != 2) {
        std::cerr << "error: tensor_print only implemented for rank 2\n";
        std::abort();
    }
    std::cout << "tensor address: " << (void*)&v << "\n";
    std::cout << "data address  : " << v.data_address() << "\n";
    std::cout << "data          :\n";
    for (size_t i = 0; i < v.shape()[0]; i++) {
        std::cout << "(";
        for (size_t j = 0; j < v.shape()[1]; j++) {
            std::cout << " " << v(i, j) << " ";
        }
        std::cout << ")\n";
    }
    std::cout << "\n";
}

struct Node {
    Tensor value;
    Tensor grad;
    std::vector<std::shared_ptr<Node>> parents;
    std::function<void()> backward_fn = [](){};
};

std::shared_ptr<Node> node_add(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    z->value = x->value + y->value;
    z->grad = Tensor(x->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    z->backward_fn = [x, y, z] () {
        x->grad += z->grad;
        y->grad += z->grad;
    };
    return z;
}

std::shared_ptr<Node> node_sub(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    z->value = x->value - y->value;
    z->grad = Tensor(x->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    z->backward_fn = [x, y, z] () {
        x->grad += z->grad;
        y->grad -= z->grad;
    };
    return z;
}

std::shared_ptr<Node> node_mul(std::shared_ptr<Node> x, std::shared_ptr<Node> y) {
    auto z = std::make_shared<Node>();
    z->value = x->value * y->value;
    z->grad = Tensor(x->value.shape());
    z->grad.fill(0);
    z->parents = { x, y };
    z->backward_fn = [x, y, z] () {
        x->grad += z->grad * y->value;
        y->grad += z->grad * x->value;
    };
    return z;
}

std::shared_ptr<Node> sum(std::shared_ptr<Node> x) {
    auto z = std::make_shared<Node>();
    z->value = x->value.sum();
    z->grad = Tensor(x->value.shape());
    z->grad.fill(0);
    z->parents = { x, };
    z->backward_fn = [x, z] () {
        for (i = 0; i < x->value.size(); i++) {
            x->value[i] += z->value.item();   // a bit ugly
        }
    };
    return z;
}

void topo_sort(std::shared_ptr<Node> node, std::vector<std::shared_ptr<Node>>& order, std::set<Node*>& visited) {
    if (visited.count(node.get())) return;
    visited.insert(node.get());
    for (auto& parent : node->parents) {
        topo_sort(parent, order, visited);
    }
    order.push_back(node);
}

void backward(std::shared_ptr<Node> loss) {
    std::vector<std::shared_ptr<Node>> order;
    std::set<Node*> visited;
    topo_sort(loss, order, visited);
    loss->grad.fill(1);
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        (*it)->backward_fn();
    }
}

int main() {
    auto x = std::make_shared<Node>();
    x->value = Tensor(std::vector<size_t>{}); x->value.fill(2);
    x->grad  = Tensor(std::vector<size_t>{}); x->grad.fill(0);

    auto y = std::make_shared<Node>();
    y->value = Tensor(std::vector<size_t>{}); y->value.fill(3);
    y->grad  = Tensor(std::vector<size_t>{}); y->grad.fill(0);

    auto xy = node_mul(x, y);
    auto L  = node_add(xy, x);   // L = (x*y) + x  -- note: x is a parent here AND inside xy

    std::cout << "L value: " << L->value.item() << " (expect 8)\n\n";

    backward(L);

    std::cout << "dL/dx: " << x->grad.item() << " (expect 4)\n";
    std::cout << "dL/dy: " << y->grad.item() << " (expect 2)\n";
    return 0;
}