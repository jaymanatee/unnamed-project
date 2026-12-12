#include "autograd/autograd.h"

#include <set>
#include <vector>

static void topo_sort(std::shared_ptr<Node> node, std::vector<std::shared_ptr<Node>>& order, std::set<Node*>& visited) {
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
        auto grads = (*it)->backward_fn((*it)->grad, (*it)->parents);
        for (size_t i = 0; i < grads.size(); i++) {
            (*it)->parents[i]->grad += grads[i];
        }
    }
}
