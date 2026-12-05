#include "sim/flow_field.hpp"

#include <algorithm>
#include <functional>

namespace slop {

void FlowField::init(uint32_t width, uint32_t height) {
    width_ = width;
    height_ = height;
    const size_t n = static_cast<size_t>(width) * height;
    dist_.assign(n, kUnreachable);
    dir_.assign(n, kNoDir);
    is_goal_.assign(n, 0);
    heap_.clear();
    heap_.reserve(n);
}

void FlowField::clear() {
    std::fill(dist_.begin(), dist_.end(), kUnreachable);
    std::fill(dir_.begin(), dir_.end(), kNoDir);
    std::fill(is_goal_.begin(), is_goal_.end(), 0);
}

void FlowField::compute(const std::vector<uint8_t>& world_passable, const std::vector<Vec2i>& goals, bool rotated) {
    clear();
    heap_.clear();
    rotated_ = rotated;

    // Everything below works in the field's own frame.
    const std::vector<uint8_t>* passable_ptr = &world_passable;
    if (rotated_) {
        frame_passable_.assign(world_passable.rbegin(), world_passable.rend()); // 180° = reversed row-major
        passable_ptr = &frame_passable_;
    }
    const std::vector<uint8_t>& passable = *passable_ptr;

    using Entry = std::pair<uint32_t, uint32_t>;
    const auto cmp = std::greater<Entry>{}; // min-heap on (distance, tile index)

    for (Vec2i world_goal : goals) {
        if (!in_bounds(world_goal)) continue;
        const Vec2i g = to_frame(world_goal);
        size_t gi = index(g);
        if (is_goal_[gi]) continue;
        is_goal_[gi] = 1;
        dist_[gi] = 0;
        heap_.emplace_back(0u, static_cast<uint32_t>(gi));
        std::push_heap(heap_.begin(), heap_.end(), cmp);
    }

    auto is_passable = [&](Vec2i p) {
        return in_bounds(p) && passable[index(p)] != 0;
    };

    // A step from `from` along kOffsets[d] is legal if the destination is passable
    // (or a goal) and, for diagonals, neither orthogonal corner tile is blocked.
    auto step_allowed = [&](Vec2i from, uint8_t d, bool dest_may_be_goal) {
        Vec2i off = kOffsets[d];
        Vec2i to = from + off;
        if (!in_bounds(to)) return false;
        bool dest_ok = passable[index(to)] != 0 || (dest_may_be_goal && is_goal_[index(to)] != 0);
        if (!dest_ok) return false;
        if (off.x != 0 && off.y != 0) {
            if (!is_passable(Vec2i{from.x + off.x, from.y}) || !is_passable(Vec2i{from.x, from.y + off.y})) {
                return false;
            }
        }
        return true;
    };

    // Dijkstra wave from the goals
    while (!heap_.empty()) {
        std::pop_heap(heap_.begin(), heap_.end(), cmp);
        auto [d, ui] = heap_.back();
        heap_.pop_back();
        if (d != dist_[ui]) continue; // stale entry

        Vec2i u{static_cast<int32_t>(ui % width_), static_cast<int32_t>(ui / width_)};
        for (uint8_t k = 0; k < 8; ++k) {
            // Expansion only enters passable tiles; the reverse move (v -> u) is what
            // units take, so check legality from v's perspective toward u.
            Vec2i v = u + kOffsets[k];
            if (!is_passable(v)) continue;
            uint8_t back = static_cast<uint8_t>((k + 4) % 8);
            if (!step_allowed(v, back, true)) continue;

            uint32_t cost = (kOffsets[k].x != 0 && kOffsets[k].y != 0) ? kCostDiagonal : kCostStraight;
            uint32_t nd = d + cost;
            size_t vi = index(v);
            if (nd < dist_[vi]) {
                dist_[vi] = nd;
                heap_.emplace_back(nd, static_cast<uint32_t>(vi));
                std::push_heap(heap_.begin(), heap_.end(), cmp);
            }
        }
    }

    // Direction field: each reachable non-goal tile points to its lowest-cost legal neighbour.
    for (int32_t y = 0; y < static_cast<int32_t>(height_); ++y) {
        for (int32_t x = 0; x < static_cast<int32_t>(width_); ++x) {
            Vec2i p{x, y};
            size_t pi = index(p);
            if (is_goal_[pi] || dist_[pi] == kUnreachable) continue;

            uint32_t best = dist_[pi];
            uint8_t best_dir = kNoDir;
            for (uint8_t k = 0; k < 8; ++k) {
                if (!step_allowed(p, k, true)) continue;
                uint32_t nd = dist_[index(p + kOffsets[k])];
                if (nd < best) {
                    best = nd;
                    best_dir = k;
                }
            }
            dir_[pi] = best_dir;
        }
    }
}

} // namespace slop
