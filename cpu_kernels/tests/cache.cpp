#include "ptx_cpu_kernels.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <thread>

namespace {
using Cache = std::unique_ptr<bs_expert_lru, decltype(&bs_expert_lru_destroy)>;

Cache create(uint64_t bytes) {
    bs_expert_lru *c = nullptr;
    assert(bs_expert_lru_create(bytes, &c) == BS_CPU_OK);
    return Cache(c, bs_expert_lru_destroy);
}

bs_expert_lru_stats_t stats(const Cache &cache) {
    bs_expert_lru_stats_t s;
    assert(!bs_expert_lru_stats(cache.get(), &s));
    assert(s.pinned <= s.ready && s.ready+s.loading <= s.capacity);
    assert(s.ready + s.evictions == s.promotions);
    assert(s.loading + s.promotions + s.cancellations == s.reservations);
    return s;
}

bs_expert_plan plan(const Cache &c, uint64_t step, const bs_expert_key *req,
                    unsigned count, unsigned limit) {
    bs_expert_plan p{};
    assert(!bs_expert_lru_lookup_and_plan(c.get(), step, req, count, limit, &p));
    assert(p.hit_count + p.miss_count == count && p.promote_count <= limit);
    assert(bool(p.lease) == bool(p.hit_count));
    bool seen[BS_CPU_ROUTES]{};
    for (unsigned j = 0; j < p.hit_count; ++j) {
        auto &h = p.gpu_hits[j];
        unsigned i = h.request_index;
        assert(i < count && !seen[i]);
        seen[i] = true;
        assert(req[i].layer_id == h.slot.key.layer_id && req[i].expert_id == h.slot.key.expert_id);
        assert(h.slot.rank[0].slot_idx == h.slot.rank[1].slot_idx);
        assert(h.slot.rank[0].gpu_rank == 0 && h.slot.rank[1].gpu_rank == 1);
    }
    for (unsigned j = 0; j < p.miss_count; ++j) {
        unsigned i = p.cpu_misses[j];
        assert(i < count && !seen[i]);
        seen[i] = true;
    }
    return p;
}

void finish(const Cache &c, const bs_expert_plan &p) {
    for (unsigned i = 0; i < p.promote_count; ++i)
        assert(!bs_expert_lru_commit_evict(c.get(), &p.async_promote_candidates[i], 3));
    assert(!bs_expert_lru_release(c.get(), p.lease));
}

void lifecycle() {
    const bs_expert_key keys[] = {{3,0},{3,1},{3,2},{3,3}};
    auto disabled = create(BS_CPU_PAIR_BYTES-1);
    assert(!stats(disabled).capacity);
    for (int i = 0; i < 3; ++i) {
        auto p = plan(disabled, i, keys, 4, 4);
        assert(p.miss_count == 4 && !p.promote_count);
    }
    auto c = create(2*BS_CPU_PAIR_BYTES+31);
    assert(stats(c).capacity == 2);
    assert(!plan(c, 1, keys, 4, 4).promote_count);
    auto initial = plan(c, 2, keys, 4, 4);
    assert(initial.miss_count == 4 && initial.promote_count == 2);
    auto &old = initial.async_promote_candidates[0];
    assert(old.key.expert_id == 0 && initial.async_promote_candidates[1].key.expert_id == 1);
    auto pending = plan(c, 3, keys, 4, 4);
    assert(!pending.hit_count && !pending.promote_count && stats(c).loading == 2);
    finish(c, initial);
    assert(bs_expert_lru_commit_evict(c.get(), &old, 3) == BS_CPU_STALE);

    // Touch 0, so 1 must go first. A subsequent reader can hold 0 even
    // if another caller tries to promote multiple candidates in front of it.
    finish(c, plan(c, 4, keys, 1, 1));
    auto evict = plan(c, 5, keys+2, 1, 1);
    assert(evict.promote_count == 1 && stats(c).evictions == 1);
    assert(evict.async_promote_candidates[0].rank[0].slot_idx != old.rank[0].slot_idx);
    finish(c, evict);
    const bs_expert_key mixed[] = {keys[1], keys[3], keys[0], keys[0], keys[2]};
    auto pinned = plan(c, 6, mixed, 5, 4);
    assert(pinned.hit_count == 3 && pinned.miss_count == 2 && !pinned.promote_count);
    assert(stats(c).pinned == 2);
    auto nested = plan(c, 6, keys, 1, 1);
    assert(nested.hit_count == 1 && nested.lease != pinned.lease);
    finish(c, pinned);
    assert(stats(c).pinned == 1 && bs_expert_lru_release(c.get(), pinned.lease) == BS_CPU_STALE);
    auto failure = plan(c, 7, keys+3, 1, 1);
    assert(failure.promote_count == 1);
    const auto &f = failure.async_promote_candidates[0];
    assert(f.rank[0].slot_idx != old.rank[0].slot_idx);
    assert(!bs_expert_lru_commit_evict(c.get(), &f, 1)); // rank 1 failed
    assert(stats(c).ready == 1 && stats(c).cancellations == 1);
    auto late = plan(c, 8, keys+3, 1, 1);
    assert(late.miss_count == 1 && late.promote_count == 1);
    bs_expert_plan scratch{};
    assert(bs_expert_lru_lookup_and_plan(c.get(), 2, keys, 1, 1, &scratch) == BS_CPU_STALE);
    assert(!bs_expert_lru_reset(c.get()));
    assert(!stats(c).reservations && !stats(c).pinned && !stats(c).hits && !stats(c).misses);
    assert(!plan(c, 0, keys+3, 1, 1).promote_count);
    auto wake = plan(c, 1, keys+3, 1, 1);
    assert(wake.promote_count == 1);
    assert(bs_expert_lru_commit_evict(c.get(), &late.async_promote_candidates[0], 3) == BS_CPU_STALE);
    assert(bs_expert_lru_release(c.get(), nested.lease) == BS_CPU_STALE);
    finish(c, wake);
    assert(!bs_expert_lru_reset(c.get()));
    assert(!plan(c, 1, keys, 1, 1).promote_count);
    assert(!plan(c, 65, keys, 1, 1).promote_count); // 64-step expiry
    assert(plan(c, 128, keys, 1, 1).promote_count == 1);
    assert(!bs_expert_lru_reset(c.get()));
    // Higher frequency in a later layer wins a global step budget of 1.
    bs_expert_key later{29,0};
    plan(c, 1, &later, 1, 0);
    plan(c, 2, &later, 1, 0);
    plan(c, 2, keys, 2, 0);
    plan(c, 3, keys, 2, 0);
    plan(c, 3, &later, 1, 0);
    assert(!bs_expert_lru_plan_promotions(c.get(), 3, 1, &scratch));
    assert(scratch.promote_count == 1 && scratch.async_promote_candidates[0].key.layer_id == 29);
    finish(c, scratch);
    assert(!plan(c, 3, keys, 1, 1).promote_count);
    std::puts("LRU capacity, order, duplicate keys, pins, partial failure, stale events, reset PASS");
}

void concurrent() {
    auto c = create(8*BS_CPU_PAIR_BYTES);
    bs_expert_key keys[8];
    for (unsigned i = 0; i < 8; ++i) keys[i] = {4,i};
    plan(c, 1, keys, 8, 8);
    auto p = plan(c, 2, keys, 8, 8);
    assert(p.promote_count == 8);
    std::thread threads[8];
    for (unsigned i = 0; i < 8; ++i)
        threads[i] = std::thread([&,i] {
            assert(!bs_expert_lru_commit_evict(c.get(), &p.async_promote_candidates[i], 3));
        });
    for (auto &t : threads) t.join();
    std::array<uint64_t, 128> tags;
    for (auto &tag : tags) tag = plan(c, 3, keys, 8, 0).lease;
    assert(bs_expert_lru_lookup_and_plan(c.get(), 3, keys, 8, 0, &p) == BS_CPU_BUSY);
    for (auto tag : tags) assert(!bs_expert_lru_release(c.get(), tag));
    for (auto &t : threads) t = std::thread([&] {
        for (unsigned j = 0; j < 4000; ++j) {
            auto batch = plan(c, 4, keys, 8, 8);
            assert(batch.hit_count == 8 && stats(c).pinned == 8);
            finish(c, batch);
        }
    });
    for (auto &t : threads) t.join();
    auto s = stats(c);
    assert(!s.pinned && s.hits == (4000*8+128)*8);
    std::printf("LRU concurrent readers=8 hits=%lu pinned=%u PASS\n", s.hits, s.pinned);
}

void zipf() {
    auto c = create(3ull << 30);
    assert(stats(c).capacity == 963);
    std::mt19937 rng(211);
    std::array<double, 512> weights;
    for (unsigned i = 0; i < weights.size(); ++i) weights[i] = std::pow(i+1., -1.1);
    std::discrete_distribution<unsigned> pick(weights.begin(), weights.end());
    constexpr unsigned layers[] = {3,4,5,7,8,9,10,12,13,22,23,24,25,27,28,29};
    uint64_t hits = 0;
    for (unsigned step = 0; step < 10000; ++step) {
        for (auto layer : layers) {
            bs_expert_key keys[10];
            bool chosen[512]{};
            for (auto &key : keys) {
                unsigned id;
                do { id = pick(rng); } while (chosen[id]);
                chosen[id] = true;
                key = {layer, id};
            }
            auto p = plan(c, step, keys, 10, 0);
            if (step >= 2000) hits += p.hit_count;
            finish(c, p);
        }
        bs_expert_plan promote{};
        assert(!bs_expert_lru_plan_promotions(c.get(), step, 1, &promote));
        assert(promote.promote_count <= 1);
        finish(c, promote);
        stats(c);
    }
    auto s = stats(c);
    const double rate = hits / (8000.*160);
    std::printf("LRU Zipf(1.1) slots=%u hits=%lu misses=%lu evictions=%lu "
                "after 2000 warmup steps %.3f%%\n", s.capacity, s.hits, s.misses, s.evictions, 100*rate);
    assert(s.hits+s.misses == 1600000 && s.ready == 963 && s.evictions > 0);
    assert(rate > .50 && rate < .90);
    assert(!bs_expert_lru_reset(c.get()) && !stats(c).ready);
}
} // namespace

int main() {
    lifecycle();
    concurrent();
    zipf();
}
