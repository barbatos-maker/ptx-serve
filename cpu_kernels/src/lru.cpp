#include "ptx_cpu_kernels.h"

#include <algorithm>
#include <array>
#include <bit>
#include <mutex>
#include <vector>

namespace {

constexpr unsigned layers = 41; // trunk plus optional draft layer
constexpr unsigned keys = layers * BS_CPU_EXPERTS;
constexpr unsigned leases = 128;
constexpr unsigned none = UINT32_MAX;

unsigned index(bs_expert_key k) {
    return k.layer_id * BS_CPU_EXPERTS + k.expert_id;
}
bool valid(bs_expert_key k) {
    return k.layer_id < layers && k.expert_id < BS_CPU_EXPERTS;
}

struct Entry {
    unsigned slot = none;
    uint64_t step = 0, history = 0, batch = 0;

    unsigned touch(uint64_t now) {
        const auto delta = now - step;
        history = (delta >= 64 ? 0 : history << delta) | 1;
        step = now;
        return std::popcount(history);
    }
};

struct Slot {
    unsigned key, prev, next, refs;
    uint64_t generation;
    bool loading;

    bs_expert_slot describe(unsigned id) const {
        return {{key / BS_CPU_EXPERTS, key % BS_CPU_EXPERTS}, {{0, id}, {1, id}}, generation};
    }
};

struct Lease {
    uint64_t tag;
    unsigned count;
    unsigned slots[BS_CPU_ROUTES];
};

struct Candidate {
    unsigned key, frequency;
    bool operator<(Candidate b) const {
        return frequency == b.frequency ? key < b.key : frequency > b.frequency;
    }
};

// At most eight transfers per step. Retain only those eight, in priority
// order, even when planning all 16 layers together.
struct Candidates {
    Candidate best[BS_CPU_BATCH];
    unsigned size = 0;

    void add(Candidate item) {
        unsigned i = size;
        while (i && item < best[i-1]) {
            if (i < BS_CPU_BATCH) best[i] = best[i-1];
            --i;
        }
        if (i < BS_CPU_BATCH) {
            best[i] = item;
            if (size < BS_CPU_BATCH) ++size;
        }
    }
};
} // namespace

struct bs_expert_lru {
    std::mutex mutex;
    std::array<Entry, keys> map;
    std::vector<Slot> slots;
    std::array<Lease, leases> readers;
    std::array<unsigned, leases> unused;
    unsigned available;
    unsigned free_head, oldest, newest;
    uint64_t serial = 0, step;
    unsigned issued;
    Candidates pending;
    bs_expert_lru_stats_t stats;

    explicit bs_expert_lru(unsigned capacity) : slots(capacity) { reset(); }

    void reset() {
        // Never rewind serial. Delayed completions cannot match new work.
        step = issued = pending.size = 0;
        stats = {};
        stats.capacity = slots.size();
        map.fill({});
        oldest = newest = none;
        free_head = none;
        for (unsigned i = stats.capacity; i-- > 0;) {
            slots[i] = {};
            slots[i].next = free_head;
            free_head = i;
        }
        available = leases;
        for (unsigned i = 0; i < leases; ++i) {
            readers[i].tag = 0;
            unused[i] = i;
        }
    }

    // Only ready slots with zero outstanding reader events are linked.
    // Pinned and loading slots therefore never cost an eviction scan.
    void unlink(unsigned i) {
        const auto &s = slots[i];
        if (s.prev == none) oldest = s.next;
        else slots[s.prev].next = s.next;
        if (s.next == none) newest = s.prev;
        else slots[s.next].prev = s.prev;
    }

    void append(unsigned i) {
        auto &s = slots[i];
        s.prev = newest;
        s.next = none;
        if (newest != none) slots[newest].next = i;
        else oldest = i;
        newest = i;
    }

    unsigned reserve(unsigned key) {
        unsigned i = free_head;
        if (i != none) free_head = slots[i].next;
        else {
            i = oldest;
            if (i == none) return none;
            unlink(i);
            map[slots[i].key].slot = none;
            ++stats.evictions;
            --stats.ready;
        }
        map[key].slot = i;
        slots[i] = {key, none, none, 0, ++serial, true};
        ++stats.reservations;
        ++stats.loading;
        ++issued;
        return i;
    }

    void promote(const Candidates &candidates, unsigned limit, bs_expert_plan &out) {
        for (unsigned j = 0; j < candidates.size && issued < limit; ++j) {
            const unsigned key = candidates.best[j].key;
            if (map[key].slot != none) continue;
            const unsigned i = reserve(key);
            if (i == none) break;
            out.async_promote_candidates[out.promote_count++] = slots[i].describe(i);
        }
    }
};

extern "C" int32_t bs_expert_lru_create(uint64_t bytes, bs_expert_lru **out) {
    if (!out) return BS_CPU_INVALID;
    *out = nullptr;
    try {
        *out = new bs_expert_lru(std::min<uint64_t>(bytes / BS_CPU_PAIR_BYTES, keys));
        return BS_CPU_OK;
    } catch (...) { return BS_CPU_NOMEM; }
}

extern "C" void bs_expert_lru_destroy(bs_expert_lru *cache) { delete cache; }

extern "C" int32_t bs_expert_lru_lookup_and_plan(
        bs_expert_lru *c, uint64_t step, const bs_expert_key *requests, uint32_t count,
        uint32_t max_promotions, bs_expert_plan *out) {
    if (!c || !requests || !count || count > BS_CPU_ROUTES ||
        max_promotions > BS_CPU_BATCH || !out) return BS_CPU_INVALID;
    for (unsigned r = 0; r < count; ++r)
        if (!valid(requests[r])) return BS_CPU_INVALID;
    std::lock_guard lock(c->mutex);
    if (step < c->step) return BS_CPU_STALE;
    if (!c->available) {
        for (unsigned r = 0; r < count; ++r) {
            const auto id = c->map[index(requests[r])].slot;
            if (id != none && !c->slots[id].loading) return BS_CPU_BUSY;
        }
    }
    if (step != c->step) c->issued = c->pending.size = 0;
    c->step = step;
    const uint64_t batch = ++c->serial;
    out->lease = 0;
    out->hit_count = out->miss_count = out->promote_count = 0;
    Candidates candidates;
    Lease *lease = nullptr;

    // Pass one protects ALL hits before any reservation may evict a slot.
    for (unsigned r = 0; r < count; ++r) {
        const auto key = index(requests[r]);
        auto &entry = c->map[key];
        const auto id = entry.slot;
        const bool unique = entry.batch != batch;
        entry.batch = batch;
        const bool new_step = entry.step != step;
        const auto freq = entry.touch(step);
        if (id == none || c->slots[id].loading) {
            out->cpu_misses[out->miss_count++] = r;
            if (id == none && unique && freq >= 2) {
                if (max_promotions) candidates.add({key, freq});
                else if (new_step) c->pending.add({key, freq});
            }
            continue;
        }
        auto &s = c->slots[id];
        if (unique) {
            if (!lease) {
                const unsigned idx = c->unused[--c->available];
                lease = &c->readers[idx];
                lease->count = 0;
                out->lease = lease->tag = batch * leases + idx;
            }
            lease->slots[lease->count++] = id;
            if (!s.refs++) {
                c->unlink(id);
                ++c->stats.pinned;
            }
        }
        out->gpu_hits[out->hit_count++] = {r, s.describe(id)};
    }
    c->stats.hits += out->hit_count;
    c->stats.misses += out->miss_count;
    c->promote(candidates, max_promotions, *out);
    return BS_CPU_OK;
}

extern "C" int32_t bs_expert_lru_plan_promotions(
        bs_expert_lru *c, uint64_t step, uint32_t limit, bs_expert_plan *out) {
    if (!c || !out || limit > BS_CPU_BATCH) return BS_CPU_INVALID;
    std::lock_guard lock(c->mutex);
    if (step != c->step) return BS_CPU_STALE;
    out->lease = 0;
    out->hit_count = out->miss_count = out->promote_count = 0;
    c->promote(c->pending, limit, *out);
    c->pending.size = 0;
    return BS_CPU_OK;
}

extern "C" int32_t bs_expert_lru_commit_evict(bs_expert_lru *c, const bs_expert_slot *slot,
                                               uint32_t mask) {
    if (!c || !slot || mask > 3 || !valid(slot->key) || slot->rank[0].gpu_rank != 0 ||
        slot->rank[1].gpu_rank != 1 || slot->rank[0].slot_idx != slot->rank[1].slot_idx)
        return BS_CPU_INVALID;
    const auto id = slot->rank[0].slot_idx;
    std::lock_guard lock(c->mutex);
    if (id >= c->stats.capacity) return BS_CPU_INVALID;
    auto &s = c->slots[id];
    if (!s.loading || slot->generation != s.generation || index(slot->key) != s.key)
        return BS_CPU_STALE;
    s.loading = false;
    --c->stats.loading;
    if (mask == 3) {
        ++c->stats.promotions;
        ++c->stats.ready;
        c->append(id);
    } else {
        c->map[s.key].slot = none;
        s.next = c->free_head;
        c->free_head = id;
        ++c->stats.cancellations;
    }
    return BS_CPU_OK;
}

extern "C" int32_t bs_expert_lru_release(bs_expert_lru *c, uint64_t tag) {
    if (!c) return BS_CPU_INVALID;
    if (!tag) return BS_CPU_OK;
    std::lock_guard lock(c->mutex);
    const unsigned idx = tag % leases;
    auto &reader = c->readers[idx];
    if (reader.tag != tag) return BS_CPU_STALE;
    for (unsigned j = 0; j < reader.count; ++j) {
        unsigned i = reader.slots[j];
        if (!--c->slots[i].refs) {
            --c->stats.pinned;
            c->append(i);
        }
    }
    reader.tag = 0;
    c->unused[c->available++] = idx;
    return BS_CPU_OK;
}

extern "C" int32_t bs_expert_lru_stats(bs_expert_lru *c, bs_expert_lru_stats_t *out) {
    if (!c || !out) return BS_CPU_INVALID;
    std::lock_guard lock(c->mutex);
    *out = c->stats;
    return BS_CPU_OK;
}

extern "C" int32_t bs_expert_lru_reset(bs_expert_lru *c) {
    if (!c) return BS_CPU_INVALID;
    std::lock_guard lock(c->mutex);
    c->reset();
    return BS_CPU_OK;
}
