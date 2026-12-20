#pragma once

#include "qwen4.h"
#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

// A bounded NVMe queue shared by both TP ranks. Each file block is read
// once. It remains owned by one upload worker until both streams have
// consumed their stripes. No Engram table or auxiliary MTP shard enters
// this queue. Workers never depend on the lifetimes of CUDA contexts.
struct bs_q4_reader {
    static constexpr size_t Block = 16 << 20, Tail = 128 << 10;
    static constexpr int Capacity = 96, Workers = 12;
    struct Batch {
        // A block extends through the last complete row that starts in
        // it. The next block resumes at the first unconsumed row.
        std::vector<Q4Tensor> rank[2];
    };
    struct Task {
        int fd;
        size_t start, needed;
    };
    struct Slot {
        unsigned char *bytes{};
        size_t job{};
        bool valid{};
        ~Slot() { free(bytes); }
    };
    std::array<Slot, Capacity> slots;
    std::array<size_t, 13> sizes{}, first{};
    std::vector<Task> tasks;
    std::vector<Batch> batches;
    Batch mapped;
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<Slot *> available, ready;
    std::vector<std::thread> threads;
    size_t next{}, remaining{};
    bool stop{};

    ~bs_q4_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        for (auto &t : threads)
            t.join();
    }
    static bool warm(const Q4File &f) {
        // Avoid bypassing an existing warm mapping. Sampling with mincore
        // neither faults in pages nor changes their cache policy.
        constexpr size_t span = 1 << 20;
        if (f.bytes < 2 * span)
            return false;
        auto p = mmap(nullptr, span, PROT_READ, MAP_PRIVATE, f.fd, (f.bytes / 2) & ~(span - 1));
        if (p == MAP_FAILED)
            return false;
        unsigned char present[span / 4096]{};
        bool cached = mincore(p, span, present) == 0;
        munmap(p, span);
        for (auto page : present)
            cached &= (page & 1) != 0;
        return cached;
    }
    bool start(const Q4File *files, size_t count) {
        if (!count || warm(files[0]))
            return false;
        for (size_t i = 0; i < count; i++) {
            const auto &f = files[i];
            if (f.shard <= 0 || f.shard >= int(sizes.size()) || sizes[f.shard] || !f.bytes ||
                f.bytes > (size_t(6) << 30))
                return false;
            sizes[f.shard] = f.bytes;
            first[f.shard] = tasks.size();
            for (size_t at = 0; at < f.bytes; at += Block)
                tasks.push_back({f.fd, at, std::min(Block + Tail, f.bytes - at)});
        }
        remaining = tasks.size();
        batches.resize(remaining);
        available.reserve(Capacity);
        ready.reserve(Capacity);
        for (auto &slot : slots)
            available.push_back(&slot);
        for (int i = 0; i < Workers; i++)
            threads.emplace_back([this] { produce(); });
        return true;
    }
    void produce() {
        for (;;) {
            Slot *slot;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stop || !available.empty() || next == tasks.size(); });
                if (stop || next == tasks.size())
                    return;
                slot = available.back();
                available.pop_back();
                slot->job = next++;
            }
            const auto &task = tasks[slot->job];
            if (!slot->bytes)
                slot->bytes = static_cast<unsigned char *>(std::aligned_alloc(4096, Block + Tail));
            ssize_t n = -1;
            if (slot->bytes) {
                do {
                    n = pread(task.fd, slot->bytes, Block + Tail, task.start);
                } while (n < 0 && errno == EINTR);
            }
            // An unsupported direct read or short read falls back to the
            // validated file-backed slices for the entire affected block.
            slot->valid = n >= 0 && size_t(n) >= task.needed;
            {
                std::lock_guard<std::mutex> lock(mutex);
                ready.push_back(slot);
            }
            cv.notify_all();
        }
    }
    Slot *acquire() {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return !remaining || !ready.empty(); });
        if (!remaining)
            return nullptr;
        --remaining;
        auto *slot = ready.back();
        ready.pop_back();
        return slot;
    }
    void release(Slot *slot) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            available.push_back(slot);
        }
        cv.notify_all();
    }
    // Matrix layout and scale offsets always come from the checked manifest.
    // Resolve column splits here, because each half can start in a different
    // file block. Row splits still share a common source and FP8 scale.
    bool partition(const Q4Tensor *ts, size_t count) {
        for (size_t i = 0; i < count; i++) {
            const auto &t = ts[i];
            const size_t stride = t.bytes / t.rows, source_stride = stride * (t.split == 2 ? 2 : 1);
            if (t.shard < 0 || t.shard >= int(sizes.size()))
                return false;
            if (!sizes[t.shard] || source_stride > Tail) {
                for (auto &rank : mapped.rank)
                    rank.push_back(t);
                continue;
            }
            const size_t size = sizes[t.shard], bytes = t.bytes * (t.split ? 2 : 1);
            if (t.file_offset > size || bytes > size - t.file_offset)
                return false;
            for (int r = 0; r < 2; r++) {
                size_t skip = t.split == 1 ? r * t.bytes : 0;
                for (int row = 0; row < t.rows;) {
                    const size_t src = skip + row * source_stride, offset = t.file_offset + src;
                    auto part = t;
                    part.rows =
                        std::min(size_t(t.rows - row),
                                 (Block - offset % Block + source_stride - 1) / source_stride);
                    part.bytes = part.rows * stride;
                    part.file_offset = offset % Block;
                    part.src = static_cast<const unsigned char *>(t.src) + src;
                    if (part.split == 1)
                        part.split = 0;
                    part.offset += row * stride / (t.scale != SIZE_MAX ? 2 : 1);
                    if (t.scale != SIZE_MAX)
                        part.scale += size_t(row) * sizeof(float);
                    batches[first[t.shard] + offset / Block].rank[r].push_back(part);
                    row += part.rows;
                }
            }
        }
        return true;
    }
};
