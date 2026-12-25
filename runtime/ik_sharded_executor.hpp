#pragma once

// ============================================================================
// incremental-kernel - Generic C++17 Multi-Thread Key-Sharded Executor
//
// External header-only wrapper around ANY AOT-generated single-thread kernel.
// Zero changes and zero overhead (no atomics, no locks, no dynamic scheduling)
// on the single-thread Planner / Codegen / Runtime hot path.
//
// Architecture:
//   Single Dispatcher -> W lock-free SPSC in_queues -> W pinned std::thread
//   Workers (each owning its disjoint dense Key subset via first-touch) ->
//   W lock-free SPSC out_queues (consumed by Dispatcher) OR WorkerDirectCallback.
//
// Sharding invariant:
//   worker_id = global_key % W
//   local_key = global_key / W
//   sum_w(local_num_keys(w)) == num_keys  (no full-state duplication)
//
// Deadlock-freedom invariant:
//   - Dispatcher continuously drains all out_queues during submit backpressure,
//     poll_results(), and drain().
//   - Under GlobalOrdered mode, Dispatcher reserves bounded reorder credit
//     (`next_read_seq - next_emit_read_seq < reorder_capacity`) BEFORE pushing a
//     read_after event, guaranteeing every popped result always has a dedicated
//     slot in `reorder_buf_[read_seq & mask]` without ever stalling out_queue
//     consumption.
// ============================================================================

#include "ik_affinity.hpp"
#include "ik_memory.hpp"
#include "ik_spsc.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ik::runtime {

enum class ResultDeliveryMode : uint8_t {
    // Per-key order strictly preserved; results across different keys delivered
    // asynchronously via Dispatcher polling out_queues (default).
    PerKeyAsync = 0,
    // Results delivered in strict global submission read_seq order via bounded
    // credit-controlled reorder buffer on the Dispatcher thread.
    // Note: guarantees global result emission order, NOT cross-key snapshot sync.
    GlobalOrdered = 1,
    // Low-overhead direct callback invoked on the owning Worker thread.
    // Contract: callback must be thread-safe across different workers, non-reentrant,
    // must not block on the Dispatcher, and should not mutate executor state.
    WorkerDirectCallback = 2,
};

enum class BatchingPolicy : uint8_t {
    // Every event is published to the target SPSC immediately (zero intra-batch wait).
    Immediate = 0,
    // Batch only events already present in the current submit_batch() call;
    // never waits for future events. Flushes every staged chunk <= submit_batch_limit
    // and flushes all remaining events before submit_batch() returns.
    Opportunistic = 1,
    // Alias using explicit user-configured submit_batch_limit (e.g., 4/8/16/32/64).
    Configurable = 2,
};

struct ShardedExecutorConfig {
    std::size_t num_keys = 1;
    std::size_t num_workers = 1;
    std::size_t in_queue_capacity = 4096;
    std::size_t out_queue_capacity = 4096;
    std::size_t worker_batch_size = 32;
    std::size_t reorder_capacity = 4096;
    ResultDeliveryMode delivery_mode = ResultDeliveryMode::PerKeyAsync;
    BatchingPolicy batching_policy = BatchingPolicy::Opportunistic;
    std::size_t submit_batch_limit = 32;
    WaitStrategy wait_strategy = WaitStrategy::BusySpin;
    PagePolicy page_policy = PagePolicy::Default;
    std::size_t mmap_threshold_bytes = 2u * 1024u * 1024u;
    int dispatcher_cpu = -1;
    std::vector<int> worker_cpus;  // empty or size == num_workers; -1 = unpinned
    bool enable_timestamps = false;
};

struct WorkerStats {
    std::size_t worker_id = 0;
    int configured_cpu = -1;
    bool pinned_ok = false;
    std::size_t local_num_keys = 0;
    std::size_t local_state_bytes = 0;
    uint64_t processed_events = 0;
    uint64_t produced_results = 0;
    uint64_t out_backpressure_spins = 0;
    uint64_t compute_ns = 0;
};

struct ExecutorStats {
    uint64_t submitted_events = 0;
    uint64_t submitted_reads = 0;
    uint64_t emitted_results = 0;
    uint64_t in_backpressure_spins = 0;
    uint64_t reorder_credit_waits = 0;
    std::size_t max_reorder_occupancy = 0;
    bool dispatcher_pinned_ok = false;
    std::vector<WorkerStats> workers;
};

inline uint64_t steady_now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

template <typename KernelT, std::size_t PrefetchDist = 0>
class KeyShardedExecutor {
public:
    using BatchEvent = typename KernelT::BatchEvent;
    static constexpr std::size_t kNumOutputs = KernelT::kNumOutputs;

    struct ResultRecord {
        uint64_t seq = 0;              // Global monotonic event sequence number
        uint64_t read_seq = 0;         // Global monotonic read-checkpoint sequence number
        uint32_t global_key = 0;       // Original global key ID
        uint32_t worker_id = 0;        // Owning worker ID
        uint64_t scheduled_ts_ns = 0;  // Optional open-loop scheduled arrival timestamp
        uint64_t enqueue_ts_ns = 0;    // Dispatcher accept timestamp (if enabled)
        uint64_t publish_ts_ns = 0;    // Actual SPSC publish timestamp (captures intra-batch wait)
        uint64_t dequeue_ts_ns = 0;    // Worker dequeue timestamp (if enabled)
        uint64_t done_ts_ns = 0;       // Worker completion timestamp (if enabled)
        std::array<double, kNumOutputs> outputs{};
    };

    using ResultCallback = std::function<void(const ResultRecord&)>;

    static constexpr std::size_t local_key_count(
        std::size_t num_keys, std::size_t num_workers, std::size_t worker_id) noexcept {
        return (num_keys > worker_id) ? ((num_keys - 1u - worker_id) / num_workers + 1u) : 0u;
    }

    explicit KeyShardedExecutor(ShardedExecutorConfig cfg, ResultCallback on_result = {})
        : cfg_(std::move(cfg)), on_result_(std::move(on_result)) {
        if (cfg_.num_keys == 0) {
            throw std::invalid_argument("ShardedExecutorConfig::num_keys must be >= 1");
        }
        if (cfg_.num_workers == 0) {
            throw std::invalid_argument("ShardedExecutorConfig::num_workers must be >= 1");
        }
        if (cfg_.worker_batch_size == 0) {
            throw std::invalid_argument("ShardedExecutorConfig::worker_batch_size must be >= 1");
        }
        if (!cfg_.worker_cpus.empty() && cfg_.worker_cpus.size() != cfg_.num_workers) {
            throw std::invalid_argument("worker_cpus must be empty or have size == num_workers");
        }
        // Round reorder_capacity to power of two for O(1) slot indexing
        std::size_t rcap = 1;
        while (rcap < std::max<std::size_t>(1, cfg_.reorder_capacity)) {
            rcap <<= 1;
        }
        reorder_cap_ = rcap;
        reorder_mask_ = rcap - 1;
    }

    ~KeyShardedExecutor() noexcept {
        try {
            force_abort_and_join_();
        } catch (...) {
        }
    }

    KeyShardedExecutor(const KeyShardedExecutor&) = delete;
    KeyShardedExecutor& operator=(const KeyShardedExecutor&) = delete;

    void set_result_callback(ResultCallback cb) {
        if (running_) {
            throw std::logic_error("Cannot change result callback while executor is running");
        }
        on_result_ = std::move(cb);
    }

    bool is_running() const noexcept { return running_; }

    // Starts all Worker threads, pins them, and constructs disjoint local Kernels
    // on each Worker thread (first-touch). Supports clean restart after stop().
    void start() {
        if (running_) {
            throw std::logic_error("KeyShardedExecutor is already running");
        }
        reset_runtime_state_();

        if (cfg_.dispatcher_cpu >= 0) {
            dispatcher_pinned_ok_ = pin_current_thread_to_cpu(cfg_.dispatcher_cpu);
        } else {
            dispatcher_pinned_ok_ = false;
        }

        const std::size_t W = cfg_.num_workers;
        workers_.clear();
        workers_.reserve(W);
        for (std::size_t w = 0; w < W; ++w) {
            auto ctx = std::make_unique<WorkerContext>();
            ctx->worker_id = w;
            ctx->configured_cpu = cfg_.worker_cpus.empty() ? -1 : cfg_.worker_cpus[w];
            ctx->local_num_keys = local_key_count(cfg_.num_keys, W, w);
            ctx->in_q = std::make_unique<SpscRing<ShardedItem>>(cfg_.in_queue_capacity);
            if (cfg_.delivery_mode != ResultDeliveryMode::WorkerDirectCallback) {
                ctx->out_q = std::make_unique<SpscRing<ResultRecord>>(cfg_.out_queue_capacity);
            }
            workers_.push_back(std::move(ctx));
        }

        if (cfg_.delivery_mode == ResultDeliveryMode::GlobalOrdered) {
            reorder_buf_.assign(reorder_cap_, ReorderSlot{});
        } else {
            reorder_buf_.clear();
        }

        submitted_to_worker_.assign(W, 0);
        ready_count_ = 0;
        init_failed_ = false;
        fatal_error_.store(false, std::memory_order_relaxed);
        stop_requested_.store(false, std::memory_order_relaxed);
        abort_requested_.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(err_mu_);
            first_error_ = nullptr;
        }

        try {
            for (std::size_t w = 0; w < W; ++w) {
                WorkerContext* ctx = workers_[w].get();
                ctx->thread = std::thread([this, ctx]() { worker_main_(ctx); });
            }
        } catch (...) {
            // Thread creation failed: abort and join any threads already launched.
            record_error_(std::current_exception());
            force_abort_and_join_();
            rethrow_if_error_();
        }

        // Wait until all workers finish first-touch initialization or report failure.
        {
            std::unique_lock<std::mutex> lk(init_mu_);
            init_cv_.wait(lk, [this, W]() { return ready_count_ == W; });
        }

        if (init_failed_ || fatal_error_.load(std::memory_order_acquire)) {
            force_abort_and_join_();
            rethrow_if_error_();
        }
        running_ = true;
    }

    // Submit a single event from the Dispatcher thread (with optional open-loop scheduled_ts_ns).
    // Never silently drops events; applies backpressure while draining out_queues.
    void submit(const BatchEvent& ev, uint64_t scheduled_ts_ns = 0) {
        if (!running_) {
            throw std::logic_error("KeyShardedExecutor::submit called when not running");
        }
        rethrow_if_error_();
        if (ev.key_id >= cfg_.num_keys) {
            throw std::out_of_range("BatchEvent::key_id out of range [0, num_keys)");
        }

        const uint32_t gkey = ev.key_id;
        const std::size_t w = static_cast<std::size_t>(gkey) % cfg_.num_workers;
        const uint32_t lkey = static_cast<uint32_t>(static_cast<std::size_t>(gkey) / cfg_.num_workers);

        uint64_t rseq = 0;
        if (ev.read_after) {
            if (cfg_.delivery_mode == ResultDeliveryMode::GlobalOrdered) {
                // Reserve bounded reorder credit BEFORE pushing to input queue.
                uint32_t idle = 0;
                while ((next_read_seq_ - next_emit_read_seq_) >= reorder_cap_) {
                    ++reorder_credit_waits_;
                    poll_results();
                    rethrow_if_error_();
                    if ((next_read_seq_ - next_emit_read_seq_) >= reorder_cap_) {
                        wait_backoff(cfg_.wait_strategy, idle);
                    }
                }
            }
            rseq = next_read_seq_++;
            ++submitted_reads_;
        }

        const uint64_t now_ts = cfg_.enable_timestamps ? steady_now_ns() : 0;
        ShardedItem item{};
        item.seq = next_seq_++;
        item.read_seq = rseq;
        item.global_key = gkey;
        item.scheduled_ts_ns = scheduled_ts_ns;
        item.enqueue_ts_ns = now_ts;
        item.publish_ts_ns = now_ts;
        item.ev = ev;
        item.ev.key_id = lkey;

        auto& q = *workers_[w]->in_q;
        uint32_t idle = 0;
        while (!q.try_push(item)) {
            ++in_backpressure_spins_;
            if (cfg_.delivery_mode != ResultDeliveryMode::WorkerDirectCallback) {
                poll_results();
            }
            rethrow_if_error_();
            wait_backoff(cfg_.wait_strategy, idle);
        }
        ++submitted_events_;
        ++submitted_to_worker_[w];
    }

    // Submit an already-arrived batch of events (never waits for future events).
    // Honors cfg_.batching_policy:
    //   - Immediate: publishes every event immediately (zero intra-batch staging wait).
    //   - Opportunistic / Configurable: stages only events already present in `events[0..count)`
    //     up to `submit_batch_limit` per worker and flushes all before returning.
    void submit_batch(const BatchEvent* events, std::size_t count, const uint64_t* scheduled_ts = nullptr) {
        if (!events || count == 0) return;
        if (!running_) {
            throw std::logic_error("KeyShardedExecutor::submit_batch called when not running");
        }
        rethrow_if_error_();
        const std::size_t W = cfg_.num_workers;
        const std::size_t limit = std::max<std::size_t>(1, cfg_.submit_batch_limit);
        if (count == 1 ||
            cfg_.batching_policy == BatchingPolicy::Immediate ||
            limit == 1 ||
            cfg_.delivery_mode == ResultDeliveryMode::GlobalOrdered) {
            for (std::size_t i = 0; i < count; ++i) {
                submit(events[i], scheduled_ts ? scheduled_ts[i] : 0);
            }
            return;
        }

        if (stage_bufs_.size() != W) {
            stage_bufs_.resize(W);
        }
        for (auto& b : stage_bufs_) {
            if (b.capacity() < limit) b.reserve(limit);
            b.clear();
        }

        auto flush_worker = [&](std::size_t w) {
            auto& sb = stage_bufs_[w];
            if (sb.empty()) return;
            if (cfg_.enable_timestamps) {
                const uint64_t pub_ts = steady_now_ns();
                for (auto& it : sb) it.publish_ts_ns = pub_ts;
            }
            auto& q = *workers_[w]->in_q;
            std::size_t off = 0;
            uint32_t idle = 0;
            while (off < sb.size()) {
                std::size_t pushed = q.try_push_batch(sb.data() + off, sb.size() - off);
                if (pushed > 0) {
                    off += pushed;
                    idle = 0;
                } else {
                    ++in_backpressure_spins_;
                    if (cfg_.delivery_mode != ResultDeliveryMode::WorkerDirectCallback) {
                        poll_results();
                    }
                    rethrow_if_error_();
                    wait_backoff(cfg_.wait_strategy, idle);
                }
            }
            submitted_events_ += sb.size();
            submitted_to_worker_[w] += sb.size();
            sb.clear();
        };

        for (std::size_t i = 0; i < count; ++i) {
            const BatchEvent& ev = events[i];
            if (ev.key_id >= cfg_.num_keys) {
                throw std::out_of_range("BatchEvent::key_id out of range [0, num_keys)");
            }
            const uint32_t gkey = ev.key_id;
            const std::size_t w = static_cast<std::size_t>(gkey) % W;
            const uint32_t lkey = static_cast<uint32_t>(static_cast<std::size_t>(gkey) / W);

            uint64_t rseq = 0;
            if (ev.read_after) {
                rseq = next_read_seq_++;
                ++submitted_reads_;
            }
            ShardedItem item{};
            item.seq = next_seq_++;
            item.read_seq = rseq;
            item.global_key = gkey;
            item.scheduled_ts_ns = scheduled_ts ? scheduled_ts[i] : 0;
            item.enqueue_ts_ns = cfg_.enable_timestamps ? steady_now_ns() : 0;
            item.publish_ts_ns = item.enqueue_ts_ns;
            item.ev = ev;
            item.ev.key_id = lkey;

            stage_bufs_[w].push_back(item);
            if (stage_bufs_[w].size() == limit) {
                flush_worker(w);
            }
        }
        for (std::size_t w = 0; w < W; ++w) {
            flush_worker(w);
        }
        if (cfg_.delivery_mode != ResultDeliveryMode::WorkerDirectCallback) {
            poll_results();
        }
    }

    // Dispatcher-side non-blocking poll of all Worker output queues.
    // Returns number of result records delivered to user callback.
    std::size_t poll_results() {
        if (cfg_.delivery_mode == ResultDeliveryMode::WorkerDirectCallback) {
            return 0;
        }
        std::size_t delivered = 0;
        ResultRecord tmp[32];
        for (std::size_t w = 0; w < workers_.size(); ++w) {
            auto& oq = *workers_[w]->out_q;
            while (true) {
                const std::size_t n = oq.try_pop_batch(tmp, 32);
                if (n == 0) break;
                if (cfg_.delivery_mode == ResultDeliveryMode::PerKeyAsync) {
                    for (std::size_t i = 0; i < n; ++i) {
                        if (on_result_) {
                            on_result_(tmp[i]);
                        }
                        ++emitted_results_;
                        ++delivered;
                    }
                } else {
                    // GlobalOrdered: O(1) credit-guaranteed direct slot placement
                    for (std::size_t i = 0; i < n; ++i) {
                        const std::size_t slot_idx = static_cast<std::size_t>(tmp[i].read_seq) & reorder_mask_;
                        reorder_buf_[slot_idx].rec = tmp[i];
                        reorder_buf_[slot_idx].occupied = true;
                        ++reorder_occupancy_;
                        if (reorder_occupancy_ > max_reorder_occupancy_) {
                            max_reorder_occupancy_ = reorder_occupancy_;
                        }
                    }
                    delivered += flush_reorder_buffer_();
                }
            }
        }
        return delivered;
    }

    // Waits until ALL submitted events (including update-only events with zero
    // reads) have finished executing on their owning Workers AND all produced
    // results have been delivered.
    void drain() {
        if (!running_) return;
        uint32_t idle = 0;
        while (true) {
            if (cfg_.delivery_mode != ResultDeliveryMode::WorkerDirectCallback) {
                if (poll_results() > 0) {
                    idle = 0;
                }
            }
            rethrow_if_error_();

            bool all_events_done = true;
            for (std::size_t w = 0; w < workers_.size(); ++w) {
                if (workers_[w]->processed_events.load(std::memory_order_acquire) < submitted_to_worker_[w]) {
                    all_events_done = false;
                    break;
                }
            }
            bool all_results_done = true;
            if (cfg_.delivery_mode == ResultDeliveryMode::WorkerDirectCallback) {
                uint64_t total_prod = 0;
                for (std::size_t w = 0; w < workers_.size(); ++w) {
                    total_prod += workers_[w]->produced_results.load(std::memory_order_acquire);
                }
                all_results_done = (total_prod == submitted_reads_);
            } else {
                all_results_done = (emitted_results_ == submitted_reads_);
            }

            if (all_events_done && all_results_done) {
                break;
            }
            wait_backoff(cfg_.wait_strategy, idle);
        }
    }

    // Graceful shutdown: drains all accepted events and results, then joins Workers.
    // Safe to call multiple times.
    void stop() {
        if (!running_) return;
        std::exception_ptr drain_err = nullptr;
        try {
            drain();
        } catch (...) {
            drain_err = std::current_exception();
            abort_requested_.store(true, std::memory_order_release);
        }
        stop_requested_.store(true, std::memory_order_release);
        for (auto& ctx : workers_) {
            if (ctx && ctx->thread.joinable()) {
                ctx->thread.join();
            }
        }
        running_ = false;
        if (drain_err) {
            std::rethrow_exception(drain_err);
        }
        rethrow_if_error_();
    }

    ExecutorStats stats() const {
        ExecutorStats st{};
        st.submitted_events = submitted_events_;
        st.submitted_reads = submitted_reads_;
        st.emitted_results = (cfg_.delivery_mode == ResultDeliveryMode::WorkerDirectCallback)
            ? 0
            : emitted_results_;
        st.in_backpressure_spins = in_backpressure_spins_;
        st.reorder_credit_waits = reorder_credit_waits_;
        st.max_reorder_occupancy = max_reorder_occupancy_;
        st.dispatcher_pinned_ok = dispatcher_pinned_ok_;
        st.workers.reserve(workers_.size());
        for (const auto& ctx : workers_) {
            WorkerStats ws{};
            ws.worker_id = ctx->worker_id;
            ws.configured_cpu = ctx->configured_cpu;
            ws.pinned_ok = ctx->pinned_ok.load(std::memory_order_acquire);
            ws.local_num_keys = ctx->local_num_keys;
            ws.local_state_bytes = ctx->local_state_bytes.load(std::memory_order_acquire);
            ws.processed_events = ctx->processed_events.load(std::memory_order_acquire);
            ws.produced_results = ctx->produced_results.load(std::memory_order_acquire);
            ws.out_backpressure_spins = ctx->out_backpressure_spins.load(std::memory_order_acquire);
            ws.compute_ns = ctx->compute_ns.load(std::memory_order_acquire);
            if (cfg_.delivery_mode == ResultDeliveryMode::WorkerDirectCallback) {
                st.emitted_results += ws.produced_results;
            }
            st.workers.push_back(ws);
        }
        return st;
    }

private:
    struct ShardedItem {
        uint64_t seq = 0;
        uint64_t read_seq = 0;
        uint32_t global_key = 0;
        uint32_t pad = 0;
        uint64_t scheduled_ts_ns = 0;
        uint64_t enqueue_ts_ns = 0;
        uint64_t publish_ts_ns = 0;
        BatchEvent ev{};
    };

    struct ReorderSlot {
        ResultRecord rec{};
        bool occupied = false;
    };

    struct WorkerContext {
        std::size_t worker_id = 0;
        int configured_cpu = -1;
        std::size_t local_num_keys = 0;
        std::unique_ptr<SpscRing<ShardedItem>> in_q;
        std::unique_ptr<SpscRing<ResultRecord>> out_q;
        std::thread thread;

        alignas(kCacheLineBytes) std::atomic<uint64_t> processed_events{0};
        alignas(kCacheLineBytes) std::atomic<uint64_t> produced_results{0};
        std::atomic<uint64_t> out_backpressure_spins{0};
        std::atomic<uint64_t> compute_ns{0};
        std::atomic<std::size_t> local_state_bytes{0};
        std::atomic<bool> pinned_ok{false};
    };

    void reset_runtime_state_() noexcept {
        next_seq_ = 0;
        next_read_seq_ = 0;
        next_emit_read_seq_ = 0;
        reorder_occupancy_ = 0;
        max_reorder_occupancy_ = 0;
        submitted_events_ = 0;
        submitted_reads_ = 0;
        emitted_results_ = 0;
        in_backpressure_spins_ = 0;
        reorder_credit_waits_ = 0;
    }

    std::size_t flush_reorder_buffer_() {
        std::size_t flushed = 0;
        while (true) {
            const std::size_t idx = static_cast<std::size_t>(next_emit_read_seq_) & reorder_mask_;
            ReorderSlot& slot = reorder_buf_[idx];
            if (!slot.occupied) break;
            ResultRecord rec = slot.rec;
            slot.occupied = false;
            --reorder_occupancy_;
            ++next_emit_read_seq_;
            if (on_result_) {
                on_result_(rec);
            }
            ++emitted_results_;
            ++flushed;
        }
        return flushed;
    }

    void record_error_(std::exception_ptr ep) noexcept {
        {
            std::lock_guard<std::mutex> lk(err_mu_);
            if (!first_error_) {
                first_error_ = ep;
            }
        }
        fatal_error_.store(true, std::memory_order_release);
        abort_requested_.store(true, std::memory_order_release);
    }

    void rethrow_if_error_() {
        if (fatal_error_.load(std::memory_order_acquire)) {
            std::exception_ptr ep;
            {
                std::lock_guard<std::mutex> lk(err_mu_);
                ep = first_error_;
            }
            if (ep) {
                std::rethrow_exception(ep);
            }
            throw std::runtime_error("KeyShardedExecutor encountered an unspecified fatal worker error");
        }
    }

    void force_abort_and_join_() noexcept {
        abort_requested_.store(true, std::memory_order_release);
        stop_requested_.store(true, std::memory_order_release);
        for (auto& ctx : workers_) {
            if (ctx && ctx->thread.joinable()) {
                ctx->thread.join();
            }
        }
        running_ = false;
    }

    void worker_main_(WorkerContext* ctx) noexcept {
        std::unique_ptr<KernelT> kernel;
        std::vector<ShardedItem> item_buf;
        std::vector<BatchEvent> ev_buf;

        try {
            if (ctx->configured_cpu >= 0) {
                ctx->pinned_ok.store(
                    pin_current_thread_to_cpu(ctx->configured_cpu), std::memory_order_release);
            }
            // First-touch allocation on the owning Worker thread
            if (ctx->local_num_keys > 0) {
                kernel = std::make_unique<KernelT>(
                    ctx->local_num_keys, cfg_.page_policy);
                ctx->local_state_bytes.store(
                    kernel->logical_state_bytes(), std::memory_order_release);
            }
            item_buf.resize(cfg_.worker_batch_size);
            ev_buf.resize(cfg_.worker_batch_size);
        } catch (...) {
            record_error_(std::current_exception());
            {
                std::lock_guard<std::mutex> lk(init_mu_);
                init_failed_ = true;
                ++ready_count_;
            }
            init_cv_.notify_one();
            return;
        }

        // Signal successful initialization
        {
            std::lock_guard<std::mutex> lk(init_mu_);
            ++ready_count_;
        }
        init_cv_.notify_one();

        auto& in_q = *ctx->in_q;
        uint32_t idle_iters = 0;

        while (!abort_requested_.load(std::memory_order_acquire)) {
            const std::size_t n = in_q.try_pop_batch(item_buf.data(), cfg_.worker_batch_size);
            if (n == 0) {
                if (stop_requested_.load(std::memory_order_acquire)) {
                    // Re-check queue once after observing stop_requested_ with acquire
                    if (in_q.empty_approx()) {
                        break;
                    }
                    continue;
                }
                wait_backoff(cfg_.wait_strategy, idle_iters);
                continue;
            }

            idle_iters = 0;
            const uint64_t t_deq = cfg_.enable_timestamps ? steady_now_ns() : 0;

            for (std::size_t i = 0; i < n; ++i) {
                ev_buf[i] = item_buf[i].ev;
            }

            if (kernel) {
                try {
                    const uint64_t t0 = cfg_.enable_timestamps ? steady_now_ns() : 0;
                    kernel->template on_batch<PrefetchDist>(
                        ev_buf.data(),
                        n,
                        [&](std::size_t batch_idx, uint32_t, const double* row) {
                            ResultRecord rec{};
                            rec.seq = item_buf[batch_idx].seq;
                            rec.read_seq = item_buf[batch_idx].read_seq;
                            rec.global_key = item_buf[batch_idx].global_key;
                            rec.worker_id = static_cast<uint32_t>(ctx->worker_id);
                            rec.scheduled_ts_ns = item_buf[batch_idx].scheduled_ts_ns;
                            rec.enqueue_ts_ns = item_buf[batch_idx].enqueue_ts_ns;
                            rec.publish_ts_ns = item_buf[batch_idx].publish_ts_ns;
                            rec.dequeue_ts_ns = t_deq;
                            rec.done_ts_ns = cfg_.enable_timestamps ? steady_now_ns() : 0;
                            std::memcpy(rec.outputs.data(), row, kNumOutputs * sizeof(double));

                            if (cfg_.delivery_mode == ResultDeliveryMode::WorkerDirectCallback) {
                                if (on_result_) {
                                    try {
                                        on_result_(rec);
                                    } catch (...) {
                                        record_error_(std::current_exception());
                                        return;
                                    }
                                }
                                ctx->produced_results.fetch_add(1, std::memory_order_release);
                            } else {
                                auto& out_q = *ctx->out_q;
                                uint32_t ob_idle = 0;
                                while (!out_q.try_push(rec)) {
                                    ctx->out_backpressure_spins.fetch_add(1, std::memory_order_relaxed);
                                    if (abort_requested_.load(std::memory_order_acquire)) {
                                        return;
                                    }
                                    wait_backoff(cfg_.wait_strategy, ob_idle);
                                }
                                ctx->produced_results.fetch_add(1, std::memory_order_release);
                            }
                        });
                    if (cfg_.enable_timestamps) {
                        const uint64_t t1 = steady_now_ns();
                        ctx->compute_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
                    }
                } catch (...) {
                    record_error_(std::current_exception());
                    return;
                }
            }
            ctx->processed_events.fetch_add(n, std::memory_order_release);
        }
    }

    ShardedExecutorConfig cfg_;
    ResultCallback on_result_;
    bool running_ = false;
    bool dispatcher_pinned_ok_ = false;

    std::size_t reorder_cap_ = 4096;
    std::size_t reorder_mask_ = 4095;
    std::vector<ReorderSlot> reorder_buf_;
    std::size_t reorder_occupancy_ = 0;
    std::size_t max_reorder_occupancy_ = 0;

    uint64_t next_seq_ = 0;
    uint64_t next_read_seq_ = 0;
    uint64_t next_emit_read_seq_ = 0;
    uint64_t submitted_events_ = 0;
    uint64_t submitted_reads_ = 0;
    uint64_t emitted_results_ = 0;
    uint64_t in_backpressure_spins_ = 0;
    uint64_t reorder_credit_waits_ = 0;

    std::vector<std::unique_ptr<WorkerContext>> workers_;
    std::vector<uint64_t> submitted_to_worker_;
    std::vector<std::vector<ShardedItem>> stage_bufs_;

    std::mutex init_mu_;
    std::condition_variable init_cv_;
    std::size_t ready_count_ = 0;
    bool init_failed_ = false;

    std::mutex err_mu_;
    std::exception_ptr first_error_ = nullptr;
    alignas(kCacheLineBytes) std::atomic<bool> fatal_error_{false};
    alignas(kCacheLineBytes) std::atomic<bool> stop_requested_{false};
    alignas(kCacheLineBytes) std::atomic<bool> abort_requested_{false};
};

}  // namespace ik::runtime
