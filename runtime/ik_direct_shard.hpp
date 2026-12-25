#pragma once

// ============================================================================
// incremental-kernel - Upstream Direct-Sharded & Zero-Queue Direct Execution
//
// Provides Mode 2 and Mode 3 alongside Mode 1 (KeyShardedExecutor):
//
//   Mode 2: DirectShardedWorker<KernelT, PrefetchDist = 0>
//     - Upstream has ALREADY partitioned events by shard_id = global_key % W.
//     - Each shard has a SINGLE dedicated upstream producer thread pushing
//       directly into its Worker's SPSC queue (bypassing any central Dispatcher).
//     - Unsynchronized concurrent producers pushing to the same shard are
//       strictly forbidden by the SPSC single-producer contract.
//
//   Mode 3: DirectShardRuntime<KernelT, PrefetchDist = 0>
//     - Upstream thread directly owns and executes its exclusive KernelT shard
//       in-place (zero Dispatcher, zero SPSC, zero extra Worker thread).
//     - Enforces single-key ownership (global_key % W == shard_id), deterministic
//       local_key = global_key / W mapping, and synchronous in-order callbacks.
//
// Zero changes and zero overhead on the single-thread Planner / Codegen path.
// ============================================================================

#include "ik_affinity.hpp"
#include "ik_memory.hpp"
#include "ik_sharded_executor.hpp"
#include "ik_spsc.hpp"

#include <array>
#include <atomic>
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

// ----------------------------------------------------------------------------
// Mode 3: Upstream thread directly owns & executes its shard (zero queues)
// ----------------------------------------------------------------------------
template <typename KernelT, std::size_t PrefetchDist = 0>
class DirectShardRuntime {
public:
    using BatchEvent = typename KernelT::BatchEvent;
    static constexpr std::size_t kNumOutputs = KernelT::kNumOutputs;

    struct Config {
        std::size_t num_keys = 1;
        std::size_t num_shards = 1;
        std::size_t shard_id = 0;
        PagePolicy page_policy = PagePolicy::Default;
        int pin_cpu = -1;
    };

    explicit DirectShardRuntime(const Config& cfg)
        : num_keys_(cfg.num_keys),
          num_shards_(cfg.num_shards),
          shard_id_(cfg.shard_id) {
        if (num_keys_ == 0 || num_shards_ == 0 || shard_id_ >= num_shards_) {
            throw std::invalid_argument("Invalid DirectShardRuntime shard configuration");
        }
        if (cfg.pin_cpu >= 0) {
            pinned_ok_ = pin_current_thread_to_cpu(cfg.pin_cpu);
        }
        local_num_keys_ = (num_keys_ > shard_id_)
            ? ((num_keys_ - 1u - shard_id_) / num_shards_ + 1u)
            : 0u;
        if (local_num_keys_ > 0) {
            kernel_ = std::make_unique<KernelT>(local_num_keys_, cfg.page_policy);
        }
    }

    inline std::size_t local_num_keys() const noexcept { return local_num_keys_; }
    inline std::size_t logical_state_bytes() const noexcept {
        return kernel_ ? kernel_->logical_state_bytes() : 0u;
    }
    inline bool pinned_ok() const noexcept { return pinned_ok_; }
    inline uint64_t processed_events() const noexcept { return processed_events_; }

    inline void reset() noexcept {
        if (kernel_) kernel_->reset();
        processed_events_ = 0;
    }

    // Processes an already-sharded batch whose events carry GLOBAL key_ids
    // belonging strictly to this shard (global_key % num_shards == shard_id).
    // Maps to dense local_key = global_key / num_shards and invokes on_read synchronously
    // with the original global_key.
    template <typename ReadCallback>
    void on_global_batch(const BatchEvent* events, std::size_t count, ReadCallback&& on_read) {
        if (!events || count == 0 || !kernel_) return;
        if (local_buf_.size() < count) local_buf_.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            const uint32_t gkey = events[i].key_id;
            if (gkey >= num_keys_ || (static_cast<std::size_t>(gkey) % num_shards_) != shard_id_) {
                throw std::out_of_range("DirectShardRuntime: event global_key does not belong to this shard");
            }
            local_buf_[i] = events[i];
            local_buf_[i].key_id = static_cast<uint32_t>(static_cast<std::size_t>(gkey) / num_shards_);
        }
        kernel_->template on_batch<PrefetchDist>(
            local_buf_.data(),
            count,
            [&](std::size_t idx, uint32_t, const double* row) {
                on_read(idx, events[idx].key_id, row);
            });
        processed_events_ += count;
    }

    // Fast path when upstream has ALREADY mapped key_id to local_key in [0, local_num_keys).
    template <typename ReadCallback>
    inline void on_local_batch(const BatchEvent* local_events, std::size_t count, ReadCallback&& on_read) noexcept {
        if (!local_events || count == 0 || !kernel_) return;
        kernel_->template on_batch<PrefetchDist>(local_events, count, std::forward<ReadCallback>(on_read));
        processed_events_ += count;
    }

private:
    std::size_t num_keys_ = 0;
    std::size_t num_shards_ = 1;
    std::size_t shard_id_ = 0;
    std::size_t local_num_keys_ = 0;
    bool pinned_ok_ = false;
    uint64_t processed_events_ = 0;
    std::unique_ptr<KernelT> kernel_;
    std::vector<BatchEvent> local_buf_;
};

// ----------------------------------------------------------------------------
// Mode 2: Upstream pre-sharded -> Direct SPSC -> Dedicated Worker Thread
// Single producer thread per DirectShardedWorker instance (no central Dispatcher).
// ----------------------------------------------------------------------------
template <typename KernelT, std::size_t PrefetchDist = 0>
class DirectShardedWorker {
public:
    using BatchEvent = typename KernelT::BatchEvent;
    static constexpr std::size_t kNumOutputs = KernelT::kNumOutputs;

    struct ResultRecord {
        uint64_t seq = 0;
        uint32_t global_key = 0;
        uint32_t shard_id = 0;
        uint64_t scheduled_ts_ns = 0;
        uint64_t enqueue_ts_ns = 0;
        uint64_t publish_ts_ns = 0;
        uint64_t dequeue_ts_ns = 0;
        uint64_t done_ts_ns = 0;
        std::array<double, kNumOutputs> outputs{};
    };

    using ResultCallback = std::function<void(const ResultRecord&)>;

    struct Config {
        std::size_t num_keys = 1;
        std::size_t num_shards = 1;
        std::size_t shard_id = 0;
        std::size_t in_queue_capacity = 4096;
        std::size_t out_queue_capacity = 4096;
        std::size_t worker_batch_size = 32;
        BatchingPolicy batching_policy = BatchingPolicy::Opportunistic;
        std::size_t submit_batch_limit = 32;
        bool use_direct_callback = false;
        WaitStrategy wait_strategy = WaitStrategy::BusySpin;
        PagePolicy page_policy = PagePolicy::Default;
        int worker_cpu = -1;
        bool enable_timestamps = false;
    };

    explicit DirectShardedWorker(Config cfg, ResultCallback on_result = {})
        : cfg_(std::move(cfg)), on_result_(std::move(on_result)) {
        if (cfg_.num_keys == 0 || cfg_.num_shards == 0 || cfg_.shard_id >= cfg_.num_shards) {
            throw std::invalid_argument("Invalid DirectShardedWorker config");
        }
        local_num_keys_ = (cfg_.num_keys > cfg_.shard_id)
            ? ((cfg_.num_keys - 1u - cfg_.shard_id) / cfg_.num_shards + 1u)
            : 0u;
    }

    ~DirectShardedWorker() noexcept {
        try {
            force_abort_and_join_();
        } catch (...) {
        }
    }

    DirectShardedWorker(const DirectShardedWorker&) = delete;
    DirectShardedWorker& operator=(const DirectShardedWorker&) = delete;

    void start() {
        if (running_) throw std::logic_error("DirectShardedWorker already running");
        in_q_ = std::make_unique<SpscRing<Item>>(cfg_.in_queue_capacity);
        if (!cfg_.use_direct_callback) {
            out_q_ = std::make_unique<SpscRing<ResultRecord>>(cfg_.out_queue_capacity);
        }
        submitted_ = 0;
        submitted_reads_ = 0;
        emitted_reads_ = 0;
        in_bp_ = 0;
        processed_.store(0, std::memory_order_relaxed);
        produced_reads_.store(0, std::memory_order_relaxed);
        out_bp_.store(0, std::memory_order_relaxed);
        fatal_.store(false, std::memory_order_relaxed);
        stop_req_.store(false, std::memory_order_relaxed);
        abort_req_.store(false, std::memory_order_relaxed);
        ready_ = false;
        {
            std::lock_guard<std::mutex> lk(err_mu_);
            err_ = nullptr;
        }
        thread_ = std::thread([this]() { worker_loop_(); });
        {
            std::unique_lock<std::mutex> lk(init_mu_);
            init_cv_.wait(lk, [this]() { return ready_; });
        }
        if (fatal_.load(std::memory_order_acquire)) {
            force_abort_and_join_();
            rethrow_if_err_();
        }
        running_ = true;
    }

    // Single-producer submit for an already-sharded global event.
    void submit(const BatchEvent& ev, uint64_t scheduled_ts_ns = 0) {
        if (!running_) throw std::logic_error("DirectShardedWorker not running");
        rethrow_if_err_();
        const uint32_t gkey = ev.key_id;
        if (gkey >= cfg_.num_keys || (static_cast<std::size_t>(gkey) % cfg_.num_shards) != cfg_.shard_id) {
            throw std::out_of_range("DirectShardedWorker: event key does not belong to this shard");
        }
        const uint64_t now_ts = cfg_.enable_timestamps ? steady_now_ns() : 0;
        Item it{};
        it.seq = submitted_;
        it.global_key = gkey;
        it.scheduled_ts_ns = scheduled_ts_ns;
        it.enqueue_ts_ns = now_ts;
        it.publish_ts_ns = now_ts;
        it.ev = ev;
        it.ev.key_id = static_cast<uint32_t>(static_cast<std::size_t>(gkey) / cfg_.num_shards);
        if (ev.read_after) ++submitted_reads_;

        uint32_t idle = 0;
        while (!in_q_->try_push(it)) {
            ++in_bp_;
            if (!cfg_.use_direct_callback) poll_results();
            rethrow_if_err_();
            wait_backoff(cfg_.wait_strategy, idle);
        }
        ++submitted_;
    }

    // Single-producer opportunistic/configurable batch submit (never waits for future events).
    void submit_batch(const BatchEvent* events, std::size_t count, const uint64_t* scheduled_ts = nullptr) {
        if (!events || count == 0) return;
        if (!running_) throw std::logic_error("DirectShardedWorker not running");
        rethrow_if_err_();
        const std::size_t limit = std::max<std::size_t>(1, cfg_.submit_batch_limit);
        if (count == 1 || cfg_.batching_policy == BatchingPolicy::Immediate || limit == 1) {
            for (std::size_t i = 0; i < count; ++i) {
                submit(events[i], scheduled_ts ? scheduled_ts[i] : 0);
            }
            return;
        }
        if (stage_.capacity() < limit) stage_.reserve(limit);
        stage_.clear();

        auto flush = [&]() {
            if (stage_.empty()) return;
            if (cfg_.enable_timestamps) {
                const uint64_t pts = steady_now_ns();
                for (auto& it : stage_) it.publish_ts_ns = pts;
            }
            std::size_t off = 0;
            uint32_t idle = 0;
            while (off < stage_.size()) {
                std::size_t pushed = in_q_->try_push_batch(stage_.data() + off, stage_.size() - off);
                if (pushed > 0) {
                    off += pushed;
                    idle = 0;
                } else {
                    ++in_bp_;
                    if (!cfg_.use_direct_callback) poll_results();
                    rethrow_if_err_();
                    wait_backoff(cfg_.wait_strategy, idle);
                }
            }
            submitted_ += stage_.size();
            stage_.clear();
        };

        for (std::size_t i = 0; i < count; ++i) {
            const uint32_t gkey = events[i].key_id;
            if (gkey >= cfg_.num_keys || (static_cast<std::size_t>(gkey) % cfg_.num_shards) != cfg_.shard_id) {
                throw std::out_of_range("DirectShardedWorker: event key does not belong to this shard");
            }
            if (events[i].read_after) ++submitted_reads_;
            Item it{};
            it.seq = submitted_ + stage_.size();
            it.global_key = gkey;
            it.scheduled_ts_ns = scheduled_ts ? scheduled_ts[i] : 0;
            it.enqueue_ts_ns = cfg_.enable_timestamps ? steady_now_ns() : 0;
            it.publish_ts_ns = it.enqueue_ts_ns;
            it.ev = events[i];
            it.ev.key_id = static_cast<uint32_t>(static_cast<std::size_t>(gkey) / cfg_.num_shards);
            stage_.push_back(it);
            if (stage_.size() == limit) flush();
        }
        flush();
        if (!cfg_.use_direct_callback) poll_results();
    }

    std::size_t poll_results() {
        if (cfg_.use_direct_callback || !out_q_) return 0;
        std::size_t tot = 0;
        ResultRecord tmp[32];
        while (true) {
            std::size_t n = out_q_->try_pop_batch(tmp, 32);
            if (n == 0) break;
            for (std::size_t i = 0; i < n; ++i) {
                if (on_result_) on_result_(tmp[i]);
                ++emitted_reads_;
                ++tot;
            }
        }
        return tot;
    }

    void drain() {
        if (!running_) return;
        uint32_t idle = 0;
        while (true) {
            if (!cfg_.use_direct_callback && poll_results() > 0) idle = 0;
            rethrow_if_err_();
            const bool ev_done = (processed_.load(std::memory_order_acquire) >= submitted_);
            const bool rd_done = cfg_.use_direct_callback
                ? (produced_reads_.load(std::memory_order_acquire) >= submitted_reads_)
                : (emitted_reads_ >= submitted_reads_);
            if (ev_done && rd_done) break;
            wait_backoff(cfg_.wait_strategy, idle);
        }
    }

    void stop() {
        if (!running_) return;
        std::exception_ptr derr = nullptr;
        try {
            drain();
        } catch (...) {
            derr = std::current_exception();
            abort_req_.store(true, std::memory_order_release);
        }
        stop_req_.store(true, std::memory_order_release);
        if (thread_.joinable()) thread_.join();
        running_ = false;
        if (derr) std::rethrow_exception(derr);
        rethrow_if_err_();
    }

    uint64_t in_backpressure_spins() const noexcept { return in_bp_; }
    uint64_t out_backpressure_spins() const noexcept { return out_bp_.load(std::memory_order_acquire); }
    uint64_t processed_events() const noexcept { return processed_.load(std::memory_order_acquire); }
    std::size_t local_num_keys() const noexcept { return local_num_keys_; }

private:
    struct Item {
        uint64_t seq = 0;
        uint32_t global_key = 0;
        uint32_t pad = 0;
        uint64_t scheduled_ts_ns = 0;
        uint64_t enqueue_ts_ns = 0;
        uint64_t publish_ts_ns = 0;
        BatchEvent ev{};
    };

    void record_err_(std::exception_ptr ep) noexcept {
        {
            std::lock_guard<std::mutex> lk(err_mu_);
            if (!err_) err_ = ep;
        }
        fatal_.store(true, std::memory_order_release);
        abort_req_.store(true, std::memory_order_release);
    }

    void rethrow_if_err_() {
        if (fatal_.load(std::memory_order_acquire)) {
            std::exception_ptr ep;
            {
                std::lock_guard<std::mutex> lk(err_mu_);
                ep = err_;
            }
            if (ep) std::rethrow_exception(ep);
            throw std::runtime_error("DirectShardedWorker fatal error");
        }
    }

    void force_abort_and_join_() noexcept {
        abort_req_.store(true, std::memory_order_release);
        stop_req_.store(true, std::memory_order_release);
        if (thread_.joinable()) thread_.join();
        running_ = false;
    }

    void worker_loop_() noexcept {
        std::unique_ptr<KernelT> kernel;
        std::vector<Item> items;
        std::vector<BatchEvent> evs;
        try {
            if (cfg_.worker_cpu >= 0) pin_current_thread_to_cpu(cfg_.worker_cpu);
            if (local_num_keys_ > 0) {
                kernel = std::make_unique<KernelT>(local_num_keys_, cfg_.page_policy);
            }
            items.resize(cfg_.worker_batch_size);
            evs.resize(cfg_.worker_batch_size);
        } catch (...) {
            record_err_(std::current_exception());
            {
                std::lock_guard<std::mutex> lk(init_mu_);
                ready_ = true;
            }
            init_cv_.notify_one();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(init_mu_);
            ready_ = true;
        }
        init_cv_.notify_one();

        uint32_t idle = 0;
        while (!abort_req_.load(std::memory_order_acquire)) {
            const std::size_t n = in_q_->try_pop_batch(items.data(), cfg_.worker_batch_size);
            if (n == 0) {
                if (stop_req_.load(std::memory_order_acquire)) {
                    if (in_q_->empty_approx()) break;
                    continue;
                }
                wait_backoff(cfg_.wait_strategy, idle);
                continue;
            }
            idle = 0;
            const uint64_t t_deq = cfg_.enable_timestamps ? steady_now_ns() : 0;
            for (std::size_t i = 0; i < n; ++i) evs[i] = items[i].ev;
            if (kernel) {
                kernel->template on_batch<PrefetchDist>(
                    evs.data(), n,
                    [&](std::size_t bi, uint32_t, const double* row) {
                        ResultRecord rec{};
                        rec.seq = items[bi].seq;
                        rec.global_key = items[bi].global_key;
                        rec.shard_id = static_cast<uint32_t>(cfg_.shard_id);
                        rec.scheduled_ts_ns = items[bi].scheduled_ts_ns;
                        rec.enqueue_ts_ns = items[bi].enqueue_ts_ns;
                        rec.publish_ts_ns = items[bi].publish_ts_ns;
                        rec.dequeue_ts_ns = t_deq;
                        rec.done_ts_ns = cfg_.enable_timestamps ? steady_now_ns() : 0;
                        std::memcpy(rec.outputs.data(), row, kNumOutputs * sizeof(double));
                        if (cfg_.use_direct_callback) {
                            if (on_result_) {
                                try {
                                    on_result_(rec);
                                } catch (...) {
                                    record_err_(std::current_exception());
                                    return;
                                }
                            }
                            produced_reads_.fetch_add(1, std::memory_order_release);
                        } else {
                            uint32_t ob = 0;
                            while (!out_q_->try_push(rec)) {
                                out_bp_.fetch_add(1, std::memory_order_relaxed);
                                if (abort_req_.load(std::memory_order_acquire)) return;
                                wait_backoff(cfg_.wait_strategy, ob);
                            }
                            produced_reads_.fetch_add(1, std::memory_order_release);
                        }
                    });
            }
            processed_.fetch_add(n, std::memory_order_release);
        }
    }

    Config cfg_;
    ResultCallback on_result_;
    std::size_t local_num_keys_ = 0;
    bool running_ = false;
    uint64_t submitted_ = 0;
    uint64_t submitted_reads_ = 0;
    uint64_t emitted_reads_ = 0;
    uint64_t in_bp_ = 0;
    std::vector<Item> stage_;
    std::unique_ptr<SpscRing<Item>> in_q_;
    std::unique_ptr<SpscRing<ResultRecord>> out_q_;
    std::thread thread_;

    alignas(kCacheLineBytes) std::atomic<uint64_t> processed_{0};
    alignas(kCacheLineBytes) std::atomic<uint64_t> produced_reads_{0};
    std::atomic<uint64_t> out_bp_{0};
    std::atomic<bool> fatal_{false};
    std::atomic<bool> stop_req_{false};
    std::atomic<bool> abort_req_{false};
    std::mutex init_mu_;
    std::condition_variable init_cv_;
    bool ready_ = false;
    std::mutex err_mu_;
    std::exception_ptr err_;
};

}  // namespace ik::runtime
