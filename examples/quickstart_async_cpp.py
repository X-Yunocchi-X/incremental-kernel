#!/usr/bin/env python3
"""Quick Start 2: Cross-event Trade/Quote async graph -> C++17 AOT header + C++ caller
demonstrating single-thread on_batch<4> and multi-thread DirectShardRuntime / KeyShardedExecutor.

Generates:
  build/examples/AsyncMicroKernel.hpp
  build/examples/async_caller_demo.cpp
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compiler.codegen import generate_cpp
from compiler.frontend import Graph
from compiler.ir import DType, LayoutPolicy, ReadPolicy
from compiler.planner import plan_kernel


CPP_CALLER = r"""#include "AsyncMicroKernel.hpp"
#include "runtime/ik_direct_shard.hpp"
#include "runtime/ik_sharded_executor.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    constexpr std::size_t kNumKeys = 4;
    using BE = AsyncMicroKernel::BatchEvent;

    // 1. Single-thread execution with event-aware prefetch (distance = 4)
    AsyncMicroKernel kernel(kNumKeys, ik::runtime::PagePolicy::Default);
    std::vector<BE> events;
    for (int i = 0; i < 40; ++i) {
        uint32_t k = static_cast<uint32_t>(i % kNumKeys);
        double base = 100.0 + k * 10.0 + 0.05 * i;
        events.push_back(BE::make_quote(k, base - 0.02, base + 0.02, 500.0, 400.0, false));
        events.push_back(BE::make_trade(k, base + 0.01, 25.0, (i % 5 == 4)));
    }
    int read_count = 0;
    double last_mid = 0.0;
    kernel.on_batch<4>(events.data(), events.size(), [&](std::size_t, uint32_t, const double* out) {
        ++read_count;
        if (std::isfinite(out[0])) last_mid = out[0];
    });
    std::printf("[1T on_batch<4>] reads=%d, last_mid=%.4f, state=%zu B/key\n",
                read_count, last_mid, AsyncMicroKernel::per_key_state_bytes());

    // 2. Multi-thread Mode 1: Central Dispatcher + 2 SPSC Workers (unsharded stream)
    ik::runtime::ShardedExecutorConfig cfg;
    cfg.num_keys = kNumKeys;
    cfg.num_workers = 2;
    cfg.batching_policy = ik::runtime::BatchingPolicy::Opportunistic;
    cfg.submit_batch_limit = 32;
    cfg.delivery_mode = ik::runtime::ResultDeliveryMode::PerKeyAsync;

    int mt_reads = 0;
    ik::runtime::KeyShardedExecutor<AsyncMicroKernel, 4> exec(
        cfg, [&](const auto&) { ++mt_reads; });
    exec.start();
    exec.submit_batch(events.data(), events.size());
    exec.drain();
    exec.stop();
    std::printf("[MT Mode 1 (1D+2W)] delivered_reads=%d\n", mt_reads);

    // 3. Multi-thread Mode 3: DirectShardRuntime (zero-queue upstream-sharded shard 0/2)
    ik::runtime::DirectShardRuntime<AsyncMicroKernel, 4>::Config scfg;
    scfg.num_keys = kNumKeys;
    scfg.num_shards = 2;
    scfg.shard_id = 0;
    ik::runtime::DirectShardRuntime<AsyncMicroKernel, 4> shard0(scfg);
    std::vector<BE> shard0_events;
    for (const auto& e : events) {
        if ((e.key_id % 2) == 0) shard0_events.push_back(e);
    }
    int s0_reads = 0;
    shard0.on_global_batch(shard0_events.data(), shard0_events.size(),
                           [&](std::size_t, uint32_t, const double*) { ++s0_reads; });
    std::printf("[MT Mode 3 (Shard 0/2)] reads=%d, processed=%llu\n",
                s0_reads, static_cast<unsigned long long>(shard0.processed_events()));
    return 0;
}
"""


def main() -> None:
    g = Graph("AsyncMicroKernel", layout=LayoutPolicy.HOT_COLD_SPLIT)

    quote = g.event("quote", expected_freq=0.90)
    bid_px = quote.field("bid_px", DType.FLOAT64)
    ask_px = quote.field("ask_px", DType.FLOAT64)
    bid_qty = quote.field("bid_qty", DType.FLOAT64)
    ask_qty = quote.field("ask_qty", DType.FLOAT64)

    trade = g.event("trade", expected_freq=0.10)
    price = trade.field("price", DType.FLOAT64)
    qty = trade.field("qty", DType.FLOAT64)

    mid = (bid_px + ask_px) * 0.5
    spread = ask_px - bid_px
    imbalance = (bid_qty - ask_qty) / (bid_qty + ask_qty + 1e-12)

    # Explicit cross-event passive read: trade samples latest quote mid without quote triggering trade windows
    basis = price - g.sample_on(trade, mid.latest())

    wf = g.count_windows(trade, [10, 50])
    vol = wf.sum(qty)
    pv = wf.sum(price * qty)
    mom = wf.moments(price)

    g.output("mid", mid, policy=ReadPolicy.AUTO, expected_read_freq=0.1)
    g.output("spread", spread, policy=ReadPolicy.AUTO, expected_read_freq=0.1)
    g.output("imbalance", imbalance, policy=ReadPolicy.AUTO, expected_read_freq=0.1)
    g.output("basis", basis, policy=ReadPolicy.AUTO, expected_read_freq=0.1)
    for w in (10, 50):
        g.output(f"vwap_{w}", pv[w] / (vol[w] + 1e-12), policy=ReadPolicy.AUTO, expected_read_freq=0.1)
        g.output(f"mean_{w}", mom.mean()[w], policy=ReadPolicy.AUTO, expected_read_freq=0.1)
        g.output(f"std_{w}", mom.stddev()[w], policy=ReadPolicy.AUTO, expected_read_freq=0.1)

    ir = g.build()
    plan = plan_kernel(
        ir,
        enable_incremental=True,
        enable_static_mat=True,
        enable_output_reuse=True,
        enable_shared_extrema=True,
    )
    out_dir = ROOT / "build" / "examples"
    res = generate_cpp(plan, output_dir=out_dir, run_optimize=False)
    caller_path = out_dir / "async_caller_demo.cpp"
    caller_path.write_text(CPP_CALLER, encoding="utf-8")
    print(f"Generated {res.header_path} and {caller_path}")


if __name__ == "__main__":
    main()
