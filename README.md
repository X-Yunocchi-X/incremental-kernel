# Incremental Kernel

[简体中文](README.zh-CN.md)

A Python-to-C++17 compiler for real-time streaming financial features. Declare asynchronous event streams, rolling windows, and feature expressions in Python, and compile them into a standalone C++17 header with zero runtime dependencies.

## What it does

Real-time market-data pipelines often maintain dozens of rolling statistics across hundreds or thousands of instruments as asynchronous quote and trade events arrive. General-purpose streaming engines add per-node scheduling overhead and duplicate rolling state across overlapping windows, while hand-writing C++ state machines for every feature set is tedious and error-prone.

Incremental Kernel takes a declarative Python feature graph and generates a self-contained C++17 header (`<GraphName>.hpp`) that runs directly in C++ without Python or any external runtime:

- Eliminates dead code and duplicate subexpressions automatically, using O(1) incremental updates for rolling sums, moments, extrema, and EMAs.
- Shares one ring buffer and cursor across multiple windows over the same signal, and shares a single moments state across `mean`, `variance`, and `stddev`.
- Separates asynchronous event streams (`quote`, `trade`, etc.) at compile time with explicit cross-event sampling (`latest()` and `sample_on()`), so reading a quote mid-price during a trade does not trigger trade windows.
- Supports opt-in 4-wide AVX2 vectorization across rolling windows (`SimdPolicy.CROSS_WINDOW_AVX2`) and lock-free key-sharded multi-threading (`runtime/ik_sharded_executor.hpp`, `runtime/ik_direct_shard.hpp`).

## Quick start

Requires Python 3.10+ (standard library only for the core compiler) and a C++17 compiler (GCC 13+, Clang 18+, or MSVC 2022).

Define a feature graph in Python ([examples/getting_started.py](examples/getting_started.py)):

```python
from compiler.codegen import generate_cpp
from compiler.frontend import Graph

g = Graph("PriceFeatures")
trade = g.event("trade")
price = trade.field("price")
qty = trade.field("qty")

windows = g.count_windows(trade, [5, 20])
moments = windows.moments(price)
vwap = windows.sum(price * qty)[20] / windows.sum(qty)[20]

g.output("mean_5", moments.mean()[5])
g.output("std_5", moments.stddev()[5])
g.output("vwap_20", vwap)
g.output("ema_px", g.ema(price, alpha=0.2))

generate_cpp(g.build(), output_dir="build/examples")
```

Call the generated header from C++:

```cpp
#include "PriceFeatures.hpp"
#include <cstdio>

int main() {
    PriceFeatures kernel(/*num_keys=*/2);
    double out[PriceFeatures::kNumOutputs];

    for (int i = 0; i < 20; ++i) {
        kernel.on_trade(/*key=*/0, 100.0 + 0.5 * i, 10.0 + (i % 5));
    }

    kernel.read_features(/*key=*/0, out);
    std::printf("mean_5=%.4f  std_5=%.4f  vwap_20=%.4f  ema=%.4f\n",
                out[0], out[1], out[2], out[3]);
    return 0;
}
```

Generate, compile, and run:

```bash
python examples/getting_started.py
g++ -O3 -std=c++17 -I. -Ibuild/examples build/examples/main.cpp -o build/examples/getting_started
./build/examples/getting_started
# mean_5=108.5000  std_5=0.7906  vwap_20=104.8333  ema=107.5288
```

More examples (multi-event `trade` + `quote`, batch prefetching, AVX2 SIMD, and sharded multi-threading) are in [examples/quickstart_rolling.py](examples/quickstart_rolling.py) and [examples/quickstart_async_cpp.py](examples/quickstart_async_cpp.py).

## API and semantics

### Declaring events, windows, and cross-event sampling

```python
from compiler.frontend import Graph
from compiler.ir import DType, ReadPolicy

g = Graph("MyKernel")
quote = g.event("quote", expected_freq=0.90)
bid = quote.field("bid_px", DType.FLOAT64)
ask = quote.field("ask_px", DType.FLOAT64)

trade = g.event("trade", expected_freq=0.10)
price = trade.field("price", DType.FLOAT64)

wf = g.count_windows(trade, [10, 50, 200])
mid = (bid + ask) * 0.5
basis = price - g.sample_on(trade, mid.latest())
g.output("basis_mean_10", wf.mean(basis)[10], policy=ReadPolicy.AUTO, expected_read_freq=0.1)
```

Combining expressions from two different events without `latest()` / `sample_on()` is rejected at compile time.

### Supported operations

| Category | Operations | Notes |
| --- | --- | --- |
| Data types | `DType.FLOAT64`, `DType.INT8` | `INT8` promotes to `FLOAT64` in arithmetic |
| Arithmetic | `+`, `-`, `*`, `/`, unary `-`, constants | IEEE-754 `float64` (no `-ffast-math`) |
| Rolling windows | `sum`, `count`, `mean`, `variance`, `stddev`, `min`, `max` | Count windows; `variance`/`stddev` use `ddof=1` (`W >= 2`) with exact-zero constant-window guard |
| Exponential | `g.ema(expr, alpha)` | `0 < alpha <= 1`, initialized on first sample |
| Cross-event | `expr.latest()`, `g.sample_on(event, latest_expr)` | Distinguishes uninitialized (`NaN`) from `0.0` |

### Generated C++ API and planner options

- `Kernel kernel(num_keys)` isolates state per key `0 .. num_keys - 1`.
- `kernel.on_<event>(key, field0, ...)` updates state for a single event; `kernel.on_batch<PrefetchDist>(events, count, on_read_cb)` processes batches with software prefetching.
- `kernel.read_features(key, double* out)` writes `Kernel::kNumOutputs` doubles in declaration order; `kernel.reset()` clears all state.
- `plan_kernel(...)` accepts `ReadPolicy` (`EAGER`, `DEFERRED`, `LAZY_CACHED`, `AUTO`), `LayoutPolicy` (`AOS`, `HOT_COLD_SPLIT`), and `SimdPolicy` (`OFF`, `CROSS_WINDOW_AVX2`).

### Scope and limitations

- All state is isolated per key; cross-sectional operators (`Rank`, `Scale`, cross-symbol aggregation) are not supported.
- Nested rolling windows are not supported (an `ema` over a rolling output is supported).
- Rolling windows return `NaN` during warmup (`count < W`). Missing (`NaN`) inputs propagate and recover automatically once evicted.
- A single kernel instance is single-threaded; multi-threading shards keys deterministically (`worker = key % W`).

## Architecture

The compiler lowers a Python graph to C++17 in five passes (frontend IR, CSE/DCE and algebraic cleanup, incremental state lowering, cost-based planning, and header codegen):

![Compilation Pipeline](docs/assets/arch_compiler_pipeline.svg)

At runtime, each event updates only the states it triggers, overlapping windows share a single ring buffer and cursor, and `ReadPolicy` controls whether outputs compute eagerly, on read, or behind a per-key dirty bitmask:

![Event Triggering and Shared State](docs/assets/arch_event_state_sharing.svg)

For multi-core execution, keys are statically partitioned across workers with no locks on the kernel hot path:

![Runtime Execution Modes](docs/assets/arch_runtime_execution.svg)

## Performance

Benchmarks below were measured on historical NASDAQ TotalView-ITCH 5.0 data (`2019-12-30`, 268.7M raw messages, 8,869 active equities, 128.7M regular-session Trade/Quote events) and 1-minute NASDAQ OHLCV bars (`1,024` stocks x `390` bars, `float64`).

### Real NASDAQ asynchronous streams (single-thread)

Measured on AMD Ryzen 5 7500F over 4M regular-session events (`K = 1,024`, `read_every = 16`). Baseline builds use MSVC 2022 (`/O2 /arch:AVX2 /fp:precise`) against Rust Cargo release; max-performance configs were selected on `[0, 2M)` and verified on the held-out `[2M, 4M)` split under strict IEEE-754 floating-point rules (`-ffast-math` is excluded because `-ffinite-math-only` breaks `std::isnan()` window recovery).

![Real NASDAQ Async Performance](docs/assets/bench_nasdaq_async.svg)

- `W_COMP` (25 outputs, windows `[10, 50, 200]`): MSVC baseline hits `8.32 ns/ev` (`120.1 M ev/s`), 14.1% faster than handwritten C++ using the same primitives (`9.49 ns/ev`) and 4.33x faster than hand-fused Wingfoil `nitro!` (`36.02 ns/ev`). With GCC 15.2 (`-O3 -march=native -flto`), holdout reaches `7.00 ns/ev` (`142.8 M ev/s`).
- `HFT_MICRO_V2` (29 outputs, windows `[8, 32, 128]`): MSVC baseline hits `20.73 ns/ev` (`48.2 M ev/s`), 7.0% faster than handwritten C++ (`22.18 ns/ev`), 2.07x faster than fused Wingfoil (`42.95 ns/ev`), and 7.45x faster than interpreted Wingfoil (`154.50 ns/ev`). With Clang 21 (`-O3 -march=native -flto`, `DEFERRED`, 3-window AVX2), holdout reaches `13.41 ns/ev` (`74.6 M ev/s`).
- Native Linux (`AMD EPYC 7K62`, 2 vCPU, GCC 13.3, `K = 1,024`): baseline beats handwritten C++ on `W_COMP` (`18.26` vs. `21.03 ns/ev`) and `HFT_MICRO_V2` (`34.47` vs. `35.74 ns/ev`); with LTO + `DEFERRED` + THP, holdout reaches `12.55 ns/ev` and `28.39 ns/ev`.
- Known regression: on Windows MSVC at `read_every = 1`, `HFT_MICRO_V2` under `ReadPolicy.AUTO` (`81.03 ns/ev`) trails handwritten C++ (`52.37 ns/ev`) and fused Wingfoil (`61.02 ns/ev`) due to eager `sqrt` on frequent quotes; on Linux GCC 13.3 the same generated code beats handwritten C++ (`79.03` vs. `83.94 ns/ev`).

### Qlib Alpha158 supported subset (44 / 158) vs. KunQuant

44 of Microsoft Qlib's 158 factors are expressible with the current operator set (`kbar` 5/9, `price` 4/4, and rolling `MA`/`STD`/`MAX`/`MIN`/`RSV`/`VMA`/`VSTD` over `[5, 10, 20, 30, 60]`). The other 114 factors require operators not yet implemented (`Ref`, `Abs`, `Slope`, `Corr`, `Quantile`, `TsRank`, etc.).

![Qlib Alpha158 Supported Subset Performance](docs/assets/bench_alpha158_ohlcv.svg)

- On Ryzen 5 7500F (`1,024` stocks x `390` bars, `float64`, strict FP, opt-in AVX2), 1T reaches `5.31 M bar-stocks/s` (`188.2 ns/bar`, 1.57x vs. KunQuant Stream, 2.18x vs. KunQuant Batch) and 6T reaches `32.47 M bar-stocks/s` (`30.8 ns/bar`, 5.60x vs. 6T KunQuant Stream).
- Under GCC 15.2 (`-O3 -march=native -flto` + AVX2, strict FP), 1T reaches `5.98 M bar-stocks/s` (`167.2 ns/bar`). Under MSVC `/GL /LTCG /fp:fast` + AVX2 (verified against all 7 NaN/warmup/zero-variance invariants, `max_err = 7.27e-16`), 1T reaches `7.47 M bar-stocks/s` and 6T reaches `37.46 M bar-stocks/s`.
- Shared extrema deques and packed moments cut per-key state from `5,744 B` (handwritten C++) to `3,712 B` (-35.4%, or `3,392 B` with `DEFERRED`), reducing per-bar cache misses by 30.8% on EPYC Linux.

### Kernel latency, multi-core scaling, and open-loop tail latency

Pure kernel processing latency (pinned core 0, serialized `lfence + rdtsc / rdtscp`, raw latency including ~20 ns timer overhead):

![Pure Kernel Processing Latency](docs/assets/bench_kernel_latency.svg)

- `W_COMP` (`K = 1,024`): `Quote-only` P50 = 20 ns / P99 = 30 ns / P99.9 = 70 ns; `Trade-only` P50 = 60 ns / P99 = 260 ns / P99.9 = 440 ns; `Mixed (r=16)` P50 = 20 ns / P99 = 150 ns / P99.9 = 360 ns.
- `HFT_MICRO_V2` (`Mixed, r=16`): P50 = 30 ns / P99 = 140 ns / P99.9 = 340 ns. `Alpha158 (44/158)`: P50 = 190 ns / P99 = 260 ns / P99.9 = 390 ns.

Multi-core scaling (`1 / 2 / 4 / 6` physical cores on Ryzen 5 7500F, `K = 1,024`, `read_every = 16`):

![Multi-Core Scaling](docs/assets/bench_multicore_scaling.svg)

- Upstream-sharded execution (Mode 3, `worker = key % W`) scales to `469.5 M ev/s` (4.50x) on `W_COMP` and `195.5 M ev/s` (5.16x, +6.1% vs. 6-core handwritten C++, 2.51x vs. 6-core Wingfoil) on `HFT_MICRO_V2`; holdout max-performance reaches `572.0 M ev/s` (MSVC 6W) on `W_COMP` and `241.1 M ev/s` (Clang 21 6W) on `HFT_MICRO_V2`.
- Single-dispatcher mode (Mode 1, `1 Dispatcher + W Workers`) caps around `60-72 M ev/s` on lightweight kernels due to central SPSC routing.

Open-loop tail latency (`1,000,000` samples per rate, scheduled arrivals, `W_COMP K = 1,024, read_every = 16`):

![Open-Loop Tail Latency](docs/assets/bench_openloop_latency.svg)

- Mode 3 (`4W DirectShard`) sustains `55 M ev/s` at P50 = 19.5 ns / P95 = 6.1 us / P99 = 39.3 us / P99.9 = 126.5 us / P99.99 = 164.2 us (native Linux EPYC 2W at `16 M ev/s`: P95 = 165 ns / P99 = 10.4 us / P99.99 = 88.2 us).
- Mode 1 (`1D + 3W Opp32`) holds P99 = 50.2 us at `10 M ev/s` and develops queuing tails at `15 M ev/s` (`P99.9 = 6.15 ms`).

## Running tests

```bash
# Compiler tests (Python 3.10+, pytest or unittest)
python -m pytest tests/compiler

# Runtime C++17 tests
cmake -S tests/runtime -B build/runtime-tests
cmake --build build/runtime-tests --config Release
```

## Layout

- `compiler/`: Python frontend, IR, optimization passes, incremental lowering, planner, and C++17 codegen
- `runtime/`: header-only C++17 rolling primitives, SIMD helpers, SPSC queue, and sharded executors
- `examples/`: minimal and full usage examples
- `tests/`: compiler and runtime test suites
- `docs/assets/`: architecture and benchmark SVG figures

## License

Licensed under the [MIT License](LICENSE).
