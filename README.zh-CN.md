# Incremental Kernel

[English](README.md)

面向实时金融流式特征计算的 Python 到 C++17 编译器。用 Python 声明异步事件流、滚动窗口和特征公式，编译生成零运行时依赖的独立 C++17 头文件。

## 核心功能

实时行情和交易系统通常需要在成百上千个标的的异步 quote / trade 事件流上维护几十个滚动统计量。通用流式框架会带来节点调度开销和重复的窗口缓存，而为每组新因子手写 C++ 状态机又容易出错。Incremental Kernel 负责把声明式 Python 特征图直接编译成独立的 C++17 头文件（`<GraphName>.hpp`），部署时不依赖 Python 或任何第三方引擎：

- 自动消除死代码与重复子表达式，对滚动求和、均值、方差、标准差、极值和 EMA 生成 O(1) 增量更新代码。
- 同一信号上的多个窗口共享同一个环形缓冲区和游标，`mean` / `variance` / `stddev` 共享同一份矩状态，降低内存占用和更新成本。
- 编译期隔离不同事件流（如 `quote` 和 `trade`），跨事件读取必须显式使用 `latest()` 和 `sample_on()`，避免误触发无关窗口。
- 支持可选的跨窗口 4-wide AVX2 向量化（`SimdPolicy.CROSS_WINDOW_AVX2`）和按 key 分片的无锁多线程执行（`runtime/ik_sharded_executor.hpp`、`runtime/ik_direct_shard.hpp`）。

## 快速开始

环境要求：Python 3.10+（核心编译器仅用标准库）和 C++17 编译器（GCC 13+、Clang 18+ 或 MSVC 2022）。

在 Python 中声明特征图（见 [examples/getting_started.py](examples/getting_started.py)）：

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

在 C++ 中直接调用生成的头文件：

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

生成、编译并运行：

```bash
python examples/getting_started.py
g++ -O3 -std=c++17 -I. -Ibuild/examples build/examples/main.cpp -o build/examples/getting_started
./build/examples/getting_started
# mean_5=108.5000  std_5=0.7906  vwap_20=104.8333  ema=107.5288
```

更多多事件 `trade` + `quote`、批量预取、AVX2 SIMD 和多线程分片示例见 [examples/quickstart_rolling.py](examples/quickstart_rolling.py) 与 [examples/quickstart_async_cpp.py](examples/quickstart_async_cpp.py)。

## 支持的算子与语义边界

| 类别 | 支持项 | 说明 |
| --- | --- | --- |
| 数据类型 | `DType.FLOAT64`、`DType.INT8` | `INT8` 在算术运算中自动提升为 `FLOAT64` |
| 算术运算 | `+`、`-`、`*`、`/`、一元负号、常量 | 遵循 IEEE-754 `float64`（不使用 `-ffast-math`） |
| 滚动窗口 | `sum`、`count`、`mean`、`variance`、`stddev`、`min`、`max` | 固定计数窗口；`variance`/`stddev` 使用 `ddof=1`（`W >= 2`）并带常值窗口精确零保护 |
| 指数平滑 | `g.ema(expr, alpha)` | `0 < alpha <= 1`，首样本初始化 |
| 跨事件采样 | `expr.latest()`、`g.sample_on(event, latest_expr)` | 区分未初始化（`NaN`）与 `0.0` |

语义限制：状态按 key 完全隔离，暂不支持横截面算子（如 `Rank`、`Scale`）；不支持滚动窗口直接嵌套（支持 `ema` 消费滚动窗口输出）；窗口未满时输出 `NaN`，缺失值（`NaN`）进入窗口后在滑出时自动恢复。

## 架构概览

编译器分五个阶段把 Python 特征图降级为 C++17 代码：

![编译管线](docs/assets/zh/arch_compiler_pipeline.svg)

运行时每个事件只更新受其驱动的状态，重叠窗口共享环形缓冲与游标，输出计算策略由 `ReadPolicy`（`EAGER` / `DEFERRED` / `LAZY_CACHED` / `AUTO`）控制：

![事件触发与状态共享](docs/assets/zh/arch_event_state_sharing.svg)

多线程模式下按 `worker = key % W` 静态分片，热路径无锁：

![运行时执行模式](docs/assets/zh/arch_runtime_execution.svg)

## 性能概况

基准测试基于历史 NASDAQ TotalView-ITCH 5.0 逐笔行情（`2019-12-30`，2.687 亿条原始消息，8,869 只活跃股票）和 1 分钟 NASDAQ OHLCV K 线（`1,024` 只股票 × `390` 根 K 线，`float64`）。详细对比数据与平台配置见英文 [README.md](README.md#performance)：

- 真实 NASDAQ 异步流单线程（Ryzen 5 7500F，`K = 1,024`，`read_every = 16`）：`W_COMP` 在 MSVC 基线下达 `8.32 ns/ev`（`120.1 M ev/s`，比手写 C++ 快 14.1%，比融合版 Wingfoil 快 4.33x），GCC 15.2 LTO holdout 达 `7.00 ns/ev`（`142.8 M ev/s`）；`HFT_MICRO_V2` 在 MSVC 基线下达 `20.73 ns/ev`，Clang 21 LTO holdout 达 `13.41 ns/ev`（`74.6 M ev/s`）。
- Qlib Alpha158 支持子集（`44 / 158` 因子，其余 114 个需未实现算子）：开启跨窗口 AVX2 后，单线程达 `5.31 M bar-stocks/s`（1.57x vs KunQuant Stream），6 线程达 `32.47 M bar-stocks/s`（5.60x vs 6T KunQuant Stream）；单标的常驻状态从手写 C++ 的 `5,744 B` 降至 `3,712 B`（-35.4%）。
- 6 核上游分片扩展（Mode 3）：`W_COMP` 基线达 `469.5 M ev/s`（最高 `572.0 M ev/s`），`HFT_MICRO_V2` 基线达 `195.5 M ev/s`（最高 `241.1 M ev/s`）；单核纯计算延迟（硬件 TSC）在 `W_COMP` 混合流下为 P50 = 20 ns / P99 = 150 ns。

![真实 NASDAQ 异步流性能](docs/assets/zh/bench_nasdaq_async.svg)

![Qlib Alpha158 支持子集性能](docs/assets/zh/bench_alpha158_ohlcv.svg)

## 运行测试

```bash
# 编译器测试
python -m pytest tests/compiler

# C++17 运行时测试
cmake -S tests/runtime -B build/runtime-tests
cmake --build build/runtime-tests --config Release
```

## 许可证

本项目采用 [MIT 许可证](LICENSE)。
