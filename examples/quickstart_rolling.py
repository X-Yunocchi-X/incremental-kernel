#!/usr/bin/env python3
"""Quick Start 1: Basic multi-window rolling statistics graph with optional AVX2 SIMD.

Generates a standalone C++17 header at build/examples/RollingFeatures.hpp.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compiler.codegen import generate_cpp
from compiler.ir import DType, LayoutPolicy, ReadPolicy, SimdPolicy
from compiler.planner import plan_kernel
from compiler.frontend import Graph


def main() -> None:
    g = Graph("RollingFeatures", layout=LayoutPolicy.AOS)
    tick = g.event("tick", expected_freq=1.0)
    price = tick.field("price", DType.FLOAT64)
    qty = tick.field("qty", DType.FLOAT64)

    # Four windows enable optional 4-wide AVX2 cross-window vectorization
    wf = g.count_windows(tick, [5, 10, 20, 60])
    mom = wf.moments(price)
    vol = wf.sum(qty)
    pv = wf.sum(price * qty)
    ext = wf.extrema(price)

    for w in (5, 10, 20, 60):
        g.output(f"mean_{w}", mom.mean()[w], policy=ReadPolicy.EAGER)
        g.output(f"std_{w}", mom.stddev()[w], policy=ReadPolicy.EAGER)
        g.output(f"vwap_{w}", pv[w] / (vol[w] + 1e-12), policy=ReadPolicy.EAGER)
        g.output(f"range_{w}", ext.max()[w] - ext.min()[w], policy=ReadPolicy.EAGER)

    g.output("ema_fast", g.ema(price, alpha=0.2), policy=ReadPolicy.EAGER)
    ir = g.build()

    # Optional Cross-Window AVX2 SIMD (default is SimdPolicy.OFF)
    plan = plan_kernel(
        ir,
        enable_incremental=True,
        enable_static_mat=True,
        enable_output_reuse=True,
        enable_shared_extrema=True,
        simd_policy=SimdPolicy.CROSS_WINDOW_AVX2,
        simd_min_windows=4,
    )
    out_dir = ROOT / "build" / "examples"
    res = generate_cpp(plan, output_dir=out_dir, run_optimize=False)
    print(f"Generated {res.header_path} ({len(ir.outputs)} outputs, {len(plan.states)} physical states)")


if __name__ == "__main__":
    main()
