#!/usr/bin/env python3
"""Minimal Getting Started example: define rolling features in Python and generate
a standalone C++17 header + runnable C++ program.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compiler.codegen import generate_cpp
from compiler.frontend import Graph


CPP_MAIN = r"""#include "PriceFeatures.hpp"
#include <cstdio>

int main() {
    PriceFeatures kernel(/*num_keys=*/2);
    double out[PriceFeatures::kNumOutputs];

    for (int i = 0; i < 20; ++i) {
        double px = 100.0 + 0.5 * i;
        double qty = 10.0 + (i % 5);
        kernel.on_trade(/*key=*/0, px, qty);
    }

    kernel.read_features(/*key=*/0, out);
    std::printf("mean_5=%.4f  std_5=%.4f  vwap_20=%.4f  ema=%.4f\n",
                out[0], out[1], out[2], out[3]);
    return 0;
}
"""


def main() -> None:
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

    out_dir = ROOT / "build" / "examples"
    res = generate_cpp(g.build(), output_dir=out_dir)
    (out_dir / "main.cpp").write_text(CPP_MAIN, encoding="utf-8")
    print(f"Generated {res.header_path} and {out_dir / 'main.cpp'}")


if __name__ == "__main__":
    main()
