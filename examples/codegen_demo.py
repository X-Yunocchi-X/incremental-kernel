"""Minimal end-to-end C++17 AOT Codegen demo (Step 6.4).

Run from repository root:
    python examples/codegen_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler import DType, Graph, LayoutPolicy, generate_cpp


def main() -> None:
    g = Graph("TradeVwapKernel", layout=LayoutPolicy.AOS)
    trade = g.event("trade")
    px = trade.field("px", DType.FLOAT64)
    qty = trade.field("qty", DType.FLOAT64)
    side = trade.field("side", DType.INT8)

    w = g.count_windows(trade, [5, 20])
    # Shared RollingSum for sum & mean of px on W=5 and W=20
    g.output("px_sum_5", w.sum(px)[5])
    g.output("px_mean_5", w.mean(px)[5])
    g.output("px_mean_20", w.mean(px)[20])
    # VWAP over W=5 (qty history cap=5 uses count_modulo vs family cursor cap=20)
    g.output("vwap_5", w.sum(px * qty)[5] / (w.sum(qty)[5] + 1e-12))
    # Net signed flow over W=5 (INT8 -> float64)
    g.output("net_flow_5", w.sum(side * qty)[5])
    # Window count over W=20 (zero extra state)
    g.output("cnt_20", w.count(px)[20])

    ir = g.build()
    res = generate_cpp(ir)
    print(res.header_code)


if __name__ == "__main__":
    main()
