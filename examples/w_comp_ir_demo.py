"""Concise usage example: declare W_COMP (25 outputs) and export readable IR.

Run from repository root:
    python examples/w_comp_ir_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler import DType, Graph, LayoutPolicy, ReadPolicy


def main() -> None:
    g = Graph("WCompKernel", layout=LayoutPolicy.AOS)
    quote = g.event("quote", expected_freq=0.7891)
    trade = g.event("trade", expected_freq=0.2109)

    bid_px = quote.field("bid_px")
    bid_qty = quote.field("bid_qty")
    ask_px = quote.field("ask_px")
    ask_qty = quote.field("ask_qty")

    px = trade.field("px")
    qty = trade.field("qty")
    side = trade.field("side", DType.INT8)

    eps = 1e-12
    mid = 0.5 * (bid_px + ask_px)
    spread = ask_px - bid_px
    obi_l1 = (bid_qty - ask_qty) / (bid_qty + ask_qty + eps)
    ema_mid_20 = g.ema(mid, alpha=2.0 / 21.0)

    g.output("mid", mid, policy=ReadPolicy.DEFERRED)
    g.output("spread", spread, policy=ReadPolicy.DEFERRED)
    g.output("obi_l1", obi_l1, policy=ReadPolicy.DEFERRED)
    g.output("ema_mid_20", ema_mid_20, policy=ReadPolicy.DEFERRED)

    # Trade samples latest Quote mid passively (Quote updates do NOT trigger Trade windows)
    latest_mid = g.latest(mid)
    mid_dev = (px - latest_mid) / (latest_mid + eps)

    w = g.count_windows(trade, [10, 50, 200])
    vwap = w.sum(px * qty) / (w.sum(qty) + eps)
    mom = w.moments(px)
    ext = w.extrema(px)
    mean_px, std_px = mom.mean(), mom.stddev()
    min_px, max_px = ext.min(), ext.max()
    net_flow = w.sum(side * qty)
    mean_mid_dev = w.mean(mid_dev)

    for win in (10, 50, 200):
        g.output(f"vwap_{win}", vwap[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"mean_px_{win}", mean_px[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"std_px_{win}", std_px[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"min_px_{win}", min_px[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"max_px_{win}", max_px[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"net_flow_{win}", net_flow[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"mean_mid_dev_{win}", mean_mid_dev[win], policy=ReadPolicy.LAZY_CACHED)

    ir = g.build()
    print(ir.to_text())


if __name__ == "__main__":
    main()
