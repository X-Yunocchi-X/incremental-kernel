"""Full W_COMP (25 outputs) C++17 AOT Codegen demo (Step 6.5).

Builds the 25-output W_COMP computation graph using the generic declarative
Python Builder and generates standalone C++17 headers across all 5 required
configurations:
  1. AoS + all Deferred
  2. AoS + all Eager
  3. AoS + all LazyCached
  4. AoS + Mixed (Selective: Quote Deferred, Trade LazyCached)
  5. HotColdSplit + Mixed (Selective: Quote Deferred, Trade LazyCached)

Run from repository root:
    python examples/w_comp_codegen_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler import CodegenResult, DType, Graph, LayoutPolicy, ReadPolicy, generate_cpp


def build_w_comp_graph(
    name: str = "WCompKernel",
    layout: LayoutPolicy = LayoutPolicy.AOS,
    quote_policy: ReadPolicy = ReadPolicy.DEFERRED,
    trade_policy: ReadPolicy = ReadPolicy.LAZY_CACHED,
) -> Graph:
    """Declare the full 25-output W_COMP graph using generic Builder APIs."""
    g = Graph(name, layout=layout)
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

    g.output("mid", mid, policy=quote_policy)
    g.output("spread", spread, policy=quote_policy)
    g.output("obi_l1", obi_l1, policy=quote_policy)
    g.output("ema_mid_20", ema_mid_20, policy=quote_policy)

    # Trade passively samples latest Quote mid (Quote updates do NOT trigger Trade windows)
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
        g.output(f"vwap_{win}", vwap[win], policy=trade_policy)
        g.output(f"mean_px_{win}", mean_px[win], policy=trade_policy)
        g.output(f"std_px_{win}", std_px[win], policy=trade_policy)
        g.output(f"min_px_{win}", min_px[win], policy=trade_policy)
        g.output(f"max_px_{win}", max_px[win], policy=trade_policy)
        g.output(f"net_flow_{win}", net_flow[win], policy=trade_policy)
        g.output(f"mean_mid_dev_{win}", mean_mid_dev[win], policy=trade_policy)

    return g


def generate_w_comp_variant(
    name: str,
    layout: LayoutPolicy,
    quote_policy: ReadPolicy,
    trade_policy: ReadPolicy,
    output_dir: Optional[Path] = None,
) -> CodegenResult:
    g = build_w_comp_graph(name=name, layout=layout, quote_policy=quote_policy, trade_policy=trade_policy)
    return generate_cpp(g.build(), output_dir=output_dir)


def main() -> None:
    res = generate_w_comp_variant(
        name="WCompHotColdSelective",
        layout=LayoutPolicy.HOT_COLD_SPLIT,
        quote_policy=ReadPolicy.DEFERRED,
        trade_policy=ReadPolicy.LAZY_CACHED,
    )
    print(res.header_code)


if __name__ == "__main__":
    main()
