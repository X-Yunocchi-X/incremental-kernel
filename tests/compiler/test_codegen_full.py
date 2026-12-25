"""Full C++17 AOT Codegen end-to-end native tests (Step 6.5).

Actually compiles and executes auto-generated C++17 headers with the host C++17
compiler (MSVC 19.44 /O2 /arch:AVX2 /std:c++17 /W4 /WX on Windows, or g++/clang++),
verifying:
1. Non-W_COMP 3-event business graph covering all ops, missing-value recovery
   (including Min/Max & Variance/Stddev), INT8 passive sources, EMA/rolling
   combinations (including NaN warmup propagation), constant-window exact zero
   variance, mixed Eager/Deferred/LazyCached policies, pre-first-event Count+1
   init, repeated reads, reset() consistency, multi-key isolation, and AoS vs
   HotColdSplit equivalence against an independent naive Python reference.
2. Full 25-output W_COMP across all 5 required configurations (AoS Deferred,
   AoS Eager, AoS LazyCached, AoS Selective, HotColdSplit Selective) replayed
   on real LOBSTER AAPL data (29,724 events x 25 outputs x 5 configs =
   3,715,500 output comparison points) against the independent Python reference.

Run with:
    python -m unittest discover -s tests/compiler -v
"""
from __future__ import annotations

import math
import struct
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

from compiler import (
    DType,
    Graph,
    LayoutPolicy,
    ReadPolicy,
    generate_cpp,
)
from examples.w_comp_codegen_demo import generate_w_comp_variant
from tests.compiler.test_codegen import BUILD_DIR, ROOT, compile_and_run_cpp

LOBSTER_IKEV = ROOT / "build" / "async_baseline" / "data" / "lobster_aapl_real.ikev"


def _compare_binary_outputs(
    actual_bytes: bytes,
    expected_rows: List[List[float]],
    atol: float = 1e-8,
) -> Tuple[int, int, float, float]:
    """Point-by-point comparison against independent Python reference.

    Returns: (total_points, nan_matches, max_abs_err, max_rel_err).
    """
    num_rows = len(expected_rows)
    num_cols = len(expected_rows[0])
    total = num_rows * num_cols
    if len(actual_bytes) != total * 8:
        raise AssertionError(f"Output byte length mismatch: got {len(actual_bytes)}, expected {total * 8}")
    actual = struct.unpack(f"<{total}d", actual_bytes)

    nan_matches = 0
    max_abs = 0.0
    max_rel = 0.0
    idx = 0
    for r in range(num_rows):
        exp_r = expected_rows[r]
        for c in range(num_cols):
            a = actual[idx]
            e = exp_r[c]
            idx += 1
            if math.isnan(e):
                if not math.isnan(a):
                    raise AssertionError(f"Row {r} col {c}: expected NaN, got {a!r}")
                nan_matches += 1
            else:
                if math.isnan(a):
                    raise AssertionError(f"Row {r} col {c}: expected {e!r}, got NaN")
                err = abs(a - e)
                if err > max_abs:
                    max_abs = err
                if abs(e) > 1e-9:
                    rel = err / abs(e)
                    if rel > max_rel:
                        max_rel = rel
                if err > atol:
                    raise AssertionError(
                        f"Row {r} col {c}: mismatch actual={a!r} vs expected={e!r} (abs_err={err:.3e} > {atol:.3e})"
                    )
    return total, nan_matches, max_abs, max_rel


def _build_three_event_business_graph(name: str, layout: LayoutPolicy) -> Graph:
    """Non-W_COMP 3-event business graph covering all Step 6.5 capabilities."""
    g = Graph(name, layout=layout)
    book = g.event("book", expected_freq=0.60)
    tick = g.event("tick", expected_freq=0.35)
    funding = g.event("funding", expected_freq=0.05)

    b_bid = book.field("bid")
    b_ask = book.field("ask")
    b_tag = book.field("tag", DType.INT8)

    t_px = tick.field("px")
    t_qty = tick.field("qty")

    f_rate = funding.field("rate")

    # Book side: mid + rolling mean (used as stateful passive source!)
    b_mid = 0.5 * (b_bid + b_ask)
    wb = g.count_windows(book, [3])
    b_mid_mean3 = wb.mean(b_mid)[3]

    # Passive sources from 2 distinct events, including INT8 direct field & stateful rolling mean
    lat_mid = g.latest(b_mid)
    lat_tag = g.latest(b_tag)  # INT8 direct field passive source (must NOT read 0 before arrival)
    lat_bmean = g.latest(b_mid_mean3)  # Stateful rolling stat as passive source
    lat_fund = g.latest(f_rate)

    # Explicit sample_on + mixed active/passive expression
    sampled_fund = g.sample_on(tick, lat_fund)
    tick_edge = (t_px - lat_mid) + sampled_fund

    # Chained EMA & rolling consuming EMA
    ema1 = g.ema(t_px, alpha=0.5)
    ema2 = g.ema(ema1 + 1.0, alpha=0.25)

    # Tick windows [4, 12] (mixed capacities: some inputs only use W=4 -> count_modulo!)
    wt = g.count_windows(tick, [4, 12])
    m_px = wt.moments(t_px)
    e_px = wt.extrema(t_px)

    # Missing-value rolling recovery on cross-event tick_edge (Sum, Mean, Var, Std, Min, Max)
    m_edge = wt.moments(tick_edge)
    e_edge = wt.extrema(tick_edge)
    sum_edge4 = wt.sum(tick_edge)[4]

    # Rolling consuming EMA + EMA consuming rolling (tests P2 + NaN warmup propagation)
    sum_ema2_4 = wt.sum(ema2)[4]
    ema_of_roll_mean = g.ema(m_px.mean()[4], alpha=0.5)

    # Outputs mixing EAGER, DEFERRED, and LAZY_CACHED (including shared node & Count+1 init!)
    g.output("b_mid_def", b_mid, policy=ReadPolicy.DEFERRED)
    g.output("b_mid_eager", b_mid, policy=ReadPolicy.EAGER)
    g.output("px_mean4_lazy", m_px.mean()[4], policy=ReadPolicy.LAZY_CACHED)
    g.output("px_var4_def", m_px.variance()[4], policy=ReadPolicy.DEFERRED)
    g.output("px_std12_eager", m_px.stddev()[12], policy=ReadPolicy.EAGER)
    g.output("px_min4_lazy", e_px.min()[4], policy=ReadPolicy.LAZY_CACHED)
    g.output("px_max12_lazy", e_px.max()[12], policy=ReadPolicy.LAZY_CACHED)
    g.output("edge_sum4_lazy", sum_edge4, policy=ReadPolicy.LAZY_CACHED)
    g.output("edge_var4_lazy", m_edge.variance()[4], policy=ReadPolicy.LAZY_CACHED)
    g.output("edge_min4_def", e_edge.min()[4], policy=ReadPolicy.DEFERRED)
    g.output("edge_max4_eager", e_edge.max()[4], policy=ReadPolicy.EAGER)
    g.output("sampled_fund_def", sampled_fund, policy=ReadPolicy.DEFERRED)
    g.output("sampled_tag_lazy", g.sample_on(tick, lat_tag), policy=ReadPolicy.LAZY_CACHED)
    g.output("sampled_bmean_eager", g.sample_on(tick, lat_bmean), policy=ReadPolicy.EAGER)
    g.output("sum_ema2_4_lazy", sum_ema2_4, policy=ReadPolicy.LAZY_CACHED)
    g.output("ema_of_roll_mean_def", ema_of_roll_mean, policy=ReadPolicy.DEFERRED)
    g.output("cnt4_plus_1_lazy", wt.count(t_px)[4] + 1.0, policy=ReadPolicy.LAZY_CACHED)
    g.output("cnt4_plus_1_eager", wt.count(t_px)[4] + 1.0, policy=ReadPolicy.EAGER)
    g.output("const_neg_zero_eager", g.const(-0.0), policy=ReadPolicy.EAGER)
    g.output("qty_sum4_def", wt.sum(t_qty)[4], policy=ReadPolicy.DEFERRED)
    return g


class TestFullCodegenAndWComp(unittest.TestCase):
    def test_01_three_event_business_graph_full_features_and_aos_vs_hotcold(self) -> None:
        """Full non-W_COMP 3-event graph: all ops, missing recovery, 3 policies, reset, AoS == HotCold."""
        work_dir = BUILD_DIR / "full_three_event"
        g_aos = _build_three_event_business_graph("BizAosKernel", LayoutPolicy.AOS)
        g_hc = _build_three_event_business_graph("BizHotColdKernel", LayoutPolicy.HOT_COLD_SPLIT)

        ir_aos = g_aos.build()
        cg_aos = generate_cpp(ir_aos, output_dir=work_dir)
        # Determinism check
        self.assertEqual(cg_aos.header_code, generate_cpp(ir_aos).header_code)

        cg_hc = generate_cpp(g_hc.build(), output_dir=work_dir)
        # Verify HotColdSplit has both HotState and ColdState
        self.assertIn("struct HotState", cg_hc.header_code)
        self.assertIn("struct ColdState", cg_hc.header_code)

        # Build a deterministic multi-key (K=3) event trace exercising:
        # - Pre-first-event reads (Count+1 == 1.0, -0.0, NaN for unarrived fields/windows/sample_on)
        # - Ticks arriving BEFORE book/funding (creates missing samples in tick_edge)
        # - Book & funding arriving -> missing samples later evicted -> Sum/Var/Min/Max recover!
        # - Constant price run (length 14) -> exact zero variance/stddev (== 0.0)
        # - Multiple ring wraps (>3x on W=12, >10x on W=4)
        # - Repeated reads & reset() followed by replay
        K = 3
        ops: List[Tuple] = [("read", 0), ("read", 1), ("read", 2)]

        # Phase 1: Ticks BEFORE book/funding on all 3 keys (2 ticks each -> missing samples)
        for rep in range(2):
            for k in range(K):
                ops.append(("tick", k, 100.0 + k * 10.0 + rep, 5.0 + rep))
                ops.append(("read", k))

        # Phase 2: Book arrives (3 times per key so b_mid_mean3 warms up) + Funding arrives
        for rep in range(3):
            for k in range(K):
                b = 100.0 + k * 10.0 + rep * 0.5
                ops.append(("book", k, b, b + 0.2, 1 if rep % 2 == 0 else -1))
                ops.append(("read", k))
        for k in range(K):
            ops.append(("funding", k, 0.01 * (k + 1)))
            ops.append(("read", k))

        # Phase 3: 14 constant-price ticks per key (tests exact 0.0 variance & missing recovery!)
        for rep in range(14):
            for k in range(K):
                ops.append(("tick", k, 200.0 + k * 50.0, 2.0))
                ops.append(("read", k))
                if rep in (2, 13):
                    ops.append(("read", k))  # Repeated read

        # Phase 4: 24 varying ticks interleaved with book/funding updates (>3x wrap on W=12)
        for rep in range(24):
            for k in range(K):
                if rep % 3 == 0:
                    b = 200.0 + k * 50.0 + (rep % 5) * 0.25
                    ops.append(("book", k, b, b + 0.5, 2))
                if rep % 5 == 0:
                    ops.append(("funding", k, 0.02 + 0.001 * rep))
                px_v = 200.0 + k * 50.0 + ((rep * 7 + k) % 11) * 0.3
                qty_v = 1.0 + (rep % 4)
                ops.append(("tick", k, px_v, qty_v))
                ops.append(("read", k))

        # Phase 5: reset() and replay first 12 ops to verify clean reset semantics
        full_ops = ops + [("reset",)] + ops[:18]

        # Independent naive Python O(W) reference
        def run_python_ref(trace: List[Tuple]) -> List[List[float]]:
            b_mid_h: List[List[float]] = [[] for _ in range(K)]
            b_last_mid = [math.nan] * K
            b_last_tag = [math.nan] * K
            b_last_mean3 = [math.nan] * K
            f_last_rate = [math.nan] * K

            t_px_h: List[List[float]] = [[] for _ in range(K)]
            t_qty_h: List[List[float]] = [[] for _ in range(K)]
            t_edge_h: List[List[float]] = [[] for _ in range(K)]
            t_ema2_h: List[List[float]] = [[] for _ in range(K)]

            ema1_v = [math.nan] * K
            ema1_init = [False] * K
            ema2_v = [math.nan] * K
            ema2_init = [False] * K
            ema_rm_v = [math.nan] * K
            ema_rm_init = [False] * K

            snap_fund = [math.nan] * K
            snap_tag = [math.nan] * K
            snap_bmean = [math.nan] * K

            rows: List[List[float]] = []

            def reset_all() -> None:
                for i in range(K):
                    b_mid_h[i].clear()
                    b_last_mid[i] = math.nan
                    b_last_tag[i] = math.nan
                    b_last_mean3[i] = math.nan
                    f_last_rate[i] = math.nan
                    t_px_h[i].clear()
                    t_qty_h[i].clear()
                    t_edge_h[i].clear()
                    t_ema2_h[i].clear()
                    ema1_v[i] = math.nan
                    ema1_init[i] = False
                    ema2_v[i] = math.nan
                    ema2_init[i] = False
                    ema_rm_v[i] = math.nan
                    ema_rm_init[i] = False
                    snap_fund[i] = math.nan
                    snap_tag[i] = math.nan
                    snap_bmean[i] = math.nan

            for op in trace:
                kind = op[0]
                if kind == "reset":
                    reset_all()
                elif kind == "book":
                    _, k, bid, ask, tag = op
                    m = 0.5 * (bid + ask)
                    b_mid_h[k].append(m)
                    b_last_mid[k] = m
                    b_last_tag[k] = float(tag)
                    b_last_mean3[k] = (sum(b_mid_h[k][-3:]) / 3.0) if len(b_mid_h[k]) >= 3 else math.nan
                elif kind == "funding":
                    _, k, rate = op
                    f_last_rate[k] = rate
                elif kind == "tick":
                    _, k, px, qty = op
                    snap_fund[k] = f_last_rate[k]
                    snap_tag[k] = b_last_tag[k]
                    snap_bmean[k] = b_last_mean3[k]
                    edge = (px - b_last_mid[k]) + snap_fund[k]

                    # ema1 -> ema2 (before rolling)
                    if not ema1_init[k]:
                        ema1_v[k] = px
                        ema1_init[k] = True
                    else:
                        ema1_v[k] = 0.5 * px + 0.5 * ema1_v[k]
                    e1_plus = ema1_v[k] + 1.0
                    if not ema2_init[k]:
                        ema2_v[k] = e1_plus
                        ema2_init[k] = True
                    else:
                        ema2_v[k] = 0.25 * e1_plus + 0.75 * ema2_v[k]

                    t_px_h[k].append(px)
                    t_qty_h[k].append(qty)
                    t_edge_h[k].append(edge)
                    t_ema2_h[k].append(ema2_v[k])

                    # Post-rolling EMA consuming m_px.mean()[4] (preserves EmaState NaN init!)
                    rm4 = (sum(t_px_h[k][-4:]) / 4.0) if len(t_px_h[k]) >= 4 else math.nan
                    if not ema_rm_init[k]:
                        ema_rm_v[k] = rm4
                        ema_rm_init[k] = True
                    else:
                        ema_rm_v[k] = 0.5 * rm4 + 0.5 * ema_rm_v[k]

                elif kind == "read":
                    _, k = op
                    nt = len(t_px_h[k])
                    px_m4 = (sum(t_px_h[k][-4:]) / 4.0) if nt >= 4 else math.nan
                    if nt >= 4:
                        seg = t_px_h[k][-4:]
                        px_v4 = 0.0 if all(x == seg[0] for x in seg) else sum((x - px_m4) ** 2 for x in seg) / 3.0
                    else:
                        px_v4 = math.nan
                    if nt >= 12:
                        seg12 = t_px_h[k][-12:]
                        m12 = sum(seg12) / 12.0
                        v12 = 0.0 if all(x == seg12[0] for x in seg12) else sum((x - m12) ** 2 for x in seg12) / 11.0
                        px_s12 = math.sqrt(max(0.0, v12))
                    else:
                        px_s12 = math.nan
                    px_min4 = min(t_px_h[k][-4:]) if nt >= 4 else math.nan
                    px_max12 = max(t_px_h[k][-12:]) if nt >= 12 else math.nan

                    if nt >= 4 and not any(math.isnan(x) for x in t_edge_h[k][-4:]):
                        se = t_edge_h[k][-4:]
                        e_sum4 = sum(se)
                        em4 = e_sum4 / 4.0
                        e_var4 = 0.0 if all(x == se[0] for x in se) else sum((x - em4) ** 2 for x in se) / 3.0
                        e_min4 = min(se)
                        e_max4 = max(se)
                    else:
                        e_sum4 = e_var4 = e_min4 = e_max4 = math.nan

                    se2_4 = sum(t_ema2_h[k][-4:]) if nt >= 4 else math.nan
                    c4p1 = float(min(nt, 4)) + 1.0
                    qs4 = sum(t_qty_h[k][-4:]) if nt >= 4 else math.nan

                    rows.append([
                        b_last_mid[k],
                        b_last_mid[k],
                        px_m4,
                        px_v4,
                        px_s12,
                        px_min4,
                        px_max12,
                        e_sum4,
                        e_var4,
                        e_min4,
                        e_max4,
                        snap_fund[k],
                        snap_tag[k],
                        snap_bmean[k],
                        se2_4,
                        ema_rm_v[k],
                        c4p1,
                        c4p1,
                        -0.0,
                        qs4,
                    ])
            return rows

        expected_rows = run_python_ref(full_ops)

        # Generate C++ driver executing BOTH AoS and HotColdSplit and asserting bitwise equality
        cpp_calls: List[str] = []
        for op in full_ops:
            if op[0] == "reset":
                cpp_calls.append("    ka.reset(); kh.reset();")
            elif op[0] == "book":
                _, k, bid, ask, tag = op
                cpp_calls.append(
                    f"    ka.on_book({k}u, {bid!r}, {ask!r}, static_cast<int8_t>({tag})); "
                    f"kh.on_book({k}u, {bid!r}, {ask!r}, static_cast<int8_t>({tag}));"
                )
            elif op[0] == "funding":
                _, k, rate = op
                cpp_calls.append(f"    ka.on_funding({k}u, {rate!r}); kh.on_funding({k}u, {rate!r});")
            elif op[0] == "tick":
                _, k, px, qty = op
                cpp_calls.append(f"    ka.on_tick({k}u, {px!r}, {qty!r}); kh.on_tick({k}u, {px!r}, {qty!r});")
            elif op[0] == "read":
                _, k = op
                cpp_calls.append(
                    f"    ka.read_features({k}u, ra); kh.read_features({k}u, rh); "
                    f"if (std::memcmp(ra, rh, sizeof(ra)) != 0) {{ std::fprintf(stderr, \"AoS != HotCold\\n\"); return 2; }} "
                    f"std::fwrite(ra, sizeof(double), 20, stdout);"
                )

        driver = (
            '#include "BizAosKernel.hpp"\n'
            '#include "BizHotColdKernel.hpp"\n'
            '#include <cstdio>\n'
            '#include <cstring>\n'
            '#ifdef _WIN32\n'
            '#include <fcntl.h>\n'
            '#include <io.h>\n'
            '#endif\n'
            'int main() {\n'
            '#ifdef _WIN32\n'
            '    _setmode(_fileno(stdout), _O_BINARY);\n'
            '#endif\n'
            '    BizAosKernel ka(3);\n'
            '    BizHotColdKernel kh(3);\n'
            '    double ra[BizAosKernel::kNumOutputs];\n'
            '    double rh[BizHotColdKernel::kNumOutputs];\n'
            + "\n".join(cpp_calls)
            + "\n    return 0;\n}\n"
        )

        raw_out = compile_and_run_cpp("full_three_event", driver, work_dir)
        total, nan_cnt, max_abs, max_rel = _compare_binary_outputs(raw_out, expected_rows, atol=1e-9)
        self.assertGreater(total, 2000)
        self.assertGreater(nan_cnt, 0)
        self.assertLess(max_abs, 1e-9)

        # Verify exact 0.0 variance/stddev on constant run & -0.0 sign bit & EMA-of-rolling NaN propagation
        unpacked = struct.unpack(f"<{total}d", raw_out)
        # Pre-first-event row 0: cnt4_plus_1_lazy (16) == 1.0, cnt4_plus_1_eager (17) == 1.0, const_neg_zero (18) == -0.0
        self.assertEqual(unpacked[16], 1.0)
        self.assertEqual(unpacked[17], 1.0)
        self.assertEqual(math.copysign(1.0, unpacked[18]), -1.0)
        # Check at least one exact 0.0 variance and stddev occurred during the constant run
        vars_col = [unpacked[r * 20 + 3] for r in range(len(expected_rows))]
        stds_col = [unpacked[r * 20 + 4] for r in range(len(expected_rows))]
        self.assertIn(0.0, vars_col)
        self.assertIn(0.0, stds_col)
        # Verify EMA consuming rolling_mean preserves NaN from warmup (first sample was NaN -> stays NaN)
        ema_rm_col = [unpacked[r * 20 + 15] for r in range(len(expected_rows))]
        self.assertTrue(all(math.isnan(v) for v in ema_rm_col))

    def test_02_w_comp_all_5_configs_real_lobster_aapl_3_7m_points(self) -> None:
        """Full 25-output W_COMP across all 5 configs on real LOBSTER AAPL (3,715,500 points)."""
        if not LOBSTER_IKEV.exists():
            self.skipTest(f"Real LOBSTER AAPL file not found: {LOBSTER_IKEV}")

        work_dir = BUILD_DIR / "w_comp_5_configs"
        configs = [
            ("WCompAosDeferred", LayoutPolicy.AOS, ReadPolicy.DEFERRED, ReadPolicy.DEFERRED),
            ("WCompAosEager", LayoutPolicy.AOS, ReadPolicy.EAGER, ReadPolicy.EAGER),
            ("WCompAosLazy", LayoutPolicy.AOS, ReadPolicy.LAZY_CACHED, ReadPolicy.LAZY_CACHED),
            ("WCompAosSelective", LayoutPolicy.AOS, ReadPolicy.DEFERRED, ReadPolicy.LAZY_CACHED),
            ("WCompHotColdSelective", LayoutPolicy.HOT_COLD_SPLIT, ReadPolicy.DEFERRED, ReadPolicy.LAZY_CACHED),
        ]

        results = {}
        for name, layout, qp, tp in configs:
            res = generate_w_comp_variant(name, layout, qp, tp, output_dir=work_dir)
            results[name] = res

        # Verify HotColdSplit on_quote NEVER touches cold_
        hc_code = results["WCompHotColdSelective"].header_code
        q_start = hc_code.index("inline void on_quote(")
        t_start = hc_code.index("inline void on_trade(")
        on_quote_src = hc_code[q_start:t_start]
        self.assertNotIn("cold_", on_quote_src)
        self.assertNotIn("ColdState", on_quote_src)

        # Compute independent Python W_COMP reference over all 29,724 real LOBSTER AAPL events
        from benchmarks.async_baseline.common.event_gen_and_ref import compute_reference

        ref_arr = compute_reference("w_comp", LOBSTER_IKEV, read_every=1)
        self.assertEqual(ref_arr.shape, (29724, 25))
        ref_rows = ref_arr.tolist()

        # Compile ONE C++17 driver running all 5 auto-generated W_COMP kernels on lobster_aapl_real.ikev
        ikev_cpp_path = str(LOBSTER_IKEV).replace("\\", "/")
        driver = f'''
#include "benchmarks/async_baseline/common/event_wire.hpp"
#include "WCompAosDeferred.hpp"
#include "WCompAosEager.hpp"
#include "WCompAosLazy.hpp"
#include "WCompAosSelective.hpp"
#include "WCompHotColdSelective.hpp"

#include <cstdio>
#include <fstream>
#include <string>

template <typename Kernel>
static void run_and_dump(const ik_async::EventStream &es, const std::string &out_path) {{
    Kernel k(es.num_keys);
    std::ofstream ofs(out_path, std::ios::binary);
    double row[25];
    for (const auto &ev : es.events) {{
        if (ev.kind == ik_async::EVENT_QUOTE) {{
            k.on_quote(ev.key_id, ev.f0, ev.f1, ev.f2, ev.f3);
        }} else {{
            k.on_trade(ev.key_id, ev.f0, ev.f1, ev.trade_side);
        }}
        k.read_features(ev.key_id, row);
        ofs.write(reinterpret_cast<const char *>(row), sizeof(row));
    }}
}}

int main() {{
    auto es = ik_async::load_event_stream("{ikev_cpp_path}");
    std::printf("SIZES %zu %zu %zu %zu %zu %zu %zu\\n",
        WCompAosDeferred::state_bytes_per_key(),
        WCompAosEager::state_bytes_per_key(),
        WCompAosLazy::state_bytes_per_key(),
        WCompAosSelective::state_bytes_per_key(),
        WCompHotColdSelective::state_bytes_per_key(),
        WCompHotColdSelective::hot_state_bytes_per_key(),
        WCompHotColdSelective::cold_state_bytes_per_key());
    run_and_dump<WCompAosDeferred>(es, "{(work_dir / 'out_aos_def.bin').as_posix()}");
    run_and_dump<WCompAosEager>(es, "{(work_dir / 'out_aos_eager.bin').as_posix()}");
    run_and_dump<WCompAosLazy>(es, "{(work_dir / 'out_aos_lazy.bin').as_posix()}");
    run_and_dump<WCompAosSelective>(es, "{(work_dir / 'out_aos_sel.bin').as_posix()}");
    run_and_dump<WCompHotColdSelective>(es, "{(work_dir / 'out_hc_sel.bin').as_posix()}");
    return 0;
}}
'''
        stdout_bytes = compile_and_run_cpp("w_comp_5_configs", driver, work_dir)
        stdout_str = stdout_bytes.decode("utf-8").strip()
        self.assertTrue(stdout_str.startswith("SIZES "))

        dump_files = [
            ("WCompAosDeferred", work_dir / "out_aos_def.bin"),
            ("WCompAosEager", work_dir / "out_aos_eager.bin"),
            ("WCompAosLazy", work_dir / "out_aos_lazy.bin"),
            ("WCompAosSelective", work_dir / "out_aos_sel.bin"),
            ("WCompHotColdSelective", work_dir / "out_hc_sel.bin"),
        ]

        total_points_all = 0
        for name, fpath in dump_files:
            raw = fpath.read_bytes()
            pts, nans, max_abs, max_rel = _compare_binary_outputs(raw, ref_rows, atol=1e-6)
            total_points_all += pts
            self.assertEqual(pts, 29724 * 25)
            self.assertLess(max_abs, 1e-6, msg=f"{name} max_abs={max_abs}")
            self.assertLess(max_rel, 1e-9, msg=f"{name} max_rel={max_rel}")

        self.assertEqual(total_points_all, 3715500)


if __name__ == "__main__":
    unittest.main()
