"""Step 8 targeted regression tests & strict bitwise V0-vs-V3 equivalence checks.

Covers all 10 required regression categories:
  1. Same window, different history sources (shares guard & index, NOT old sample)
  2. Same window, same history source (RollingSum + ShiftedMoments share single old load)
  3. Different buffer capacities & index modes (cursor_direct vs count_modulo)
  4. Multiple window families on the same event
  5. Warmup boundaries & multiple ring wraps
  6. Shared missing-mask ring & numeric ring (shares index, distinct buffers/types)
  7. Multi-event presence isolation (FLOAT64 + INT8 mixed fields)
  8. Same-event & rolling-source latest publication ordering (NOT unsafely merged)
  9. Pre-first-event read, LazyCached invalidation, and reset()
 10. Both AoS and HotColdSplit layouts + pre-built KernelPlan consistency
 11. Strict IEEE-754 bitwise equivalence (including +0.0/-0.0; NaN positions matched separately)
     between V0 (Step 7 baseline) and V3 (both Step 8 optimizations enabled).
"""
from __future__ import annotations

import math
import struct
import unittest
from pathlib import Path

from compiler import DType, Graph, LayoutPolicy, ReadPolicy, generate_cpp, plan_kernel
from examples.w_comp_codegen_demo import build_w_comp_graph
from tests.compiler.test_codegen import BUILD_DIR, ROOT, compile_and_run_cpp

LOBSTER_IKEV = ROOT / "build" / "async_baseline" / "data" / "lobster_aapl_real.ikev"


def assert_bitwise_equal_stream(raw_a: bytes, raw_b: bytes) -> int:
    """Assert exact bit-level IEEE-754 equality for all non-NaN doubles (incl. +0.0/-0.0)
    and exact position equality for all NaNs. Returns total double count checked.
    """
    if len(raw_a) != len(raw_b) or (len(raw_a) % 8 != 0):
        raise AssertionError(f"Byte length mismatch: {len(raw_a)} vs {len(raw_b)}")
    n = len(raw_a) // 8
    da = struct.unpack(f"<{n}d", raw_a)
    db = struct.unpack(f"<{n}d", raw_b)
    for i in range(n):
        a, b = da[i], db[i]
        if math.isnan(a) or math.isnan(b):
            if not (math.isnan(a) and math.isnan(b)):
                raise AssertionError(f"NaN mismatch at index {i}: {a!r} vs {b!r}")
        else:
            ba = raw_a[i * 8 : (i + 1) * 8]
            bb = raw_b[i * 8 : (i + 1) * 8]
            if ba != bb:
                raise AssertionError(
                    f"Bitwise mismatch at index {i}: a={a!r} ({ba.hex()}) vs b={b!r} ({bb.hex()})"
                )
    return n


class TestStep8CodegenOptimizations(unittest.TestCase):
    def test_01_evict_dedup_and_presence_merge_structural_invariants(self) -> None:
        """Verify structural dedup counts and HotState compression on W_COMP."""
        g_hc = build_w_comp_graph("WCompStep8Hc", LayoutPolicy.HOT_COLD_SPLIT, ReadPolicy.DEFERRED, ReadPolicy.LAZY_CACHED)
        ir = g_hc.build()

        v0 = generate_cpp(ir, _dedup_evict=False, _merge_event_presence=False, _sort_struct_fields=False)
        v3 = generate_cpp(ir, _dedup_evict=True, _merge_event_presence=True, _sort_struct_fields=True)

        # P0-1: In W_COMP on_trade, 3 windows (10, 50, 200) -> only 3 evict_index calls (down from 18!)
        self.assertEqual(v0.header_code.count("evict_index("), 18)
        self.assertEqual(v3.header_code.count("evict_index("), 3)
        self.assertEqual(v3.header_code.count("ev_wf0_cursor_w10 ="), 1)
        self.assertEqual(v3.header_code.count("ev_wf0_cursor_w50 ="), 1)
        self.assertEqual(v3.header_code.count("ev_wf0_cursor_w200 ="), 1)

        # P0-2: Quote's 4 field_slots + cross-event passive_source (mid) share ONE bool `has_ev_quote`
        self.assertIn("bool has_ev_quote = false;", v3.header_code)
        self.assertNotIn("has_value", v3.header_code)
        # on_quote sets has_ev_quote = true ONCE and never touches cold_
        q_body = v3.header_code[v3.header_code.index("on_quote(") : v3.header_code.index("on_trade(")]
        self.assertEqual(q_body.count("h.has_ev_quote = true;"), 1)
        self.assertNotIn("cold_", q_body)

        # Pre-built KernelPlan consistency: passing V0 plan into generate_cpp() must NOT break it
        plan_v0 = plan_kernel(ir, _merge_event_presence=False)
        cg_from_plan = generate_cpp(plan_v0, _dedup_evict=True, _merge_event_presence=True)
        self.assertIn("has_value", cg_from_plan.header_code)
        self.assertNotIn("has_ev_quote", cg_from_plan.header_code)

    def test_02_ten_targeted_scenarios_and_strict_bitwise_v0_vs_v3(self) -> None:
        """All 10 regression scenarios compiled & executed natively, asserting bitwise V0 == V3."""
        def make_graph(name: str, layout: LayoutPolicy) -> Graph:
            g = Graph(name, layout=layout)
            q = g.event("quote", expected_freq=0.7)
            t = g.event("trade", expected_freq=0.3)

            q_px = q.field("px")
            q_tag = q.field("tag", DType.INT8)
            t_px = t.field("px")
            t_qty = t.field("qty")
            t_side = t.field("side", DType.INT8)

            # Two distinct window families on the same event `trade`
            wf_a = g.count_windows(t, [4, 12])
            wf_b = g.count_windows(t, [4, 8])

            # Same window (W=4), SAME history source (t_px): RollingSum + ShiftedMoments -> 1 old load
            sum_px4 = wf_a.sum(t_px)[4]
            mom_px4 = wf_a.moments(t_px)
            # Same window (W=4), DIFFERENT history source (t_qty, cap=4 -> count_modulo vs cap=12 -> cursor_direct)
            sum_qty4 = wf_a.sum(t_qty)[4]
            # Second window family on same event (W=4)
            sum_px_b4 = wf_b.sum(t_px)[4]
            # Cross-event passive sources:
            # 1) Non-rolling cross-event (safe to merge into has_ev_quote)
            lat_qpx = g.latest(q_px)
            lat_qtag = g.latest(q_tag)
            # 2) Rolling source on quote (must NOT merge into has_ev_quote!)
            wq = g.count_windows(q, [3])
            q_mean3 = wq.mean(q_px)[3]
            lat_qmean3 = g.latest(q_mean3)

            # Shared missing-mask ring + numeric ring on W=4 (shares index, distinct double/uint8 buffers)
            diff = t_px - lat_qpx
            sum_diff4 = wf_a.sum(diff)[4]
            var_diff4 = wf_a.variance(diff)[4]
            min_diff4 = wf_a.min(diff)[4]

            # Outputs covering all 3 policies, INT8 fields, +0.0/-0.0, rolling passive source
            g.output("q_px_def", q_px, policy=ReadPolicy.DEFERRED)
            g.output("q_tag_eager", q_tag, policy=ReadPolicy.EAGER)
            g.output("t_side_lazy", t_side, policy=ReadPolicy.LAZY_CACHED)
            g.output("sum_px4_lazy", sum_px4, policy=ReadPolicy.LAZY_CACHED)
            g.output("mean_px4_def", mom_px4.mean()[4], policy=ReadPolicy.DEFERRED)
            g.output("std_px4_eager", mom_px4.stddev()[4], policy=ReadPolicy.EAGER)
            g.output("std_px12_lazy", mom_px4.stddev()[12], policy=ReadPolicy.LAZY_CACHED)
            g.output("sum_qty4_def", sum_qty4, policy=ReadPolicy.DEFERRED)
            g.output("sum_px_b4_lazy", sum_px_b4, policy=ReadPolicy.LAZY_CACHED)
            g.output("sum_diff4_lazy", sum_diff4, policy=ReadPolicy.LAZY_CACHED)
            g.output("var_diff4_def", var_diff4, policy=ReadPolicy.DEFERRED)
            g.output("min_diff4_eager", min_diff4, policy=ReadPolicy.EAGER)
            g.output("samp_qtag_def", g.sample_on(t, lat_qtag), policy=ReadPolicy.DEFERRED)
            g.output("samp_qmean3_lazy", g.sample_on(t, lat_qmean3), policy=ReadPolicy.LAZY_CACHED)
            g.output("pos_zero", g.const(0.0), policy=ReadPolicy.EAGER)
            g.output("neg_zero", g.const(-0.0), policy=ReadPolicy.LAZY_CACHED)
            return g

        work_dir = BUILD_DIR / "step8_regressions"
        for layout, tag in [(LayoutPolicy.AOS, "Aos"), (LayoutPolicy.HOT_COLD_SPLIT, "Hc")]:
            ir0 = make_graph(f"RegV0{tag}", layout).build()
            ir3 = make_graph(f"RegV3{tag}", layout).build()
            c0 = generate_cpp(ir0, work_dir, _dedup_evict=False, _merge_event_presence=False, _sort_struct_fields=False)
            c3 = generate_cpp(ir3, work_dir, _dedup_evict=True, _merge_event_presence=True, _sort_struct_fields=True)

            # Verify rolling passive source `latest_src_` for q_mean3 kept its own `has_value`
            self.assertIn("has_value", c3.header_code)

            driver = f'''
#include "{c0.header_filename}"
#include "{c3.header_filename}"
#include <cstdio>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
int main() {{
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    RegV0{tag} k0(3);
    RegV3{tag} k3(3);
    double r0[16], r3[16];
    auto emit = [&](uint32_t k) {{
        k0.read_features(k, r0);
        k3.read_features(k, r3);
        std::fwrite(r0, sizeof(double), 16, stdout);
        std::fwrite(r3, sizeof(double), 16, stdout);
    }};
    // Pre-first-event reads
    emit(0); emit(1); emit(2);
    // Trades before quotes (missing samples)
    for (int i = 0; i < 6; ++i) {{
        uint32_t k = static_cast<uint32_t>(i % 3);
        k0.on_trade(k, 100.0 + i, 5.0 + i, static_cast<int8_t>(i % 2 ? 1 : -1));
        k3.on_trade(k, 100.0 + i, 5.0 + i, static_cast<int8_t>(i % 2 ? 1 : -1));
        emit(k);
    }}
    // Interleaved quotes & trades across >4x wrap on W=12
    for (int i = 0; i < 150; ++i) {{
        uint32_t k = static_cast<uint32_t>(i % 3);
        if (i % 3 == 0) {{
            double qpx = 100.0 + k * 10.0 + (i % 7) * 0.25;
            int8_t qtag = static_cast<int8_t>((i % 5) - 2);
            k0.on_quote(k, qpx, qtag);
            k3.on_quote(k, qpx, qtag);
        }} else {{
            double tpx = 100.0 + k * 10.0 + (i % 11) * 0.1;
            double tqty = 2.0 + (i % 4);
            int8_t s = static_cast<int8_t>((i % 2) ? 1 : -1);
            k0.on_trade(k, tpx, tqty, s);
            k3.on_trade(k, tpx, tqty, s);
        }}
        emit(k);
        if (i == 20 || i == 95) emit(k); // repeated read
        if (i == 110) {{ k0.reset(); k3.reset(); emit(k); }}
    }}
    return 0;
}}
'''
            raw = compile_and_run_cpp(f"step8_reg_{tag}", driver, work_dir)
            # Interleaved [r0 (16 doubles), r3 (16 doubles)] per emit
            stride = 16 * 8
            buf0 = bytearray()
            buf3 = bytearray()
            for off in range(0, len(raw), stride * 2):
                buf0.extend(raw[off : off + stride])
                buf3.extend(raw[off + stride : off + stride * 2])
            checked = assert_bitwise_equal_stream(bytes(buf0), bytes(buf3))
            self.assertGreater(checked, 2400)

    def test_03_w_comp_lobster_aapl_bitwise_v0_vs_v3(self) -> None:
        """Strict IEEE-754 bitwise equivalence V0 == V3 across all 29,724 real LOBSTER AAPL events."""
        if not LOBSTER_IKEV.exists():
            self.skipTest(f"Missing LOBSTER AAPL data: {LOBSTER_IKEV}")
        work_dir = BUILD_DIR / "step8_wcomp_bitwise"
        ir0 = build_w_comp_graph("WCompBitV0", LayoutPolicy.HOT_COLD_SPLIT, ReadPolicy.DEFERRED, ReadPolicy.LAZY_CACHED).build()
        ir3 = build_w_comp_graph("WCompBitV3", LayoutPolicy.HOT_COLD_SPLIT, ReadPolicy.DEFERRED, ReadPolicy.LAZY_CACHED).build()
        c0 = generate_cpp(ir0, work_dir, _dedup_evict=False, _merge_event_presence=False, _sort_struct_fields=False)
        c3 = generate_cpp(ir3, work_dir, _dedup_evict=True, _merge_event_presence=True, _sort_struct_fields=True)

        ikev_str = str(LOBSTER_IKEV).replace("\\", "/")
        driver = f'''
#include "benchmarks/async_baseline/common/event_wire.hpp"
#include "{c0.header_filename}"
#include "{c3.header_filename}"
#include <cstdio>
#include <fstream>
int main() {{
    auto es = ik_async::load_event_stream("{ikev_str}");
    WCompBitV0 k0(es.num_keys);
    WCompBitV3 k3(es.num_keys);
    std::ofstream f0("{(work_dir / 'v0.bin').as_posix()}", std::ios::binary);
    std::ofstream f3("{(work_dir / 'v3.bin').as_posix()}", std::ios::binary);
    double r0[25], r3[25];
    // Pre-first-event read
    k0.read_features(0, r0); k3.read_features(0, r3);
    f0.write(reinterpret_cast<const char *>(r0), sizeof(r0));
    f3.write(reinterpret_cast<const char *>(r3), sizeof(r3));
    for (const auto &ev : es.events) {{
        if (ev.kind == ik_async::EVENT_QUOTE) {{
            k0.on_quote(ev.key_id, ev.f0, ev.f1, ev.f2, ev.f3);
            k3.on_quote(ev.key_id, ev.f0, ev.f1, ev.f2, ev.f3);
        }} else {{
            k0.on_trade(ev.key_id, ev.f0, ev.f1, ev.trade_side);
            k3.on_trade(ev.key_id, ev.f0, ev.f1, ev.trade_side);
        }}
        k0.read_features(ev.key_id, r0);
        k3.read_features(ev.key_id, r3);
        f0.write(reinterpret_cast<const char *>(r0), sizeof(r0));
        f3.write(reinterpret_cast<const char *>(r3), sizeof(r3));
    }}
    std::printf("HOT_COLD_BYTES V0=%zu/%zu V3=%zu/%zu\\n",
        WCompBitV0::hot_state_bytes_per_key(), WCompBitV0::cold_state_bytes_per_key(),
        WCompBitV3::hot_state_bytes_per_key(), WCompBitV3::cold_state_bytes_per_key());
    return 0;
}}
'''
        out = compile_and_run_cpp("step8_wcomp_bitwise", driver, work_dir).decode("utf-8").strip()
        self.assertIn("HOT_COLD_BYTES", out)
        checked = assert_bitwise_equal_stream((work_dir / "v0.bin").read_bytes(), (work_dir / "v3.bin").read_bytes())
        self.assertEqual(checked, (29724 + 1) * 25)


if __name__ == "__main__":
    unittest.main()
