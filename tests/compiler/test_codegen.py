"""End-to-end C++17 AOT Codegen tests (Step 6.4).

Actually compiles and executes auto-generated C++17 headers with the host C++17
compiler (MSVC 19.44 on Windows, or g++/clang++ fallback), and compares every
output point-by-point against an independent naive Python reference implementation.

Zero external Python dependencies. Run with:
    python -m unittest discover -s tests/compiler -v
"""
from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

from compiler import (
    CodegenError,
    DType,
    Graph,
    LayoutPolicy,
    ReadPolicy,
    generate_cpp,
)

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "build" / "codegen_tests"
VCVARS64 = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")


def compile_and_run_cpp(test_name: str, driver_cpp: str, work_dir: Path) -> bytes:
    """Compile `driver_cpp` with C++17 (/O2 /W4 on MSVC or -O3 -Wall on GCC/Clang) and run it."""
    work_dir.mkdir(parents=True, exist_ok=True)
    src_path = work_dir / f"{test_name}_driver.cpp"
    exe_path = work_dir / (f"{test_name}.exe" if os.name == "nt" else test_name)
    src_path.write_text(driver_cpp, encoding="utf-8")

    if os.name == "nt" and VCVARS64.exists():
        obj_path = work_dir / f"{test_name}.obj"
        bat_path = work_dir / f"build_{test_name}.bat"
        bat_lines = [
            "@echo off",
            f'call "{VCVARS64}" >nul',
            (
                f'cl.exe /nologo /O2 /arch:AVX2 /std:c++17 /W4 /WX /EHsc /utf-8 /DNOMINMAX '
                f'/I"{ROOT}" /I"{work_dir}" '
                f'/Fo"{obj_path}" /Fe"{exe_path}" "{src_path}"'
            ),
        ]
        bat_path.write_text("\r\n".join(bat_lines) + "\r\n", encoding="utf-8")
        comp = subprocess.run(["cmd.exe", "/c", str(bat_path)], capture_output=True, text=True)
        if comp.returncode != 0:
            raise AssertionError(
                f"MSVC compile failed for {test_name}:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"
            )
    else:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise RuntimeError("No C++17 compiler found (cl.exe / g++ / clang++).")
        comp = subprocess.run(
            [cxx, "-O3", "-std=c++17", "-Wall", "-Wextra", f"-I{ROOT}", f"-I{work_dir}", str(src_path), "-o", str(exe_path)],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            raise AssertionError(f"{cxx} compile failed:\n{comp.stderr}")

    run = subprocess.run([str(exe_path)], capture_output=True)
    if run.returncode != 0:
        raise AssertionError(
            f"Generated binary {exe_path} exited with {run.returncode}:\n{run.stderr.decode(errors='ignore')}"
        )
    return run.stdout


def compare_rows(actual_bytes: bytes, expected_rows: List[List[float]], atol: float = 1e-9) -> float:
    """Compare binary little-endian float64 output against independent Python reference."""
    num_rows = len(expected_rows)
    num_cols = len(expected_rows[0])
    expected_count = num_rows * num_cols
    actual_vals = struct.unpack(f"<{expected_count}d", actual_bytes)
    max_abs = 0.0
    for r in range(num_rows):
        for c in range(num_cols):
            got = actual_vals[r * num_cols + c]
            ref = expected_rows[r][c]
            if math.isnan(ref):
                if not math.isnan(got):
                    raise AssertionError(f"Row {r} col {c}: expected NaN, got {got}")
            else:
                if math.isnan(got):
                    raise AssertionError(f"Row {r} col {c}: expected {ref}, got NaN")
                err = abs(got - ref)
                if err > atol:
                    raise AssertionError(f"Row {r} col {c}: got={got} vs ref={ref} (err={err:.3e} > {atol})")
                if err > max_abs:
                    max_abs = err
    return max_abs


class TestCodegenEndToEnd(unittest.TestCase):
    def test_01_multi_window_sum_mean_count_mixed_caps_int8_cse_dce_multi_key_and_multi_event(self) -> None:
        """Comprehensive E2E native compile & run covering scenarios 1-10:
        - Multi-window Sum + shared Sum/Mean RollingSum
        - Different input capacities (cap=20 vs cap=4 using count_modulo)
        - Derived expressions with *, /, unary -, INT8->float64 cast, +0.0/-0.0 constants
        - Dead nodes + duplicate CSE expressions + unused declared event field
        - 2 independent event domains (trade + quote) + 3 independent Keys interleaved
        - Pre-first-event (Count=0, INT8/FLOAT64 field=NaN, Const readable), warmup,
          exact window fill, multiple ring wrap-arounds, and repeated reads (no state mutation).
        """
        g = Graph("E2EBasicKernel", layout=LayoutPolicy.AOS)
        trade = g.event("trade")
        quote = g.event("quote")

        px = trade.field("px", DType.FLOAT64)
        qty = trade.field("qty", DType.FLOAT64)
        side = trade.field("side", DType.INT8)
        _unused_trade = trade.field("unused_tag", DType.INT8)

        bid = quote.field("bid", DType.FLOAT64)
        ask = quote.field("ask", DType.FLOAT64)

        # Dead compute (must be eliminated by DCE, zero effect on outputs)
        _dead = (px + qty) * 99.0

        # Shared window family [4, 20] on trade
        w = g.count_windows(trade, [4, 20])
        # px uses [4, 20] -> cap=20 (cursor_direct); shares Sum & Mean on W=4 and W=20
        px_sum4 = w.sum(px)[4]
        px_mean4 = w.mean(px)[4]
        px_sum20 = w.sum(px)[20]
        px_mean20 = w.mean(px)[20]
        # qty uses ONLY W=4 -> cap=4 (count_modulo!)
        qty_sum4 = w.sum(qty)[4]
        # Derived INT8 * FLOAT64 + unary neg + CSE duplicate
        signed_flow_a = side * qty
        signed_flow_b = qty * side  # CSE-equivalent to signed_flow_a!
        nf4 = w.sum(signed_flow_a)[4]
        neg_nf4 = -w.sum(signed_flow_b)[4]
        # VWAP-like division over W=4 (amt / (qty_sum + 1e-12))
        amt4 = w.sum(px * qty)[4]
        vwap4 = amt4 / (qty_sum4 + 1e-12)
        # Count over W=4 and W=20
        cnt4 = w.count(px)[4]
        cnt20 = w.count(px)[20]

        # Independent quote event outputs + direct INT8 field + signed zero constants
        mid = 0.5 * (bid + ask)
        spread = ask - bid
        const_val = g.const(42.5)
        pos_zero = g.const(0.0)
        neg_zero = g.const(-0.0)

        g.output("px_sum4", px_sum4)
        g.output("px_mean4", px_mean4)
        g.output("px_sum20", px_sum20)
        g.output("px_mean20", px_mean20)
        g.output("qty_sum4", qty_sum4)
        g.output("nf4", nf4)
        g.output("neg_nf4", neg_nf4)
        g.output("vwap4", vwap4)
        g.output("cnt4", cnt4)
        g.output("cnt20", cnt20)
        g.output("mid", mid)
        g.output("spread", spread)
        g.output("last_side", side)
        g.output("const_42_5", const_val)
        g.output("pos_zero", pos_zero)
        g.output("neg_zero", neg_zero)

        ir = g.build()
        work_dir = BUILD_DIR / "e2e_basic"
        cg = generate_cpp(ir, output_dir=work_dir)

        # Verify determinism: generating again produces byte-identical header
        cg2 = generate_cpp(ir)
        self.assertEqual(cg.header_code, cg2.header_code)

        # Verify count_modulo and cursor_direct both appear in generated code
        self.assertIn("% 4ULL", cg.header_code)
        self.assertIn("evict_index(20ULL)", cg.header_code)
        self.assertIn("(void)in_unused_tag;", cg.header_code)

        # Build deterministic multi-key (K=3) event trace with 180 events:
        # Each key receives 45 trades (>2x wrap on W=20, >11x wrap on W=4) and 15 quotes.
        # Format: ("read", k) | ("trade", k, px, qty, side, unused) | ("quote", k, bid, ask)
        ops = []
        # 1) Pre-first-event read on key 0 and key 1 (tests init semantics: Count=0, INT8/FLOAT64=NaN, Const=42.5/+0.0/-0.0)
        ops.append(("read", 0))
        ops.append(("read", 1))
        for step in range(180):
            k = step % 3
            base = 100.0 * (k + 1)
            if (step // 3) % 4 == 0:
                bid_v = base + (step % 7) * 0.25
                ask_v = bid_v + 0.10
                ops.append(("quote", k, bid_v, ask_v))
            else:
                px_v = base + ((step * 13) % 19) * 0.05
                qty_v = float(10 + (step % 11))
                side_v = 1 if (step % 2 == 0) else -1
                ops.append(("trade", k, px_v, qty_v, side_v, 7))
            ops.append(("read", k))
            # Repeated read on same key to verify read_features does NOT mutate state
            if step in (5, 18, 65, 140):
                ops.append(("read", k))

        # Independent naive Python O(W) reference
        K = 3
        ref_px: List[List[float]] = [[] for _ in range(K)]
        ref_qty: List[List[float]] = [[] for _ in range(K)]
        ref_sf: List[List[float]] = [[] for _ in range(K)]
        ref_amt: List[List[float]] = [[] for _ in range(K)]
        ref_side: List[float] = [float("nan")] * K
        ref_bid: List[float] = [float("nan")] * K
        ref_ask: List[float] = [float("nan")] * K

        expected_rows: List[List[float]] = []
        cpp_calls: List[str] = []
        for op in ops:
            if op[0] == "trade":
                _, k, px_v, qty_v, side_v, unused_v = op
                ref_px[k].append(px_v)
                ref_qty[k].append(qty_v)
                ref_sf[k].append(float(side_v) * qty_v)
                ref_amt[k].append(px_v * qty_v)
                ref_side[k] = float(side_v)
                cpp_calls.append(f"    k.on_trade({k}u, {px_v!r}, {qty_v!r}, static_cast<int8_t>({side_v}), static_cast<int8_t>({unused_v}));")
            elif op[0] == "quote":
                _, k, bid_v, ask_v = op
                ref_bid[k] = bid_v
                ref_ask[k] = ask_v
                cpp_calls.append(f"    k.on_quote({k}u, {bid_v!r}, {ask_v!r});")
            elif op[0] == "read":
                _, k = op
                n_t = len(ref_px[k])
                s4 = sum(ref_px[k][-4:]) if n_t >= 4 else float("nan")
                m4 = (s4 / 4.0) if n_t >= 4 else float("nan")
                s20 = sum(ref_px[k][-20:]) if n_t >= 20 else float("nan")
                m20 = (s20 / 20.0) if n_t >= 20 else float("nan")
                qs4 = sum(ref_qty[k][-4:]) if n_t >= 4 else float("nan")
                nf4_v = sum(ref_sf[k][-4:]) if n_t >= 4 else float("nan")
                neg_nf4_v = -nf4_v if n_t >= 4 else float("nan")
                a4 = sum(ref_amt[k][-4:]) if n_t >= 4 else float("nan")
                vw4 = (a4 / (qs4 + 1e-12)) if n_t >= 4 else float("nan")
                c4 = float(min(n_t, 4))
                c20 = float(min(n_t, 20))
                mid_v = 0.5 * (ref_bid[k] + ref_ask[k]) if not math.isnan(ref_bid[k]) else float("nan")
                spr_v = (ref_ask[k] - ref_bid[k]) if not math.isnan(ref_bid[k]) else float("nan")
                expected_rows.append([s4, m4, s20, m20, qs4, nf4_v, neg_nf4_v, vw4, c4, c20, mid_v, spr_v, ref_side[k], 42.5, 0.0, -0.0])
                cpp_calls.append(f"    k.read_features({k}u, row); std::fwrite(row, sizeof(double), 16, stdout);")

        driver = (
            '#include "E2EBasicKernel.hpp"\n'
            '#include <cstdio>\n'
            '#ifdef _WIN32\n'
            '#include <fcntl.h>\n'
            '#include <io.h>\n'
            '#endif\n'
            'int main() {\n'
            '#ifdef _WIN32\n'
            '    _setmode(_fileno(stdout), _O_BINARY);\n'
            '#endif\n'
            '    E2EBasicKernel k(3);\n'
            '    double row[E2EBasicKernel::kNumOutputs];\n'
            + "\n".join(cpp_calls)
            + "\n    return 0;\n}\n"
        )
        raw_out = compile_and_run_cpp("e2e_basic", driver, work_dir)
        max_err = compare_rows(raw_out, expected_rows, atol=1e-9)
        self.assertLess(max_err, 1e-9)
        # Verify signed zero (+0.0 vs -0.0) bit-level sign preservation in native execution
        first_row = struct.unpack("<16d", raw_out[: 16 * 8])
        self.assertEqual(math.copysign(1.0, first_row[14]), 1.0)
        self.assertEqual(math.copysign(1.0, first_row[15]), -1.0)

    def test_02_count_only_zero_ring_buffers_native_run(self) -> None:
        """Count-only kernel compiles with zero RingBuffer members and returns exact min(arrived, W)."""
        g = Graph("CountOnlyNative")
        ev = g.event("tick")
        x = ev.field("x")
        w = g.count_windows(ev, [3, 10])
        g.output("c3", w.count(x)[3])
        g.output("c10", w.count(x)[10])

        work_dir = BUILD_DIR / "count_only"
        cg = generate_cpp(g.build(), output_dir=work_dir)
        self.assertNotIn("RingBuffer", cg.header_code)

        expected = [[0.0, 0.0]]
        calls = ["    k.read_features(0u, row); std::fwrite(row, sizeof(double), 2, stdout);"]
        for i in range(1, 16):
            expected.append([float(min(i, 3)), float(min(i, 10))])
            calls.append(f"    k.on_tick(0u, {float(i)!r});")
            calls.append("    k.read_features(0u, row); std::fwrite(row, sizeof(double), 2, stdout);")

        driver = (
            '#include "CountOnlyNative.hpp"\n'
            '#include <cstdio>\n'
            '#ifdef _WIN32\n'
            '#include <fcntl.h>\n'
            '#include <io.h>\n'
            '#endif\n'
            'int main() {\n'
            '#ifdef _WIN32\n'
            '    _setmode(_fileno(stdout), _O_BINARY);\n'
            '#endif\n'
            '    CountOnlyNative k(1);\n'
            '    double row[2];\n'
            + "\n".join(calls)
            + "\n    return 0;\n}\n"
        )
        raw_out = compile_and_run_cpp("count_only", driver, work_dir)
        max_err = compare_rows(raw_out, expected, atol=0.0)
        self.assertEqual(max_err, 0.0)

    def test_03_formerly_deferred_features_now_generate_valid_headers(self) -> None:
        """Step 6.5: features rejected in Step 6.4 now generate valid C++17 headers."""
        # 1. HOT_COLD_SPLIT
        g1 = Graph("HotColdOk", layout=LayoutPolicy.HOT_COLD_SPLIT)
        e1 = g1.event("ev")
        g1.output("o", e1.field("x"))
        self.assertIn("struct HotState", generate_cpp(g1.build()).header_code)

        # 2. LAZY_CACHED & EAGER
        g2 = Graph("LazyOk")
        e2 = g2.event("ev")
        g2.output("o", e2.field("x"), policy=ReadPolicy.LAZY_CACHED)
        self.assertIn("dirty_mask", generate_cpp(g2.build()).header_code)

        g3 = Graph("EagerOk")
        e3 = g3.event("ev")
        g3.output("o", e3.field("x"), policy=ReadPolicy.EAGER)
        self.assertIn("eager_out_o", generate_cpp(g3.build()).header_code)

        # 3. stddev, min, ema, latest
        g4 = Graph("StdOk")
        e4 = g4.event("ev")
        w4 = g4.count_windows(e4, [5])
        g4.output("o", w4.stddev(e4.field("x"))[5])
        self.assertIn("ShiftedMoments", generate_cpp(g4.build()).header_code)

        g5 = Graph("MinOk")
        e5 = g5.event("ev")
        w5 = g5.count_windows(e5, [5])
        g5.output("o", w5.min(e5.field("x"))[5])
        self.assertIn("MonoDeque<5, true>", generate_cpp(g5.build()).header_code)

        g6 = Graph("EmaOk")
        e6 = g6.event("ev")
        g6.output("o", g6.ema(e6.field("x"), alpha=0.2))
        self.assertIn("EmaState", generate_cpp(g6.build()).header_code)

        g7 = Graph("LatestOk")
        q7 = g7.event("q")
        t7 = g7.event("t")
        g7.output("o", t7.field("px") - g7.latest(q7.field("mid")))
        self.assertIn("latest_src_", generate_cpp(g7.build()).header_code)

        # 4. Invalid argument type still raises CodegenError explicitly
        with self.assertRaises(CodegenError):
            generate_cpp("not_an_ir_or_plan")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
