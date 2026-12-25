"""Run Step 5.2 LazyCached ReadPolicy correctness verification and attribution benchmarks.

Compares Eager, Deferred, LazyCachedFull, and LazyCachedSelective on:
  - Real LOBSTER AAPL (K=1, 29,724 events, read_every = 1, 16, 64; full & steady-state)
  - Calibrated multi-key scaling: K=64 (N=200k, r=1, 16) and K=1024 (N=1.5M, r=1, 16)
  - Alternating comparison with Wingfoil fused Custom Op compiled (r=1 on AAPL & K=64)
    with explicit compiler/language boundary disclosure.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "async_baseline" / "common"))
import event_gen_and_ref as egr  # noqa: E402

PROTO_EXE = ROOT / "build" / "runtime_tests" / "Release" / "ik_test_w_comp_kernel.exe"
WF_EXE = ROOT / "build" / "async_baseline" / "wingfoil_target" / "release" / "ik_wingfoil_bench.exe"
DATA_DIR = ROOT / "build" / "async_baseline" / "data"
OUT_JSON = ROOT / "evidence" / "runtime_verify" / "lazy_cached_audit.json"

POLICIES = ["eager", "deferred", "lazy_full", "lazy_selective"]


def run_proto(
    ev_path: Path,
    policy: str,
    read_every: int,
    warmup_events: int = 0,
    warmup: int = 1,
    rounds: int = 3,
    dump_out: Path | None = None,
) -> Dict:
    cmd = [
        str(PROTO_EXE),
        "--events", str(ev_path),
        "--policy", policy,
        "--read-every", str(read_every),
        "--warmup-events", str(warmup_events),
        "--warmup", str(warmup),
        "--rounds", str(rounds),
    ]
    if dump_out is not None:
        cmd += ["--dump-out", str(dump_out)]
    return json.loads(subprocess.check_output(cmd, text=True))


def run_wf_fused(ev_path: Path, read_every: int, warmup: int = 1, rounds: int = 3) -> Dict:
    cmd = [
        str(WF_EXE),
        "--events", str(ev_path),
        "--workload", "w_comp_fused",
        "--mode", "compiled",
        "--read-every", str(read_every),
        "--warmup", str(warmup),
        "--rounds", str(rounds),
    ]
    return json.loads(subprocess.check_output(cmd, text=True))


def summarize(round_ms: List[float], measured_events: int) -> Dict:
    med = statistics.median(round_ms)
    mean = statistics.mean(round_ms)
    sd = statistics.stdev(round_ms) if len(round_ms) > 1 else 0.0
    ns_med = med * 1e6 / measured_events
    return {
        "round_ms": round_ms,
        "median_ms": round(med, 4),
        "cv_pct": round(100.0 * sd / mean, 2) if mean > 0 else 0.0,
        "median_ns_per_event": round(ns_med, 2),
        "mev_per_sec": round(1000.0 / ns_med, 2) if ns_med > 0 else 0.0,
    }


def run_alternating(runners: List[Tuple[str, callable]], reps: int) -> Dict[str, Dict]:
    raw: Dict[str, List[float]] = {n: [] for n, _ in runners}
    meta: Dict[str, Dict] = {}
    for rep in range(reps):
        order = runners if rep % 2 == 0 else list(reversed(runners))
        for name, fn in order:
            r = fn()
            raw[name].extend(r["round_ms"])
            if name not in meta:
                meta[name] = {k: v for k, v in r.items() if k != "round_ms"}
    out = {}
    for name, _ in runners:
        m = meta[name]
        ev = m.get("measured_events", m["num_events"])
        out[name] = {**m, "stats": summarize(raw[name], ev)}
    return out


def main() -> None:
    print("=== 1. Cache Boundary & Multi-Key Isolation Unit Tests ===")
    ut = json.loads(subprocess.check_output([str(PROTO_EXE), "--unit-tests"], text=True))
    print(f"  Unit tests: {ut}")
    assert ut["unit_tests"]["checks_failed"] == 0

    print("\n=== 2. Independent Reference Correctness Verification (All 4 Policies) ===")
    aapl_path = DATA_DIR / "lobster_aapl_real.ikev"
    k64_path = DATA_DIR / "calibrated_k64_n200k.ikev"
    k1024_path = DATA_DIR / "calibrated_k1024_n1500k.ikev"
    clean_path = DATA_DIR / "class_c_clean_boundary.ikev"

    verify_summary = {}
    for ds_name, ds_path, re_v in [
        ("lobster_aapl_r1", aapl_path, 1),
        ("lobster_aapl_r16", aapl_path, 16),
        ("k64_n200k_r16", k64_path, 16),
        ("clean_boundary_r1", clean_path, 1),
    ]:
        ref = egr.compute_reference("w_comp", ds_path, read_every=re_v)
        verify_summary[ds_name] = {}
        for pol in POLICIES:
            dp = DATA_DIR / f"proto_{ds_name}_{pol}.f64"
            run_proto(ds_path, pol, re_v, warmup=0, rounds=1, dump_out=dp)
            res = egr.verify_output_file("w_comp", dp, ref, atol=1e-7, rtol=1e-8)
            verify_summary[ds_name][pol] = res
            assert res["pass"], f"FAIL {ds_name} {pol}: {res}"
        print(f"  {ds_name:20s}: ALL 4 POLICIES PASS (max_abs={max(v['max_abs_diff'] for v in verify_summary[ds_name].values()):.3e})")

    print("\n=== 3. Real LOBSTER AAPL (K=1, 29,724 events; steady split=803) ===")
    aapl_results = {}
    for re_v in (1, 16, 64):
        runners = []
        for pol in POLICIES:
            runners.append((f"{pol}_full", lambda p=pol, r=re_v: run_proto(aapl_path, p, r, warmup_events=0, warmup=1, rounds=3)))
            runners.append((f"{pol}_steady", lambda p=pol, r=re_v: run_proto(aapl_path, p, r, warmup_events=803, warmup=1, rounds=3)))
        if re_v == 1:
            runners.append(("wf_fused_compiled", lambda r=re_v: run_wf_fused(aapl_path, r, warmup=1, rounds=3)))
        res = run_alternating(runners, reps=5)
        aapl_results[f"r{re_v}"] = res
        print(f"  --- AAPL read_every={re_v} ---")
        for k, v in res.items():
            st = v["stats"]
            ctr = v.get("counters")
            ctr_s = f" | q_cmp={ctr['quote_group_computes']} t_cmp={ctr['trade_group_computes']}" if ctr else ""
            print(f"    {k:22s}: {st['median_ns_per_event']:6.1f} ns/ev (cv={st['cv_pct']:4.1f}%){ctr_s}")

    print("\n=== 4. Representative Multi-Key Scaling (K=64 & K=1024) ===")
    multi_results = {}
    for label, path, split_ev, re_list, reps in [
        ("k64_n200k", k64_path, 100_000, [1, 16], 3),
        ("k1024_n1500k", k1024_path, 750_000, [1, 16], 2),
    ]:
        multi_results[label] = {}
        for re_v in re_list:
            runners = []
            for pol in POLICIES:
                runners.append((f"{pol}_full", lambda p=pol, r=re_v, pp=path: run_proto(pp, p, r, warmup_events=0, warmup=1, rounds=3)))
                runners.append((f"{pol}_steady", lambda p=pol, r=re_v, pp=path, sp=split_ev: run_proto(pp, p, r, warmup_events=sp, warmup=1, rounds=3)))
            if label == "k64_n200k" and re_v == 1:
                runners.append(("wf_fused_compiled", lambda r=re_v, pp=path: run_wf_fused(pp, r, warmup=1, rounds=3)))
            res = run_alternating(runners, reps=reps)
            multi_results[label][f"r{re_v}"] = res
            print(f"  --- {label} read_every={re_v} ---")
            for k, v in res.items():
                st = v["stats"]
                ctr = v.get("counters")
                ctr_s = f" | t_cmp={ctr['trade_group_computes']} mem={v['state_bytes_total']/1e6:.2f}MB" if ctr else ""
                print(f"    {k:22s}: {st['median_ns_per_event']:6.1f} ns/ev (cv={st['cv_pct']:4.1f}%){ctr_s}")

    payload = {
        "meta": {
            "platform": "Windows 10 Pro x64 (preliminary; Linux x86-64 & PMU NOT RUN)",
            "cpu": "AMD Ryzen 5 7500F (6C/12T, L1 384KB, L2 6MB, L3 32MB)",
            "cpp_compiler": "MSVC 19.44 (/O2 /arch:AVX2 /W4 /std:c++17)",
            "rust_compiler": "rustc 1.99.1 (release, -C target-cpu=native) — language/compiler difference disclosed",
            "affinity": "Logical Core 0 pinned",
        },
        "unit_tests": ut,
        "correctness_verify": verify_summary,
        "real_lobster_aapl": aapl_results,
        "multi_key_scaling": multi_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full LazyCached audit results to {OUT_JSON}")


if __name__ == "__main__":
    main()
