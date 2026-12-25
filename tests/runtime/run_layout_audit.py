"""Run Step 5.3 AoS vs HotColdSplit layout correctness and performance audit.

Focuses on same-policy layout comparisons without Cartesian bloat:
  - r=1  : LazyCachedSelective (AoS vs HotColdSplit) across K=1 (AAPL), K=64, K=1024
  - r=16 : Deferred            (AoS vs HotColdSplit) across K=1 (AAPL), K=64, K=1024
  - r=64 : Deferred            (AoS vs HotColdSplit) across K=1 (AAPL), K=64, K=1024

Preserves Step 5.2 run_lazy_cached_audit.py and lazy_cached_audit.json untouched.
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
DATA_DIR = ROOT / "build" / "async_baseline" / "data"
OUT_JSON = ROOT / "evidence" / "runtime_verify" / "layout_audit.json"

ALL_POLICIES = ["eager", "deferred", "lazy_full", "lazy_selective"]


def run_proto(
    ev_path: Path,
    policy: str,
    layout: str,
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
        "--layout", layout,
        "--read-every", str(read_every),
        "--warmup-events", str(warmup_events),
        "--warmup", str(warmup),
        "--rounds", str(rounds),
    ]
    if dump_out is not None:
        cmd += ["--dump-out", str(dump_out)]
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
    print("=== 1. Unit Tests (AoS + HotColdSplit + Cross-Layout K=4 Isolation) ===")
    ut = json.loads(subprocess.check_output([str(PROTO_EXE), "--unit-tests"], text=True))
    print(f"  checks_run={ut['unit_tests']['checks_run']} checks_failed={ut['unit_tests']['checks_failed']}")
    print(f"  layout_sizes={json.dumps(ut['layout_sizes'])}")
    assert ut["unit_tests"]["checks_failed"] == 0

    print("\n=== 2. Independent Reference Verification (HotColdSplit, All 4 Policies) ===")
    aapl_path = DATA_DIR / "lobster_aapl_real.ikev"
    k64_path = DATA_DIR / "calibrated_k64_n200k.ikev"
    k1024_path = DATA_DIR / "calibrated_k1024_n1500k.ikev"
    clean_path = DATA_DIR / "class_c_clean_boundary.ikev"

    verify = {}
    for ds_name, ds_path, re_v in [
        ("lobster_aapl_r1", aapl_path, 1),
        ("lobster_aapl_r16", aapl_path, 16),
        ("k64_n200k_r16", k64_path, 16),
        ("clean_boundary_r1", clean_path, 1),
    ]:
        ref = egr.compute_reference("w_comp", ds_path, read_every=re_v)
        verify[ds_name] = {}
        for pol in ALL_POLICIES:
            dp = DATA_DIR / f"proto_hc_{ds_name}_{pol}.f64"
            run_proto(ds_path, pol, "hot_cold", re_v, warmup=0, rounds=1, dump_out=dp)
            res = egr.verify_output_file("w_comp", dp, ref, atol=1e-7, rtol=1e-8)
            verify[ds_name][pol] = res
            assert res["pass"], f"FAIL {ds_name} {pol}: {res}"
        print(f"  {ds_name:20s}: ALL 4 POLICIES (HotColdSplit) PASS (max_abs={max(v['max_abs_diff'] for v in verify[ds_name].values()):.3e})")

    print("\n=== 3. AoS vs HotColdSplit Performance Comparison (Same Policy, Alternating) ===")
    datasets = [
        ("aapl_k1", aapl_path, 803, 5),
        ("k64_n200k", k64_path, 100_000, 3),
        ("k1024_n1500k", k1024_path, 750_000, 2),
    ]
    # Focused policy/read_every pairs: r=1 -> lazy_selective; r=16 & r=64 -> deferred
    focus_pairs = [
        ("lazy_selective", 1),
        ("deferred", 16),
        ("deferred", 64),
    ]

    benchmarks: Dict[str, Dict] = {}
    for ds_label, ds_path, split_ev, reps in datasets:
        benchmarks[ds_label] = {}
        print(f"  --- Dataset: {ds_label} ---")
        for pol, re_v in focus_pairs:
            key = f"{pol}_r{re_v}"
            runners = [
                ("aos_full", lambda p=pol, r=re_v, pp=ds_path: run_proto(pp, p, "aos", r, 0, 1, 3)),
                ("hot_cold_full", lambda p=pol, r=re_v, pp=ds_path: run_proto(pp, p, "hot_cold", r, 0, 1, 3)),
                ("aos_steady", lambda p=pol, r=re_v, pp=ds_path, sp=split_ev: run_proto(pp, p, "aos", r, sp, 1, 3)),
                ("hot_cold_steady", lambda p=pol, r=re_v, pp=ds_path, sp=split_ev: run_proto(pp, p, "hot_cold", r, sp, 1, 3)),
            ]
            res = run_alternating(runners, reps=reps)
            benchmarks[ds_label][key] = res
            af = res["aos_full"]["stats"]["median_ns_per_event"]
            hf = res["hot_cold_full"]["stats"]["median_ns_per_event"]
            as_ = res["aos_steady"]["stats"]["median_ns_per_event"]
            hs = res["hot_cold_steady"]["stats"]["median_ns_per_event"]
            print(
                f"    {key:18s}: full AoS={af:5.1f} vs HC={hf:5.1f} ({af/hf:.2f}x) | "
                f"steady AoS={as_:5.1f} vs HC={hs:5.1f} ({as_/hs:.2f}x)"
            )

    payload = {
        "meta": {
            "platform": "Windows 10 Pro x64 (preliminary; Linux x86-64 & PMU NOT RUN)",
            "cpu": "AMD Ryzen 5 7500F (6C/12T, L1 384KB, L2 6MB, L3 32MB)",
            "compiler": "MSVC 19.44 (/O2 /arch:AVX2 /W4 /std:c++17)",
            "affinity": "Logical Core 0 pinned",
            "alignment_note": "Natural alignment only; sizeof(HotState)==64 does NOT guarantee single-cache-line placement.",
            "pmu_note": "Linux PMU NOT RUN; latency differences are NOT directly asserted as Cache Miss / TLB Miss reductions.",
        },
        "unit_tests": ut,
        "correctness_verify": verify,
        "benchmarks": benchmarks,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Step 5.3 layout audit results to {OUT_JSON}")


if __name__ == "__main__":
    main()
