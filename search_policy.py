#!/usr/bin/env python3
"""Spike-tolerant two-stage concurrency search, Pareto frontier, and offline replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _flag_value(flags: list[str], name: str):
    for index, token in enumerate(flags):
        if token == name and index + 1 < len(flags):
            return flags[index + 1]
        if token.startswith(name + "="):
            return token.split("=", 1)[1]
    return None


def choose_coarse_anchors(levels: list[int], max_anchors: int = 5) -> list[int]:
    """Select value-spaced anchor concurrencies across sorted levels (robust to non-uniform grids)."""
    levels = sorted(set(levels))
    if len(levels) <= max_anchors:
        return list(levels)
    start_val = levels[1] if len(levels) >= 6 else levels[0]
    end_val = levels[-1]
    targets = [start_val + (end_val - start_val) * k / (max_anchors - 1) for k in range(max_anchors)]
    anchors = []
    for target in targets:
        nearest = min(levels, key=lambda c: (abs(c - target), c))
        if nearest not in anchors:
            anchors.append(nearest)
    return sorted(anchors)


def adaptive_single_seed_levels(levels: list[int], eval_fn) -> bool:
    """Run live single-seed spike-tolerant two-stage search over sorted concurrency levels.

    `eval_fn(concurrency)` executes warmup+formal measurement and returns metrics dict (or None on fatal error).
    Returns False if a fatal runtime/warmup error occurred, True otherwise.
    """
    levels = sorted(set(levels))
    if not levels:
        return True
    measured: dict[int, dict] = {}

    def probe(c: int) -> dict | None:
        if c not in measured:
            res = eval_fn(c)
            if res is None:
                return None
            measured[c] = res
        return measured[c]

    # Stage 1: Coarse scan across anchors without stopping on a single low-C failure
    anchors = choose_coarse_anchors(levels)
    for c in anchors:
        if probe(c) is None:
            return False

    # Cold-JIT non-monotonic TTFT auto-reprobe (v3): if a lower anchor failed with >=1.5x worse TTFT
    # than a higher anchor (classic 1st-level Triton JIT spike), re-evaluate that lower anchor once.
    tested_sorted = sorted(measured.keys())
    for i, c_low in enumerate(tested_sorted[:-1]):
        m_low = measured[c_low]
        ttft_low = m_low.get("p95_ttft_ms")
        if not m_low.get("eligible") and isinstance(ttft_low, (int, float)) and ttft_low > 0:
            higher_ttfts = [
                measured[c_hi].get("p95_ttft_ms")
                for c_hi in tested_sorted[i + 1:]
                if isinstance(measured[c_hi].get("p95_ttft_ms"), (int, float))
            ]
            if higher_ttfts and ttft_low > 1.5 * min(higher_ttfts):
                refreshed = eval_fn(c_low)
                if refreshed is None:
                    return False
                measured[c_low] = refreshed

    feasible_idx = [i for i, c in enumerate(levels) if c in measured and measured[c].get("eligible")]
    if not feasible_idx and levels[0] not in measured:
        if probe(levels[0]) is None:
            return False
        if measured[levels[0]].get("eligible"):
            feasible_idx = [0]

    if not feasible_idx:
        return True

    # Stage 2: Bracket bisection between highest feasible anchor and next infeasible anchor
    hi_feas = max(feasible_idx)
    infeas_above = [i for i, c in enumerate(levels) if i > hi_feas and c in measured and not measured[c].get("eligible")]
    lo = hi_feas
    hi = min(infeas_above) if infeas_above else len(levels) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        res = probe(levels[mid])
        if res is None:
            return False
        if res.get("eligible"):
            lo = mid
        else:
            hi = mid

    # Guard against local goodput dips or transient spikes immediately below refined upper bound
    for idx in (lo - 1, lo - 2):
        if 0 <= idx < len(levels):
            if probe(levels[idx]) is None:
                return False
    return True


def propose_next_mutation(candidate: dict, metrics: dict, *, gpu_budget: int = 16) -> dict:
    """Bottleneck-driven candidate mutator (v5): converts structured telemetry into a concrete next action."""
    primary = (metrics.get("bottleneck") or {}).get("primary", "healthy")
    topo = candidate.get("topology", "aggregated")
    mode = topo.get("mode", "pd" if "prefill" in topo else "aggregated") if isinstance(topo, dict) else "aggregated"
    decode_replicas = topo.get("decode_replicas", 1) if isinstance(topo, dict) else 1
    prefill_replicas = topo.get("prefill_replicas", 1) if isinstance(topo, dict) else 1

    if primary == "prefill_decode_interference" and mode != "pd":
        return {
            "action": "switch_to_pd",
            "bottleneck": primary,
            "reason": "Colocated ITL P99 breached SLO due to prefill blocking decode; decouple into PD.",
            "suggested_changes": {
                "topology": {"mode": "pd", "prefill_replicas": 1, "prefill_tp": 8,
                             "decode_replicas": max(1, gpu_budget // 8 - 1), "decode_tp": 8,
                             "router_policy": "round_robin"},
                "decode_flags": ["--disaggregation-decode-enable-radix-cache"],
            },
        }
    if primary in ("decode_kv_pool", "decode_kv_alloc_wait", "prefill_wait_decode"):
        changes = {
            "decode_flags": [
                "--disaggregation-decode-enable-radix-cache",
            ],
            "decode_env": {
                "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
                "SGLANG_DSHARE_PROMPT_MAMBA": "1",
            },
            "decode_replicas_delta": +1 if decode_replicas < max(1, gpu_budget // 8 - 1) else 0,
            "router_policy": "cache_aware",
        }
        return {
            "action": "relieve_decode_kv_pool",
            "bottleneck": primary,
            "reason": ("D-side KV pool/allocation or P->D bootstrap is the limiter. Enable the decode "
                       "prefix-sharing patch first, then add a Decode replica or reduce per-request KV; "
                       "adding another Prefill replica does not relieve this."),
            "suggested_changes": changes,
        }
    if primary == "kv_transfer":
        return {
            "action": "fix_kv_transfer_overlap",
            "bottleneck": primary,
            "reason": ("KV transfer remains exposed after subtracting overlapped Prefill compute. "
                       "Enable decode prefix sharing, inspect RDMA path, or add Decode capacity."),
            "suggested_changes": {
                "decode_flags": ["--disaggregation-decode-enable-radix-cache"],
                "decode_replicas_delta": +1,
            },
        }
    if primary == "mamba_slots":
        return {
            "action": "raise_mamba_slot_capacity",
            "bottleneck": primary,
            "reason": "Mamba/KDA state slots cap per-rank running requests; raise state memory ratio or extra-buffer capacity.",
            "suggested_changes": {
                "flags": ["--mamba-ssm-dtype", "bfloat16", "--mamba-full-memory-ratio", "0.55",
                          "--mamba-radix-cache-strategy", "extra_buffer"],
            },
        }
    if primary in ("prefill_queue", "prefill_compute", "ttft_slo_breach"):
        p_flags = list(candidate.get("prefill_flags", [])) + list(candidate.get("flags", []))
        chunk = _flag_value(p_flags, "--chunked-prefill-size")
        has_small_chunk = chunk is not None and int(chunk) <= 8192
        if has_small_chunk:
            return {
                "action": "increase_prefill_chunk",
                "bottleneck": primary,
                "reason": "Prefill bottleneck with 8K chunk; raise to 16384 (TP8) or 32768 (Wide-EP16).",
                "suggested_changes": {"prefill_flags": ["--chunked-prefill-size", "16384"]},
            }
        return {
            "action": "scale_prefill_replicas",
            "bottleneck": primary,
            "reason": "Prefill capacity saturated while Decode has headroom; add a Prefill replica.",
            "suggested_changes": {"prefill_replicas_delta": +1, "router_policy": "cache_aware"},
        }
    if primary == "decode_tpot":
        return {
            "action": "unlock_decode_capacity",
            "bottleneck": primary,
            "reason": "Decode TPOT breached SLO; enforce bf16 Mamba 0.55, Decode Radix Cache, or scale Decode replicas.",
            "suggested_changes": {
                "decode_flags": [
                    "--mamba-ssm-dtype", "bfloat16", "--mamba-full-memory-ratio", "0.55",
                    "--disaggregation-decode-enable-radix-cache",
                ],
                "decode_replicas_delta": +1,
            },
        }
    if primary == "cache_miss":
        if mode == "pd" and prefill_replicas > 1:
            return {
                "action": "prewarm_each_prefill",
                "bottleneck": primary,
                "reason": "cache_aware sticks one document to one hot Prefill; prewarm every Prefill replica before formal traffic.",
                "suggested_changes": {"prime_each_prefill": True, "router_policy": "cache_aware"},
            }
        return {
            "action": "enable_cache_aware_routing",
            "bottleneck": primary,
            "reason": "Prefix cache miss/eviction detected; switch router to cache_aware with tokenizer.json.",
            "suggested_changes": {"router_policy": "cache_aware", "input_mode": "text"},
        }
    return {
        "action": "push_concurrency_or_confirm",
        "bottleneck": primary,
        "reason": "Operating point is healthy; advance concurrency bracket or run dual-seed confirmation.",
        "suggested_changes": {},
    }


def _eval_dual_seed_summary(measured: dict[tuple[str, int], dict], seeds: list[str], levels: list[int]):
    best_gp, best_c, max_c = 0.0, None, None
    for c in levels:
        if all((s, c) in measured for s in seeds):
            rows = [measured[(s, c)] for s in seeds]
            if all(r.get("eligible") for r in rows):
                gp = sum(r["goodput_output_tok_s_per_gpu"] for r in rows) / len(rows)
                if max_c is None or c > max_c:
                    max_c = c
                if gp > best_gp:
                    best_gp, best_c = gp, c
    return {
        "points": len(measured),
        "measure_s": round(sum(r.get("duration_s", 0.0) for r in measured.values()), 2),
        "best_c": best_c,
        "best_goodput_per_gpu": round(best_gp, 2),
        "highest_c": max_c,
    }


def _replay_policy(arm_points: dict[str, dict[str, dict]], policy: str):
    seeds = sorted(arm_points.keys())
    levels = sorted({int(c) for s in seeds for c in arm_points[s].keys()})
    measured: dict[tuple[str, int], dict] = {}

    def fetch(seed: str, c: int) -> dict:
        key = (seed, c)
        if key not in measured:
            measured[key] = arm_points[seed][str(c)]
        return measured[key]

    if policy == "full_sweep":
        for s in seeds:
            for c in levels:
                fetch(s, c)
    elif policy == "early_stop":
        for s in seeds:
            for c in levels:
                if not fetch(s, c).get("eligible"):
                    break
    elif policy == "binary_search":
        s0 = seeds[0]
        lo, hi, best_idx = 0, len(levels) - 1, -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if fetch(s0, levels[mid]).get("eligible"):
                best_idx = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if best_idx >= 0 and len(seeds) > 1:
            for s in seeds[1:]:
                fetch(s, levels[best_idx])
                if best_idx > 0:
                    fetch(s, levels[best_idx - 1])
    elif policy == "two_stage_adaptive":
        s0 = seeds[0]
        adaptive_single_seed_levels(levels, lambda c: fetch(s0, c))
        # Stage 3: Dual-seed confirmation on top-2 goodput + highest feasible concurrency (with fallback)
        s0_feas = [
            (c, measured[(s0, c)]["goodput_output_tok_s_per_gpu"])
            for c in levels
            if (s0, c) in measured and measured[(s0, c)].get("eligible")
        ]
        confirm: list[int] = []
        for c, _ in sorted(s0_feas, key=lambda x: -x[1])[:2]:
            if c not in confirm:
                confirm.append(c)
        if s0_feas:
            hi_c = max(c for c, _ in s0_feas)
            if hi_c not in confirm:
                confirm.append(hi_c)
            for s in seeds[1:]:
                for c in confirm:
                    fetch(s, c)
                ok = [c for c in confirm if measured[(s, c)].get("eligible")]
                if len(ok) < 2:
                    for c, _ in sorted(s0_feas, key=lambda x: -x[1]):
                        if c not in confirm:
                            fetch(s, c)
                            confirm.append(c)
                            if measured[(s, c)].get("eligible"):
                                ok.append(c)
                            if len(ok) >= 2:
                                break
    else:
        raise ValueError(f"unknown policy: {policy}")

    return _eval_dual_seed_summary(measured, seeds, levels)


def pareto_frontier(comparison: dict, tpot_caps: list[float | None] | None = None) -> dict:
    """Compute InferenceMAX-style Interactivity (tok/s/user) vs Goodput/GPU Pareto & multi-TPOT winners."""
    tpot_caps = [None, 15.0, 12.0, 10.0, 7.0] if tpot_caps is None else tpot_caps
    all_dual_points = []
    for arm, payload in comparison.items():
        pts = payload.get("points", {})
        seeds = sorted(pts.keys())
        if not seeds:
            continue
        levels = sorted({int(c) for s in seeds for c in pts[s].keys()})
        for c in levels:
            if all(str(c) in pts[s] for s in seeds):
                rows = [pts[s][str(c)] for s in seeds]
                if all(r.get("eligible") for r in rows):
                    gp = sum(r["goodput_output_tok_s_per_gpu"] for r in rows) / len(rows)
                    tpot = sum(r["p95_tpot_ms"] for r in rows) / len(rows)
                    max_tpot = max(r["p95_tpot_ms"] for r in rows)
                    interactivity = round(1000.0 / tpot, 2) if tpot > 0 else None
                    pareto_j = round(gp * interactivity, 1) if interactivity else None
                    all_dual_points.append({
                        "arm": arm,
                        "concurrency": c,
                        "goodput_output_tok_s_per_gpu": round(gp, 2),
                        "mean_p95_tpot_ms": round(tpot, 2),
                        "max_p95_tpot_ms": round(max_tpot, 2),
                        "interactivity_tok_s_per_user": interactivity,
                        "pareto_product_j": pareto_j,
                    })

    # Pareto frontier maximizing both goodput_output_tok_s_per_gpu and interactivity_tok_s_per_user
    frontier = []
    for p in sorted(all_dual_points, key=lambda x: (-x["goodput_output_tok_s_per_gpu"], x["mean_p95_tpot_ms"])):
        if not frontier or (p["interactivity_tok_s_per_user"] or 0) > (frontier[-1]["interactivity_tok_s_per_user"] or 0):
            frontier.append(p)

    by_tpot_slo = []
    for cap in tpot_caps:
        candidates = [p for p in all_dual_points if cap is None or p["max_p95_tpot_ms"] <= cap]
        best_per_arm = {}
        for p in candidates:
            prev = best_per_arm.get(p["arm"])
            if prev is None or p["goodput_output_tok_s_per_gpu"] > prev["goodput_output_tok_s_per_gpu"]:
                best_per_arm[p["arm"]] = p
        ranked = sorted(best_per_arm.values(), key=lambda x: -x["goodput_output_tok_s_per_gpu"])
        by_tpot_slo.append({
            "tpot_slo_ms": cap,
            "winner": ranked[0]["arm"] if ranked else None,
            "ranked": ranked,
        })

    return {"pareto_frontier": frontier, "by_tpot_slo": by_tpot_slo}


def replay_comparison(path: Path, tpot_caps: list[float | None] | None = None) -> dict:
    comparison = json.loads(path.read_text(encoding="utf-8"))
    arms = [arm for arm, payload in comparison.items() if isinstance(payload, dict) and "points" in payload]
    policies = ("full_sweep", "early_stop", "binary_search", "two_stage_adaptive")
    oracle = {arm: _replay_policy(comparison[arm]["points"], "full_sweep") for arm in arms}
    oracle_total_s = sum(oracle[arm]["measure_s"] for arm in arms)

    policy_reports = {}
    for policy in policies:
        per_arm = {}
        tot_pts = 0
        tot_s = 0.0
        ratios = []
        for arm in arms:
            res = _replay_policy(comparison[arm]["points"], policy)
            opt_gp = oracle[arm]["best_goodput_per_gpu"]
            ratio = (100.0 * res["best_goodput_per_gpu"] / opt_gp) if opt_gp > 0 else 0.0
            res["attainment_pct"] = round(ratio, 1)
            per_arm[arm] = res
            tot_pts += res["points"]
            tot_s += res["measure_s"]
            ratios.append(ratio)
        policy_reports[policy] = {
            "total_points": tot_pts,
            "total_measure_s": round(tot_s, 2),
            "time_saved_pct": round(100.0 * (1.0 - tot_s / oracle_total_s), 1) if oracle_total_s > 0 else 0.0,
            "mean_attainment_pct": round(sum(ratios) / len(ratios), 1) if ratios else 0.0,
            "arms": per_arm,
        }

    return {
        "source": str(path),
        "arms": arms,
        "policies": policy_reports,
        **pareto_frontier(comparison, tpot_caps=tpot_caps),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline search-policy replay and Pareto analysis.")
    parser.add_argument("comparison", type=Path, help="Path to comparison.json containing per-arm points")
    parser.add_argument("--tpot-slos", type=float, nargs="*", default=[15.0, 12.0, 10.0, 7.0],
                        help="TPOT P95 SLO thresholds (ms) to evaluate alongside unconstrained")
    parser.add_argument("--json", action="store_true", help="Emit full JSON report")
    args = parser.parse_args(argv)
    report = replay_comparison(args.comparison, tpot_caps=[None, *args.tpot_slos])
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    print(f"Replay source: {report['source']}")
    print(f"{'Policy':<20} | {'Points':>6} | {'Time(s)':>8} | {'Saved':>6} | {'Avg Attain':>10}")
    print("-" * 62)
    for name, info in report["policies"].items():
        print(f"{name:<20} | {info['total_points']:>6} | {info['total_measure_s']:>8.1f} | "
              f"{info['time_saved_pct']:>5.1f}% | {info['mean_attainment_pct']:>9.1f}%")
    print("\nPareto Frontier (Goodput/GPU vs Interactivity tok/s/user, with J = GP * Interactivity):")
    for p in report["pareto_frontier"]:
        print(f"  {p['arm']:<6} C{p['concurrency']:<2} | {p['goodput_output_tok_s_per_gpu']:>6.1f} tok/s/GPU | "
              f"P95 TPOT {p['mean_p95_tpot_ms']:>5.2f} ms ({p['interactivity_tok_s_per_user']:>5.1f} tok/s/user) | "
              f"J={p['pareto_product_j']:>7.1f}")
    print("\nWinners by TPOT SLO:")
    for item in report["by_tpot_slo"]:
        cap = "unconstrained" if item["tpot_slo_ms"] is None else f"<= {item['tpot_slo_ms']:.0f}ms"
        ranked = ", ".join(f"{r['arm']}={r['goodput_output_tok_s_per_gpu']:.1f}@C{r['concurrency']}"
                           for r in item["ranked"])
        print(f"  TPOT {cap:<13} -> {str(item['winner']):<6} ({ranked})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
