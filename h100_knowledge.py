#!/usr/bin/env python3
"""H100-80GB SGLang v1.0.0 constraint guardrails, analytical P:D advisor, and 64K/128K candidate planner.

Encodes verified physical findings and crash guardrails from H100 GLM-5.3-Flash / GLM-5.3 / Kimi-K3.1 tuning:
  - Mamba/KDA state wall: --mamba-ssm-dtype bfloat16 --mamba-full-memory-ratio 0.55 (+120%~344% concurrency)
  - Hard-fail pruning before spending GPU hours (FP8 KV on TileLang DSA, TBO on Glm5Next, Attn-DP8+EAGLE on H100-80GB,
    DeepEP low_latency bs>128, no_buffer in colocated DSA, TP8 Prefill chunk>16K, cache_aware+--no-tokenizer,
    write_through HiCache on hybrid KDA/Mamba models)
  - Analytical xP:yD ratio estimation from (ISL, OSL, cache_hit_ratio, per-GPU prefill/decode capacity)
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass

# Empirical H100-80GB per-8GPU-node safe capacities for GLM-5.3-Flash (from verified H100 reports)
GLM53_FLASH_NODE_PROFILES = {
    "prefill_uncached_tok_s_per_8gpu": 17_250.0,   # 75% safe headroom of 23K peak (TTFT P50 < 3s)
    "decode_output_tok_s_per_8gpu_eagle": 1_400.0,  # TP8+EP8+bf16M+EAGLE3 (ITL P99 < 40ms, >110 tok/s/user)
    "decode_output_tok_s_per_8gpu_no_eagle": 3_000.0,
}

PRESET_LENGTHS = {
    "64k-1k": (65_536, 1_024),
    "128k-1k": (131_072, 1_024),
}


def _flag_value(flags: list[str], name: str, default=None):
    for i, tok in enumerate(flags):
        if tok == name and i + 1 < len(flags):
            return flags[i + 1]
        if tok.startswith(name + "="):
            return tok.split("=", 1)[1]
    return default


def _has_flag(flags: list[str], name: str) -> bool:
    return any(tok == name or tok.startswith(name + "=") for tok in flags)


@dataclass
class ValidationIssue:
    severity: str  # "error" (hard crash / OOM) or "warning" (severe perf degradation)
    rule: str
    message: str


def validate_h100_candidate(candidate: dict, *, gpu_budget: int = 16,
                            model_family: str = "glm53-flash", gpu_vram_gb: int = 80) -> list[ValidationIssue]:
    """Check a candidate topology + flags against verified H100-80GB SGLang v1.0.0 constraints."""
    issues: list[ValidationIssue] = []
    topo = candidate.get("topology", "aggregated")
    base_flags = list(candidate.get("flags", []))
    p_flags = base_flags + list(candidate.get("prefill_flags", []))
    d_flags = base_flags + list(candidate.get("decode_flags", []))
    r_flags = list(candidate.get("router_flags", []))
    all_flags = base_flags + list(candidate.get("prefill_flags", [])) + list(candidate.get("decode_flags", []))

    mode = topo.get("mode", "pd" if "prefill" in topo else "aggregated") if isinstance(topo, dict) else "aggregated"
    is_hybrid_kda = model_family in ("glm53-flash", "kimi-k31")
    is_pd = mode == "pd"
    eagle_on = _has_flag(all_flags, "--speculative-algorithm")

    # 1. FP8 KV cache + TileLang DSA silently crashes at 128K on H100
    kv_dtype = _flag_value(all_flags, "--kv-cache-dtype")
    dsa_backend = _flag_value(all_flags, "--dsa-prefill-backend") or _flag_value(all_flags, "--dsa-decode-backend")
    if kv_dtype and "fp8" in kv_dtype.lower() and (dsa_backend == "tilelang" or model_family.startswith("glm53")):
        issues.append(ValidationIssue(
            "error", "h100_fp8_kv_tilelang_crash",
            "H100 TileLang DSA silently crashes at 128K with fp8 KV cache; lock --kv-cache-dtype bfloat16/bf16.",
        ))

    # 2. TBO not implemented for Glm5Next (KDA+DSA) in SGLang v1.0.0
    if _has_flag(all_flags, "--enable-two-batch-overlap") and model_family.startswith("glm53"):
        issues.append(ValidationIssue(
            "error", "glm5next_tbo_unsupported",
            "SGLang v1.0.0 raises NotImplementedError for --enable-two-batch-overlap on Glm5Next.",
        ))

    # 3. Attn-DP8 + EAGLE on 8xH100-80GB crashes with max_mamba_cache_size=4
    attn_dp = int(_flag_value(all_flags, "--attn-dp-size", 0) or (topo.get("attn_dp", topo.get("dp", 0)) if isinstance(topo, dict) else 0))
    if model_family == "glm53-flash" and gpu_vram_gb <= 80 and gpu_budget == 8 and attn_dp >= 8 and eagle_on:
        issues.append(ValidationIssue(
            "error", "h100_80g_attndp8_eagle_oom",
            "8xH100-80GB cannot run --attn-dp-size 8 with EAGLE (max_mamba_cache_size=4); use TP8+EP8 or 16G Wide-EP16.",
        ))

    # 4. DeepEP low_latency max dispatch tokens per rank <= 128
    deepep_mode = _flag_value(d_flags, "--deepep-mode")
    cg_max_bs = _flag_value(d_flags, "--cuda-graph-max-bs-decode")
    if deepep_mode == "low_latency" and cg_max_bs is not None and int(cg_max_bs) > 128:
        issues.append(ValidationIssue(
            "error", "deepep_low_latency_bs_limit",
            f"DeepEP low_latency asserts --cuda-graph-max-bs-decode <= 128 (got {cg_max_bs}).",
        ))

    # 5. mamba-radix-cache-strategy=no_buffer incompatible with colocated DSA (page_size=64)
    mamba_strat_coloc = _flag_value(base_flags, "--mamba-radix-cache-strategy")
    if not is_pd and mamba_strat_coloc == "no_buffer" and is_hybrid_kda:
        issues.append(ValidationIssue(
            "error", "mamba_no_buffer_colocated",
            "--mamba-radix-cache-strategy no_buffer is only valid for pure Decode (not colocated DSA page_size=64).",
        ))

    # 6. TP8+EP8 pure Prefill OOMs on chunked-prefill-size > 16384 on H100-80GB
    prefill_tp = topo.get("prefill_tp", 8) if isinstance(topo, dict) and is_pd else (8 if gpu_budget == 8 else 16)
    p_chunk = _flag_value(p_flags, "--chunked-prefill-size")
    if model_family == "glm53-flash" and gpu_vram_gb <= 80 and prefill_tp == 8 and p_chunk is not None and int(p_chunk) > 16384:
        issues.append(ValidationIssue(
            "error", "tp8_prefill_chunk_oom",
            f"8xH100 TP8+EP8 (~38.25 GB weights/GPU) OOMs with --chunked-prefill-size {p_chunk} > 16384.",
        ))

    # 7. sgl-router cache_aware cannot be combined with --no-tokenizer
    router_policy = topo.get("router_policy") if isinstance(topo, dict) else None
    if (router_policy == "cache_aware" or _flag_value(r_flags, "--policy") == "cache_aware") and _has_flag(r_flags, "--no-tokenizer"):
        issues.append(ValidationIssue(
            "error", "router_cache_aware_needs_tokenizer",
            "sgl-router --policy cache_aware requires --tokenizer-path and cannot use --no-tokenizer.",
        ))

    # 8. Hybrid KDA/Mamba + write_through HiCache collapses throughput by ~5x
    if is_hybrid_kda and _has_flag(all_flags, "--enable-hierarchical-cache"):
        if _flag_value(all_flags, "--hicache-write-policy", "write_through") == "write_through":
            issues.append(ValidationIssue(
                "warning", "kda_write_through_hicache_collapse",
                "Hybrid KDA/Mamba models suffer ~5x throughput collapse with write_through HiCache; disable it and tune HBM Mamba ratio.",
            ))

    # 9. Severe H100 performance warnings (what handicapped the original pd-p/pd-d/agg manifests!)
    if is_hybrid_kda:
        mamba_dtype = _flag_value(all_flags, "--mamba-ssm-dtype")
        if mamba_dtype not in ("bfloat16", "bf16"):
            issues.append(ValidationIssue(
                "warning", "mamba_fp32_state_wall",
                "Missing --mamba-ssm-dtype bfloat16; default fp32 Mamba halves state capacity and caps concurrency.",
            ))
        mamba_ratio = _flag_value(all_flags, "--mamba-full-memory-ratio")
        if mamba_ratio is not None and float(mamba_ratio) < 0.45:
            issues.append(ValidationIssue(
                "warning", "mamba_low_memory_ratio",
                f"--mamba-full-memory-ratio {mamba_ratio} starves 34 KDA layers on H100; 0.50-0.55 unlocks 2-3x concurrency.",
            ))

    if not _has_flag(all_flags, "--disable-prefill-cuda-graph") and model_family == "glm53-flash":
        issues.append(ValidationIssue(
            "warning", "prefill_cuda_graph_wasted_vram",
            "Add --disable-prefill-cuda-graph to save ~6-8 GB HBM and ~5 min startup time on GLM-5.3-Flash.",
        ))

    if mode == "wide_ep" and eagle_on:
        issues.append(ValidationIssue(
            "warning", "wide_ep_colocated_eagle_itl_spike",
            "Colocated Wide-EP + Attn-DP + EAGLE suffers severe ITL P99 stalls (~2,900 ms) under 64K/128K prefill; "
            "either disable EAGLE for max throughput (T6) or use PD disaggregation for interactive SLA (E3).",
        ))

    return issues


def estimate_pd_split(input_tokens: int, output_tokens: int, cache_hit_ratio: float,
                      gpu_budget: int, *, gpus_per_node: int = 8, eagle: bool = True) -> dict:
    """Analytical xP:yD split estimator from H100 first-principles formula:
       N_P / N_D ~= (ISL * (1 - h) / T_prefill_per_node) / (OSL / T_decode_per_node)
    """
    nodes = gpu_budget // gpus_per_node
    uncached = max(1.0, input_tokens * (1.0 - cache_hit_ratio))
    t_p = GLM53_FLASH_NODE_PROFILES["prefill_uncached_tok_s_per_8gpu"]
    t_d = (GLM53_FLASH_NODE_PROFILES["decode_output_tok_s_per_8gpu_eagle"] if eagle
           else GLM53_FLASH_NODE_PROFILES["decode_output_tok_s_per_8gpu_no_eagle"])
    ideal_p_over_d = (uncached / t_p) / (output_tokens / t_d)
    if nodes < 2:
        return {"nodes": nodes, "prefill_nodes": 0, "decode_nodes": 0, "ideal_p_to_d": round(ideal_p_over_d, 2)}
    p_nodes = max(1, min(nodes - 1, round(nodes * ideal_p_over_d / (1.0 + ideal_p_over_d))))
    d_nodes = nodes - p_nodes
    est_cluster_out_tok_s = min(p_nodes * t_p / uncached * output_tokens, d_nodes * t_d)
    est_tpm = est_cluster_out_tok_s * (input_tokens + output_tokens) / output_tokens * 60.0
    return {
        "nodes": nodes,
        "prefill_nodes": p_nodes,
        "decode_nodes": d_nodes,
        "ideal_p_to_d": round(ideal_p_over_d, 2),
        "est_goodput_out_tok_s_per_gpu": round(est_cluster_out_tok_s / gpu_budget, 1),
        "est_cluster_tpm_millions": round(est_tpm / 1e6, 2),
    }


def recommend_h100_candidates(preset: str = "64k-1k", gpu_budget: int = 16,
                              cache_hit_ratio: float = 0.90, goal: str = "pareto_j",
                              model_family: str = "glm53-flash") -> dict:
    """Generate validated H100 candidate configs tailored for 64K/128K->1K optimization."""
    input_tokens, output_tokens = PRESET_LENGTHS[preset]
    ctx = input_tokens + output_tokens + 2048
    pd_est = estimate_pd_split(input_tokens, output_tokens, cache_hit_ratio, gpu_budget, eagle=True)

    common_glm_flash = [
        "--context-length", str(ctx),
        "--kv-cache-dtype", "bfloat16",
        "--dsa-prefill-backend", "tilelang",
        "--dsa-decode-backend", "tilelang",
        "--moe-runner-backend", "deep_gemm",
        "--mamba-ssm-dtype", "bfloat16",
        "--mamba-full-memory-ratio", "0.55",
        "--disable-prefill-cuda-graph",
        "--mm-enable-dp-encoder",
        "--enable-cache-report",
        "--enable-metrics",
        "--enable-request-time-stats-logging",
    ]
    eagle3 = [
        "--speculative-algorithm", "EAGLE",
        "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1",
        "--speculative-num-draft-tokens", "4",
    ]

    candidates = []
    if gpu_budget >= 16 and gpu_budget % 16 == 0:
        # T6-style Wide-EP16 (NO EAGLE): Max Goodput/GPU & 100M TPM champion
        candidates.append({
            "id": f"sglang/wide-ep16-no-eagle/{preset}",
            "engine": "sglang",
            "target_regime": "max_throughput",
            "topology": {"mode": "wide_ep", "ep": 16, "attn_dp": 16, "a2a_backend": "deepep"},
            "flags": common_glm_flash + [
                "--mem-fraction-static", "0.84",
                "--chunked-prefill-size", "32768",
                "--cuda-graph-max-bs-decode", "128",
                "--max-running-requests", "384" if preset == "64k-1k" else "192",
            ],
            "prefill_flags": [], "decode_flags": [], "router_flags": [],
        })

    if gpu_budget >= 16 and gpu_budget % 8 == 0:
        p_rep = pd_est["prefill_nodes"]
        d_rep = pd_est["decode_nodes"]
        # Upgraded E3/F8a-style PD (fixes the handicapped mamba fp32 / ratio 0.25 / mem 0.75 / chunk 8192!)
        candidates.append({
            "id": f"sglang/{p_rep}P{d_rep}D-tp8-bf16m-eagle3/{preset}",
            "engine": "sglang",
            "target_regime": "interactive_sla",
            "topology": {
                "mode": "pd",
                "prefill_replicas": p_rep, "prefill_tp": 8,
                "decode_replicas": d_rep, "decode_tp": 8,
                "router_policy": "cache_aware" if p_rep > 1 else "round_robin",
            },
            "flags": common_glm_flash + eagle3 + ["--ep-size", "8"],
            "prefill_flags": [
                "--mem-fraction-static", "0.84",
                "--chunked-prefill-size", "16384",
                "--disable-decode-cuda-graph",
                "--max-running-requests", "64",
            ],
            "decode_flags": [
                "--mem-fraction-static", "0.88",
                "--mamba-radix-cache-strategy", "no_buffer",
                "--disaggregation-decode-enable-radix-cache",
                "--cuda-graph-max-bs-decode", "96",
                "--max-running-requests", "128",
            ],
            "router_flags": [],
        })

    if gpu_budget >= 8 and gpu_budget % 8 == 0:
        reps = gpu_budget // 8
        # T4-style Replicated TP8+EP8 + bf16M + cache_aware router (no EAGLE for max single-node throughput)
        candidates.append({
            "id": f"sglang/{reps}x-tp8-bf16m-no-eagle/{preset}",
            "engine": "sglang",
            "target_regime": "max_throughput",
            "topology": {
                "mode": "replicated_agg", "replicas": reps, "tp": 8,
                "router_policy": "cache_aware" if reps > 1 else "round_robin",
            },
            "flags": common_glm_flash + [
                "--ep-size", "8",
                "--mem-fraction-static", "0.85",
                "--chunked-prefill-size", "16384",
                "--cuda-graph-max-bs-decode", "256",
                "--max-running-requests", "256" if preset == "64k-1k" else "128",
            ],
            "prefill_flags": [], "decode_flags": [], "router_flags": [],
        })

    # Score & sort candidates by requested goal, attaching validation audit
    priority = {
        "max_throughput": {"max_throughput": 0, "interactive_sla": 1},
        "interactive_sla": {"interactive_sla": 0, "max_throughput": 1},
        "pareto_j": {"interactive_sla": 0, "max_throughput": 0},
    }[goal]
    for cand in candidates:
        issues = validate_h100_candidate(cand, gpu_budget=gpu_budget, model_family=model_family)
        cand["validation"] = {
            "passed": not any(i.severity == "error" for i in issues),
            "issues": [{"severity": i.severity, "rule": i.rule, "message": i.message} for i in issues],
        }
    candidates.sort(key=lambda c: priority.get(c["target_regime"], 9))
    return {
        "preset": preset,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_hit_ratio": cache_hit_ratio,
        "gpu_budget": gpu_budget,
        "goal": goal,
        "analytical_pd_estimate": pd_est,
        "candidates": candidates,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="H100 analytical P:D advisor & candidate pre-flight validator.")
    parser.add_argument("--preset", choices=tuple(PRESET_LENGTHS), default="64k-1k")
    parser.add_argument("--gpus", type=int, default=16)
    parser.add_argument("--hit-ratio", type=float, default=0.90)
    parser.add_argument("--goal", choices=("max_throughput", "interactive_sla", "pareto_j"), default="pareto_j")
    parser.add_argument("--model-family", choices=("glm53-flash", "glm53", "kimi-k31"), default="glm53-flash")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    plan = recommend_h100_candidates(args.preset, args.gpus, args.hit_ratio, args.goal, args.model_family)
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    est = plan["analytical_pd_estimate"]
    print(f"H100 Advisor | {args.preset} | {args.gpus} GPUs | hit={args.hit_ratio:.0%} | goal={args.goal}")
    print(f"  Analytical P:D split (8-GPU nodes): {est['prefill_nodes']}P:{est['decode_nodes']}D "
          f"(ideal P/D={est['ideal_p_to_d']}, est {est.get('est_goodput_out_tok_s_per_gpu')} out tok/s/GPU, "
          f"{est.get('est_cluster_tpm_millions')}M TPM)")
    for cand in plan["candidates"]:
        status = "PASS" if cand["validation"]["passed"] else "BLOCKED"
        print(f"  [{status}] {cand['id']} ({cand['target_regime']})")
        for issue in cand["validation"]["issues"]:
            print(f"      - {issue['severity'].upper()} ({issue['rule']}): {issue['message']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
