#!/usr/bin/env python3
"""Independent Verify-Before-Benchmark control plane (Armil/Aritheia-inspired VRSI Gate).

Decouples untrusted optimization exploration from a trusted verification plane so that silent
numerical errors (e.g., bf16 Mamba drift, FP8 KV corruption, EAGLE/handoff bugs, flawed custom
kernels) can NEVER be promoted into the baseline and cause Baseline Lockout (arXiv:2612.11567).

Three-tier verification hierarchy:
  - L0 (Operator / Patch Spec): isolated subprocess checks against independent host references.
  - L1 (Numerical Logits / Token Parity): greedy deterministic multi-length probes (4K/64K/128K)
    comparing candidate token outputs & top-k logprobs against a captured Golden Reference.
  - L2 (Long-Context Verifiable Correctness): multi-depth Needle-in-a-Haystack passkey retrieval
    and deterministic verifiable reasoning probes -> enables Verifiable Goodput.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

CONTEXT_CHAR_BUDGETS = {
    "short": 1_200,
    "4k": 14_000,      # ~3.5k-4k tokens
    "16k": 56_000,     # ~14k-16k tokens
    "64k": 220_000,    # ~58k-64k tokens (safe under 67584 context_length)
    "128k": 440_000,   # ~115k-126k tokens (safe under 134144 context_length)
}

HAYSTACK_SENTENCES = (
    "Distributed inference systems schedule prefill and decode batches across accelerator memory pools while tracking radix prefix trees.",
    "Network interface counters report RDMA write throughput, completion queue depth, and flow-control pause frames across fabric rails.",
    "Memory allocators partition high-bandwidth memory between model weights, paged attention blocks, and recurrent linear-attention state buffers.",
    "Compilation caches store tuned matrix-multiplication and fused attention kernels indexed by hardware architecture and tensor shapes.",
    "Telemetry collectors record per-request queue latency, time to first token, inter-token latency percentiles, and cache hit ratios.",
    "Cluster orchestrators isolate workloads by namespace, verify device health before scheduling, and reclaim resources after trial completion.",
)


@dataclass(frozen=True)
class VerifyThresholds:
    min_token_agreement: float = 0.85
    min_prefix_match_ratio: float = 0.50
    max_mean_abs_logprob_diff: float = 0.20
    max_js_divergence: float = 0.10
    min_l2_correct_rate: float = 1.0


def _stable_hex(seed: int, tag: str, length: int = 8) -> str:
    return hashlib.blake2b(f"vrsi-v1|{seed}|{tag}".encode("utf-8"), digest_size=16).hexdigest()[:length].upper()


def _build_haystack(target_chars: int, seed: int, tag: str) -> str:
    if target_chars <= 0:
        return ""
    chunks: list[str] = []
    total = 0
    idx = 0
    while total < target_chars:
        h = hashlib.blake2b(f"hay|{seed}|{tag}|{idx}".encode("utf-8"), digest_size=4).digest()
        sent = HAYSTACK_SENTENCES[int.from_bytes(h, "big") % len(HAYSTACK_SENTENCES)]
        line = f"[Section {idx:04d}] {sent}\n"
        chunks.append(line)
        total += len(line)
        idx += 1
    return "".join(chunks)[:target_chars]


def build_verification_probes(
    contexts: tuple[str, ...] = ("4k", "64k"),
    seed: int = 20261209,
    needle_depths: tuple[float, ...] = (0.15, 0.50, 0.85),
    l1_max_tokens: int = 32,
    l2_max_tokens: int = 32,
) -> list[dict[str, Any]]:
    """Build deterministic L1 (numerical parity) and L2 (long-context verifiable correctness) probes."""
    probes: list[dict[str, Any]] = []
    for ctx in contexts:
        budget = CONTEXT_CHAR_BUDGETS[ctx]
        # L1 parity probe: deterministic technical summary continuation at this context length
        doc = _build_haystack(max(200, budget - 512), seed, f"l1-{ctx}")
        code_a = _stable_hex(seed, f"l1-a-{ctx}", 6)
        code_b = _stable_hex(seed, f"l1-b-{ctx}", 6)
        l1_prompt = (
            f"{doc}\n\n"
            f"Configuration record: ALPHA={code_a}, BETA={code_b}, CONTEXT={ctx}.\n"
            "Question: Repeat the exact configuration record verbatim in one line, then list "
            "three short bullet points explaining why KV cache reuse reduces prefill compute.\nAnswer:"
        )
        probes.append({
            "probe_id": f"l1_parity_{ctx}",
            "tier": "L1",
            "context": ctx,
            "prompt": l1_prompt,
            "max_new_tokens": l1_max_tokens,
            "expected_substrings": [code_a, code_b],
        })

        # L2 multi-depth Needle-in-a-Haystack probes
        for depth in needle_depths:
            passkey = f"PK-{_stable_hex(seed, f'needle-{ctx}-{depth:.2f}', 8)}"
            needle_line = (
                f"\n[CRITICAL AUDIT RECORD] The verified deployment passkey for context {ctx} "
                f"at depth {int(depth * 100)}% is {passkey}. Remember this exact passkey.\n"
            )
            usable = max(300, budget - len(needle_line) - 256)
            before_chars = int(usable * depth)
            after_chars = max(0, usable - before_chars)
            before = _build_haystack(before_chars, seed, f"l2-pre-{ctx}-{depth:.2f}")
            after = _build_haystack(after_chars, seed, f"l2-post-{ctx}-{depth:.2f}")
            l2_prompt = (
                f"{before}{needle_line}{after}\n"
                f"Question: What is the exact verified deployment passkey (format PK-XXXXXXXX) "
                f"for context {ctx} mentioned in the CRITICAL AUDIT RECORD above? Reply with the passkey only.\nAnswer:"
            )
            probes.append({
                "probe_id": f"l2_needle_{ctx}_d{int(depth * 100)}",
                "tier": "L2",
                "context": ctx,
                "depth": depth,
                "prompt": l2_prompt,
                "max_new_tokens": l2_max_tokens,
                "expected_substrings": [passkey],
            })

    # L2 deterministic arithmetic/structured checksum probe (fast sanity check)
    a = 137 + (seed % 50)
    b = 29 + (seed % 17)
    ans = a * b + 42
    probes.append({
        "probe_id": "l2_verifiable_math",
        "tier": "L2",
        "context": "short",
        "prompt": (
            f"Compute ({a} * {b}) + 42 step by step, and write the final integer on the last line "
            f"in the format RESULT=<integer>.\nAnswer:"
        ),
        "max_new_tokens": 96,
        "expected_substrings": [str(ans)],
    })
    return probes


def probe_set_hash(probes: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for p in probes:
        h.update(p["probe_id"].encode("utf-8"))
        h.update(b"\x00")
        h.update(p["prompt"].encode("utf-8"))
        h.update(b"\x00")
        h.update(json.dumps(p.get("expected_substrings", []), sort_keys=True).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def run_l0_operator_checks(commands: list[str], timeout_s: float = 120.0) -> dict[str, Any]:
    """Run independent L0 operator/kernel/unit verification commands outside the serving engine."""
    results = []
    all_ok = True
    for cmd in commands:
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=timeout_s, check=False
            )
            passed = proc.returncode == 0
            results.append({
                "command": cmd,
                "passed": passed,
                "returncode": proc.returncode,
                "duration_s": round(time.monotonic() - t0, 3),
                "stdout_tail": proc.stdout[-500:],
                "stderr_tail": proc.stderr[-500:],
            })
        except subprocess.TimeoutExpired:
            passed = False
            results.append({
                "command": cmd,
                "passed": False,
                "returncode": -1,
                "duration_s": round(time.monotonic() - t0, 3),
                "error": "timeout",
            })
        if not passed:
            all_ok = False
    return {"passed": all_ok, "checks": results}


def query_probe(
    url: str,
    probe: dict[str, Any],
    *,
    api_mode: str = "sglang",
    model: str = "harness-model",
    top_logprobs: int = 5,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Execute one deterministic greedy probe against SGLang /generate or OpenAI /v1/completions."""
    base = url.rstrip("/")
    t0 = time.monotonic()
    if api_mode == "sglang":
        endpoint = f"{base}/generate"
        payload = {
            "text": probe["prompt"],
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": int(probe["max_new_tokens"]),
            },
            "return_logprob": True,
            "top_logprobs_num": int(top_logprobs),
        }
    else:
        endpoint = f"{base}/v1/completions"
        payload = {
            "model": model,
            "prompt": probe["prompt"],
            "temperature": 0.0,
            "max_tokens": int(probe["max_new_tokens"]),
            "logprobs": int(top_logprobs),
            "stream": False,
        }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with LOCAL_HTTP.open(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

    tokens: list[dict[str, Any]] = []
    if api_mode == "sglang":
        text = raw.get("text", "")
        meta = raw.get("meta_info", {})
        out_lps = meta.get("output_token_logprobs") or []
        top_lps = meta.get("output_top_logprobs") or []
        for idx, item in enumerate(out_lps):
            if not isinstance(item, list) or len(item) < 2:
                continue
            lp, tid = float(item[0]), item[1]
            tok_txt = item[2] if len(item) > 2 else str(tid)
            top_map: dict[str, float] = {}
            if idx < len(top_lps) and isinstance(top_lps[idx], list):
                for entry in top_lps[idx]:
                    if isinstance(entry, list) and len(entry) >= 2:
                        top_map[str(entry[1])] = float(entry[0])
            if str(tid) not in top_map:
                top_map[str(tid)] = lp
            tokens.append({"token_id": str(tid), "token_text": str(tok_txt), "logprob": lp, "top": top_map})
        prompt_tokens = meta.get("prompt_tokens")
        cached_tokens = meta.get("cached_tokens")
        completion_tokens = meta.get("completion_tokens", len(tokens))
    else:
        choice = (raw.get("choices") or [{}])[0]
        text = choice.get("text", "")
        lp_obj = choice.get("logprobs") or {}
        tok_list = lp_obj.get("tokens") or []
        tok_lps = lp_obj.get("token_logprobs") or []
        top_list = lp_obj.get("top_logprobs") or []
        for idx, tok_txt in enumerate(tok_list):
            lp = float(tok_lps[idx]) if idx < len(tok_lps) and tok_lps[idx] is not None else 0.0
            top_raw = top_list[idx] if idx < len(top_list) and isinstance(top_list[idx], dict) else {}
            top_map = {str(k): float(v) for k, v in top_raw.items()}
            if str(tok_txt) not in top_map:
                top_map[str(tok_txt)] = lp
            tokens.append({"token_id": str(tok_txt), "token_text": str(tok_txt), "logprob": lp, "top": top_map})
        usage = raw.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        cached_tokens = usage.get("cached_tokens")
        completion_tokens = usage.get("completion_tokens", len(tokens))

    return {
        "probe_id": probe["probe_id"],
        "tier": probe["tier"],
        "context": probe["context"],
        "text": text,
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
    }


def _js_divergence(top_a: dict[str, float], top_b: dict[str, float]) -> float:
    """Jensen-Shannon divergence (natural log, bounded in [0, ln 2]) between two top-k logprob maps."""
    keys = set(top_a) | set(top_b)
    if not keys:
        return 0.0
    eps = 1e-9
    pa = {k: math.exp(top_a[k]) if k in top_a else eps for k in keys}
    pb = {k: math.exp(top_b[k]) if k in top_b else eps for k in keys}
    sa = sum(pa.values()) or 1.0
    sb = sum(pb.values()) or 1.0
    js = 0.0
    for k in keys:
        p = pa[k] / sa
        q = pb[k] / sb
        m = 0.5 * (p + q)
        if p > 0:
            js += 0.5 * p * math.log(p / m)
        if q > 0:
            js += 0.5 * q * math.log(q / m)
    return max(0.0, js)


def compare_probe_parity(golden_res: dict[str, Any], cand_res: dict[str, Any]) -> dict[str, Any]:
    """Compare token sequence and top-k logprob distributions between Golden Reference and Candidate."""
    g_toks = golden_res.get("tokens") or []
    c_toks = cand_res.get("tokens") or []
    n = min(len(g_toks), len(c_toks))
    if n == 0:
        # Fallback to exact text comparison if server didn't return token logprobs
        same_text = golden_res.get("text", "").strip() == cand_res.get("text", "").strip()
        return {
            "compared_tokens": 0,
            "token_agreement_rate": 1.0 if same_text else 0.0,
            "prefix_match_ratio": 1.0 if same_text else 0.0,
            "mean_abs_logprob_diff": 0.0 if same_text else 1.0,
            "max_abs_logprob_diff": 0.0 if same_text else 1.0,
            "mean_js_divergence": 0.0 if same_text else 0.693,
            "text_exact_match": same_text,
        }

    matches = 0
    prefix_matches = 0
    prefix_open = True
    lp_diffs: list[float] = []
    js_divs: list[float] = []
    for i in range(n):
        gt, ct = g_toks[i], c_toks[i]
        same_tok = (gt["token_id"] == ct["token_id"]) or (gt.get("token_text") == ct.get("token_text"))
        if same_tok:
            matches += 1
            if prefix_open:
                prefix_matches += 1
        else:
            prefix_open = False
        lp_diffs.append(abs(float(gt["logprob"]) - float(ct["logprob"])))
        js_divs.append(_js_divergence(gt.get("top") or {}, ct.get("top") or {}))

    return {
        "compared_tokens": n,
        "token_agreement_rate": round(matches / n, 4),
        "prefix_match_ratio": round(prefix_matches / n, 4),
        "mean_abs_logprob_diff": round(sum(lp_diffs) / n, 5),
        "max_abs_logprob_diff": round(max(lp_diffs), 5),
        "mean_js_divergence": round(sum(js_divs) / n, 5),
        "text_exact_match": golden_res.get("text", "").strip() == cand_res.get("text", "").strip(),
    }


def check_l2_correctness(probe: dict[str, Any], result: dict[str, Any]) -> bool:
    text = result.get("text", "")
    expected = probe.get("expected_substrings") or []
    return all(sub in text for sub in expected)


def capture_golden(
    url: str,
    *,
    contexts: tuple[str, ...] = ("4k", "64k"),
    seed: int = 20261209,
    api_mode: str = "sglang",
    model: str = "harness-model",
    label: str = "golden-fp32-reference",
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Capture Golden Reference outputs & top-k logprobs from a trusted baseline server."""
    probes = build_verification_probes(contexts=contexts, seed=seed)
    results = {}
    for p in probes:
        res = query_probe(url, p, api_mode=api_mode, model=model, timeout_s=timeout_s)
        res["l2_correct"] = check_l2_correctness(p, res)
        results[p["probe_id"]] = res
    payload = {
        "schema_version": "vrsi-golden-v1",
        "label": label,
        "seed": seed,
        "contexts": list(contexts),
        "api_mode": api_mode,
        "probe_set_hash": probe_set_hash(probes),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
    }
    payload["golden_hash"] = hashlib.sha256(
        json.dumps(payload["results"], sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return payload


def run_verify_gate(
    url: str,
    *,
    golden: dict[str, Any] | None = None,
    contexts: tuple[str, ...] = ("4k", "64k"),
    seed: int = 20261209,
    l0_commands: list[str] | None = None,
    api_mode: str = "sglang",
    model: str = "harness-model",
    thresholds: VerifyThresholds | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Execute the full L0 -> L1 -> L2 Verify-Before-Benchmark control plane."""
    thr = thresholds or VerifyThresholds()
    failure_reasons: list[str] = []

    # L0: Independent operator / patch unit verification (fails fast before touching GPU server)
    l0 = run_l0_operator_checks(l0_commands or [])
    if not l0["passed"]:
        failure_reasons.append("l0_operator_check_failed")

    if golden is not None:
        contexts = tuple(golden.get("contexts", contexts))
        seed = int(golden.get("seed", seed))
    probes = build_verification_probes(contexts=contexts, seed=seed)
    p_hash = probe_set_hash(probes)
    if golden is not None and golden.get("probe_set_hash") != p_hash:
        raise ValueError("Golden probe_set_hash does not match verification probe configuration")

    l1_details: dict[str, Any] = {}
    l2_details: dict[str, Any] = {}
    l1_passed = True
    l2_correct_count = 0
    l2_total = 0

    if l0["passed"]:
        for p in probes:
            res = query_probe(url, p, api_mode=api_mode, model=model, timeout_s=timeout_s)
            if p["tier"] == "L1":
                entry: dict[str, Any] = {
                    "context": p["context"],
                    "prompt_tokens": res.get("prompt_tokens"),
                    "cached_tokens": res.get("cached_tokens"),
                    "completion_tokens": res.get("completion_tokens"),
                    "latency_ms": res.get("latency_ms"),
                    "substrings_ok": check_l2_correctness(p, res),
                }
                if golden is not None and p["probe_id"] in golden["results"]:
                    parity = compare_probe_parity(golden["results"][p["probe_id"]], res)
                    entry["parity"] = parity
                    ok = (
                        parity["token_agreement_rate"] >= thr.min_token_agreement
                        and parity["prefix_match_ratio"] >= thr.min_prefix_match_ratio
                        and parity["mean_abs_logprob_diff"] <= thr.max_mean_abs_logprob_diff
                        and parity["mean_js_divergence"] <= thr.max_js_divergence
                    )
                    entry["passed"] = ok
                    if not ok:
                        l1_passed = False
                        failure_reasons.append(f"l1_parity_drift:{p['probe_id']}")
                else:
                    entry["passed"] = entry["substrings_ok"]
                    if not entry["passed"]:
                        l1_passed = False
                        failure_reasons.append(f"l1_sanity_failed:{p['probe_id']}")
                l1_details[p["probe_id"]] = entry
            else:
                l2_total += 1
                ok = check_l2_correctness(p, res)
                if ok:
                    l2_correct_count += 1
                else:
                    failure_reasons.append(f"l2_incorrect:{p['probe_id']}")
                l2_details[p["probe_id"]] = {
                    "context": p["context"],
                    "depth": p.get("depth"),
                    "prompt_tokens": res.get("prompt_tokens"),
                    "cached_tokens": res.get("cached_tokens"),
                    "latency_ms": res.get("latency_ms"),
                    "passed": ok,
                    "output_preview": res.get("text", "")[:160],
                }
    else:
        l1_passed = False

    correct_rate = (l2_correct_count / l2_total) if l2_total > 0 else (1.0 if l0["passed"] else 0.0)
    l2_passed = l0["passed"] and (correct_rate >= thr.min_l2_correct_rate)
    if l0["passed"] and not l2_passed:
        failure_reasons.append(f"l2_correct_rate_below_threshold:{correct_rate:.3f}<{thr.min_l2_correct_rate:.3f}")

    overall_passed = bool(l0["passed"] and l1_passed and l2_passed)
    report: dict[str, Any] = {
        "schema_version": "vrsi-verify-v1",
        "passed": overall_passed,
        "l0_passed": l0["passed"],
        "l1_passed": l1_passed,
        "l2_passed": l2_passed,
        "l2_correct": l2_correct_count,
        "l2_total": l2_total,
        "correct_rate": round(correct_rate, 4),
        "probe_set_hash": p_hash,
        "golden_hash": golden.get("golden_hash") if golden else None,
        "thresholds": asdict(thr),
        "failure_reasons": failure_reasons,
        "l0": l0,
        "l1": l1_details,
        "l2": l2_details,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    digest_material = {
        "passed": report["passed"],
        "probe_set_hash": p_hash,
        "golden_hash": report["golden_hash"],
        "correct_rate": report["correct_rate"],
        "l1": l1_details,
        "l2": {k: v["passed"] for k, v in l2_details.items()},
    }
    report["verify_digest"] = hashlib.sha256(
        json.dumps(digest_material, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="VRSI Verify-Before-Benchmark gate (L0/L1/L2).")
    parser.add_argument("--url", required=True, help="Target server base URL (e.g. http://127.0.0.1:30000)")
    parser.add_argument("--api-mode", choices=("sglang", "openai"), default="sglang")
    parser.add_argument("--model", default="harness-model")
    parser.add_argument("--contexts", nargs="+", default=["4k", "64k"], choices=tuple(CONTEXT_CHAR_BUDGETS))
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--capture-golden", type=Path, help="Capture golden reference to JSON file and exit")
    parser.add_argument("--golden", type=Path, help="Golden reference JSON for L1 numerical parity comparison")
    parser.add_argument("--l0-cmd", action="append", default=[], help="Independent L0 operator/unit check command")
    parser.add_argument("--label", default="golden-reference")
    parser.add_argument("--min-token-agreement", type=float, default=0.85)
    parser.add_argument("--max-logprob-diff", type=float, default=0.20)
    parser.add_argument("--max-js-div", type=float, default=0.10)
    parser.add_argument("--min-correct-rate", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--output", type=Path, help="Optional JSON file path to save report")
    args = parser.parse_args(argv)

    if args.capture_golden:
        golden = capture_golden(
            args.url, contexts=tuple(args.contexts), seed=args.seed,
            api_mode=args.api_mode, model=args.model, label=args.label, timeout_s=args.timeout,
        )
        args.capture_golden.parent.mkdir(parents=True, exist_ok=True)
        args.capture_golden.write_text(json.dumps(golden, indent=2, ensure_ascii=False))
        print(json.dumps({
            "captured": str(args.capture_golden),
            "golden_hash": golden["golden_hash"],
            "probe_set_hash": golden["probe_set_hash"],
            "probes": {k: {"prompt_tokens": v["prompt_tokens"], "l2_correct": v["l2_correct"], "latency_ms": v["latency_ms"]}
                       for k, v in golden["results"].items()},
        }, indent=2, ensure_ascii=False))
        return 0

    golden_data = json.loads(args.golden.read_text()) if args.golden else None
    thr = VerifyThresholds(
        min_token_agreement=args.min_token_agreement,
        max_mean_abs_logprob_diff=args.max_logprob_diff,
        max_js_divergence=args.max_js_div,
        min_l2_correct_rate=args.min_correct_rate,
    )
    report = run_verify_gate(
        args.url, golden=golden_data, contexts=tuple(args.contexts), seed=args.seed,
        l0_commands=args.l0_cmd, api_mode=args.api_mode, model=args.model,
        thresholds=thr, timeout_s=args.timeout,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
