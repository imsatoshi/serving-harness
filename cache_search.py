#!/usr/bin/env python3
"""Measure 64K/128K->1K SGLang goodput with a verified hot prefix on an owned server."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPException
from itertools import count

from benchmark import (
    LOCAL_HTTP,
    itl_under_slo,
    percentile,
    score,
    steady_state_window,
    stream_response,
    tpot_under_slo,
    ttft_under_slo,
)

INPUT_TOKENS = 65_536
OUTPUT_TOKENS = 1_024
TARGET_CACHE_RATIO = 0.90
MIN_CACHED_TOKENS = math.ceil(INPUT_TOKENS * TARGET_CACHE_RATIO)
SLO = {"ttft_ms": 3000, "strict_ttft": True, "tpot_ms": None, "min_success_rate": 1}
GPU_COUNT = 8
WORKLOAD_VERSION = "v2-stateless"

# Presets keep shared prefix aligned to 256-token KV/Mamba cache pages (>=90% hit ratio).
PRESETS = {
    "64k-1k": {"input_tokens": 65_536, "prefix_tokens": 59_136, "output_tokens": 1_024},
    "128k-1k": {"input_tokens": 131_072, "prefix_tokens": 118_016, "output_tokens": 1_024},
}


def aligned_prefix_tokens(input_tokens: int, cache_ratio: float = TARGET_CACHE_RATIO, align: int = 256) -> int:
    raw = math.ceil(input_tokens * cache_ratio)
    aligned = math.ceil(raw / align) * align
    return min(aligned, input_tokens - 2)


def generate(url, ids_or_text, output, timeout, *, routed_dp_rank=None, rid=None, window_start=None):
    started = time.monotonic()
    is_text = isinstance(ids_or_text, str)
    body = {
        ("text" if is_text else "input_ids"): ids_or_text,
        "stream": True,
        "sampling_params": {
            "max_new_tokens": output, "temperature": 0, "ignore_eos": True,
        },
    }
    if routed_dp_rank is not None:
        body["routed_dp_rank"] = routed_dp_rank
    if rid is not None:
        body["rid"] = rid
    first = last = None
    generated = 0
    itl_gaps = []
    meta = {}
    done = False
    try:
        with stream_response(url, body, started + timeout, route="/generate") as response:
            if response.status != 200:
                return {"error": f"http_{response.status}", "detail": response.read(600).decode(errors="replace"),
                        **({"client_request_id": rid} if rid else {})}
            for line in response:
                now = time.monotonic()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    return {"error": "stream_error", "detail": str(event["error"])[:600],
                            **({"client_request_id": rid} if rid else {})}
                meta.update(event.get("meta_info", {}))
                tokens = meta.get("completion_tokens", generated)
                if tokens > generated:
                    if first is None:
                        first = now
                    else:
                        itl_gaps.append(1000.0 * (now - last))
                    last, generated = now, tokens
    except (OSError, HTTPException, ValueError, TypeError) as exc:
        return {"error": type(exc).__name__, **({"client_request_id": rid} if rid else {})}
    finished = time.monotonic()
    finish = meta.get("finish_reason")
    aborted = isinstance(finish, dict) and finish.get("type") == "abort"
    if not done or aborted or generated != output or first is None or (output > 1 and first == last):
        return {"error": "incomplete_stream", "reported_tokens": generated, "done": done, "finish": finish,
                **({"client_request_id": rid} if rid else {})}
    prompt, cached = meta.get("prompt_tokens"), meta.get("cached_tokens")
    if ((not is_text and prompt != len(ids_or_text))
            or (is_text and (type(prompt) is not int or prompt <= 0))
            or type(cached) is not int or not 0 <= cached <= prompt):
        return {"error": "invalid_cache_metrics", "prompt_tokens": prompt, "cached_tokens": cached,
                **({"client_request_id": rid} if rid else {})}
    row = {
        "prompt_tokens": prompt, "cached_tokens": cached, "output_tokens": generated,
        "ttft_ms": 1000 * (first - started),
        "tpot_ms": 1000 * (last - first) / (generated - 1) if generated > 1 else None,
        **({
            "p95_itl_ms": percentile(itl_gaps, 0.95),
            "p99_itl_ms": percentile(itl_gaps, 0.99),
            "max_itl_ms": max(itl_gaps),
        } if itl_gaps else {}),
        **({
            "started_rel_s": started - window_start,
            "finished_rel_s": finished - window_start,
        } if window_start is not None else {}),
        **({"client_request_id": rid} if rid is not None else {}),
        **{key: meta[key] for key in ("id", "spec_accept_length", "spec_accept_rate", "spec_verify_ct",
                                      "e2e_latency", "first_token_latency", "before_queue",
                                      "queue_time", "storage_prefetch_wait", "other_queue",
                                      "prefill_latency", "after_prefill", "decode_throughput",
                                      "decode_latency", "kv_transfer_latency_ms") if key in meta},
    }
    return row


class Workload:
    """Stateless, order-independent, namespace-isolated deterministic workload generator.

    Formal requests are addressed strictly by `(seed, namespace, concurrency, index)` so
    reordering concurrency levels, changing warmup waves, or resuming a single point never
    alters prompt content. Legacy `request(lane)` calls remain supported via a local counter.
    """

    def __init__(self, seed, prefix_tokens, hot_prefixes, input_tokens=INPUT_TOKENS, run_id=None):
        self.seed = seed
        self.prefix_tokens = prefix_tokens
        self.hot_prefixes = hot_prefixes
        self.input_tokens = input_tokens
        self.run_id = run_id or f"s{seed}"
        self.prefixes = [self._derive_tokens(f"prefix:{lane}", prefix_tokens) for lane in range(hot_prefixes)]
        self._legacy_counter = count(0)

    def _derive_seed(self, scope: str) -> int:
        raw = f"{WORKLOAD_VERSION}|{self.seed}|{self.input_tokens}|{self.prefix_tokens}|{scope}".encode("utf-8")
        return int.from_bytes(hashlib.blake2b(raw, digest_size=16).digest(), "big")

    def _derive_tokens(self, scope: str, length: int) -> list[int]:
        rng = random.Random(self._derive_seed(scope))
        return [rng.randrange(4096, 90_000) for _ in range(length)]

    def _branch_nonce(self, scope: str) -> int:
        return 100_000 + (self._derive_seed(f"nonce:{scope}") % 900_000_000)

    def tokens(self, length, *, scope=None):
        scope = scope or f"adhoc:{next(self._legacy_counter)}"
        return self._derive_tokens(scope, length)

    def request_with_id(self, namespace: str, concurrency: int, index: int,
                        length: int | None = None, lane: int | None = None) -> tuple[str, list[int]]:
        length = self.input_tokens if length is None else length
        lane = (index % self.hot_prefixes) if lane is None else (lane % self.hot_prefixes)
        prefix = self.prefixes[lane]
        scope = f"{namespace}:c{concurrency}:i{index}:l{lane}:len{length}"
        nonce = self._branch_nonce(scope)
        tail = self._derive_tokens(f"tail:{scope}", length - len(prefix) - 1)
        rid = f"{self.run_id}-{namespace}-c{concurrency}-i{index:04d}"
        return rid, prefix + [nonce] + tail

    def request_text_with_id(self, namespace: str, concurrency: int, index: int,
                             approx_tokens: int | None = None, lane: int | None = None) -> tuple[str, str]:
        """Generate deterministic structured text payload so text-based `sgl-router --policy cache_aware`
        can shard hot prefixes across multiple Prefill replicas realistically."""
        approx_tokens = self.input_tokens if approx_tokens is None else approx_tokens
        lane = (index % self.hot_prefixes) if lane is None else (lane % self.hot_prefixes)
        prefix_words = max(16, int(self.prefix_tokens * 0.72))
        tail_words = max(8, int(max(1, approx_tokens - self.prefix_tokens) * 0.72))
        vocab = ("module", "kernel", "cache", "router", "prefill", "decode", "tensor", "batch",
                 "worker", "rdma", "stream", "block", "matrix", "layer", "graph", "queue")

        def make_prose(scope: str, n_words: int) -> str:
            rng = random.Random(self._derive_seed(scope))
            return " ".join(vocab[rng.randrange(len(vocab))] + str(rng.randrange(997)) for _ in range(n_words))

        prefix_text = f"### SHARED_CONTEXT_LANE_{lane}_SEED_{self.seed}\n" + make_prose(f"text_prefix:{lane}", prefix_words)
        scope = f"text:{namespace}:c{concurrency}:i{index}:l{lane}:len{approx_tokens}"
        tail_text = f"\n### REQUEST_{scope}\n" + make_prose(f"text_tail:{scope}", tail_words) + "\nAnswer:\n"
        rid = f"{self.run_id}-{namespace}-c{concurrency}-i{index:04d}"
        return rid, prefix_text + tail_text

    def request(self, lane, length=None, *, namespace=None, concurrency=0, index=None):
        length = self.input_tokens if length is None else length
        if namespace is None:
            index = next(self._legacy_counter) if index is None else index
            namespace = "legacy"
        elif index is None:
            index = lane
        _, ids = self.request_with_id(namespace, concurrency, index, length=length, lane=lane)
        return ids

    def workload_hash(self) -> str:
        h = hashlib.sha256()
        h.update(f"{WORKLOAD_VERSION}|{self.seed}|{self.input_tokens}|{self.prefix_tokens}|{self.hot_prefixes}".encode())
        for prefix in self.prefixes:
            h.update(str(prefix[:16] + prefix[-16:]).encode())
        return h.hexdigest()[:16]

    def prompt_set_hash(self, concurrency: int, count_requests: int, namespace: str = "formal") -> str:
        h = hashlib.sha256()
        for idx in range(count_requests):
            rid, ids = self.request_with_id(namespace, concurrency, idx)
            # Hash boundary tokens + nonce + length (exact prompt identity without O(N*128K) string overhead)
            sig = f"{rid}:{len(ids)}:{ids[0]}:{ids[self.prefix_tokens - 1]}:{ids[self.prefix_tokens]}:{ids[-1]}"
            h.update(sig.encode())
        return h.hexdigest()[:16]


def measure_closed_loop(url, requests, concurrency, timeout, output=OUTPUT_TOKENS, *, stagger_ms=0.0):
    """Run closed-loop concurrency benchmark.

    `requests` may be a list of `ids` or a list of `(rid, ids)` tuples.
    Optional `stagger_ms` spreads the initial wave launch to avoid thundering-herd bias.
    """
    window_start = time.monotonic()

    def issue(item):
        idx, payload = item
        if stagger_ms > 0 and idx < concurrency:
            target = window_start + (idx * stagger_ms) / 1000.0
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        if isinstance(payload, tuple):
            rid, ids = payload
        else:
            rid, ids = None, payload
        return generate(url, ids, output, timeout, rid=rid, window_start=window_start)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        rows = list(executor.map(issue, enumerate(requests)))
        return rows, time.monotonic() - window_start


def measure_open_loop_poisson(url, requests, qps, max_in_flight, timeout,
                              output=OUTPUT_TOKENS, *, seed=0):
    """Open-loop Poisson arrival load generator (matches real production traffic arrival distributions)."""
    rng = random.Random(seed)
    window_start = time.monotonic()
    scheduled_offsets = []
    t = 0.0
    for _ in requests:
        t += rng.expovariate(qps)
        scheduled_offsets.append(t)

    def issue(item):
        offset, payload = item
        target = window_start + offset
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        rid, content = payload if isinstance(payload, tuple) else (None, payload)
        return generate(url, content, output, timeout, rid=rid, window_start=window_start)

    with ThreadPoolExecutor(max_workers=max_in_flight) as executor:
        futures = [executor.submit(issue, pair) for pair in zip(scheduled_offsets, requests)]
        rows = [f.result() for f in futures]
        return rows, time.monotonic() - window_start


def reported_speculation(row):
    length = row.get("spec_accept_length")
    rate = row.get("spec_accept_rate")
    return (type(length) in (int, float) and math.isfinite(length) and length >= 1
            and type(rate) in (int, float) and 0 <= rate <= 1)


def diagnose_bottleneck(rows, metrics, slo):
    """Infer primary serving bottleneck from client + server phase telemetry."""
    successes = [r for r in rows if "error" not in r]
    if not successes:
        return {"primary": "runtime_failure", "detail": "no successful requests"}
    if metrics.get("cache_compliant", len(successes)) < len(rows):
        return {"primary": "cache_miss", "detail": f"min_cached={metrics.get('cached_tokens_min')}"}
    p95_ttft = metrics.get("p95_ttft_ms") or 0.0
    p95_tpot = metrics.get("p95_tpot_ms")
    p99_itl = metrics.get("p99_itl_ms")
    ttft_bad = not ttft_under_slo(p95_ttft, slo)
    tpot_bad = not tpot_under_slo(p95_tpot, slo)
    itl_bad = not itl_under_slo(p99_itl, slo)

    def p95_field(name):
        vals = [r[name] for r in successes if isinstance(r.get(name), (int, float))]
        return percentile(vals, 0.95) if vals else None

    q_s = p95_field("queue_time")
    pf_s = p95_field("prefill_latency")
    kv_ms = p95_field("kv_transfer_latency_ms")
    if itl_bad and not ttft_bad:
        primary = "prefill_decode_interference"
    elif ttft_bad:
        if kv_ms is not None and kv_ms > 500:
            primary = "kv_transfer"
        elif q_s is not None and pf_s is not None and q_s > pf_s:
            primary = "prefill_queue"
        elif pf_s is not None:
            primary = "prefill_compute"
        else:
            primary = "ttft_slo_breach"
    elif tpot_bad:
        primary = "decode_tpot"
    elif itl_bad:
        primary = "prefill_decode_interference"
    else:
        primary = "healthy"
    return {
        "primary": primary,
        "p95_queue_ms": round(q_s * 1000, 1) if q_s is not None else None,
        "p95_prefill_ms": round(pf_s * 1000, 1) if pf_s is not None else None,
        "p95_kv_transfer_ms": round(kv_ms, 1) if kv_ms is not None else None,
    }


def summarize(rows, duration, concurrency, gpus=GPU_COUNT, require_speculation=False,
              *, input_tokens=INPUT_TOKENS, cache_ratio=TARGET_CACHE_RATIO, slo=None):
    slo = dict(SLO) if slo is None else dict(slo)
    min_cached = math.ceil(input_tokens * cache_ratio)
    metrics = score(rows, duration, slo)
    successes = [row for row in rows if "error" not in row]
    cache_compliant = [row for row in successes if row["cached_tokens"] >= min_cached]
    spec_measured = [row for row in successes if reported_speculation(row)]
    qualified = [
        row for row in cache_compliant
        if ttft_under_slo(row["ttft_ms"], slo)
        and tpot_under_slo(row.get("tpot_ms"), slo)
        and (slo.get("itl_p99_ms") is None or itl_under_slo(row.get("p99_itl_ms"), slo))
        and (not require_speculation or reported_speculation(row))
    ]
    hit_ratio = (sum(row["cached_tokens"] for row in successes) / (input_tokens * len(rows))) if rows else 0.0

    # Aggregate ITL P99 from per-request p99_itl_ms when raw itl_samples_ms are omitted to keep JSONL compact
    if metrics.get("p99_itl_ms") is None:
        req_p99_itls = [r["p99_itl_ms"] for r in successes if isinstance(r.get("p99_itl_ms"), (int, float))]
        if req_p99_itls:
            metrics["p99_itl_ms"] = percentile(req_p99_itls, 0.99)
    if metrics.get("p95_itl_ms") is None:
        req_p95_itls = [r["p95_itl_ms"] for r in successes if isinstance(r.get("p95_itl_ms"), (int, float))]
        if req_p95_itls:
            metrics["p95_itl_ms"] = percentile(req_p95_itls, 0.95)

    # Steady-state goodput (when timestamps are recorded) to remove ramp-up & tail-drain distortion
    ss = steady_state_window(rows)
    ss_goodput_per_gpu = None
    ss_duration = None
    if ss is not None:
        t_start, t_end, in_win = ss
        ss_duration = t_end - t_start
        ss_qual = [
            r for r in in_win
            if r["cached_tokens"] >= min_cached
            and ttft_under_slo(r["ttft_ms"], slo)
            and tpot_under_slo(r.get("tpot_ms"), slo)
            and (not require_speculation or reported_speculation(r))
        ]
        ss_goodput_per_gpu = sum(r["output_tokens"] for r in ss_qual) / (gpus * ss_duration)

    metrics["failure_reasons"]["cache_miss"] = len(successes) - len(cache_compliant)
    if require_speculation:
        metrics["failure_reasons"]["spec_missing"] = len(successes) - len(spec_measured)

    goodput_per_gpu = (sum(row["output_tokens"] for row in qualified) / (gpus * duration)) if duration > 0 else 0.0
    interactivity = metrics.get("interactivity_tok_s_per_user")
    pareto_j = (goodput_per_gpu * interactivity) if (interactivity is not None) else None
    total_tokens_per_gpu_min = (
        60.0 * sum(row["prompt_tokens"] + row["output_tokens"] for row in qualified) / (gpus * duration)
        if duration > 0 else 0.0
    )

    metrics.update(
        concurrency=concurrency,
        input_tokens=input_tokens,
        min_cached_tokens=min_cached,
        cache_hit_ratio=hit_ratio,
        cached_tokens_min=min((row["cached_tokens"] for row in successes), default=None),
        p99_ttft_ms=percentile([row["ttft_ms"] for row in successes], 0.99),
        max_ttft_ms=max((row["ttft_ms"] for row in successes), default=None),
        cache_compliant=len(cache_compliant),
        joint_compliant=len(qualified),
        spec_measured=len(spec_measured),
        mean_spec_accept_length=(sum(row["spec_accept_length"] for row in spec_measured)
                                 / len(spec_measured) if spec_measured else None),
        mean_spec_accept_rate=(sum(row["spec_accept_rate"] for row in spec_measured)
                               / len(spec_measured) if spec_measured else None),
        all_under_slo=len(qualified) == len(rows) and len(rows) > 0,
        goodput_output_tok_s_per_gpu=goodput_per_gpu,
        tpm_per_gpu=total_tokens_per_gpu_min,
        pareto_product_j=pareto_j,
        steady_state_goodput_output_tok_s_per_gpu=ss_goodput_per_gpu,
        steady_state_duration_s=ss_duration,
        output_tok_s_per_gpu=metrics["output_tok_s"] / gpus,
        output_tok_s_per_gpu_per_concurrency=metrics["output_tok_s"] / (gpus * concurrency),
    )
    p95_ttft_ok = metrics["p95_ttft_ms"] is not None and ttft_under_slo(metrics["p95_ttft_ms"], slo)
    p95_tpot_ok = tpot_under_slo(metrics["p95_tpot_ms"], slo)
    p99_itl_ok = itl_under_slo(metrics.get("p99_itl_ms"), slo)
    metrics["eligible"] = (
        metrics["eligible"]
        and len(cache_compliant) == len(rows)
        and (not require_speculation or len(spec_measured) == len(rows))
        and p95_ttft_ok
        and p95_tpot_ok
        and p99_itl_ok
    )
    metrics["bottleneck"] = diagnose_bottleneck(rows, metrics, slo)
    return metrics


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def direct_cache_ranks(url, timeout):
    with LOCAL_HTTP.open(url.rstrip("/") + "/server_info", timeout=timeout) as response:
        info = json.load(response)
    states = info.get("internal_states") if isinstance(info, dict) else None
    if not isinstance(states, list) or not states:
        raise ValueError("server_info is missing DP scheduler states")
    return list(range(len(states))) if len(states) > 1 else [None]


def discover_prime_ranks(url, timeout):
    """Discover DP ranks on direct SGLang workers; fall back to [None] for router feeder URLs."""
    try:
        return direct_cache_ranks(url, timeout)
    except HTTPException:
        return [None]
    except OSError as exc:
        # HTTP 404/405 from sgl-router /server_info -> treat as single logical feeder endpoint
        if getattr(exc, "code", None) in (404, 405, 501):
            return [None]
        raise
    except ValueError:
        return [None]


def prime_and_probe(url, prime_urls, workload, prefix_tokens, timeout, require_speculation=False,
                    *, ranks_by_url=None, input_tokens=INPUT_TOKENS, cache_ratio=TARGET_CACHE_RATIO):
    ranks_by_url = ranks_by_url or {}
    targets = [(worker, rank) for worker in prime_urls for rank in ranks_by_url.get(worker, [None])]
    has_ranked_targets = any(rank is not None for _, rank in targets)
    min_cached = math.ceil(input_tokens * cache_ratio)

    def request(target, ids, output):
        worker, rank = target
        if rank is None:
            return generate(worker, ids, output, timeout)
        return generate(worker, ids, output, timeout, routed_dp_rank=rank)

    def valid_probe(sample):
        return ("error" not in sample and sample["cached_tokens"] >= min_cached
                and (not require_speculation or reported_speculation(sample)))

    with ThreadPoolExecutor(max_workers=len(targets)) as executor:
        def prime(ids, output):
            return list(executor.map(lambda target: request(target, ids, output), targets))

        preheated = prime(workload.tokens(input_tokens, scope="preheat:0"), 32)
        for index, sample in enumerate(preheated):
            emit(phase="preheat", worker=index, dp_rank=targets[index][1], sample=sample)
        if any("error" in sample for sample in preheated):
            return False
        for lane in range(len(workload.prefixes)):
            # The final unique token keeps the aligned checkpoint at the shared prefix.
            primed = prime(workload.request(lane, prefix_tokens + 1, namespace="prime", index=lane), 1)
            probe_ids = workload.request(lane, input_tokens, namespace="probe", index=lane)
            probes = prime(probe_ids, 32) if has_ranked_targets else [generate(url, probe_ids, 32, timeout)]
            emit(phase="probe", lane=lane, prime=primed[0], primes=primed, sample=probes[0],
                 **({"ranked_probes": [{"worker": worker, "dp_rank": rank, "sample": sample}
                                      for (worker, rank), sample in zip(targets, probes)]}
                    if has_ranked_targets else {}))
            if any("error" in sample for sample in primed) or not all(map(valid_probe, probes)):
                return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--prime-url", action="append", help="warm each independent prefill cache before routed traffic")
    parser.add_argument("--preset", choices=tuple(PRESETS), help="workload preset: 64k-1k or 128k-1k")
    parser.add_argument("--input-tokens", type=int, default=None)
    parser.add_argument("--output-tokens", type=int, default=None)
    parser.add_argument("--prefix-tokens", type=int, default=None)
    parser.add_argument("--cache-ratio", type=float, default=TARGET_CACHE_RATIO)
    parser.add_argument("--hot-prefixes", type=int, default=4)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--gpus", type=int, default=GPU_COUNT, help="total GPUs behind the endpoint")
    parser.add_argument("--min-requests", type=int, default=16, help="minimum samples per concurrency level")
    parser.add_argument("--warmup-waves", type=int, default=2, help="warmup waves outside measurement")
    parser.add_argument("--warmup-output", type=int, default=64, help="output tokens per warmup request")
    parser.add_argument("--stagger-ms", type=float, default=0.0,
                        help="spread initial wave launch by stagger_ms per slot to reduce thundering-herd queuing")
    parser.add_argument("--auto-stagger", action="store_true",
                        help="automatically pace initial wave across estimated single-request E2E duration to avoid Wave-1 burst")
    parser.add_argument("--ttft-slo-ms", type=float, default=SLO["ttft_ms"])
    parser.add_argument("--tpot-slo-ms", type=float, default=None, help="optional P95/per-request TPOT SLO in ms")
    parser.add_argument("--itl-p99-slo-ms", type=float, default=None,
                        help="optional ITL P99 stall SLO in ms (e.g. 500ms interactive redline)")
    parser.add_argument("--seed", type=int, default=695003)
    parser.add_argument("--run-id", default=None, help="campaign/run identifier injected into SGLang rid")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--prime-timeout", type=float, default=None,
                        help="timeout for initial preheat/prime/probe (defaults to max(timeout, 420) for cold JIT)")
    parser.add_argument("--require-speculation", action="store_true",
                        help="require measured speculative acceptance on every formal request")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--continue-after-slo", action="store_true")
    parser.add_argument("--search-policy", choices=("early_stop", "sweep", "adaptive"), default=None,
                        help="concurrency search policy: early_stop (legacy default), sweep, or adaptive")
    parser.add_argument("--input-mode", choices=("ids", "text"), default="ids",
                        help="send exact token input_ids or structured text (enables text-based cache_aware routing)")
    parser.add_argument("--arrival-mode", choices=("closed_loop", "poisson"), default="closed_loop",
                        help="closed-loop concurrency or open-loop Poisson arrivals (--qps)")
    parser.add_argument("--qps", type=float, default=None,
                        help="target request rate (req/s) when --arrival-mode poisson is used")
    args = parser.parse_args(argv)

    preset = PRESETS[args.preset] if args.preset else PRESETS["64k-1k"]
    input_tokens = args.input_tokens if args.input_tokens is not None else preset["input_tokens"]
    output_tokens = args.output_tokens if args.output_tokens is not None else preset["output_tokens"]
    if args.prefix_tokens is not None:
        prefix_tokens = args.prefix_tokens
    elif args.input_tokens is None and args.cache_ratio == TARGET_CACHE_RATIO:
        prefix_tokens = preset["prefix_tokens"]
    else:
        prefix_tokens = aligned_prefix_tokens(input_tokens, args.cache_ratio)

    min_cached = math.ceil(input_tokens * args.cache_ratio)
    slo = {
        "ttft_ms": args.ttft_slo_ms, "strict_ttft": True,
        "tpot_ms": args.tpot_slo_ms,
        "itl_p99_ms": args.itl_p99_slo_ms,
        "min_success_rate": 1,
    }
    policy = args.search_policy or ("sweep" if args.continue_after_slo else "early_stop")

    if not (min_cached <= prefix_tokens < input_tokens
            and 0 < args.hot_prefixes <= 32 and 0 < args.timeout and args.gpus > 0
            and 0 < args.min_requests <= 512 and 0 < args.warmup_waves <= 4
            and 2 <= args.warmup_output <= output_tokens and args.stagger_ms >= 0
            and args.ttft_slo_ms > 0
            and (args.tpot_slo_ms is None or args.tpot_slo_ms > 0)
            and (args.itl_p99_slo_ms is None or args.itl_p99_slo_ms > 0)
            and all(0 < value <= 512 for value in args.concurrency)):
        parser.error("invalid workload, SLO, or concurrency")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("r%Y%m%d%H%M%S")
    workload = Workload(args.seed, prefix_tokens, args.hot_prefixes, input_tokens=input_tokens, run_id=run_id)
    prime_urls = args.prime_url or [args.url]
    try:
        ranks_by_url = {worker: discover_prime_ranks(worker, args.timeout) for worker in args.prime_url or []}
    except (OSError, ValueError, HTTPException) as exc:
        emit(phase="priming_error", error=type(exc).__name__, detail=str(exc))
        return 2
    emit(phase="workload", workload_version=WORKLOAD_VERSION, workload_hash=workload.workload_hash(),
         run_id=run_id, input_tokens=input_tokens, output_tokens=output_tokens,
         cache_target=args.cache_ratio, prefix_tokens=prefix_tokens, hot_prefixes=args.hot_prefixes,
         seed=args.seed, gpus=args.gpus, warmup_waves=args.warmup_waves,
         warmup_output=args.warmup_output, stagger_ms=args.stagger_ms, auto_stagger=args.auto_stagger,
         priming_endpoints=len(prime_urls), slo=slo, open_loop=False, search_policy=policy,
         require_speculation=args.require_speculation, priming_dp_ranks=ranks_by_url)
    prime_timeout = args.prime_timeout if args.prime_timeout is not None else max(args.timeout, 420.0)
    if not prime_and_probe(args.url, prime_urls, workload, prefix_tokens, prime_timeout,
                           args.require_speculation, ranks_by_url=ranks_by_url,
                           input_tokens=input_tokens, cache_ratio=args.cache_ratio):
        return 2
    if args.probe_only:
        return 0

    def compute_stagger_ms(concurrency: int, warm_rows: list[dict]) -> float:
        if not args.auto_stagger:
            return args.stagger_ms
        # Estimate formal 1K-output E2E duration from warmup TTFT + TPOT so Wave 1 is paced smoothly
        ok = [r for r in warm_rows if "error" not in r and r.get("tpot_ms")]
        if ok:
            med_ttft = percentile([r["ttft_ms"] for r in ok], 0.50) or 1000.0
            med_tpot = percentile([r["tpot_ms"] for r in ok], 0.50) or 8.0
            est_e2e_ms = med_ttft + med_tpot * max(1, output_tokens - 1)
        else:
            est_e2e_ms = 6000.0
        # Pace Wave 1 uniformly across ~80% of 1-request E2E time (capped at 1500ms per slot)
        return min(1500.0, max(args.stagger_ms, (0.8 * est_e2e_ms) / max(1, concurrency)))

    def build_requests(namespace: str, concurrency: int, n_reqs: int):
        if args.input_mode == "text":
            return [workload.request_text_with_id(namespace, concurrency, i) for i in range(n_reqs)]
        return [workload.request_with_id(namespace, concurrency, i) for i in range(n_reqs)]

    def run_level(concurrency: int):
        warm_requests = build_requests("warmup", concurrency, args.warmup_waves * concurrency)
        warm_stagger = args.stagger_ms if not args.auto_stagger else max(args.stagger_ms, 80.0)
        warm_rows, warm_seconds = measure_closed_loop(
            args.url, warm_requests, concurrency, args.timeout, args.warmup_output, stagger_ms=warm_stagger,
        )
        emit(phase="concurrency_warmup", concurrency=concurrency, duration_s=warm_seconds, samples=warm_rows)
        if any("error" in row for row in warm_rows):
            return None
        waves = max(2, math.ceil(args.min_requests / concurrency))
        formal_count = waves * concurrency
        requests = build_requests("formal", concurrency, formal_count)
        formal_stagger = compute_stagger_ms(concurrency, warm_rows)
        if args.arrival_mode == "poisson":
            qps = args.qps or max(0.1, concurrency / max(1.0, (formal_stagger * concurrency) / 1000.0))
            rows, elapsed = measure_open_loop_poisson(
                args.url, requests, qps, max(concurrency, 64), args.timeout,
                output=output_tokens, seed=args.seed + concurrency,
            )
        else:
            rows, elapsed = measure_closed_loop(
                args.url, requests, concurrency, args.timeout, output=output_tokens, stagger_ms=formal_stagger,
            )
        metrics = summarize(
            rows, elapsed, concurrency, args.gpus, args.require_speculation,
            input_tokens=input_tokens, cache_ratio=args.cache_ratio, slo=slo,
        )
        metrics["input_mode"] = args.input_mode
        metrics["arrival_mode"] = args.arrival_mode
        metrics["stagger_ms_used"] = round(formal_stagger, 1)
        metrics["prompt_set_hash"] = workload.prompt_set_hash(concurrency, formal_count)
        emit(phase="measurement", metrics=metrics, samples=rows)
        return metrics

    if policy == "adaptive":
        from search_policy import adaptive_single_seed_levels

        levels = sorted(set(args.concurrency))
        ok = adaptive_single_seed_levels(levels, run_level)
        return 0 if ok else 2

    for concurrency in args.concurrency:
        metrics = run_level(concurrency)
        if metrics is None:
            return 2
        if not metrics["eligible"] and policy == "early_stop":
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
