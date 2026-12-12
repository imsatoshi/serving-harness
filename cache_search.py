#!/usr/bin/env python3
"""Measure 64K/128K->1K SGLang goodput with a verified hot prefix on an owned server."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPException
from itertools import count
from pathlib import Path

from benchmark import (
    LOCAL_HTTP,
    itl_under_slo,
    percentile,
    percentile_under_slo,
    score,
    slo_percentile,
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
CUSTOMER_INPUT_MIN = 55_700
CUSTOMER_INPUT_MAX = 61_900
CUSTOMER_TAIL_TOKENS = 300
CUSTOMER_SLO = {
    "ttft_ms": 6_000,
    "strict_ttft": False,
    "tpot_ms": 30,
    "strict_tpot": False,
    "itl_p99_ms": None,
    "min_success_rate": 1,
    "percentile": 90,
    "comparison": "<=",
}

# Presets keep shared prefix aligned to 256-token KV/Mamba cache pages (>=90% hit ratio).
PRESETS = {
    "64k-1k": {"input_tokens": 65_536, "prefix_tokens": 59_136, "output_tokens": 1_024},
    "128k-1k": {"input_tokens": 131_072, "prefix_tokens": 118_016, "output_tokens": 1_024},
    "customer-1211": {
        "input_tokens": 58_800,
        "input_tokens_min": CUSTOMER_INPUT_MIN,
        "input_tokens_max": CUSTOMER_INPUT_MAX,
        # Prime the longest document prefix (max input - unique tail); shorter
        # requests are prefixes of it, so every request hits about 99%.
        "prefix_tokens": CUSTOMER_INPUT_MAX - CUSTOMER_TAIL_TOKENS,
        "output_tokens": 128,
        "cache_ratio": 0.98,
        "arrival_mode": "uniform",
        "qps": [20.0],
        "duration_s": 60.0,
        "rounds": 3,
        "warmup_requests": 64,
        "concurrency": [128],
        "fresh_token_range": [400, 500],
        "ttft_bucket_s": 10.0,
        "slo": CUSTOMER_SLO,
        "text_mode": True,
        "tail_tokens": CUSTOMER_TAIL_TOKENS,
    },
}


def aligned_prefix_tokens(input_tokens: int, cache_ratio: float = TARGET_CACHE_RATIO, align: int = 256) -> int:
    raw = math.ceil(input_tokens * cache_ratio)
    aligned = math.ceil(raw / align) * align
    return min(aligned, input_tokens - 2)


def qps_by_level(concurrency_levels, qps_values):
    """Map one arrival rate to each concurrency level.

    A single `--qps` value applies to every level (v6 behaviour); a list is
    consumed in the same order as `--concurrency`, with the last value repeated.
    """
    values = list(qps_values)
    if not values:
        raise ValueError("at least one qps value is required")
    return {
        level: values[min(index, len(values) - 1)]
        for index, level in enumerate(concurrency_levels)
    }


def client_cpu_usage(cpu_seconds, elapsed_seconds, nproc=None):
    """Record load-generator CPU cost so client saturation cannot hide in TTFT."""
    return {
        "client_cpu_s": round(cpu_seconds, 3),
        "client_cpu_cores_avg": (
            round(cpu_seconds / elapsed_seconds, 3)
            if isinstance(elapsed_seconds, (int, float)) and elapsed_seconds > 0 else None
        ),
        "nproc": os.cpu_count() if nproc is None else nproc,
    }


def generate(url, ids_or_text, output, timeout, *, routed_dp_rank=None, rid=None,
             window_start=None, scheduled_start=None, temperature=0, ignore_eos=True):
    """Issue one SGLang /generate stream.

    `scheduled_start` is the time the client intended to send the request.  On an
    open-loop run it must be passed through so client-side queueing and request
    serialization are included in TTFT.
    """
    started = scheduled_start if scheduled_start is not None else time.monotonic()
    issued = time.monotonic()
    is_text = isinstance(ids_or_text, str)
    sampling = {"max_new_tokens": output, "temperature": temperature}
    if ignore_eos:
        sampling["ignore_eos"] = True
    body = {
        ("text" if is_text else "input_ids"): ids_or_text,
        "stream": True,
        "sampling_params": sampling,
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
    if (not done or aborted or first is None or (output > 1 and first == last)
            or (ignore_eos and generated != output)):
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
        "issued_rel_s": issued - window_start if window_start is not None else None,
        "client_queue_ms": 1000 * (issued - started) if scheduled_start is not None else 0.0,
        **({"client_request_id": rid} if rid is not None else {}),
        **{key: meta[key] for key in ("id", "spec_accept_length", "spec_accept_rate", "spec_verify_ct",
                                      "e2e_latency", "first_token_latency", "before_queue",
                                      "queue_time", "storage_prefetch_wait", "other_queue",
                                      "prefill_latency", "after_prefill", "decode_throughput",
                                      "decode_latency", "kv_transfer_latency_ms", "decode_prefix_len",
                                      "bootstrap_time", "alloc_wait", "kv_transfer_bytes") if key in meta},
    }
    if isinstance(row.get("bootstrap_time"), (int, float)):
        row["prefill_bootstrap_wait_ms"] = 1000.0 * row["bootstrap_time"]
    if isinstance(row.get("alloc_wait"), (int, float)):
        row["decode_kv_alloc_wait_ms"] = 1000.0 * row["alloc_wait"]
    return row


class Workload:
    """Stateless, order-independent, namespace-isolated deterministic workload generator.

    Formal requests are addressed strictly by `(seed, namespace, concurrency, index)` so
    reordering concurrency levels, changing warmup waves, or resuming a single point never
    alters prompt content. Legacy `request(lane)` calls remain supported via a local counter.
    """

    def __init__(self, seed, prefix_tokens, hot_prefixes, input_tokens=INPUT_TOKENS, run_id=None,
                 *, text_source=None, input_tokens_min=None, input_tokens_max=None,
                 tail_tokens=CUSTOMER_TAIL_TOKENS, text_tokens_per_word=1.32):
        self.seed = seed
        self.prefix_tokens = prefix_tokens
        self.hot_prefixes = hot_prefixes
        self.input_tokens = input_tokens
        self.run_id = run_id or f"s{seed}"
        self.text_source = text_source
        self.input_tokens_min = input_tokens_min
        self.input_tokens_max = input_tokens_max
        self.tail_tokens = tail_tokens
        self.text_tokens_per_word = text_tokens_per_word
        self._corpus_words = text_source.split() if isinstance(text_source, str) else []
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
        if approx_tokens is None:
            if self.input_tokens_min is not None and self.input_tokens_max is not None:
                rng = random.Random(self._derive_seed(f"length:{namespace}:c{concurrency}:i{index}"))
                approx_tokens = rng.randint(self.input_tokens_min, self.input_tokens_max)
            else:
                approx_tokens = self.input_tokens
        lane = (index % self.hot_prefixes) if lane is None else (lane % self.hot_prefixes)
        rid = f"{self.run_id}-{namespace}-c{concurrency}-i{index:04d}"
        if self._corpus_words:
            tail_tokens = max(1, min(self.tail_tokens, max(1, approx_tokens - 1)))
            prefix_target = max(1, approx_tokens - tail_tokens)
            prefix_words = max(1, int(prefix_target / self.text_tokens_per_word))
            prefix_text = " ".join(self._corpus_words[:prefix_words])
            tail_words = max(8, int(tail_tokens / self.text_tokens_per_word) + 8)
            vocab = self._corpus_words[::max(1, len(self._corpus_words) // 512)][:512]
            rng = random.Random(self._derive_seed(f"text_tail:{namespace}:c{concurrency}:i{index}:l{lane}"))
            tail = " ".join(vocab[rng.randrange(len(vocab))] for _ in range(tail_words))
            return rid, f"{prefix_text}\n\n[request {rid}] {tail}\n\nSummarize the passage above, then answer: what is the main subject?"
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
        return rid, prefix_text + tail_text

    def text_length_for(self, namespace: str, concurrency: int, index: int) -> int:
        """Return the deterministic approximate input length used by text mode."""
        if self.input_tokens_min is not None and self.input_tokens_max is not None:
            rng = random.Random(self._derive_seed(f"length:{namespace}:c{concurrency}:i{index}"))
            return rng.randint(self.input_tokens_min, self.input_tokens_max)
        return self.input_tokens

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
        source_hash = hashlib.sha256(" ".join(self._corpus_words).encode("utf-8")).hexdigest() if self._corpus_words else ""
        h.update(f"{WORKLOAD_VERSION}|{self.seed}|{self.input_tokens}|{self.prefix_tokens}|{self.hot_prefixes}"
                 f"|{self.input_tokens_min}|{self.input_tokens_max}|{self.tail_tokens}|{self.text_tokens_per_word}"
                 f"|{source_hash}".encode())
        for prefix in self.prefixes:
            h.update(str(prefix[:16] + prefix[-16:]).encode())
        return h.hexdigest()[:16]

    def prompt_set_hash(self, concurrency: int, count_requests: int, namespace: str = "formal") -> str:
        h = hashlib.sha256()
        for idx in range(count_requests):
            if self._corpus_words:
                rid = f"{self.run_id}-{namespace}-c{concurrency}-i{idx:04d}"
                sig = f"{rid}:{self.text_length_for(namespace, concurrency, idx)}"
            else:
                rid, ids = self.request_with_id(namespace, concurrency, idx)
                # Hash boundary tokens + nonce + length (exact prompt identity without O(N*128K) string overhead)
                sig = f"{rid}:{len(ids)}:{ids[0]}:{ids[self.prefix_tokens - 1]}:{ids[self.prefix_tokens]}:{ids[-1]}"
            h.update(sig.encode())
        return h.hexdigest()[:16]


def measure_closed_loop(url, requests, concurrency, timeout, output=OUTPUT_TOKENS, *, stagger_ms=0.0,
                        temperature=0, ignore_eos=True):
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
        return generate(url, ids, output, timeout, rid=rid, window_start=window_start,
                        temperature=temperature, ignore_eos=ignore_eos)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        rows = list(executor.map(issue, enumerate(requests)))
        return rows, time.monotonic() - window_start


def measure_open_loop_poisson(url, requests, qps, max_in_flight, timeout,
                              output=OUTPUT_TOKENS, *, seed=0, temperature=0, ignore_eos=True):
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
        return generate(url, content, output, timeout, rid=rid, window_start=window_start,
                        scheduled_start=target, temperature=temperature, ignore_eos=ignore_eos)

    with ThreadPoolExecutor(max_workers=max_in_flight) as executor:
        futures = [executor.submit(issue, pair) for pair in zip(scheduled_offsets, requests)]
        rows = [f.result() for f in futures]
        return rows, time.monotonic() - window_start


def measure_open_loop_uniform(url, requests, qps, max_in_flight, timeout,
                              output=OUTPUT_TOKENS, *, window_start=None, request_count=None,
                              temperature=0, ignore_eos=True):
    """Open-loop constant-rate arrivals, scheduling by request index.

    `requests` may be a list or a callable taking the request index.  Lazy
    construction keeps 1,200 x 60K-token text prompts from being retained in RAM.
    TTFT is measured from the scheduled send time, so a saturated thread pool is
    visible as client queue time rather than being hidden inside the worker.
    """
    if qps <= 0:
        raise ValueError("qps must be positive")
    window_start = window_start or time.monotonic()
    count_requests = len(requests) if isinstance(requests, (list, tuple)) else request_count
    if count_requests is None:
        raise ValueError("uniform open loop needs a concrete request count")
    scheduled_offsets = [index / qps for index in range(count_requests)]

    def issue(item):
        index, offset = item
        target = window_start + offset
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        payload = requests[index] if isinstance(requests, (list, tuple)) else requests(index)
        rid, content = payload if isinstance(payload, tuple) else (None, payload)
        return generate(url, content, output, timeout, rid=rid, window_start=window_start,
                        scheduled_start=target, temperature=temperature, ignore_eos=ignore_eos)

    with ThreadPoolExecutor(max_workers=max_in_flight) as executor:
        futures = [executor.submit(issue, (index, offset))
                   for index, offset in enumerate(scheduled_offsets)]
        rows = [future.result() for future in futures]
        return rows, time.monotonic() - window_start


def reported_speculation(row):
    length = row.get("spec_accept_length")
    rate = row.get("spec_accept_rate")
    return (type(length) in (int, float) and math.isfinite(length) and length >= 1
            and type(rate) in (int, float) and 0 <= rate <= 1)


def diagnose_bottleneck(rows, metrics, slo):
    """Infer primary serving bottleneck from client + server phase telemetry."""
    successes = [r for r in rows if "error" not in r]
    if not successes and not metrics.get("successful") and not metrics.get("requests"):
        return {"primary": "runtime_failure", "detail": "no successful requests"}
    if metrics.get("cache_compliant", len(successes)) < len(rows):
        return {"primary": "cache_miss", "detail": f"min_cached={metrics.get('cached_tokens_min')}"}
    percentile_q = slo_percentile(slo)
    profile_ttft = metrics.get(f"p{percentile_q:g}_ttft_ms", metrics.get("p95_ttft_ms")) or 0.0
    profile_tpot = metrics.get(f"p{percentile_q:g}_tpot_ms", metrics.get("p95_tpot_ms"))
    profile_itl = metrics.get("p99_itl_ms")
    ttft_bad = not percentile_under_slo(profile_ttft, slo, "ttft")
    tpot_bad = not percentile_under_slo(profile_tpot, slo, "tpot")
    itl_bad = not percentile_under_slo(profile_itl, slo, "itl")

    def profile_field(name):
        vals = [r[name] for r in successes if isinstance(r.get(name), (int, float))]
        return percentile(vals, percentile_q / 100.0) if vals else None

    def percentile_field(name, q=0.90):
        vals = [r[name] for r in successes if isinstance(r.get(name), (int, float))]
        return percentile(vals, q) if vals else None

    q_s = profile_field("queue_time")
    pf_s = profile_field("prefill_latency")
    kv_ms = profile_field("kv_transfer_latency_ms")
    kv_net_ms = metrics.get("kv_transfer_net_wait_p90_ms")
    if kv_net_ms is None and kv_ms is not None and pf_s is not None:
        kv_net_ms = max(0.0, kv_ms - 1000.0 * pf_s)
    decode_pool_pct = metrics.get("decode_kv_pool_peak_pct")
    alloc_wait_ms = metrics.get("decode_kv_alloc_wait_p90_ms")
    if alloc_wait_ms is None:
        alloc_wait_ms = percentile_field("decode_kv_alloc_wait_ms")
    bootstrap_ms = metrics.get("prefill_bootstrap_wait_p50_ms")
    if bootstrap_ms is None:
        bootstrap_ms = percentile_field("prefill_bootstrap_wait_ms")
    mamba_capped = metrics.get("mamba_slots_capped")
    if mamba_capped is None:
        mamba_used = metrics.get("mamba_slots_used")
        mamba_cap = metrics.get("mamba_slots_capacity")
        mamba_capped = (isinstance(mamba_used, (int, float)) and isinstance(mamba_cap, (int, float))
                        and mamba_cap > 0 and mamba_used >= 0.95 * mamba_cap)

    primary = None
    if (isinstance(decode_pool_pct, (int, float)) and decode_pool_pct >= 95
            and (ttft_bad or (isinstance(alloc_wait_ms, (int, float)) and alloc_wait_ms >= 1000))):
        primary = "decode_kv_pool"
    elif isinstance(alloc_wait_ms, (int, float)) and alloc_wait_ms >= 500:
        primary = "decode_kv_alloc_wait"
    elif mamba_capped:
        primary = "mamba_slots"
    elif (isinstance(bootstrap_ms, (int, float)) and bootstrap_ms >= 500
          and (q_s is None or bootstrap_ms >= 1000.0 * q_s)):
        primary = "prefill_wait_decode"
    if itl_bad and not ttft_bad:
        if (primary is None and not (isinstance(alloc_wait_ms, (int, float)) and alloc_wait_ms >= 500)
                and not mamba_capped):
            primary = "prefill_decode_interference"
    elif ttft_bad:
        if primary in ("decode_kv_pool", "decode_kv_alloc_wait", "mamba_slots", "prefill_wait_decode"):
            pass
        elif isinstance(kv_net_ms, (int, float)) and kv_net_ms > 500:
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
        f"p{percentile_q:g}_queue_ms": round(q_s * 1000, 1) if q_s is not None else None,
        f"p{percentile_q:g}_prefill_ms": round(pf_s * 1000, 1) if pf_s is not None else None,
        f"p{percentile_q:g}_kv_transfer_ms": round(kv_ms, 1) if kv_ms is not None else None,
        "kv_transfer_net_wait_ms": round(kv_net_ms, 1) if isinstance(kv_net_ms, (int, float)) else None,
        "decode_kv_pool_peak_pct": decode_pool_pct,
        "decode_kv_alloc_wait_p90_ms": alloc_wait_ms,
        "prefill_bootstrap_wait_p50_ms": bootstrap_ms,
        "mamba_slots_capped": bool(mamba_capped),
        "p95_queue_ms": round(q_s * 1000, 1) if q_s is not None else None,
        "p95_prefill_ms": round(pf_s * 1000, 1) if pf_s is not None else None,
        "p95_kv_transfer_ms": round(kv_ms, 1) if kv_ms is not None else None,
    }


def fresh_token_median(rows):
    """Median prompt tokens that were computed rather than served from prefix cache."""
    values = [row["prompt_tokens"] - row["cached_tokens"] for row in rows
              if "error" not in row
              and isinstance(row.get("prompt_tokens"), int)
              and isinstance(row.get("cached_tokens"), int)]
    return percentile(values, 0.50)


def ttft_bucket_p90(rows, bucket_s=10.0, percentile_q=90):
    """Bucket TTFT by planned-arrival time and return each bucket's configured percentile."""
    if bucket_s <= 0:
        return []
    timed = [row for row in rows if "error" not in row
             and isinstance(row.get("started_rel_s"), (int, float))]
    if not timed:
        return []
    max_bucket = int(max(row["started_rel_s"] for row in timed) // bucket_s)
    buckets = []
    for index in range(max_bucket + 1):
        values = [row["ttft_ms"] for row in timed
                  if int(row["started_rel_s"] // bucket_s) == index]
        if values:
            buckets.append({
                "start_s": index * bucket_s,
                "end_s": (index + 1) * bucket_s,
                "samples": len(values),
                f"p{percentile_q:g}_ttft_ms": percentile(values, percentile_q / 100.0),
            })
    return buckets


def ttft_sustained_rise(buckets, min_buckets=3):
    """True when the final at-least-three buckets rise monotonically.

    The customer benchmark rejects a run whose TTFT P90 keeps climbing.  A single
    warm-up or drain bucket is not enough; require three consecutive increases.
    """
    key = next((k for k in (buckets[0] if buckets else {}) if k.endswith("_ttft_ms")), None)
    if key is None or len(buckets) < min_buckets:
        return False
    tail = buckets[-min_buckets:]
    values = [bucket[key] for bucket in tail]
    first = buckets[0].get(key)
    if not isinstance(first, (int, float)) or not all(isinstance(value, (int, float)) for value in values):
        return False
    monotonic = all(values[index] < values[index + 1] for index in range(len(values) - 1))
    return monotonic and values[0] > first * 1.10 and values[-1] > first * 1.15


def summarize(rows, duration, concurrency, gpus=GPU_COUNT, require_speculation=False,
              *, input_tokens=INPUT_TOKENS, cache_ratio=TARGET_CACHE_RATIO, slo=None,
              cache_per_request=False, fresh_token_range=None, ttft_bucket_s=None):
    slo = dict(SLO) if slo is None else dict(slo)
    min_cached = math.ceil(input_tokens * cache_ratio)
    metrics = score(rows, duration, slo)
    successes = [row for row in rows if "error" not in row]
    def cache_ok(row):
        threshold = math.ceil(row["prompt_tokens"] * cache_ratio) if cache_per_request else min_cached
        return row["cached_tokens"] >= threshold

    if cache_per_request:
        cache_compliant = [row for row in successes if cache_ok(row)]
    else:
        cache_compliant = [row for row in successes if row["cached_tokens"] >= min_cached]
    spec_measured = [row for row in successes if reported_speculation(row)]
    qualified = [
        row for row in cache_compliant
        if ttft_under_slo(row["ttft_ms"], slo)
        and tpot_under_slo(row.get("tpot_ms"), slo)
        and (slo.get("itl_p99_ms") is None or itl_under_slo(row.get("p99_itl_ms"), slo))
        and (not require_speculation or reported_speculation(row))
    ]
    prompt_total = sum(row["prompt_tokens"] for row in successes)
    hit_ratio = (sum(row["cached_tokens"] for row in successes) / prompt_total) if prompt_total else 0.0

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
    ss = steady_state_window(rows, slo)
    ss_goodput_per_gpu = None
    ss_duration = None
    if ss is not None:
        t_start, t_end, in_win = ss
        ss_duration = t_end - t_start
        ss_qual = [
            r for r in in_win
            if cache_ok(r)
            and ttft_under_slo(r["ttft_ms"], slo)
            and tpot_under_slo(r.get("tpot_ms"), slo)
            and (slo.get("itl_p99_ms") is None or itl_under_slo(r.get("p99_itl_ms"), slo))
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
        prefill_hit_ratio=hit_ratio,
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
    decode_prefix_values = [
        row["decode_prefix_len"] / row["prompt_tokens"]
        for row in successes
        if isinstance(row.get("decode_prefix_len"), (int, float))
        and isinstance(row.get("prompt_tokens"), int) and row["prompt_tokens"] > 0
    ]
    metrics["decode_prefix_hit_ratio"] = percentile(decode_prefix_values, 0.50)
    transfer_bytes = [
        row["kv_transfer_bytes"] for row in successes if isinstance(row.get("kv_transfer_bytes"), (int, float))
    ]
    metrics["kv_transfer_bytes_per_request_median"] = percentile(transfer_bytes, 0.50)
    kv_net_wait = [
        max(0.0, row["kv_transfer_latency_ms"] - 1000.0 * row["prefill_latency"])
        for row in successes
        if isinstance(row.get("kv_transfer_latency_ms"), (int, float))
        and isinstance(row.get("prefill_latency"), (int, float))
    ]
    metrics["kv_transfer_net_wait_p90_ms"] = percentile(kv_net_wait, 0.90)
    percentile_q = slo_percentile(slo)
    profile_ttft = metrics.get(f"p{percentile_q:g}_ttft_ms", metrics["p95_ttft_ms"])
    profile_tpot = metrics.get(f"p{percentile_q:g}_tpot_ms", metrics["p95_tpot_ms"])
    ttft_ok = percentile_under_slo(profile_ttft, slo, "ttft")
    tpot_ok = percentile_under_slo(profile_tpot, slo, "tpot")
    itl_ok = percentile_under_slo(metrics.get("p99_itl_ms"), slo, "itl")
    metrics["eligible"] = (
        metrics["eligible"]
        and len(cache_compliant) == len(rows)
        and (not require_speculation or len(spec_measured) == len(rows))
        and ttft_ok
        and tpot_ok
        and itl_ok
    )
    fresh_median = fresh_token_median(successes)
    metrics["fresh_tokens_median"] = fresh_median
    metrics["fresh_tokens_valid"] = True
    if fresh_token_range is not None:
        low, high = fresh_token_range
        metrics["fresh_tokens_valid"] = (
            fresh_median is not None and low <= fresh_median <= high
        )
    if ttft_bucket_s:
        buckets = ttft_bucket_p90(successes, ttft_bucket_s, percentile_q)
        metrics["ttft_buckets"] = buckets
        metrics["ttft_sustained_rise"] = ttft_sustained_rise(buckets)
    else:
        metrics["ttft_buckets"] = []
        metrics["ttft_sustained_rise"] = False
    metrics["valid"] = (
        metrics["eligible"]
        and metrics["fresh_tokens_valid"]
        and not metrics["ttft_sustained_rise"]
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
    text_mode = bool(workload._corpus_words)
    min_cached = math.ceil(input_tokens * cache_ratio)

    def request(target, payload, output):
        worker, rank = target
        rid, content = payload if isinstance(payload, tuple) else (None, payload)
        routing = {"routed_dp_rank": rank} if rank is not None else {}
        if rid is not None:
            routing["rid"] = rid
        if rank is None:
            return generate(worker, content, output, timeout, **routing)
        return generate(worker, content, output, timeout, **routing)

    def valid_probe(sample):
        threshold = (math.ceil(sample.get("prompt_tokens", 0) * cache_ratio)
                     if text_mode else min_cached)
        return ("error" not in sample and sample["cached_tokens"] >= threshold
                and (not require_speculation or reported_speculation(sample)))

    with ThreadPoolExecutor(max_workers=len(targets)) as executor:
        def prime(ids, output):
            return list(executor.map(lambda target: request(target, ids, output), targets))

        preheat = (workload.request_text_with_id("preheat", 1, 0, approx_tokens=input_tokens, lane=0)
                   if text_mode else workload.tokens(input_tokens, scope="preheat:0"))
        preheated = prime(preheat, 32)
        for index, sample in enumerate(preheated):
            emit(phase="preheat", worker=index, dp_rank=targets[index][1], sample=sample)
        if any("error" in sample for sample in preheated):
            return False
        for lane in range(len(workload.prefixes)):
            # The final unique token keeps the aligned checkpoint at the shared prefix.
            if text_mode:
                primed = prime(workload.request_text_with_id(
                    "prime", 1, lane,
                    approx_tokens=prefix_tokens + workload.tail_tokens + 1, lane=lane), 1)
                probe_tokens = workload.input_tokens_max or input_tokens
                probe_payload = workload.request_text_with_id(
                    "probe", 1, lane, approx_tokens=probe_tokens, lane=lane)
            else:
                primed = prime(workload.request(lane, prefix_tokens + 1, namespace="prime", index=lane), 1)
                probe_payload = workload.request(lane, input_tokens, namespace="probe", index=lane)
            if has_ranked_targets:
                probes = prime(probe_payload, 32)
            else:
                probe_rid, probe_content = (probe_payload if isinstance(probe_payload, tuple)
                                            else (None, probe_payload))
                probes = [generate(url, probe_content, 32, timeout,
                                   **({"rid": probe_rid} if probe_rid is not None else {}))]
            emit(phase="probe", lane=lane, prime=primed[0], primes=primed, sample=probes[0],
                 **({"ranked_probes": [{"worker": worker, "dp_rank": rank, "sample": sample}
                                      for (worker, rank), sample in zip(targets, probes)]}
                    if has_ranked_targets else {}))
            if any("error" in sample for sample in primed) or not all(map(valid_probe, probes)):
                return False
    return True


def normalize_customer_rows(raw_rows):
    """Convert customer-1211 load-generator JSONL rows into harness row schema."""
    rows = []
    starts = [row["start"] for row in raw_rows if isinstance(row.get("start"), (int, float))]
    epoch = min(starts) if starts else 0.0
    for raw in raw_rows:
        if not raw.get("ok", True):
            rows.append({"error": raw.get("err") or "request_failed"})
            continue
        completion = raw.get("completion")
        ttft = raw.get("ttft")
        end = raw.get("end")
        start = raw.get("start")
        if type(completion) is not int or not isinstance(ttft, (int, float)) or not isinstance(end, (int, float)) or not isinstance(start, (int, float)):
            rows.append({"error": "invalid_raw_row"})
            continue
        row = {
            "prompt_tokens": raw.get("prompt"),
            "cached_tokens": raw.get("cached"),
            "output_tokens": completion,
            "ttft_ms": ttft * 1000.0,
            "tpot_ms": ((end - start - ttft) / (completion - 1) * 1000.0) if completion > 1 else None,
            "started_rel_s": start - epoch,
            "finished_rel_s": end - epoch,
        }
        if raw.get("chunk_ts"):
            gaps = [1000.0 * (raw["chunk_ts"][i + 1] - raw["chunk_ts"][i])
                    for i in range(len(raw["chunk_ts"]) - 1)]
            if gaps:
                row.update({
                    "p95_itl_ms": percentile(gaps, 0.95),
                    "p99_itl_ms": percentile(gaps, 0.99),
                    "max_itl_ms": max(gaps),
                })
        rows.append(row)
    return rows


def aggregate_rounds(round_metrics):
    """Customer-1211 gate: every round must be individually valid."""
    rounds = list(round_metrics)
    passed = [bool(metrics.get("valid")) for metrics in rounds]
    return {
        "rounds": len(rounds),
        "rounds_passed": sum(passed),
        "all_rounds_passed": bool(rounds) and all(passed),
        "round_validity": passed,
        "round_metrics": rounds,
    }


def _metric_numbers(text, name):
    pattern = rf"(?m)^[A-Za-z_:][\w:]*{re.escape(name)}(?:\{{[^\n]*\}})?\s+([-+0-9.eE]+)"
    return [float(match) for match in re.findall(pattern, text)]


def _log_number(text, pattern, q=0.50):
    values = [float(match) for match in re.findall(pattern, text, flags=re.IGNORECASE)]
    return percentile(values, q) if values else None


def _ms_from_log(text, *patterns, q=0.50):
    for pattern in patterns:
        value = _log_number(text, pattern, q=q)
        if value is not None:
            return value
    return None


def parse_pd_telemetry(metrics_texts, log_texts):
    """Extract PD telemetry without inventing unavailable fields.

    SGLang's decode log `cached_input_len` is the Prefill hit length, not the D-side
    hit.  It is deliberately reported under `prefill_cached_input_len_median`; D
    hit is derived only from `decode_prefix_len`.
    """
    metrics_text = "\n".join(metrics_texts)
    log_text = "\n".join(log_texts)
    kv_used = _metric_numbers(metrics_text, "kv_used_tokens")
    kv_available = _metric_numbers(metrics_text, "kv_available_tokens")
    token_usage = _metric_numbers(metrics_text, "token_usage")
    pool_pct = None
    if token_usage:
        pool_pct = max(token_usage) * 100.0
    elif kv_used and kv_available:
        capacities = [used + available for used, available in zip(kv_used, kv_available)]
        ratios = [used / capacity for used, capacity in zip(kv_used, capacities) if capacity > 0]
        pool_pct = max(ratios) * 100.0 if ratios else None

    decode_prefix = _log_number(log_text, r"decode_prefix_len[=: ]+(\d+)")
    cached_input = _log_number(log_text, r"cached_input_len[=: ]+(\d+)")
    decode_hit_ratio = None
    if decode_prefix is not None and cached_input:
        # decode_prefix_len is compared to the prompt length when the log also
        # carries prompt length; otherwise leave the ratio explicitly missing.
        prompt_len = _log_number(log_text, r"prompt[_ ]?len(?:gth)?[=: ]+(\d+)")
        if prompt_len:
            decode_hit_ratio = decode_prefix / prompt_len

    transfer_mb = _log_number(log_text, r"transfer(?:_total)?[=: ]+([\d.]+)\s*MB")
    if transfer_mb is None:
        transfer_mb = _log_number(log_text, r"transfer[_ ]?(?:bytes|total)[=: ]+([\d.]+)")
    alloc_wait = _ms_from_log(
        log_text,
        r"alloc(?:ation)?[_ ]?wait[=: ]+([\d.]+)\s*ms",
        r"pending[_ ]prealloc[_ ]wait[=: ]+([\d.]+)\s*ms",
        q=0.90,
    )
    bootstrap_wait = _ms_from_log(
        log_text,
        r"bootstrap(?:[_ ](?:time|wait))?[=: ]+([\d.]+)\s*ms",
        r"wait[_ ]decode[=: ]+([\d.]+)\s*ms",
    )
    mamba_used = _metric_numbers(metrics_text, "mamba_used_tokens")
    mamba_available = _metric_numbers(metrics_text, "mamba_available_tokens")
    mamba_used_value = max(mamba_used) if mamba_used else None
    mamba_capacity = (max(used + available for used, available in zip(mamba_used, mamba_available))
                      if mamba_used and mamba_available else None)
    mamba_capped = "max_running_requests is capped" in log_text
    if mamba_capped:
        slot_match = re.search(r"max_running_requests is capped[^\n]*?(\d+)", log_text, re.IGNORECASE)
        if slot_match and mamba_capacity is None:
            mamba_capacity = float(slot_match.group(1))

    telemetry = {
        "decode_kv_pool_peak_pct": pool_pct,
        "decode_kv_pool_used_tokens": max(kv_used) if kv_used else None,
        "decode_kv_pool_capacity_tokens": (
            max(used + available for used, available in zip(kv_used, kv_available))
            if kv_used and kv_available else None
        ),
        "decode_kv_alloc_wait_p90_ms": alloc_wait,
        "decode_kv_alloc_wait_queue_peak": (
            max(_metric_numbers(metrics_text, "num_decode_transfer_queue_reqs"))
            if _metric_numbers(metrics_text, "num_decode_transfer_queue_reqs") else None
        ),
        "kv_transfer_bytes_per_request_median": (transfer_mb * 1024 * 1024 if transfer_mb is not None else None),
        "decode_prefix_len_median": decode_prefix,
        "decode_prefix_hit_ratio": decode_hit_ratio,
        "prefill_cached_input_len_median": cached_input,
        "prefill_bootstrap_wait_p50_ms": bootstrap_wait,
        "mamba_slots_used": mamba_used_value,
        "mamba_slots_capacity": mamba_capacity,
        "mamba_slots_capped": mamba_capped,
    }
    telemetry["missing"] = [key for key, value in telemetry.items() if value is None]
    return telemetry


def collect_pd_telemetry(metrics_urls, log_paths, timeout=10.0):
    """Collect one snapshot from D /metrics endpoints and local P/D logs."""
    metrics_texts = []
    for url in metrics_urls:
        endpoint = url.rstrip("/") + ("" if url.rstrip("/").endswith("/metrics") else "/metrics")
        try:
            with LOCAL_HTTP.open(endpoint, timeout=timeout) as response:
                metrics_texts.append(response.read().decode("utf-8", errors="replace"))
        except (OSError, HTTPException) as exc:
            metrics_texts.append(f"# metrics unavailable: {type(exc).__name__}")
    log_texts = []
    for path in log_paths:
        try:
            log_texts.append(Path(path).read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:
            log_texts.append(f"# log unavailable: {type(exc).__name__}")
    return parse_pd_telemetry(metrics_texts, log_texts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--prime-url", action="append", help="warm each independent prefill cache before routed traffic")
    parser.add_argument("--preset", choices=tuple(PRESETS), help="workload preset: 64k-1k, 128k-1k, or customer-1211")
    parser.add_argument("--input-tokens", type=int, default=None)
    parser.add_argument("--output-tokens", type=int, default=None)
    parser.add_argument("--prefix-tokens", type=int, default=None)
    parser.add_argument("--cache-ratio", type=float, default=None)
    parser.add_argument("--hot-prefixes", type=int, default=4)
    parser.add_argument("--concurrency", type=int, nargs="+", default=None)
    parser.add_argument("--gpus", type=int, default=GPU_COUNT, help="total GPUs behind the endpoint")
    parser.add_argument("--min-requests", type=int, default=16, help="minimum samples per concurrency level")
    parser.add_argument("--warmup-waves", type=int, default=2, help="warmup waves outside measurement")
    parser.add_argument("--warmup-output", type=int, default=64, help="output tokens per warmup request")
    parser.add_argument("--stagger-ms", type=float, default=0.0,
                        help="spread initial wave launch by stagger_ms per slot to reduce thundering-herd queuing")
    parser.add_argument("--auto-stagger", action="store_true",
                        help="automatically pace initial wave across estimated single-request E2E duration to avoid Wave-1 burst")
    parser.add_argument("--ttft-slo-ms", type=float, default=None)
    parser.add_argument("--tpot-slo-ms", type=float, default=None, help="optional TPOT percentile SLO in ms")
    parser.add_argument("--itl-p99-slo-ms", type=float, default=None,
                        help="optional ITL P99 stall SLO in ms (e.g. 500ms interactive redline)")
    parser.add_argument("--percentile", type=float, default=None, help="percentile used for TTFT/TPOT/ITL gates")
    parser.add_argument("--comparison", choices=("<", "<="), default=None,
                        help="comparison operator for percentile gates; legacy default is strict <")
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
    parser.add_argument("--input-mode", choices=("ids", "text"), default=None,
                        help="send exact token input_ids or structured text (enables text-based cache_aware routing)")
    parser.add_argument("--arrival-mode", choices=("closed_loop", "poisson", "uniform"), default=None,
                        help="closed-loop concurrency or open-loop Poisson/uniform arrivals (--qps)")
    parser.add_argument("--qps", type=float, nargs="+", default=None,
                        help="one arrival rate per concurrency level, or one rate for all levels")
    parser.add_argument("--duration", type=float, default=None,
                        help="open-loop send duration in seconds (customer-1211 default: 60)")
    parser.add_argument("--rounds", type=int, default=None,
                        help="measured rounds per level; customer-1211 requires all rounds to pass")
    parser.add_argument("--max-in-flight", type=int, default=None,
                        help="open-loop client worker cap (TTFT includes queued work)")
    parser.add_argument("--fresh-token-min", type=int, default=None)
    parser.add_argument("--fresh-token-max", type=int, default=None)
    parser.add_argument("--ttft-bucket-s", type=float, default=None)
    parser.add_argument("--text-file", default=None,
                        help="local UTF-8 long document used as the customer-1211 shared prefix")
    parser.add_argument("--text-tokens-per-word", type=float, default=1.32,
                        help="approximate words->tokens factor; server token counts remain authoritative")
    parser.add_argument("--tail-tokens", type=int, default=None)
    parser.add_argument("--metrics-url", action="append", default=[],
                        help="D-side SGLang /metrics endpoint(s) for one-shot PD telemetry")
    parser.add_argument("--server-log", action="append", default=[],
                        help="local SGLang P/D log file(s) for PD telemetry parsing")
    args = parser.parse_args(argv)

    preset_name = args.preset or "64k-1k"
    preset = PRESETS[preset_name]
    customer = preset_name == "customer-1211"
    input_mode = args.input_mode or ("text" if preset.get("text_mode") else "ids")
    input_tokens = args.input_tokens if args.input_tokens is not None else preset["input_tokens"]
    output_tokens = args.output_tokens if args.output_tokens is not None else preset["output_tokens"]
    tail_tokens = args.tail_tokens if args.tail_tokens is not None else preset.get("tail_tokens", CUSTOMER_TAIL_TOKENS)
    input_tokens_min = preset.get("input_tokens_min")
    input_tokens_max = preset.get("input_tokens_max")
    cache_ratio = args.cache_ratio if args.cache_ratio is not None else preset.get("cache_ratio", TARGET_CACHE_RATIO)
    if args.prefix_tokens is not None:
        prefix_tokens = args.prefix_tokens
    elif customer and input_tokens_max is not None:
        prefix_tokens = input_tokens_max - tail_tokens
    elif args.input_tokens is None and cache_ratio == preset.get("cache_ratio", TARGET_CACHE_RATIO):
        prefix_tokens = preset["prefix_tokens"]
    else:
        prefix_tokens = aligned_prefix_tokens(input_tokens, cache_ratio)

    slo = dict(preset.get("slo", SLO))
    if args.ttft_slo_ms is not None:
        slo["ttft_ms"] = args.ttft_slo_ms
    if args.tpot_slo_ms is not None:
        slo["tpot_ms"] = args.tpot_slo_ms
    if args.itl_p99_slo_ms is not None:
        slo["itl_p99_ms"] = args.itl_p99_slo_ms
    if args.percentile is not None:
        slo["percentile"] = args.percentile
    if args.comparison is not None:
        slo["comparison"] = args.comparison
        slo["strict_ttft"] = args.comparison == "<"
        slo["strict_tpot"] = args.comparison == "<"
    slo.setdefault("percentile", 95)
    slo.setdefault("strict_ttft", True)
    slo.setdefault("strict_tpot", False)
    slo.setdefault("min_success_rate", 1)

    arrival_mode = args.arrival_mode or preset.get("arrival_mode", "closed_loop")
    rounds = args.rounds if args.rounds is not None else preset.get("rounds", 1)
    duration_s = args.duration if args.duration is not None else preset.get("duration_s")
    qps_values = list(args.qps) if args.qps is not None else list(preset.get("qps", [1.0]))
    concurrency_levels = list(args.concurrency) if args.concurrency is not None else list(preset.get("concurrency", [4, 8, 16, 32, 64]))
    ttft_bucket_s = args.ttft_bucket_s if args.ttft_bucket_s is not None else preset.get("ttft_bucket_s")
    fresh_range = None
    if args.fresh_token_min is not None or args.fresh_token_max is not None:
        low = args.fresh_token_min if args.fresh_token_min is not None else preset.get("fresh_token_range", [0, 10**9])[0]
        high = args.fresh_token_max if args.fresh_token_max is not None else preset.get("fresh_token_range", [0, 10**9])[1]
        fresh_range = (low, high)
    elif preset.get("fresh_token_range") is not None:
        fresh_range = tuple(preset["fresh_token_range"])
    if customer and not args.text_file:
        parser.error("customer-1211 requires --text-file with a local long document")
    if customer and input_mode != "text":
        parser.error("customer-1211 requires --input-mode text")
    text_source = None
    if args.text_file:
        try:
            text_source = Path(args.text_file).read_text(encoding="utf-8")
        except OSError as exc:
            parser.error(f"cannot read --text-file: {exc}")
        if input_mode == "text":
            corpus_words = len(text_source.split())
            required_words = (math.ceil((input_tokens_max - tail_tokens) / args.text_tokens_per_word)
                              if input_tokens_max else 1)
            if corpus_words < required_words:
                parser.error(f"text source too short: {corpus_words} words < {required_words} required")
        else:
            text_source = None

    min_cached = math.ceil(input_tokens * cache_ratio)
    policy = args.search_policy or ("sweep" if args.continue_after_slo else "early_stop")

    if not (0 < cache_ratio < 1
            and 0 < args.hot_prefixes <= 32 and 0 < args.timeout and args.gpus > 0
            and 0 < args.min_requests <= 512 and 0 < args.warmup_waves <= 4
            and 2 <= args.warmup_output <= output_tokens and args.stagger_ms >= 0
            and slo["ttft_ms"] > 0
            and (slo.get("tpot_ms") is None or slo["tpot_ms"] > 0)
            and (slo.get("itl_p99_ms") is None or slo["itl_p99_ms"] > 0)
            and 1 <= rounds <= 10
            and (duration_s is None or duration_s > 0)
            and all(value > 0 for value in qps_values)
            and all(0 < value <= 4096 for value in concurrency_levels)
            and (args.max_in_flight is None or args.max_in_flight > 0)
            and (customer or min_cached <= prefix_tokens < input_tokens)):
        parser.error("invalid workload, SLO, or concurrency")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("r%Y%m%d%H%M%S")
    workload = Workload(
        args.seed, prefix_tokens, args.hot_prefixes, input_tokens=input_tokens, run_id=run_id,
        text_source=text_source, input_tokens_min=input_tokens_min, input_tokens_max=input_tokens_max,
        tail_tokens=tail_tokens, text_tokens_per_word=args.text_tokens_per_word,
    )
    prime_urls = args.prime_url or [args.url]
    try:
        ranks_by_url = {worker: discover_prime_ranks(worker, args.timeout) for worker in args.prime_url or []}
    except (OSError, ValueError, HTTPException) as exc:
        emit(phase="priming_error", error=type(exc).__name__, detail=str(exc))
        return 2
    emit(phase="workload", workload_version=WORKLOAD_VERSION, workload_hash=workload.workload_hash(),
         run_id=run_id, preset=preset_name, input_tokens=input_tokens,
         input_tokens_min=input_tokens_min, input_tokens_max=input_tokens_max,
         output_tokens=output_tokens, cache_target=cache_ratio, prefix_tokens=prefix_tokens,
         hot_prefixes=args.hot_prefixes, tail_tokens=tail_tokens, input_mode=input_mode,
         seed=args.seed, gpus=args.gpus, warmup_waves=args.warmup_waves,
         warmup_output=args.warmup_output, stagger_ms=args.stagger_ms, auto_stagger=args.auto_stagger,
         priming_endpoints=len(prime_urls), slo=slo, open_loop=arrival_mode != "closed_loop",
         arrival_mode=arrival_mode, qps=qps_values, duration_s=duration_s, rounds=rounds,
         fresh_token_range=fresh_range, ttft_bucket_s=ttft_bucket_s, search_policy=policy,
         require_speculation=args.require_speculation, priming_dp_ranks=ranks_by_url,
         text_source_sha256=(hashlib.sha256(text_source.encode("utf-8")).hexdigest() if text_source else None))
    prime_timeout = args.prime_timeout if args.prime_timeout is not None else max(args.timeout, 420.0)
    if not prime_and_probe(args.url, prime_urls, workload, prefix_tokens, prime_timeout,
                           args.require_speculation, ranks_by_url=ranks_by_url,
                           input_tokens=input_tokens, cache_ratio=cache_ratio):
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
        if input_mode == "text":
            return [workload.request_text_with_id(namespace, concurrency, i) for i in range(n_reqs)]
        return [workload.request_with_id(namespace, concurrency, i) for i in range(n_reqs)]

    max_in_flight = args.max_in_flight or max(max(concurrency_levels), 256)
    qps_for_level = qps_by_level(concurrency_levels, qps_values)

    def run_level(concurrency: int):
        warm_count = preset.get("warmup_requests") or args.warmup_waves * concurrency
        warm_concurrency = min(concurrency, warm_count)
        warm_output = output_tokens if customer else args.warmup_output
        warm_requests = build_requests("warmup", warm_concurrency, warm_count)
        warm_stagger = args.stagger_ms if not args.auto_stagger else max(args.stagger_ms, 80.0)
        warm_rows, warm_seconds = measure_closed_loop(
            args.url, warm_requests, warm_concurrency, args.timeout, warm_output,
            stagger_ms=warm_stagger, ignore_eos=not customer,
        )
        emit(phase="concurrency_warmup", concurrency=warm_concurrency, requests=warm_count,
             output_tokens=warm_output, duration_s=warm_seconds, samples=warm_rows)
        if any("error" in row for row in warm_rows):
            return None
        formal_stagger = compute_stagger_ms(concurrency, warm_rows)
        qps = qps_for_level.get(concurrency, qps_values[0])
        round_metrics = []
        for round_index in range(rounds):
            namespace = f"formal-r{round_index + 1}" if rounds > 1 else "formal"
            cpu_started = time.process_time()
            if arrival_mode == "closed_loop":
                waves = max(2, math.ceil(args.min_requests / concurrency))
                formal_count = waves * concurrency
                rows, elapsed = measure_closed_loop(
                    args.url, build_requests(namespace, concurrency, formal_count), concurrency,
                    args.timeout, output=output_tokens, stagger_ms=formal_stagger,
                    ignore_eos=not customer,
                )
            else:
                if duration_s:
                    formal_count = max(1, int(round(qps * duration_s)))
                else:
                    waves = max(2, math.ceil(args.min_requests / concurrency))
                    formal_count = waves * concurrency
                if input_mode == "text":
                    requests = lambda index, ns=namespace: workload.request_text_with_id(ns, concurrency, index)
                else:
                    requests = [workload.request_with_id(namespace, concurrency, i) for i in range(formal_count)]
                if arrival_mode == "poisson":
                    if not isinstance(requests, list):
                        requests = [requests(i) for i in range(formal_count)]
                    rows, elapsed = measure_open_loop_poisson(
                        args.url, requests, qps, max_in_flight, args.timeout,
                        output=output_tokens, seed=args.seed + concurrency + round_index,
                        ignore_eos=not customer,
                    )
                else:
                    rows, elapsed = measure_open_loop_uniform(
                        args.url, requests, qps, max_in_flight, args.timeout,
                        output=output_tokens, request_count=formal_count,
                        ignore_eos=not customer,
                    )
            round_cpu = client_cpu_usage(time.process_time() - cpu_started, elapsed)
            metrics = summarize(
                rows, elapsed, concurrency, args.gpus, args.require_speculation,
                input_tokens=input_tokens, cache_ratio=cache_ratio, slo=slo,
                cache_per_request=customer, fresh_token_range=fresh_range,
                ttft_bucket_s=ttft_bucket_s,
            )
            metrics.update(
                input_mode=input_mode,
                arrival_mode=arrival_mode,
                qps=qps,
                round=round_index + 1,
                rounds=rounds,
                duration_target_s=duration_s,
                stagger_ms_used=round(formal_stagger, 1),
                prompt_set_hash=workload.prompt_set_hash(concurrency, formal_count, namespace),
                **round_cpu,
            )
            emit(phase="measurement", metrics=metrics, samples=rows)
            round_metrics.append(metrics)
        summary = aggregate_rounds(round_metrics)
        total_cpu = sum(metrics.get("client_cpu_s") or 0.0 for metrics in round_metrics)
        total_elapsed = sum(metrics.get("duration_s") or 0.0 for metrics in round_metrics)
        summary_cpu = client_cpu_usage(total_cpu, total_elapsed)
        summary.update({
            "concurrency": concurrency,
            "qps": qps,
            "eligible": summary["all_rounds_passed"],
            "valid": summary["all_rounds_passed"],
            "requests": round_metrics[-1].get("requests") if round_metrics else 0,
            "successful": round_metrics[-1].get("successful") if round_metrics else 0,
            "cache_compliant": round_metrics[-1].get("cache_compliant") if round_metrics else 0,
            "p95_ttft_ms": max((m.get("p95_ttft_ms") or 0) for m in round_metrics) if round_metrics else None,
            "p95_tpot_ms": max((m.get("p95_tpot_ms") or 0) for m in round_metrics) if round_metrics else None,
            f"p{slo_percentile(slo):g}_ttft_ms": max(
                (m.get(f"p{slo_percentile(slo):g}_ttft_ms") or 0) for m in round_metrics
            ) if round_metrics else None,
            f"p{slo_percentile(slo):g}_tpot_ms": max(
                (m.get(f"p{slo_percentile(slo):g}_tpot_ms") or 0) for m in round_metrics
            ) if round_metrics else None,
            **summary_cpu,
        })
        if args.metrics_url or args.server_log:
            telemetry = collect_pd_telemetry(args.metrics_url, args.server_log, timeout=min(args.timeout, 10.0))
            summary["pd_telemetry"] = telemetry
            summary.update({key: value for key, value in telemetry.items() if value is not None})
            summary["bottleneck"] = diagnose_bottleneck([], summary, slo)
        emit(phase="round_summary", metrics=summary)
        return summary

    if policy == "adaptive":
        from search_policy import adaptive_single_seed_levels

        levels = sorted(set(concurrency_levels))
        ok = adaptive_single_seed_levels(levels, run_level)
        return 0 if ok else 2

    for concurrency in concurrency_levels:
        metrics = run_level(concurrency)
        if metrics is None:
            return 2
        if not metrics["eligible"] and policy == "early_stop":
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
