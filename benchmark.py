"""Common OpenAI completions workload and unified goodput evaluator."""
from __future__ import annotations

import json
import math
import socket
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from threading import Timer
from urllib.parse import urlsplit

LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SCORE_CONTRACT_VERSION = "v3"


@contextmanager
def stream_response(url, body, deadline, route="/v1/completions", api_key=None):
    address = urlsplit(url)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    connection = HTTPConnection(address.hostname, address.port, timeout=remaining)
    try:
        connection.connect()
        peer = connection.sock

        def stop_reading():
            try:
                peer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        timer = Timer(max(0, deadline - time.monotonic()), stop_reading)
        timer.daemon = True
        timer.start()
        try:
            headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            connection.request("POST", route, body=json.dumps(body).encode(), headers=headers)
            with connection.getresponse() as response:
                yield response
        finally:
            timer.cancel()
    finally:
        connection.close()


def completions(url, model, request, scheduled, timeout):
    deadline = scheduled + timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return {"error": "client_queue_timeout"}
    body = {
        "model": model, "prompt": request["prompt"], "max_tokens": request["max_tokens"],
        "temperature": 0, "ignore_eos": True, "stream": True,
        "stream_options": {"include_usage": True},
    }
    first = last = usage = finish = None
    done = False
    try:
        with stream_response(url, body, deadline) as response:
            if response.status != 200:
                return {"error": f"http_{response.status}"}
            for line in response:
                now = time.monotonic()
                if now > deadline:
                    return {"error": "request_timeout"}
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    return {"error": "stream_error"}
                if event.get("usage") is not None:
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    if choice.get("text"):
                        if first is None:
                            first = now
                        last = now
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
    except (ValueError, TypeError, AttributeError, OSError, HTTPException) as exc:
        if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
            return {"error": "request_timeout"}
        return {"error": type(exc).__name__}
    if not done and time.monotonic() >= deadline:
        return {"error": "request_timeout"}
    count = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if not done or first is None or finish not in ("length", "stop"):
        return {"error": "incomplete_stream"}
    if type(count) is not int or count != request["max_tokens"]:
        return {"error": "output_length_mismatch", "reported_tokens": count}
    if first == last:
        return {"error": "unobservable_tpot"}
    return {
        "ttft_ms": 1000 * (first - scheduled),
        "tpot_ms": 1000 * (last - first) / (count - 1),
        "output_tokens": count,
        "prompt_tokens": usage.get("prompt_tokens"),
    }


def measure(url, model, requests, rate, workers, timeout):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        start = time.monotonic()
        futures = []
        for index, request in enumerate(requests):
            scheduled = start + index / rate
            time.sleep(max(0, scheduled - time.monotonic()))
            futures.append(executor.submit(completions, url, model, request, scheduled, timeout))
        rows = [future.result() for future in futures]
        duration = time.monotonic() - start
    return rows, duration


def percentile(values, quantile):
    return sorted(values)[math.ceil(len(values) * quantile) - 1] if values else None


def ttft_under_slo(ttft_ms, slo):
    return ttft_ms < slo["ttft_ms"] if slo.get("strict_ttft") else ttft_ms <= slo["ttft_ms"]


def tpot_under_slo(tpot_ms, slo):
    limit = slo.get("tpot_ms")
    if limit is None:
        return True
    if tpot_ms is None:
        return False
    return tpot_ms < limit if slo.get("strict_tpot") else tpot_ms <= limit


def row_tpot_ok(row, slo):
    """Judge one request's TPOT, excluding completion_tokens <= 1 from TPOT."""
    if row.get("tpot_excluded") or row.get("completion_le_1"):
        return True
    return tpot_under_slo(row.get("tpot_ms"), slo)


def itl_under_slo(itl_ms, slo):
    limit = slo.get("itl_p99_ms")
    if limit is None:
        return True
    if itl_ms is None:
        return False
    return itl_ms < limit if slo.get("strict_itl") else itl_ms <= limit


def slo_percentile(slo):
    """Return the configured latency percentile, defaulting to v6's P95."""
    value = slo.get("percentile", 95)
    if type(value) not in (int, float) or not 1 <= value <= 100:
        raise ValueError("slo.percentile must be between 1 and 100")
    return float(value)


def latency_under_slo(value, limit, *, strict=True):
    """Compare a percentile value with the configured operator.

    v6 behaviour is strict `<`; the customer-1211 profile uses `<=`.  Keeping the
    operator in the SLO record avoids silently changing historical results.
    """
    if limit is None:
        return True
    if value is None:
        return False
    comparator = "<" if strict else "<="
    return value < limit if comparator == "<" else value <= limit


def percentile_under_slo(value, slo, metric):
    """Apply the profile's percentile and comparison operator to one aggregate metric."""
    key = "itl_p99_ms" if metric == "itl" else f"{metric}_ms"
    limit = slo.get(key)
    if limit is None:
        return True
    # v6's direct-call default for a missing strict_ttft key was `<=`.
    # The CLI still writes strict_ttft=True, so the normal default remains strict.
    strict_default = {"ttft": False, "tpot": False, "itl": False}
    strict = slo.get(f"strict_{metric}", strict_default[metric])
    if "comparison" in slo:
        comparator = slo["comparison"]
        if comparator not in ("<", "<="):
            raise ValueError("slo.comparison must be '<' or '<='")
        strict = comparator == "<"
    return latency_under_slo(value, limit, strict=strict)


def steady_state_window(rows):
    """Compute steady-state overlap window (after first wave starts, before last wave drains).

    Requires rows with numeric `started_rel_s` and `finished_rel_s`. Returns None if unavailable
    or if the steady window collapses.  The window is trimmed by wall-clock time, not by
    completion-count quantiles; completions are counted on a half-open interval so the old
    k+1 completions / k intervals fence bias cannot inflate steady goodput.
    """
    timed = [
        r for r in rows
        if "error" not in r
        and isinstance(r.get("started_rel_s"), (int, float))
        and isinstance(r.get("finished_rel_s"), (int, float))
        and r["finished_rel_s"] > r["started_rel_s"]
    ]
    if len(timed) < 4:
        return None
    span_start = min(r["started_rel_s"] for r in timed)
    span_end = max(r["finished_rel_s"] for r in timed)
    trim = 0.15
    t_start = span_start + (span_end - span_start) * trim
    t_end = span_end - (span_end - span_start) * trim
    if t_end <= t_start:
        return None
    in_window = [r for r in timed if t_start < r["finished_rel_s"] <= t_end]
    return t_start, t_end, in_window


def score(rows, duration, slo, verify_report=None):
    percentile_q = slo_percentile(slo)
    successes = [row for row in rows if "error" not in row]
    compliant = [
        row for row in successes
        if ttft_under_slo(row["ttft_ms"], slo) and row_tpot_ok(row, slo)
    ]
    success_rate = len(successes) / len(rows) if rows else 0.0
    ttft_values = [row["ttft_ms"] for row in successes]
    p95_ttft = percentile(ttft_values, 0.95)
    p90_ttft = percentile(ttft_values, 0.90)
    profile_ttft = percentile(ttft_values, percentile_q / 100.0)
    tpot_values = [row["tpot_ms"] for row in successes if row.get("tpot_ms") is not None]
    p95_tpot = percentile(tpot_values, 0.95)
    p90_tpot = percentile(tpot_values, 0.90)
    profile_tpot = percentile(tpot_values, percentile_q / 100.0)
    interactivity = (1000.0 / profile_tpot) if (profile_tpot and profile_tpot > 0) else None
    interactivity_p90 = (1000.0 / p90_tpot) if (p90_tpot and p90_tpot > 0) else None

    # Aggregate per-chunk inter-token stall latencies (critical for catching 64K/128K prefill-blocking stalls)
    all_itls = [
        gap for row in successes for gap in row.get("itl_samples_ms", [])
        if isinstance(gap, (int, float))
    ]
    p95_itl = percentile(all_itls, 0.95)
    p99_itl = percentile(all_itls, 0.99)
    profile_itl = percentile(all_itls, percentile_q / 100.0)
    max_itl = max(all_itls) if all_itls else max(
        (row["max_itl_ms"] for row in successes if isinstance(row.get("max_itl_ms"), (int, float))),
        default=None,
    )

    verify_passed = True if verify_report is None else bool(verify_report.get("passed"))
    correct_rate = 1.0 if verify_report is None else float(verify_report.get("correct_rate", 0.0))
    goodput_out = sum(row["output_tokens"] for row in compliant) / duration if duration > 0 else 0.0
    verifiable_goodput_out = (goodput_out * correct_rate) if verify_passed else 0.0

    failures = {
        "transport_or_stream": len(rows) - len(successes),
        "ttft_slo": sum(1 for r in successes if not ttft_under_slo(r["ttft_ms"], slo)),
        "tpot_slo": sum(1 for r in successes if not row_tpot_ok(r, slo)),
        "itl_slo": sum(1 for r in successes if not itl_under_slo(r.get("p99_itl_ms"), slo))
        if slo.get("itl_p99_ms") is not None else 0,
        "verify_gate": 0 if verify_passed else 1,
    }
    return {
        "score_version": SCORE_CONTRACT_VERSION,
        "requests": len(rows), "successful": len(successes), "slo_compliant": len(compliant),
        "duration_s": duration, "success_rate": success_rate,
        "verify_passed": verify_passed,
        "verify_digest": verify_report.get("verify_digest") if verify_report else None,
        "correct_rate": round(correct_rate, 4),
        "eligible": bool(compliant) and success_rate >= slo["min_success_rate"] and verify_passed,
        "goodput_rps": len(compliant) / duration if duration > 0 else 0.0,
        "goodput_output_tok_s": goodput_out,
        "verifiable_goodput_output_tok_s": verifiable_goodput_out,
        "output_tok_s": sum(row["output_tokens"] for row in successes) / duration if duration > 0 else 0.0,
        "p95_ttft_ms": p95_ttft,
        "p90_ttft_ms": p90_ttft,
        f"p{percentile_q:g}_ttft_ms": profile_ttft,
        "p95_tpot_ms": p95_tpot,
        "p90_tpot_ms": p90_tpot,
        f"p{percentile_q:g}_tpot_ms": profile_tpot,
        "p95_itl_ms": p95_itl,
        "p99_itl_ms": p99_itl,
        f"p{percentile_q:g}_itl_ms": profile_itl,
        "percentile": percentile_q,
        "comparison": slo.get("comparison", "<" if slo.get("strict_ttft", True) else "<="),
        "max_itl_ms": max_itl,
        "interactivity_tok_s_per_user": interactivity,
        "interactivity_p90_tok_s_per_user": interactivity_p90,
        "failure_reasons": failures,
    }
