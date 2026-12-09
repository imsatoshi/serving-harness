#!/usr/bin/env python3
"""Benchmark two serving baselines, then search within a bounded campaign."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import socket
import sys
import tempfile
import urllib.request
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path

from benchmark import measure, score
from launch import deployment, services

ENGINES = ("sglang", "vllm")
HERE = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _normalize_profile(spec):
    """Support both legacy list-of-flags and structured role-scoped profile dicts."""
    if isinstance(spec, list):
        return {"flags": spec, "prefill_flags": [], "decode_flags": [], "router_flags": []}
    if isinstance(spec, dict):
        return {
            "flags": list(spec.get("flags", [])),
            "prefill_flags": list(spec.get("prefill_flags", [])),
            "decode_flags": list(spec.get("decode_flags", [])),
            "router_flags": list(spec.get("router_flags", [])),
        }
    raise ValueError("profile must be a list of CLI flags or a role-scoped dict")


def candidate_space(config, engines=ENGINES):
    gpus = config["gpus"]
    if (not gpus or len(gpus) != len(set(gpus))
            or any(not isinstance(gpu, str) or not gpu.isascii() or not gpu.isdecimal()
                   or str(int(gpu)) != gpu for gpu in gpus)):
        raise ValueError("gpus must be unique CUDA device indices written as strings")
    ratios = config.get("pd_prefill_gpus", [])
    if any(type(p) is not int or not 0 < p < len(gpus) for p in ratios):
        raise ValueError("each PD split needs at least one GPU per role")
    if len(ratios) != len(set(ratios)):
        raise ValueError("duplicate PD split")
    if not 1024 <= config["base_port"] <= 65535 - 3 * len(gpus):
        raise ValueError("base_port leaves insufficient room for workers and side channels")
    shape_options = [("aggregated", "aggregated")] + [
        (f"{p}P{len(gpus)-p}D", {"prefill": p, "decode": len(gpus)-p}) for p in ratios
    ]
    for extra in config.get("topologies", []):
        shape_options.append((extra["name"], extra["topology"]))
    result = []
    for name, topology in shape_options:
        for engine in engines:
            profiles = config["engines"][engine]["profiles"]
            if profiles.get("default") not in ([], {"flags": []}):
                raise ValueError(f"{engine} must define an empty default profile")
            for profile, raw_flags in profiles.items():
                norm = _normalize_profile(raw_flags)
                result.append({
                    "id": f"{engine}/{name}/{profile}",
                    "engine": engine,
                    "topology": topology,
                    **norm,
                })
    return result


def resolve_gpu_ids(indices, inherited_mask):
    if inherited_mask is None:
        return indices
    available = [device.strip() for device in inherited_mask.split(",")]
    if any(not device or device == "-1" for device in available):
        raise ValueError("inherited CUDA_VISIBLE_DEVICES exposes no usable allocation")
    try:
        return [available[int(index)] for index in indices]
    except IndexError as exc:
        raise ValueError("configured GPU index exceeds inherited CUDA_VISIBLE_DEVICES") from exc


def load_workload(config, path):
    workload = config["workload"]
    values = [workload["num_requests"], workload["warmup_requests"], workload["max_in_flight"]]
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("request counts and max_in_flight must be positive integers")
    if not (0 < workload["rate_rps"] and 0 < workload["timeout_s"]):
        raise ValueError("rate and request timeout must be positive")
    slo = config["slo"]
    if not (0 < slo["ttft_ms"] and 0 < slo["tpot_ms"] and 0 <= slo["min_success_rate"] <= 1):
        raise ValueError("invalid TTFT, TPOT, or success-rate threshold")
    count = sum(values[:2])
    if path:
        requests = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(requests) != count:
            raise ValueError(f"workload must have exactly {count} rows (warmup rows first)")
    else:
        subjects = ("cache scheduling", "network routing", "storage replication",
                    "GPU inference", "database indexing", "distributed tracing")
        requests = [
            {"prompt": f"Scenario {index}: Describe {subjects[index % len(subjects)]} "
                       "in a distributed system. Explain the observable bottlenecks "
                       "and how you would measure them. Answer:\n",
             "max_tokens": workload["output_tokens"]}
            for index in range(count)
        ]
    if any(not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"]
           or type(row.get("max_tokens")) is not int or not 2 <= row["max_tokens"] < config["context_length"]
           for row in requests):
        raise ValueError("each row needs a nonempty prompt and integer max_tokens between 2 and context_length")
    return [{"prompt": row["prompt"], "max_tokens": row["max_tokens"]} for row in requests]


def agent_settings():
    url = os.environ.get("HARNESS_AGENT_URL", "")
    model = os.environ.get("HARNESS_AGENT_MODEL", "")
    if not url.startswith(("http://", "https://")) or not model:
        raise ValueError("set HARNESS_AGENT_URL (an OpenAI-compatible base ending in /v1) and HARNESS_AGENT_MODEL")
    return url.rstrip("/"), model, os.environ.get("HARNESS_AGENT_KEY")


def agent_pick(settings, remaining, history, config):
    url, model, key = settings
    summary = [{k: row[k] for k in ("candidate_id", "status", "metrics", "error") if k in row}
               for row in history]
    data = {"slo": config["slo"], "workload_settings": config["workload"],
            "gpu_budget": len(config["gpus"]), "history": summary, "remaining": remaining}
    body = {"model": model, "messages": [
        {"role": "system", "content": (
            "You choose the next LLM serving benchmark to maximize SLO-compliant goodput per GPU "
            "while respecting both TTFT and TPOT/interactivity targets. Use previous success rate, "
            "TTFT/TPOT, failure_reasons, and bottleneck signals to decide between aggregated batching, "
            "Wide-EP/DP, prefill/decode splits, role-scoped chunk/batch parameters, and cache-aware routing: "
            "if TTFT or prefill queue dominates, allocate more Prefill capacity or larger prefill chunks; "
            "if TPOT or decode allocation wait dominates, allocate more Decode capacity or adjust decode batch limits. "
            "A candidate with failed status produced no usable measurement. Choose exactly one remaining "
            "candidate, balancing exploration and exploitation. Reply with only a JSON object containing "
            "candidate_id and reason."
        )},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False, allow_nan=False)},
    ]}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(url + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=45) as response:
        answer = json.loads(response.read(128_000))
    message = answer["choices"][0]["message"]["content"].strip()
    if message.startswith("```") and message.endswith("```"):
        message = message.split("\n", 1)[1].rsplit("```", 1)[0]
    proposal = json.loads(message)
    selected = next(candidate for candidate in remaining if candidate["id"] == proposal["candidate_id"])
    reason = proposal.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("agent did not provide a rationale")
    if key:
        reason = reason.replace(key, "[redacted]")
    return selected, {"policy": "agent", "reason": reason[:1000]}


def choose(remaining, history, config, settings):
    if settings is None:
        return remaining[0], {"policy": "sweep"}
    try:
        return agent_pick(settings, remaining, history, config)
    except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError,
            AttributeError, StopIteration) as exc:
        return remaining[0], {"policy": "sweep_fallback", "agent_error": type(exc).__name__}


def run_trial(config, candidate, selection, requests, output, demo):
    plan = services(config, candidate)
    write_json(output / "launch.json", [asdict(service) for service in plan])
    row = {"candidate_id": candidate["id"], "candidate": candidate, "selection": selection,
           "status": "failed", "artifacts": output.name}
    workload = config["workload"]
    warmup_count = workload["warmup_requests"]
    args = (workload["rate_rps"], workload["max_in_flight"], workload["timeout_s"])
    try:
        profile = demo_profile(candidate) if demo else None
        with deployment(plan, output, config["startup_timeout_s"], profile) as url:
            warmup, _ = measure(url, "harness-model", requests[:warmup_count],
                                args[0], args[1], max(args[2], config["startup_timeout_s"]))
            write_json(output / "warmup.json", warmup)
            failures = sorted({sample["error"] for sample in warmup if "error" in sample})
            if failures:
                raise RuntimeError(f"warmup failed ({', '.join(failures)}); see warmup.json")
            samples, duration = measure(url, "harness-model", requests[warmup_count:], *args)
            write_json(output / "requests.json", samples)
        row.update(status="ok", metrics=score(samples, duration, config["slo"]))
    except (OSError, RuntimeError) as exc:
        row["error"] = str(exc)
    write_json(output / "result.json", row)
    return row


def demo_profile(candidate):
    topology = candidate["topology"]
    if topology != "aggregated":
        prefill = topology.get("prefill", topology.get("prefill_replicas", 1))
        return {1: "decode-heavy", 2: "balanced", 3: "prefill-heavy"}.get(prefill, "baseline")
    if candidate.get("flags") or candidate.get("prefill_flags") or candidate.get("decode_flags"):
        return "tuned"
    return "baseline" if candidate["engine"] == "sglang" else "other"


def best_trial(history):
    eligible = [
        row for row in history
        if row["status"] == "ok"
        and row["metrics"]["eligible"]
        and row["metrics"].get("verify_passed", True) is not False
    ]
    return max(eligible, default=None, key=lambda row: (
        row["metrics"]["goodput_rps"], row["metrics"]["output_tok_s"],
        -row["metrics"]["p95_ttft_ms"], -row["metrics"]["p95_tpot_ms"],
    ))


@contextmanager
def reserve_resources(config, demo):
    with ExitStack() as stack:
        locks = Path(tempfile.gettempdir()) / f"serving-harness-{os.getuid()}"
        locks.mkdir(mode=0o700, exist_ok=True)
        base, count = config["base_port"], len(config["gpus"])
        resources = [f"port-{port}" for port in range(base, base + count + 1)]
        resources += [f"port-{port}" for port in range(base + 2 * count, base + 3 * count)]
        if not demo:
            resources.extend("gpu-" + hashlib.sha256(device.encode()).hexdigest()
                             for device in config["resolved_gpus"])
        for resource in sorted(set(resources)):
            lock = stack.enter_context((locks / f"{resource}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"{resource} is in use by another harness process") from exc
        yield


def run_campaign(config, candidates, requests, output, settings, demo):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "campaign.json", config)
    write_json(output / "workload.json", requests)
    write_json(output / "run.json", {"mode": "demo" if demo else "gpu", "host": socket.gethostname()})
    baselines = [candidate for candidate in candidates if candidate["id"].endswith("/aggregated/default")]
    remaining = [candidate for candidate in candidates if candidate not in baselines]
    # Give the fallback an early look at PD and at aggregated tuning.
    remaining.sort(key=lambda candidate: (
        bool(candidate.get("flags") or candidate.get("prefill_flags") or candidate.get("decode_flags")),
        candidate["topology"] == "aggregated",
    ))
    history = []
    rounds = len(baselines) + min(config["rounds"], len(remaining))
    for index in range(rounds):
        if index < len(baselines):
            candidate, selection = baselines[index], {"policy": "baseline"}
        else:
            candidate, selection = choose(remaining, history, config, settings)
            remaining.remove(candidate)
        print(f"[{index + 1}/{rounds}] {candidate['id']} ({selection['policy']})", flush=True)
        trial_dir = output / f"{index + 1:03d}"
        trial_dir.mkdir()
        row = run_trial(config, candidate, selection, requests, trial_dir, demo)
        history.append(row)
        with (output / "results.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        best = best_trial(history)
        write_json(output / "best.json", best)
        if row["status"] == "ok":
            metrics = row["metrics"]
            print(f"  {metrics['goodput_rps']:.2f} good req/s, "
                  f"{metrics['slo_compliant']}/{metrics['requests']} compliant", flush=True)
        else:
            print(f"  failed: {row['error']}", flush=True)
    best = best_trial(history)
    print(f"Winner: {best['candidate_id']}" if best else "No eligible candidate")
    print(f"Artifacts: {output}")
    return 0 if best else 2


def main():
    if sys.argv[1:2] == ["cache-search"]:
        from cache_search import main as cache_search

        return cache_search(sys.argv[2:])
    if sys.argv[1:2] == ["replay"]:
        from search_policy import main as replay_main

        return replay_main(sys.argv[2:])
    if sys.argv[1:2] == ["advise"]:
        from h100_knowledge import main as advise_main

        return advise_main(sys.argv[2:])
    if sys.argv[1:2] == ["k8s-plan"]:
        from k8s_runner import main as k8s_main

        return k8s_main(sys.argv[2:])
    if sys.argv[1:2] == ["verify"]:
        from verify_gate import main as verify_main

        return verify_main(sys.argv[2:])
    if sys.argv[1:2] == ["lineage"]:
        from lineage import main as lineage_main

        return lineage_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "campaign.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workload", type=Path, help="JSONL with prompt and max_tokens per line")
    parser.add_argument("--rounds", type=int, help="trials after the baselines")
    parser.add_argument("--only-engine", choices=ENGINES, help="run a single-engine smoke test")
    parser.add_argument("--policy", choices=("agent", "sweep"), default="agent")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="exercise the loop using local fixtures")
    modes.add_argument("--plan", action="store_true", help="render commands without starting processes")
    args = parser.parse_args()
    try:
        config = load_json(args.config)
        if args.rounds is not None:
            config["rounds"] = args.rounds
        if type(config["rounds"]) is not int or config["rounds"] < 0 or config["startup_timeout_s"] <= 0:
            raise ValueError("rounds must be a nonnegative integer and startup timeout positive")
        if args.demo:
            config["workload"].update(num_requests=8, warmup_requests=2, rate_rps=40)
            config["slo"].update(ttft_ms=160, tpot_ms=35)
        candidates = candidate_space(config, (args.only_engine,) if args.only_engine else ENGINES)
        if not args.demo:
            config["resolved_gpus"] = resolve_gpu_ids(config["gpus"], os.environ.get("CUDA_VISIBLE_DEVICES"))
        if args.plan:
            print(json.dumps([{"candidate": candidate, "services": [
                asdict(service) for service in services(config, candidate)
            ]} for candidate in candidates], indent=2))
            return 0
        requests = load_workload(config, args.workload)
        output = args.output or HERE / "runs" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        settings = None
        with ExitStack() as stack:
            if args.policy == "agent" and config["rounds"]:
                if args.demo:
                    from demo import demo_agent
                    settings = stack.enter_context(demo_agent())
                else:
                    settings = agent_settings()
            stack.enter_context(reserve_resources(config, args.demo))
            return run_campaign(config, candidates, requests, output.resolve(), settings, args.demo)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"harness: {exc}\n")


def stop_campaign(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_campaign)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
