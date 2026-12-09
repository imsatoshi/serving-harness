"""Render and own single-host engine and router processes (with role-scoped PD, multi-replica, and Wide-EP)."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path

from benchmark import LOCAL_HTTP

HOST = "127.0.0.1"


@dataclass
class Service:
    name: str
    port: int
    argv: list
    readiness: str = "/health"
    env: dict = field(default_factory=dict)


def _expand_roles(topology, gpu_ids):
    """Expand topology into `(roles_list, needs_router, router_policy, extra_role_flags)`.

    Supports:
      - Legacy `"aggregated"`: single TP group across all `gpu_ids`
      - Legacy `{"prefill": p, "decode": d}`: TP1 workers per GPU
      - Structured `{"mode": "replicated_agg", "replicas": r, "tp": tp, "router_policy": ...}`
      - Structured `{"mode": "pd", "prefill_replicas": pr, "prefill_tp": ptp,
                     "decode_replicas": dr, "decode_tp": dtp, "router_policy": ...}`
      - Structured `{"mode": "wide_ep", "tp": tp, "dp": dp, "ep": ep}`
    """
    if topology == "aggregated":
        return [("aggregated", list(gpu_ids))], False, None, {}

    if isinstance(topology, dict) and "mode" not in topology:
        p = topology["prefill"]
        roles = [("prefill", [gpu]) for gpu in gpu_ids[:p]]
        roles += [("decode", [gpu]) for gpu in gpu_ids[p:]]
        return roles, True, topology.get("router_policy", "round_robin"), {}

    mode = topology["mode"]
    router_policy = topology.get("router_policy", "round_robin")
    if mode == "replicated_agg":
        replicas = topology["replicas"]
        tp = topology.get("tp", len(gpu_ids) // replicas)
        if replicas * tp != len(gpu_ids):
            raise ValueError(f"replicated_agg replicas*tp ({replicas}*{tp}) != gpu count ({len(gpu_ids)})")
        roles = [("aggregated", list(gpu_ids[i * tp:(i + 1) * tp])) for i in range(replicas)]
        return roles, replicas > 1, router_policy, {}

    if mode == "pd":
        pr, ptp = topology["prefill_replicas"], topology.get("prefill_tp", 1)
        dr, dtp = topology["decode_replicas"], topology.get("decode_tp", 1)
        if pr * ptp + dr * dtp != len(gpu_ids):
            raise ValueError("PD role GPU allocation does not match total GPU budget")
        roles = []
        cursor = 0
        for _ in range(pr):
            roles.append(("prefill", list(gpu_ids[cursor:cursor + ptp])))
            cursor += ptp
        for _ in range(dr):
            roles.append(("decode", list(gpu_ids[cursor:cursor + dtp])))
            cursor += dtp
        return roles, True, router_policy, {}

    if mode == "wide_ep":
        dp = topology.get("attn_dp", topology.get("dp", len(gpu_ids)))
        ep = topology.get("ep", len(gpu_ids))
        extra = {"aggregated": [
            "--ep-size", str(ep),
            "--attn-dp-size", str(dp),
            "--moe-a2a-backend", topology.get("a2a_backend", "deepep"),
            "--moe-dense-tp-size", "1",
            "--enable-dp-lm-head",
        ]}
        return [("aggregated", list(gpu_ids))], False, None, extra

    raise ValueError(f"unsupported topology mode: {mode}")


def services(config, candidate):
    engine = candidate["engine"]
    engine_config = config["engines"][engine]
    gpu_ids = config.get("resolved_gpus", config["gpus"])
    ports = config["base_port"]
    topology = candidate["topology"]
    roles, needs_router, router_policy, extra_role_flags = _expand_roles(topology, gpu_ids)
    enable_prefix_cache = bool(config.get("enable_prefix_cache", False))

    result = []
    role_ports = {"prefill": [], "decode": [], "aggregated": []}
    for index, (role, devices) in enumerate(roles):
        port = ports + index
        env = {"CUDA_VISIBLE_DEVICES": ",".join(devices)}
        common = ["--served-model-name", "harness-model", "--host", HOST, "--port", str(port),
                  "--dtype", config["dtype"]]
        if engine == "sglang":
            env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] = "false"
            args = ["--model-path", config["model"], "--tp-size", str(len(devices)),
                    "--context-length", str(config["context_length"])]
            if not enable_prefix_cache:
                args.append("--disable-radix-cache")
            if role != "aggregated":
                args += ["--disaggregation-mode", role, "--disaggregation-transfer-backend",
                         engine_config["transfer_backend"]]
                if role == "prefill":
                    args += ["--disaggregation-bootstrap-port", str(ports + 2 * len(gpu_ids) + index)]
        else:
            args = [config["model"], "--tensor-parallel-size", str(len(devices)),
                    "--max-model-len", str(config["context_length"])]
            if not enable_prefix_cache:
                args.append("--no-enable-prefix-caching")
            if role != "aggregated":
                env.update(VLLM_NIXL_SIDE_CHANNEL_HOST=HOST,
                           VLLM_NIXL_SIDE_CHANNEL_PORT=str(ports + 2 * len(gpu_ids) + index),
                           UCX_NET_DEVICES="all")
                connector = {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
                    "kv_load_failure_policy": "fail",
                }
                args += ["--kv-transfer-config", json.dumps(connector, separators=(",", ":"))]
        role_ports[role].append(port)
        # Role-scoped flags allow tuning P and D independently (e.g., P chunk size vs D batch limit)
        role_flags = list(extra_role_flags.get(role, []))
        role_flags += list(candidate.get(f"{role}_flags", []))
        argv = engine_config["command"] + args + common
        argv += engine_config.get("base_flags", []) + candidate.get("flags", []) + role_flags
        result.append(Service(f"{role}-{index}", port, argv, env=env))

    if not needs_router:
        return result

    port = ports + len(gpu_ids)
    listen = ["--host", HOST, "--port", str(port)]
    router_extra = list(candidate.get("router_flags", []))
    if engine == "sglang":
        args = listen + ["--model-id", "harness-model"]
        # SGLang sgl-router 0.1.0 requires a file-level tokenizer path (e.g. tokenizer.json) for cache_aware routing.
        if router_policy == "cache_aware":
            tok_path = config.get("tokenizer_path")
            if not tok_path:
                tok_path = str(Path(config["model"]) / "tokenizer.json")
            args += ["--tokenizer-path", tok_path, "--policy", "cache_aware",
                     "--request-timeout-secs", str(config.get("router_timeout_s", 600))]
        else:
            args += ["--no-tokenizer"]
            if router_policy:
                args += ["--policy", router_policy]
        args += router_extra + ["--worker-urls"]
        args += [f"http://{HOST}:{worker.port}" for worker in result]
        result.append(Service("router", port, engine_config["router"] + args, "/readiness"))
    else:
        args = listen
        for role, flag in (("prefill", "prefiller"), ("decode", "decoder")):
            args += [f"--{flag}-hosts", *([HOST] * len(role_ports[role])),
                     f"--{flag}-ports", *map(str, role_ports[role])]
        args += router_extra
        result.append(Service("router", port, engine_config["router"] + args, "/healthcheck"))
    return result


def check_ports(plan):
    for service in plan:
        ports = [service.port]
        if "VLLM_NIXL_SIDE_CHANNEL_PORT" in service.env:
            ports.append(int(service.env["VLLM_NIXL_SIDE_CHANNEL_PORT"]))
        if "--disaggregation-bootstrap-port" in service.argv:
            ports.append(int(service.argv[service.argv.index("--disaggregation-bootstrap-port") + 1]))
        for port in ports:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((HOST, port))


def wait_ready(services_and_processes, deadline):
    while True:
        ready = True
        for service, process in services_and_processes:
            if process.poll() is not None:
                raise RuntimeError(f"{service.name} exited with status {process.returncode}")
            try:
                url = f"http://{HOST}:{service.port}{service.readiness}"
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("service readiness timed out")
                with LOCAL_HTTP.open(url, timeout=min(2, remaining)) as response:
                    ready &= response.status == 200
            except (OSError, HTTPException):
                ready = False
        if ready:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("service readiness timed out")
        time.sleep(0.15)


def signal_group(process, signum):
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


@contextmanager
def finish_before_interrupt():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    pending = []
    previous = {sig: signal.signal(sig, lambda signum, _: pending.append(signum))
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if pending:
            raise KeyboardInterrupt


@contextmanager
def deployment(plan, output, timeout, demo_profile=None):
    check_ports(plan)
    active = []
    deadline = time.monotonic() + timeout
    try:
        for service in plan:
            if service.name == "router":
                wait_ready(active, deadline)
            env = os.environ.copy()
            env.pop("HARNESS_AGENT_KEY", None)
            env.update(service.env)
            argv = service.argv
            if demo_profile is not None:
                argv = [sys.executable, str(Path(__file__).with_name("demo.py")),
                        "server", str(service.port), str(demo_profile)]
            with finish_before_interrupt():
                with (output / f"{service.name}.log").open("wb") as log:
                    process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                               stdin=subprocess.DEVNULL, start_new_session=True)
                active.append((service, process))
        wait_ready(active, deadline)
        yield f"http://{HOST}:{plan[-1].port}"
        for service, process in active:
            if process.poll() is not None:
                raise RuntimeError(f"{service.name} exited during measurement")
    finally:
        with finish_before_interrupt():
            running = [process for _, process in active]
            for process in reversed(running):
                signal_group(process, signal.SIGTERM)
            grace = time.monotonic() + 3
            for process in reversed(running):
                try:
                    process.wait(timeout=max(0, grace - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass
            for process in reversed(running):
                signal_group(process, signal.SIGKILL)
                process.wait()
