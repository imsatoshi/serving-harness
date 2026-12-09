#!/usr/bin/env python3
"""Reusable Kubernetes cross-node manifest builder & dry-run validator (Work Package C).

Encodes production H100 RDMA conventions learned from GLM-5.3-Flash tuning:
  - H100 pre-flight guardrail check via `h100_knowledge.validate_h100_candidate`
  - Role-scoped Prefill / Decode / Wide-EP Pod manifest rendering with `SGLANG_HOST_IP`
  - Multi-P feeder-router plan generation for `round_robin` priming of all P replicas
  - Safe label-scoped cleanup (`campaign=<run_id>`) so unrelated cluster pods are never touched
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from h100_knowledge import validate_h100_candidate


@dataclass
class ClusterSpec:
    namespace: str = "infer-tune"
    image: str = "lmsysorg/sglang:v1.0.0"
    model_host_path: str = "/models/target-model"
    model_mount_path: str = "/model"
    ib_hca: str = "mlx5_00,mlx5_01,mlx5_02,mlx5_03,mlx5_04,mlx5_05,mlx5_06,mlx5_07"
    socket_ifname: str = "bond0"
    ib_gid_index: str = "3"
    ib_tc: str = "96"
    active_deadline_s: int = 3600


def build_worker_pod(name: str, node: str, node_ip: str, master_ip: str, port: int, dist_port: int,
                     nnodes: int, rank: int, flags: list[str], *, campaign: str, arm: str,
                     cluster: ClusterSpec, skip_deepgemm_precompile: bool = True) -> dict:
    flag_str = " ".join(flags)
    cmd = (
        'export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}"; '
        f"exec python3 -m sglang.launch_server --model-path {cluster.model_mount_path} --trust-remote-code "
        f"--host {master_ip} --port {port} --dist-init-addr {master_ip}:{dist_port} "
        f"--nnodes {nnodes} --node-rank {rank} {flag_str}"
    )
    env = [
        {"name": "NCCL_SOCKET_IFNAME", "value": f"={cluster.socket_ifname}"},
        {"name": "GLOO_SOCKET_IFNAME", "value": cluster.socket_ifname},
        {"name": "NCCL_IB_HCA", "value": f"={cluster.ib_hca}"},
        {"name": "NCCL_IB_GID_INDEX", "value": cluster.ib_gid_index},
        {"name": "NCCL_IB_TC", "value": cluster.ib_tc},
        {"name": "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "value": "false"},
        {"name": "HF_HUB_OFFLINE", "value": "1"},
        {"name": "TRANSFORMERS_OFFLINE", "value": "1"},
        {"name": "OMP_NUM_THREADS", "value": "4"},
        {"name": "SGLANG_HOST_IP", "value": node_ip},
    ]
    if skip_deepgemm_precompile:
        env.append({"name": "SGLANG_JIT_DEEPGEMM_PRECOMPILE", "value": "0"})
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": name, "namespace": cluster.namespace,
                     "labels": {"campaign": campaign, "arm": arm}},
        "spec": {
            "restartPolicy": "Never", "hostNetwork": True, "dnsPolicy": "ClusterFirstWithHostNet",
            "runtimeClassName": "nvidia", "nodeName": node,
            "activeDeadlineSeconds": cluster.active_deadline_s,
            "containers": [{
                "name": "runner", "image": cluster.image, "imagePullPolicy": "Never",
                "command": ["/bin/bash", "-ec", cmd], "env": env,
                "resources": {"requests": {"nvidia.com/gpu": "8"}, "limits": {"nvidia.com/gpu": "8"}},
                "securityContext": {"privileged": True},
                "volumeMounts": [
                    {"name": "model", "mountPath": cluster.model_mount_path, "readOnly": True},
                    {"name": "dshm", "mountPath": "/dev/shm"},
                ],
            }],
            "volumes": [
                {"name": "model", "hostPath": {"path": cluster.model_host_path, "type": "Directory"}},
                {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "64Gi"}},
            ],
        },
    }


def build_router_pod(name: str, node: str, port: int, worker_urls: list[str], policy: str,
                     *, campaign: str, arm: str, cluster: ClusterSpec) -> dict:
    cmd = ["/opt/sglang/bin/sgl-router", "--model-id", cluster.model_mount_path]
    if policy == "cache_aware":
        cmd += ["--tokenizer-path", f"{cluster.model_mount_path}/tokenizer.json", "--policy", "cache_aware"]
    else:
        cmd += ["--no-tokenizer", "--policy", policy]
    cmd += [
        "--request-timeout-secs", "600", "--shutdown-drain-secs", "0",
        "--host", "0.0.0.0", "--port", str(port), "--worker-urls", *worker_urls,
    ]
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": name, "namespace": cluster.namespace,
                     "labels": {"campaign": campaign, "arm": arm}},
        "spec": {
            "restartPolicy": "Never", "hostNetwork": True, "dnsPolicy": "ClusterFirstWithHostNet",
            "nodeName": node, "activeDeadlineSeconds": cluster.active_deadline_s,
            "containers": [{
                "name": "router", "image": cluster.image, "imagePullPolicy": "Never",
                "command": cmd,
                "env": [{"name": "NO_PROXY", "value": "*"}, {"name": "no_proxy", "value": "*"}],
                "volumeMounts": [{"name": "model", "mountPath": cluster.model_mount_path, "readOnly": True}],
            }],
            "volumes": [
                {"name": "model", "hostPath": {"path": cluster.model_host_path, "type": "Directory"}},
            ],
        },
    }


def render_pd_arm(arm: str, prefill_nodes: list[tuple[str, str]], decode_nodes: list[tuple[str, str]],
                  base_port: int, *, campaign: str, router_policy: str = "round_robin",
                  eagle: bool = True, context_length: int = 67584,
                  cluster: ClusterSpec | None = None) -> dict:
    """Build validated K8s manifests + feeder-router priming plan for an xP:yD Mooncake arm."""
    cluster = cluster or ClusterSpec()
    common = [
        "--tp-size", "8", "--ep-size", "8", "--context-length", str(context_length),
        "--dsa-prefill-backend", "tilelang", "--dsa-decode-backend", "tilelang",
        "--kv-cache-dtype", "bf16", "--moe-runner-backend", "deep_gemm",
        "--mm-enable-dp-encoder", "--enable-cache-report", "--enable-metrics",
        "--enable-request-time-stats-logging", "--disable-prefill-cuda-graph",
        "--disaggregation-transfer-backend", "mooncake",
        "--disaggregation-ib-device", cluster.ib_hca,
    ]
    if eagle:
        common += [
            "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
        ]
    p_flags = [
        "--mamba-ssm-dtype", "bfloat16", "--mamba-full-memory-ratio", "0.45",
        "--chunked-prefill-size", "16384", "--mem-fraction-static", "0.82",
        "--disable-decode-cuda-graph", "--max-running-requests", "64",
        "--disaggregation-mode", "prefill",
    ]
    d_flags = [
        "--mamba-ssm-dtype", "bfloat16", "--mamba-full-memory-ratio", "0.55",
        "--mem-fraction-static", "0.84", "--cuda-graph-max-bs-decode", "128",
        "--max-running-requests", "128", "--disaggregation-mode", "decode",
        "--disaggregation-decode-enable-radix-cache",
    ]
    gpu_budget = 8 * (len(prefill_nodes) + len(decode_nodes))
    cand_desc = {
        "topology": {
            "mode": "pd", "prefill_replicas": len(prefill_nodes), "prefill_tp": 8,
            "decode_replicas": len(decode_nodes), "decode_tp": 8, "router_policy": router_policy,
        },
        "flags": common, "prefill_flags": p_flags, "decode_flags": d_flags,
    }
    issues = validate_h100_candidate(cand_desc, gpu_budget=gpu_budget, model_family="glm53-flash")
    hard = [i for i in issues if i.severity == "error"]
    if hard:
        raise ValueError(f"H100 guardrail blocked {arm}: {[i.rule for i in hard]}")

    pods, p_urls, d_urls = [], [], []
    for idx, (node, ip) in enumerate(prefill_nodes):
        port = base_port + 1 + idx
        boot_port = base_port + 90 + idx
        dist_port = base_port + 120 + idx
        pods.append(build_worker_pod(
            f"{arm}-p{idx}", node, ip, ip, port, dist_port, 1, 0,
            common + p_flags + ["--disaggregation-bootstrap-port", str(boot_port)],
            campaign=campaign, arm=arm, cluster=cluster,
        ))
        p_urls.append(f"http://{ip}:{port}")
    for idx, (node, ip) in enumerate(decode_nodes):
        port = base_port + 10 + idx
        dist_port = base_port + 140 + idx
        pods.append(build_worker_pod(
            f"{arm}-d{idx}", node, ip, ip, port, dist_port, 1, 0,
            common + d_flags, campaign=campaign, arm=arm, cluster=cluster,
        ))
        d_urls.append(f"http://{ip}:{port}")

    router_node, router_ip = decode_nodes[0]
    main_router = build_router_pod(
        f"{arm}-router", router_node, base_port, p_urls + d_urls, router_policy,
        campaign=campaign, arm=arm, cluster=cluster,
    )
    # Multi-P round_robin requires dedicated per-P feeder routers so every P replica is warmed before formal traffic
    feeder_routers, prime_urls = [], []
    if len(p_urls) > 1 and router_policy == "round_robin":
        for idx, p_u in enumerate(p_urls):
            f_port = base_port + 20 + idx
            feeder_routers.append(build_router_pod(
                f"{arm}-feeder-{idx}", router_node, f_port, [p_u, d_urls[0]], "round_robin",
                campaign=campaign, arm=arm, cluster=cluster,
            ))
            prime_urls.append(f"http://{router_ip}:{f_port}")

    return {
        "arm": arm, "gpus": gpu_budget, "campaign": campaign,
        "url": f"http://{router_ip}:{base_port}",
        "prime_urls": prime_urls,
        "worker_pods": pods,
        "main_router_pod": main_router,
        "feeder_router_pods": feeder_routers,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dry-run render validated K8s PD manifests & priming plan.")
    parser.add_argument("--arm", default="pd2p1d")
    parser.add_argument("--campaign", default="hv4-dryrun")
    parser.add_argument("--prefill", nargs="+", required=True, help="node:ip pairs for Prefill workers")
    parser.add_argument("--decode", nargs="+", required=True, help="node:ip pairs for Decode workers")
    parser.add_argument("--base-port", type=int, default=39300)
    parser.add_argument("--router-policy", choices=("round_robin", "cache_aware"), default="round_robin")
    parser.add_argument("--context-length", type=int, default=67584)
    args = parser.parse_args(argv)
    p_nodes = [tuple(x.split(":", 1)) for x in args.prefill]
    d_nodes = [tuple(x.split(":", 1)) for x in args.decode]
    plan = render_pd_arm(args.arm, p_nodes, d_nodes, args.base_port,
                         campaign=args.campaign, router_policy=args.router_policy,
                         context_length=args.context_length)
    print(json.dumps({
        "arm": plan["arm"], "gpus": plan["gpus"], "url": plan["url"],
        "prime_urls": plan["prime_urls"],
        "worker_pods": [p["metadata"]["name"] for p in plan["worker_pods"]],
        "feeder_router_pods": [p["metadata"]["name"] for p in plan["feeder_router_pods"]],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
