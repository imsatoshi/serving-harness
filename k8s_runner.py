#!/usr/bin/env python3
"""Reusable Kubernetes cross-node manifest builder, Pod-Diff reuser, and GPU-hour CostLedger.

Encodes production H100 RDMA conventions:
  - H100 pre-flight guardrail check via `h100_knowledge.validate_h100_candidate`
  - Role-scoped Prefill / Decode / Wide-EP Pod manifest rendering with `SGLANG_HOST_IP`
  - Optional shared persistent JIT cache mounts (`/root/.cache/sglang`, `triton`, `deep_gemm`)
  - Pod-Diff incremental reuse (`diff_pod_plans`) to keep unchanged roles warm across tuning rounds
  - Multi-P feeder-router plan generation for `round_robin` priming of all P replicas
  - GPU-hour & `$/M output tokens` cost ledger (`CostLedger`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field

from h100_knowledge import validate_h100_candidate


@dataclass
class ClusterSpec:
    namespace: str = "infer-tune"
    image: str = "lmsysorg/sglang:v1.0.0"
    model_host_path: str = "/models/target-model"
    model_mount_path: str = "/model"
    jit_cache_host_path: str | None = None
    ib_hca: str = "mlx5_00,mlx5_01,mlx5_02,mlx5_03,mlx5_04,mlx5_05,mlx5_06,mlx5_07"
    socket_ifname: str = "bond0"
    ib_gid_index: str = "3"
    ib_tc: str = "96"
    active_deadline_s: int = 3600


@dataclass
class CostLedger:
    """Tracks GPU-hours broken down by lifecycle phase and estimates $/M output tokens."""
    phase_gpu_seconds: dict[str, float] = field(default_factory=dict)

    def record(self, phase: str, gpus: int, seconds: float):
        if gpus < 0 or seconds < 0:
            raise ValueError("gpus and seconds must be non-negative")
        self.phase_gpu_seconds[phase] = self.phase_gpu_seconds.get(phase, 0.0) + gpus * seconds

    def summary(self, hourly_gpu_usd: float = 3.0, best_goodput_out_tok_s_per_gpu: float | None = None) -> dict:
        by_phase = {k: round(v / 3600.0, 4) for k, v in sorted(self.phase_gpu_seconds.items())}
        total_gpu_h = round(sum(self.phase_gpu_seconds.values()) / 3600.0, 4)
        usd_per_m_out = None
        if best_goodput_out_tok_s_per_gpu and best_goodput_out_tok_s_per_gpu > 0:
            tokens_per_gpu_hour = best_goodput_out_tok_s_per_gpu * 3600.0
            usd_per_m_out = round(hourly_gpu_usd / (tokens_per_gpu_hour / 1e6), 4)
        return {
            "gpu_hours_by_phase": by_phase,
            "gpu_hours_total": total_gpu_h,
            "estimated_experiment_usd": round(total_gpu_h * hourly_gpu_usd, 2),
            "hourly_gpu_usd": hourly_gpu_usd,
            "usd_per_million_output_tokens": usd_per_m_out,
        }


def pod_fingerprint(pod: dict) -> str:
    """Deterministic fingerprint of a Pod's node placement, image, command, env, and resources."""
    spec = pod.get("spec", {})
    containers = spec.get("containers", [])
    key = {
        "nodeName": spec.get("nodeName"),
        "containers": [
            {
                "image": c.get("image"),
                "command": c.get("command"),
                "env": sorted((e["name"], e.get("value")) for e in c.get("env", [])),
                "resources": c.get("resources"),
            }
            for c in containers
        ],
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def diff_pod_plans(current_pods: list[dict], target_pods: list[dict]) -> dict[str, list[str]]:
    """Compute incremental Pod-Diff so unchanged role pods (e.g. warm Decode) stay running across rounds."""
    cur_map = {p["metadata"]["name"]: pod_fingerprint(p) for p in current_pods}
    tgt_map = {p["metadata"]["name"]: pod_fingerprint(p) for p in target_pods}
    keep = sorted(name for name, fp in tgt_map.items() if cur_map.get(name) == fp)
    create_or_replace = sorted(name for name, fp in tgt_map.items() if cur_map.get(name) != fp)
    delete = sorted(name for name in cur_map if name not in tgt_map)
    return {"keep": keep, "create_or_replace": create_or_replace, "delete": delete}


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
    mounts = [
        {"name": "model", "mountPath": cluster.model_mount_path, "readOnly": True},
        {"name": "dshm", "mountPath": "/dev/shm"},
    ]
    volumes = [
        {"name": "model", "hostPath": {"path": cluster.model_host_path, "type": "Directory"}},
        {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "64Gi"}},
    ]
    if cluster.jit_cache_host_path:
        # Persist compiled Triton / DeepGEMM / SGLang kernels across pods to cut cold startup from ~8m to <90s
        mounts.extend([
            {"name": "jit-cache", "mountPath": "/root/.cache/sglang", "subPath": "sglang"},
            {"name": "jit-cache", "mountPath": "/root/.cache/triton", "subPath": "triton"},
            {"name": "jit-cache", "mountPath": "/root/.cache/deep_gemm", "subPath": "deep_gemm"},
        ])
        volumes.append({
            "name": "jit-cache",
            "hostPath": {"path": cluster.jit_cache_host_path, "type": "DirectoryOrCreate"},
        })

    pod = {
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
                "volumeMounts": mounts,
            }],
            "volumes": volumes,
        },
    }
    pod["metadata"]["annotations"] = {"serving-harness/fingerprint": pod_fingerprint(pod)}
    return pod


def build_router_pod(name: str, node: str, port: int, worker_urls: list[str], policy: str,
                     *, campaign: str, arm: str, cluster: ClusterSpec, dp_aware: bool = True) -> dict:
    cmd = ["/opt/sglang/bin/sgl-router", "--model-id", cluster.model_mount_path]
    if policy == "cache_aware":
        cmd += ["--tokenizer-path", f"{cluster.model_mount_path}/tokenizer.json", "--policy", "cache_aware"]
    else:
        cmd += ["--no-tokenizer", "--policy", policy]
    if dp_aware:
        cmd.append("--dp-aware")
    cmd += [
        "--request-timeout-secs", "600", "--shutdown-drain-secs", "0",
        "--host", "0.0.0.0", "--port", str(port), "--worker-urls", *worker_urls,
    ]
    health_script = (
        "import sys,time,urllib.request\n"
        "urls=sys.argv[1:]\n"
        "deadline=time.time()+600\n"
        "while time.time()<deadline:\n"
        "  ok=True\n"
        "  for url in urls:\n"
        "    try:\n"
        "      with urllib.request.urlopen(url.rstrip('/')+'/health',timeout=5) as r:\n"
        "        ok = ok and r.status == 200\n"
        "    except Exception:\n"
        "      ok=False\n"
        "  if ok: sys.exit(0)\n"
        "  time.sleep(2)\n"
        "sys.exit(1)\n"
    )
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": name, "namespace": cluster.namespace,
                     "labels": {"campaign": campaign, "arm": arm}},
        "spec": {
            "restartPolicy": "Never", "hostNetwork": True, "dnsPolicy": "ClusterFirstWithHostNet",
            "nodeName": node, "activeDeadlineSeconds": cluster.active_deadline_s,
            "initContainers": [{
                "name": "wait-for-workers", "image": cluster.image, "imagePullPolicy": "Never",
                "command": ["python3", "-c", health_script, *worker_urls],
                "env": [{"name": "NO_PROXY", "value": "*"}, {"name": "no_proxy", "value": "*"}],
            }],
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
            "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
        ]
    p_flags = [
        "--mamba-ssm-dtype", "bfloat16", "--mamba-full-memory-ratio", "0.45",
        "--chunked-prefill-size", "16384", "--mem-fraction-static", "0.75",
        "--disable-decode-cuda-graph", "--max-running-requests", "64",
        "--disaggregation-mode", "prefill",
    ]
    d_flags = [
        "--mamba-ssm-dtype", "bfloat16", "--mamba-full-memory-ratio", "0.55",
        "--mem-fraction-static", "0.75", "--cuda-graph-max-bs-decode", "128",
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
    feeder_routers, prime_urls = [], []
    if len(p_urls) > 1:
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
        "router_started_after_worker_health": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dry-run render validated K8s PD manifests & priming plan.")
    parser.add_argument("--arm", default="pd2p1d")
    parser.add_argument("--campaign", default="hv5-dryrun")
    parser.add_argument("--prefill", nargs="+", required=True, help="node:ip pairs for Prefill workers")
    parser.add_argument("--decode", nargs="+", required=True, help="node:ip pairs for Decode workers")
    parser.add_argument("--base-port", type=int, default=39300)
    parser.add_argument("--router-policy", choices=("round_robin", "cache_aware"), default="round_robin")
    parser.add_argument("--context-length", type=int, default=67584)
    parser.add_argument("--jit-cache-path", default=None, help="optional shared host/NFS path for JIT cache persistence")
    args = parser.parse_args(argv)
    p_nodes = [tuple(x.split(":", 1)) for x in args.prefill]
    d_nodes = [tuple(x.split(":", 1)) for x in args.decode]
    cluster = ClusterSpec(jit_cache_host_path=args.jit_cache_path)
    plan = render_pd_arm(args.arm, p_nodes, d_nodes, args.base_port,
                         campaign=args.campaign, router_policy=args.router_policy,
                         context_length=args.context_length, cluster=cluster)
    print(json.dumps({
        "arm": plan["arm"], "gpus": plan["gpus"], "url": plan["url"],
        "prime_urls": plan["prime_urls"],
        "worker_pods": [
            {"name": p["metadata"]["name"], "fingerprint": p["metadata"]["annotations"]["serving-harness/fingerprint"]}
            for p in plan["worker_pods"]
        ],
        "feeder_router_pods": [p["metadata"]["name"] for p in plan["feeder_router_pods"]],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
