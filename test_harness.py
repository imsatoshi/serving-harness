import json
import signal
import tempfile
import time
import unittest
from contextlib import nullcontext
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

from benchmark import completions, score
from cache_search import (
    CUSTOMER_SLO,
    INPUT_TOKENS,
    PRESETS,
    Workload,
    aggregate_rounds,
    aligned_prefix_tokens,
    client_cpu_usage,
    collect_pd_telemetry,
    diagnose_bottleneck,
    direct_cache_ranks,
    generate,
    measure_open_loop_uniform,
    normalize_customer_rows,
    parse_pd_telemetry,
    prime_and_probe,
    qps_by_level,
    summarize,
    ttft_bucket_p90,
    ttft_sustained_rise,
)
from harness import HERE, best_trial, candidate_space, choose, load_json, reserve_resources, resolve_gpu_ids
from h100_knowledge import recommend_h100_candidates, validate_h100_candidate
from k8s_runner import ClusterSpec, CostLedger, diff_pod_plans, render_pd_arm
from launch import finish_before_interrupt, services
from lineage import LineageStore, adaptive_trial_plan
from search_policy import adaptive_single_seed_levels, propose_next_mutation, replay_comparison
from verify_gate import VerifyThresholds, build_verification_probes, capture_golden, run_verify_gate


class HarnessTests(unittest.TestCase):
    def test_cache_search_verifies_measured_hits_and_strict_ttft(self):
        workload = Workload(seed=21, prefix_tokens=59_136, hot_prefixes=2)
        first, second = workload.request(0), workload.request(0)
        self.assertEqual(len(first), INPUT_TOKENS)
        self.assertEqual(first[:59_136], second[:59_136])
        self.assertNotEqual(first[59_136], second[59_136])
        row = {"prompt_tokens": INPUT_TOKENS, "cached_tokens": 59_136,
               "output_tokens": 1_024, "ttft_ms": 2999.9, "tpot_ms": 10}
        metrics = summarize([row], 1, 1)
        self.assertTrue(metrics["eligible"])
        self.assertEqual(metrics["goodput_output_tok_s_per_gpu"], 128)
        self.assertFalse(summarize([dict(row, cached_tokens=58_880)], 1, 1)["eligible"])
        self.assertFalse(summarize([dict(row, ttft_ms=3000)], 1, 1)["eligible"])
        mixed = summarize([row, dict(row, cached_tokens=58_880), dict(row, cached_tokens=59_392)], 1, 3)
        self.assertGreaterEqual(mixed["cache_hit_ratio"], 0.90)
        self.assertFalse(mixed["eligible"])
        self.assertEqual(mixed["joint_compliant"], 2)

    def test_required_speculation_uses_reported_acceptance(self):
        row = {"prompt_tokens": INPUT_TOKENS, "cached_tokens": 59_136,
               "output_tokens": 1_024, "ttft_ms": 1300, "tpot_ms": 10}
        measured = dict(row, spec_accept_length=3.1, spec_accept_rate=0.7)
        mixed = summarize([measured, row], 2, 2, require_speculation=True)
        self.assertEqual(mixed["spec_measured"], 1)
        self.assertEqual(mixed["goodput_output_tok_s_per_gpu"], 64)
        self.assertFalse(mixed["eligible"])
        self.assertTrue(summarize([measured], 2, 1, require_speculation=True)["eligible"])

    def test_priming_populates_each_cache_before_routed_probe(self):
        workload = Workload(seed=31, prefix_tokens=59_136, hot_prefixes=1)
        a, b, router = "http://worker-a", "http://worker-b", "http://router"
        with patch("cache_search.generate", return_value={"cached_tokens": 59_136}) as generate_sample:
            with patch("cache_search.emit"):
                self.assertTrue(prime_and_probe(router, [a, b], workload, 59_136, 1))
        calls = [call.args for call in generate_sample.call_args_list]
        self.assertCountEqual([args[0] for args in calls[:2]], [a, b])
        self.assertCountEqual([args[0] for args in calls[2:4]], [a, b])
        self.assertEqual(calls[4][0], router)
        self.assertEqual(calls[2][1], calls[3][1])
        self.assertEqual(calls[3][1][:-1], calls[4][1][:59_136])
        self.assertNotEqual(calls[3][1][-1], calls[4][1][59_136])

    def test_wide_expert_priming_checks_each_rank_without_changing_workload(self):
        worker, router = "http://worker", "http://router"
        wide, normal = (Workload(seed=31, prefix_tokens=59_136, hot_prefixes=2) for _ in range(2))
        hot = {"cached_tokens": 59_136, "spec_accept_length": 3, "spec_accept_rate": .8}
        with patch("cache_search.emit"), patch("cache_search.generate", return_value=hot) as sample:
            self.assertTrue(prime_and_probe(router, [worker], normal, 59_136, 1, True))
            sample.reset_mock()
            self.assertTrue(prime_and_probe(router, [worker], wide, 59_136, 1, True,
                                            ranks_by_url={worker: [0, 1, 2]}))
            for start in range(0, len(sample.call_args_list), 3):
                calls = sample.call_args_list[start:start + 3]
                self.assertCountEqual([call.kwargs["routed_dp_rank"] for call in calls], [0, 1, 2])
                self.assertTrue(all(call.args[:3] == calls[0].args[:3] for call in calls))
            self.assertEqual(sample.call_count, 15)
            self.assertEqual(normal.request(0), wide.request(0))

            def miss_on_one_rank(url, ids, output, timeout, *, routed_dp_rank):
                return dict(hot, cached_tokens=0) if output == 32 and routed_dp_rank == 1 else hot

            sample.side_effect = miss_on_one_rank
            self.assertFalse(prime_and_probe(router, [worker], wide, 59_136, 1, True,
                                             ranks_by_url={worker: [0, 1, 2]}))

    def test_cache_rank_discovery_uses_scheduler_membership(self):
        with patch("cache_search.LOCAL_HTTP.open") as open_url, patch("cache_search.json.load") as load_json:
            load_json.return_value = {"internal_states": [{}, {}, {}]}
            self.assertEqual(direct_cache_ranks("http://worker/", 1), [0, 1, 2])
            open_url.assert_called_once_with("http://worker/server_info", timeout=1)
            load_json.return_value = {"internal_states": [{}]}
            self.assertEqual(direct_cache_ranks("http://worker", 1), [None])
            load_json.return_value = {"internal_states": []}
            with self.assertRaisesRegex(ValueError, "scheduler states"):
                direct_cache_ranks("http://worker", 1)

    def test_cache_search_requires_valid_server_token_counts(self):
        class Response(list):
            status = 200

        def request(cached, **routing):
            meta = {"prompt_tokens": 3, "cached_tokens": cached, "completion_tokens": 1}
            lines = [b"data: " + json.dumps({"meta_info": meta}).encode(), b"data: [DONE]"]
            with patch("cache_search.stream_response", return_value=nullcontext(Response(lines))) as stream:
                row = generate("http://localhost", [1, 2, 3], 1, 1, **routing)
                self.assertEqual(stream.call_args.kwargs["route"], "/generate")
                self.assertEqual({key: stream.call_args.args[1][key] for key in routing}, routing)
                return row

        self.assertEqual(request(2)["cached_tokens"], 2)
        self.assertEqual(request(2, routed_dp_rank=0)["cached_tokens"], 2)
        self.assertEqual(request(4)["error"], "invalid_cache_metrics")
        self.assertEqual(request(None)["error"], "invalid_cache_metrics")

    def test_goodput_counts_requests_meeting_both_thresholds(self):
        rows = [
            {"ttft_ms": 100, "tpot_ms": 20, "output_tokens": 8},
            {"ttft_ms": 101, "tpot_ms": 1, "output_tokens": 8},
            {"ttft_ms": 10, "tpot_ms": 21, "output_tokens": 8},
            {"error": "incomplete_stream"},
        ]
        slo = {"ttft_ms": 100, "tpot_ms": 20, "min_success_rate": 0.75}
        metrics = score(rows, 2.0, slo)
        self.assertEqual(metrics["goodput_rps"], 0.5)
        self.assertEqual(metrics["success_rate"], 0.75)
        self.assertTrue(metrics["eligible"])
        slo["min_success_rate"] = 0.8
        fast_but_unreliable = {"status": "ok", "metrics": score(rows, 0.1, slo)}
        eligible = {"status": "ok", "metrics": metrics}
        self.assertIs(best_trial([fast_but_unreliable, eligible]), eligible)

    def test_stream_requires_done_and_requested_output_count(self):
        request = {"prompt": "test", "max_tokens": 2}
        event = {"choices": [{"text": "first", "finish_reason": "length"}], "usage": {
            "completion_tokens": 2, "prompt_tokens": 1,
        }}
        class Response(list):
            status = 200

        def read(lines):
            with patch("benchmark.time.monotonic", side_effect=[10.0, 10.1, 10.2]):
                with patch("benchmark.stream_response", return_value=nullcontext(Response(lines))):
                    return completions("http://localhost", "m", request, 10.0, 1.0)

        self.assertEqual(read([b"data: " + json.dumps(event).encode()]), {"error": "incomplete_stream"})
        event["usage"]["completion_tokens"] = 1
        lines = [b"data: " + json.dumps(event).encode(), b"data: [DONE]"]
        self.assertEqual(read(lines)["error"], "output_length_mismatch")
        event["usage"]["completion_tokens"] = 2
        lines[0] = b"data: " + json.dumps(event).encode()
        self.assertEqual(read(lines), {"error": "unobservable_tpot"})

    def test_request_deadline_covers_headers_and_body(self):
        class DelayedStream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                time.sleep(0.08)
                self.send_response(200)
                self.end_headers()
                time.sleep(0.50)

        with ThreadingHTTPServer(("127.0.0.1", 0), DelayedStream) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                start = time.monotonic()
                result = completions(f"http://127.0.0.1:{server.server_port}", "m",
                                     {"prompt": "test", "max_tokens": 2}, start, 0.15)
                elapsed = time.monotonic() - start
                self.assertEqual(result, {"error": "request_timeout"})
                self.assertLess(elapsed, 0.22)
            finally:
                server.shutdown()
                thread.join()

    def test_pd_uses_the_same_devices_as_aggregated(self):
        config = load_json(HERE / "campaign.json")
        candidates = candidate_space(config)
        for candidate in candidates:
            plan = services(config, candidate)
            used = [gpu for service in plan for gpu in
                    service.env.get("CUDA_VISIBLE_DEVICES", "").split(",") if gpu]
            self.assertEqual(used, config["gpus"])
            self.assertEqual(len({service.port for service in plan}), len(plan))
            if candidate["topology"] != "aggregated":
                self.assertEqual(plan[-1].name, "router")
                self.assertEqual(sum(s.name.startswith("prefill") for s in plan),
                                 candidate["topology"]["prefill"])

    def test_invalid_agent_choice_cannot_supply_a_command(self):
        config = load_json(HERE / "campaign.json")
        remaining = candidate_space(config)[:2]
        response = {"choices": [{"message": {"content": '{"candidate_id":"unlisted","reason":"x"}'}}]}
        with patch("harness.urllib.request.urlopen") as opener:
            opener.return_value.__enter__.return_value = SimpleNamespace(
                read=lambda _: json.dumps(response).encode(),
            )
            chosen, decision = choose(remaining, [], config, ("http://localhost/v1", "agent", None))
        self.assertIs(chosen, remaining[0])
        self.assertEqual(decision["policy"], "sweep_fallback")

    def test_truncated_agent_response_falls_back(self):
        config = load_json(HERE / "campaign.json")
        remaining = candidate_space(config)[:2]
        with patch("harness.urllib.request.urlopen") as opener:
            opener.return_value.__enter__.return_value.read.side_effect = IncompleteRead(b"{}")
            _, decision = choose(remaining, [], config, ("http://localhost/v1", "agent", None))
        self.assertEqual(decision, {"policy": "sweep_fallback", "agent_error": "IncompleteRead"})

    def test_child_devices_stay_in_inherited_allocation(self):
        self.assertEqual(resolve_gpu_ids(["0", "2"], "4,GPU-abc,6,7"), ["4", "6"])
        with self.assertRaisesRegex(ValueError, "exceeds inherited"):
            resolve_gpu_ids(["3"], "4,5")

    def test_two_campaigns_cannot_reserve_same_port(self):
        config = load_json(HERE / "campaign.json")
        config["base_port"] = 28880
        with reserve_resources(config, demo=True):
            with self.assertRaisesRegex(ValueError, "port-28880"):
                with reserve_resources(config, demo=True):
                    self.fail("second campaign acquired the same ports")

    def test_teardown_finishes_before_handling_interrupt(self):
        finished = False
        with self.assertRaises(KeyboardInterrupt):
            with finish_before_interrupt():
                signal.raise_signal(signal.SIGTERM)
                finished = True
        self.assertTrue(finished)

    def test_stateless_workload_is_order_and_warmup_invariant(self):
        w_seq = Workload(seed=697111, prefix_tokens=256, hot_prefixes=4, input_tokens=300, run_id="r1")
        for c in (10, 12, 13):
            _ = [w_seq.request_with_id("warmup", c, i) for i in range(3 * c)]
            _ = [w_seq.request_with_id("formal", c, i) for i in range(4 * c)]
        rid_seq, ids_seq = w_seq.request_with_id("formal", 14, 0)

        w_direct = Workload(seed=697111, prefix_tokens=256, hot_prefixes=4, input_tokens=300, run_id="r1")
        _ = [w_direct.request_with_id("warmup", 14, i) for i in range(1 * 14)]
        rid_dir, ids_dir = w_direct.request_with_id("formal", 14, 0)

        self.assertEqual(rid_seq, rid_dir)
        self.assertEqual(ids_seq, ids_dir)
        self.assertEqual(w_seq.prompt_set_hash(14, 8), w_direct.prompt_set_hash(14, 8))

        w_other = Workload(seed=697112, prefix_tokens=256, hot_prefixes=4, input_tokens=300, run_id="r1")
        _, ids_other = w_other.request_with_id("formal", 14, 0)
        self.assertNotEqual(ids_seq[:256], ids_other[:256])
        self.assertNotEqual(ids_seq[256:], ids_other[256:])

        # 128K preset alignment check
        self.assertEqual(PRESETS["128k-1k"]["input_tokens"], 131_072)
        self.assertEqual(PRESETS["128k-1k"]["prefix_tokens"], 118_016)
        self.assertEqual(aligned_prefix_tokens(131_072, 0.90), 118_016)
        self.assertEqual(aligned_prefix_tokens(65_536, 0.90), 59_136)

    def test_tpot_slo_steady_state_and_bottleneck_diagnosis(self):
        rows = [
            {"prompt_tokens": 131_072, "cached_tokens": 118_272, "output_tokens": 1_024,
             "ttft_ms": 2100, "tpot_ms": 12.5, "started_rel_s": i * 0.2, "finished_rel_s": 10.0 + i * 0.5,
             "queue_time": 0.4, "prefill_latency": 1.6}
            for i in range(8)
        ]
        m_no_tpot = summarize(rows, 15.0, 4, gpus=16, input_tokens=131_072)
        self.assertTrue(m_no_tpot["eligible"])
        self.assertAlmostEqual(m_no_tpot["interactivity_tok_s_per_user"], 80.0)
        self.assertIsNotNone(m_no_tpot["steady_state_goodput_output_tok_s_per_gpu"])
        self.assertEqual(m_no_tpot["bottleneck"]["primary"], "healthy")

        m_strict_tpot = summarize(
            rows, 15.0, 4, gpus=16, input_tokens=131_072,
            slo={"ttft_ms": 3000, "strict_ttft": True, "tpot_ms": 10.0, "min_success_rate": 1},
        )
        self.assertFalse(m_strict_tpot["eligible"])
        self.assertEqual(m_strict_tpot["bottleneck"]["primary"], "decode_tpot")

    def test_role_scoped_pd_and_replicated_topology_rendering(self):
        config = load_json(HERE / "campaign.json")
        config["gpus"] = [str(i) for i in range(16)]
        config["enable_prefix_cache"] = True
        pd_cand = {
            "id": "sglang/1P1D-tp8/tuned",
            "engine": "sglang",
            "topology": {
                "mode": "pd", "prefill_replicas": 1, "prefill_tp": 8,
                "decode_replicas": 1, "decode_tp": 8, "router_policy": "cache_aware",
            },
            "flags": [],
            "prefill_flags": ["--chunked-prefill-size", "32768"],
            "decode_flags": ["--max-running-requests", "128"],
        }
        plan = services(config, pd_cand)
        self.assertEqual(len(plan), 3)
        self.assertEqual(plan[0].env["CUDA_VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7")
        self.assertIn("--chunked-prefill-size", plan[0].argv)
        self.assertNotIn("--max-running-requests", plan[0].argv)
        self.assertEqual(plan[1].env["CUDA_VISIBLE_DEVICES"], "8,9,10,11,12,13,14,15")
        self.assertIn("--max-running-requests", plan[1].argv)
        self.assertNotIn("--chunked-prefill-size", plan[1].argv)
        self.assertNotIn("--disable-radix-cache", plan[0].argv)
        self.assertIn("cache_aware", plan[2].argv)
        self.assertIn("--tokenizer-path", plan[2].argv)
        tok_idx = plan[2].argv.index("--tokenizer-path")
        self.assertTrue(plan[2].argv[tok_idx + 1].endswith("tokenizer.json"))
        self.assertNotIn("--no-tokenizer", plan[2].argv)

        wide_cand = {
            "id": "sglang/wide-ep16/default",
            "engine": "sglang",
            "topology": {"mode": "wide_ep", "dp": 16, "ep": 16},
            "flags": [],
        }
        wide_plan = services(config, wide_cand)
        self.assertEqual(len(wide_plan), 1)
        self.assertIn("--attn-dp-size", wide_plan[0].argv)
        self.assertIn("--ep-size", wide_plan[0].argv)

    def test_adaptive_search_survives_low_concurrency_spike(self):
        # Simulated curve with a transient spike at C10 (like real PD seed 697111) and boundary at C15
        levels = [10, 12, 13, 14, 15, 16, 17, 18, 20, 24, 32, 40]
        evaluated = []

        def fake_eval(c):
            evaluated.append(c)
            eligible = (12 <= c <= 15)
            return {"eligible": eligible, "goodput_output_tok_s_per_gpu": 100.0 + c if eligible else 50.0}

        self.assertTrue(adaptive_single_seed_levels(levels, fake_eval))
        self.assertIn(15, evaluated)
        self.assertLess(len(evaluated), len(levels))

    def test_adaptive_search_reprobes_cold_jit_non_monotonic_spike(self):
        # Simulates real H100 pd1p1d C=12 cold JIT spike (16.5s TTFT) while C=20 has 5.2s TTFT.
        levels = [8, 12, 14, 16, 18, 20, 24, 32, 48]
        calls = {}

        def fake_eval(c):
            calls[c] = calls.get(c, 0) + 1
            if c == 12 and calls[c] == 1:
                return {"eligible": False, "p95_ttft_ms": 16500.0, "goodput_output_tok_s_per_gpu": 64.0}
            if c <= 16:
                return {"eligible": True, "p95_ttft_ms": 2200.0 + c * 40, "goodput_output_tok_s_per_gpu": 110.0 + c * 2}
            return {"eligible": False, "p95_ttft_ms": 4000.0 + c * 150, "goodput_output_tok_s_per_gpu": 100.0}

        self.assertTrue(adaptive_single_seed_levels(levels, fake_eval))
        # C=12 must be automatically re-probed after C=20 shows 3x lower TTFT, unlocking C=16!
        self.assertEqual(calls[12], 2)
        self.assertIn(16, calls)

    def test_offline_replay_on_real_90_point_comparison_if_present(self):
        comp = HERE / "runs/glm53flash-wide32-20261209/comparison.json"
        if not comp.exists():
            self.skipTest("90-point comparison.json not present")
        report = replay_comparison(comp)
        adaptive = report["policies"]["two_stage_adaptive"]
        self.assertGreaterEqual(adaptive["mean_attainment_pct"], 98.0)
        self.assertGreater(adaptive["time_saved_pct"], 60.0)
        self.assertLessEqual(adaptive["total_points"], 35)
        # Verify TPOT <= 12ms flips winner from wide to pd
        tpot12 = next(item for item in report["by_tpot_slo"] if item["tpot_slo_ms"] == 12.0)
        self.assertEqual(tpot12["winner"], "pd")

    def test_itl_p99_stall_gate_and_pareto_j(self):
        rows = [
            {"prompt_tokens": 65_536, "cached_tokens": 59_136, "output_tokens": 1_024,
             "ttft_ms": 1800, "tpot_ms": 12.0, "p95_itl_ms": 40.0, "p99_itl_ms": 920.0, "max_itl_ms": 1200.0}
            for _ in range(4)
        ]
        m = summarize(
            rows, 10.0, 4, gpus=16, input_tokens=65_536,
            slo={"ttft_ms": 3000, "strict_ttft": True, "tpot_ms": 20.0, "itl_p99_ms": 500.0, "min_success_rate": 1},
        )
        self.assertFalse(m["eligible"])
        self.assertEqual(m["bottleneck"]["primary"], "prefill_decode_interference")
        self.assertEqual(m["p99_itl_ms"], 920.0)
        self.assertIsNotNone(m["pareto_product_j"])

    def test_h100_guardrails_and_64k_128k_advisor(self):
        # Known H100 crash configurations must be blocked
        bad_fp8_kv = {
            "topology": "aggregated",
            "flags": ["--kv-cache-dtype", "fp8_e4m3", "--dsa-prefill-backend", "tilelang",
                      "--enable-two-batch-overlap", "--mamba-radix-cache-strategy", "no_buffer"],
        }
        rules = {i.rule for i in validate_h100_candidate(bad_fp8_kv, gpu_budget=8, model_family="glm53-flash")}
        self.assertIn("h100_fp8_kv_tilelang_crash", rules)
        self.assertIn("glm5next_tbo_unsupported", rules)
        self.assertIn("mamba_no_buffer_colocated", rules)

        # Handicapped PD config (like original pd-p.pod.json) must trigger Mamba warnings
        handicapped_pd = {
            "topology": {"mode": "pd", "prefill_replicas": 1, "prefill_tp": 8, "decode_replicas": 1, "decode_tp": 8},
            "flags": ["--mamba-full-memory-ratio", "0.25", "--disable-prefill-cuda-graph"],
            "prefill_flags": ["--chunked-prefill-size", "32768"],
        }
        pd_rules = {i.rule for i in validate_h100_candidate(handicapped_pd, gpu_budget=16, model_family="glm53-flash")}
        self.assertIn("mamba_fp32_state_wall", pd_rules)
        self.assertIn("mamba_low_memory_ratio", pd_rules)
        self.assertIn("tp8_prefill_chunk_oom", pd_rules)

        # Recommended 128K candidates at 40 GPUs (85% hit -> 3P2D) must all pass hard guardrails
        plan128 = recommend_h100_candidates("128k-1k", gpu_budget=40, cache_hit_ratio=0.85, goal="interactive_sla")
        self.assertEqual(plan128["analytical_pd_estimate"]["prefill_nodes"], 3)
        self.assertEqual(plan128["analytical_pd_estimate"]["decode_nodes"], 2)
        self.assertTrue(all(c["validation"]["passed"] for c in plan128["candidates"]))

    def test_k8s_runner_renders_2p1d_with_feeder_primers(self):
        plan = render_pd_arm(
            "pd2p1d",
            [("gpu-node-0", "192.0.2.11"), ("gpu-node-1", "192.0.2.12")],
            [("gpu-node-2", "192.0.2.13")],
            39300,
            campaign="test-run",
            router_policy="round_robin",
        )
        self.assertEqual(plan["gpus"], 24)
        self.assertEqual(len(plan["worker_pods"]), 3)
        self.assertEqual(len(plan["feeder_router_pods"]), 2)
        self.assertEqual(len(plan["prime_urls"]), 2)

    def test_pod_diff_reuses_warm_decode_and_mounts_jit_cache(self):
        cluster = ClusterSpec(jit_cache_host_path="/shared/jit-cache")
        p_1p1d = render_pd_arm("pd", [("gpu-node-0", "192.0.2.11")],
                               [("gpu-node-2", "192.0.2.13")], 39300,
                               campaign="r1", router_policy="round_robin", cluster=cluster)
        p_2p1d = render_pd_arm("pd", [("gpu-node-0", "192.0.2.11"), ("gpu-node-1", "192.0.2.12")],
                               [("gpu-node-2", "192.0.2.13")], 39300,
                               campaign="r1", router_policy="round_robin", cluster=cluster)
        diff = diff_pod_plans(p_1p1d["worker_pods"], p_2p1d["worker_pods"])
        # Warm p0 and d0 must stay alive; ONLY p1 is newly created!
        self.assertEqual(diff["keep"], ["pd-d0", "pd-p0"])
        self.assertEqual(diff["create_or_replace"], ["pd-p1"])
        self.assertEqual(diff["delete"], [])
        mounts = {m["mountPath"] for m in p_1p1d["worker_pods"][0]["spec"]["containers"][0]["volumeMounts"]}
        self.assertTrue({"/root/.cache/sglang", "/root/.cache/triton", "/root/.cache/deep_gemm"}.issubset(mounts))

    def test_cost_ledger_tracks_gpu_hours_and_token_cost(self):
        ledger = CostLedger()
        ledger.record("startup", 16, 180)
        ledger.record("measure", 16, 720)
        summary = ledger.summary(hourly_gpu_usd=3.0, best_goodput_out_tok_s_per_gpu=150.0)
        self.assertEqual(summary["gpu_hours_total"], 4.0)
        self.assertEqual(summary["estimated_experiment_usd"], 12.0)
        # 150 tok/s/GPU * 3600s = 0.54M tok/GPU-h -> $3 / 0.54M = $5.5556 / M output tokens
        self.assertAlmostEqual(summary["usd_per_million_output_tokens"], 5.5556, places=3)

    def test_text_mode_workload_and_generate_payload(self):
        w = Workload(seed=77, prefix_tokens=64, hot_prefixes=2, input_tokens=80, run_id="txt")
        rid1, txt1 = w.request_text_with_id("formal", 16, 0)
        rid2, txt2 = w.request_text_with_id("formal", 16, 0)
        self.assertEqual(rid1, rid2)
        self.assertEqual(txt1, txt2)
        self.assertIn("SHARED_CONTEXT_LANE_0_SEED_77", txt1)

        class Response(list):
            status = 200

        meta = {"prompt_tokens": 80, "cached_tokens": 72, "completion_tokens": 1}
        lines = [b"data: " + json.dumps({"meta_info": meta}).encode(), b"data: [DONE]"]
        with patch("cache_search.stream_response", return_value=nullcontext(Response(lines))) as stream:
            row = generate("http://localhost", txt1, 1, 5, rid=rid1)
            body = stream.call_args.args[1]
            self.assertIn("text", body)
            self.assertNotIn("input_ids", body)
            self.assertEqual(body["rid"], rid1)
            self.assertEqual(row["cached_tokens"], 72)

    def test_bottleneck_driven_candidate_mutator(self):
        m_itl = propose_next_mutation(
            {"topology": {"mode": "wide_ep", "ep": 16}, "flags": []},
            {"bottleneck": {"primary": "prefill_decode_interference"}},
            gpu_budget=16,
        )
        self.assertEqual(m_itl["action"], "switch_to_pd")

        m_pf = propose_next_mutation(
            {"topology": {"mode": "pd"}, "prefill_flags": ["--chunked-prefill-size", "8192"]},
            {"bottleneck": {"primary": "prefill_queue"}},
            gpu_budget=16,
        )
        self.assertEqual(m_pf["action"], "increase_prefill_chunk")

        m_dec = propose_next_mutation(
            {"topology": {"mode": "pd"}, "decode_flags": []},
            {"bottleneck": {"primary": "decode_tpot"}},
            gpu_budget=16,
        )
        self.assertEqual(m_dec["action"], "unlock_decode_capacity")

        m_cm = propose_next_mutation(
            {"topology": {"mode": "pd"}},
            {"bottleneck": {"primary": "cache_miss"}},
            gpu_budget=24,
        )
        self.assertEqual(m_cm["action"], "enable_cache_aware_routing")

    def test_customer_1211_b5_replay_and_three_round_gate(self):
        replay = []
        for round_index in (3, 4, 5):
            raw = [json.loads(line) for line in (HERE / f"fixtures/b5-r{round_index}.jsonl").read_text().splitlines()]
            rows = normalize_customer_rows(raw)
            metrics = summarize(
                rows, 60.0, 128, gpus=64, slo=CUSTOMER_SLO, input_tokens=58_800,
                cache_ratio=0.98, cache_per_request=True,
                fresh_token_range=(400, 500), ttft_bucket_s=10.0,
            )
            self.assertGreaterEqual(metrics["p90_ttft_ms"], 660.0)
            self.assertLessEqual(metrics["p90_ttft_ms"], 675.0)
            self.assertGreaterEqual(metrics["p90_tpot_ms"], 16.1)
            self.assertLessEqual(metrics["p90_tpot_ms"], 16.45)
            self.assertEqual(metrics["fresh_tokens_median"], 450.0)
            self.assertTrue(metrics["valid"])
            self.assertFalse(metrics["ttft_sustained_rise"])
            self.assertGreater(metrics["cache_hit_ratio"], 0.992)
            replay.append(metrics)
        gate = aggregate_rounds(replay)
        self.assertTrue(gate["all_rounds_passed"])
        self.assertEqual(gate["rounds_passed"], 3)
        self.assertFalse(aggregate_rounds([replay[0], dict(replay[1], valid=False)])["all_rounds_passed"])

    def test_customer_1211_p90_comparison_and_open_loop_schedule(self):
        rows = [
            {"prompt_tokens": 1_000, "cached_tokens": 990, "output_tokens": 8,
             "ttft_ms": 1_000 if index < 9 else 7_000, "tpot_ms": 10.0}
            for index in range(10)
        ]
        customer = summarize(
            rows, 10.0, 1, input_tokens=1_000, cache_ratio=0.98,
            slo=CUSTOMER_SLO, fresh_token_range=(0, 20),
        )
        self.assertTrue(customer["valid"])
        self.assertEqual(customer["percentile"], 90)
        legacy = summarize(
            [dict(row, ttft_ms=3_000) for row in rows[:2]], 2.0, 1,
            input_tokens=1_000, cache_ratio=0.90,
            slo={"ttft_ms": 3_000, "strict_ttft": True, "tpot_ms": 20, "min_success_rate": 1},
        )
        self.assertFalse(legacy["eligible"])

        captured = []

        def fake_generate(url, content, output, timeout, **kwargs):
            captured.append(kwargs)
            return {"prompt_tokens": 1, "cached_tokens": 1, "output_tokens": output,
                    "ttft_ms": 1.0, "tpot_ms": 1.0}

        with patch("cache_search.generate", side_effect=fake_generate):
            measure_open_loop_uniform(
                "http://localhost", [("r0", [1]), ("r1", [2])], qps=50,
                max_in_flight=2, timeout=1, output=2,
            )
        self.assertTrue(all(call.get("scheduled_start") is not None for call in captured))
        self.assertEqual(len({call["scheduled_start"] for call in captured}), 2)

    def test_customer_1211_per_level_qps_and_client_cpu_accounting(self):
        self.assertEqual(
            qps_by_level([8, 16, 32, 64], [20.0]),
            {8: 20.0, 16: 20.0, 32: 20.0, 64: 20.0},
        )
        self.assertEqual(
            qps_by_level([8, 16, 32, 64], [5.0, 10.0, 20.0]),
            {8: 5.0, 16: 10.0, 32: 20.0, 64: 20.0},
        )
        self.assertEqual(
            client_cpu_usage(4.0, 2.0, nproc=16),
            {"client_cpu_s": 4.0, "client_cpu_cores_avg": 2.0, "nproc": 16},
        )
        self.assertIsNone(client_cpu_usage(1.0, 0.0, nproc=8)["client_cpu_cores_avg"])

    def test_customer_1211_generate_omits_ignore_eos_and_keeps_planned_ttft(self):
        captured = {}

        class FakeResponse:
            status = 200

            def __iter__(self):
                return iter([
                    b'data: {"meta_info": {"completion_tokens": 1, "prompt_tokens": 10, "cached_tokens": 8}}\n',
                    b'data: {"meta_info": {"completion_tokens": 2, "prompt_tokens": 10, "cached_tokens": 8}}\n',
                    b"data: [DONE]\n",
                ])

            def read(self, _size):
                return b""

        def fake_stream(_url, body, _deadline, route="/generate"):
            captured["body"] = body
            captured["route"] = route
            return nullcontext(FakeResponse())

        scheduled = time.monotonic() - 0.5
        with patch("cache_search.stream_response", side_effect=fake_stream):
            row = generate(
                "http://localhost", "document tail", 2, timeout=10,
                scheduled_start=scheduled, ignore_eos=False,
            )
        self.assertEqual(captured["route"], "/generate")
        self.assertNotIn("ignore_eos", captured["body"]["sampling_params"])
        self.assertEqual(captured["body"]["sampling_params"]["max_new_tokens"], 2)
        self.assertGreaterEqual(row["ttft_ms"], 500.0)
        self.assertGreaterEqual(row["client_queue_ms"], 500.0)

    def test_customer_1211_text_corpus_and_steady_state_fence(self):
        corpus = " ".join(f"word{index}" for index in range(60_000))
        workload = Workload(
            seed=1211, prefix_tokens=55_366, hot_prefixes=2, input_tokens=58_800,
            input_tokens_min=55_700, input_tokens_max=61_900,
            text_source=corpus, tail_tokens=300,
        )
        rid_a, text_a = workload.request_text_with_id("formal", 128, 0)
        rid_b, text_b = workload.request_text_with_id("formal", 128, 0)
        self.assertEqual((rid_a, text_a), (rid_b, text_b))
        self.assertIn(rid_a, text_a)
        self.assertIn("Summarize the passage", text_a)
        self.assertGreater(len(text_a.split()), 40_000)
        self.assertTrue(55_700 <= workload.text_length_for("formal", 128, 0) <= 61_900)
        _, other = workload.request_text_with_id("formal", 128, 1)
        self.assertNotEqual(text_a, other)

        from benchmark import steady_state_window
        timeline = [
            {"started_rel_s": 0.0, "finished_rel_s": float(index),
             "ttft_ms": 1, "tpot_ms": 1, "output_tokens": 1,
             "prompt_tokens": 1, "cached_tokens": 1}
            for index in range(1, 101)
        ]
        start, end, in_window = steady_state_window(timeline)
        self.assertEqual(len(in_window), 70)
        self.assertEqual(end - start, 70.0)
        itl_rows = [
            {"prompt_tokens": 1_000, "cached_tokens": 990, "output_tokens": 8,
             "ttft_ms": 100, "tpot_ms": 10, "p99_itl_ms": 920,
             "started_rel_s": index * 0.1, "finished_rel_s": 1 + index * 0.1}
            for index in range(20)
        ]
        metrics = summarize(
            itl_rows, 10.0, 1, input_tokens=1_000, cache_ratio=0.90,
            slo={"ttft_ms": 500, "strict_ttft": True, "tpot_ms": 20,
                 "itl_p99_ms": 500, "min_success_rate": 1},
        )
        self.assertEqual(metrics["steady_state_goodput_output_tok_s_per_gpu"], 0.0)

    def test_pd_telemetry_separates_prefill_and_decode_hits(self):
        metrics = """
sglang:kv_used_tokens{engine="0"} 958208
sglang:kv_available_tokens{engine="0"} 7712
sglang:mamba_used_tokens{engine="0"} 192
sglang:mamba_available_tokens{engine="0"} 196
sglang:num_decode_transfer_queue_reqs{engine="0"} 24
"""
        logs = """
Req rid=abc queue_time=32ms cached_input_len=58368 decode_prefix_len=0 alloc_wait=4552 ms bootstrap=4177 ms transfer_total=2883 MB
WARN max_running_requests is capped by mamba slots (12)
"""
        telemetry = parse_pd_telemetry([metrics], [logs])
        self.assertAlmostEqual(telemetry["decode_kv_pool_peak_pct"], 99.2, places=1)
        self.assertEqual(telemetry["prefill_cached_input_len_median"], 58_368)
        self.assertEqual(telemetry["decode_prefix_len_median"], 0)
        self.assertIsNone(telemetry["decode_prefix_hit_ratio"])
        self.assertEqual(telemetry["decode_kv_alloc_wait_p90_ms"], 4552)
        self.assertEqual(telemetry["prefill_bootstrap_wait_p50_ms"], 4177)
        self.assertEqual(telemetry["mamba_slots_used"], 192)
        self.assertTrue(telemetry["mamba_slots_capped"])
        with_prompt = parse_pd_telemetry([], ["prompt_len=59198 cached_input_len=58368 decode_prefix_len=0"])
        self.assertEqual(with_prompt["decode_prefix_hit_ratio"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decode.log"
            path.write_text(logs)
            local = collect_pd_telemetry([], [str(path)])
            self.assertEqual(local["prefill_cached_input_len_median"], 58_368)

    def test_pd_bottleneck_replay_and_directed_mutator(self):
        one_p = json.loads((HERE / "fixtures/1p7d-34rps.json").read_text())
        fixed = json.loads((HERE / "fixtures/2p2d-fixed-48rps.json").read_text())
        one_diag = diagnose_bottleneck([], one_p["metrics"], CUSTOMER_SLO)
        fixed_diag = diagnose_bottleneck([], fixed["metrics"], CUSTOMER_SLO)
        self.assertEqual(one_diag["primary"], "decode_kv_pool")
        self.assertEqual(fixed_diag["primary"], "healthy")
        self.assertEqual(one_p["metrics"]["prefill_cached_input_len_median"], 58_200)
        self.assertEqual(one_p["metrics"]["decode_prefix_len_median"], 0)

        mutated = propose_next_mutation(
            {"topology": {"mode": "pd", "prefill_replicas": 1, "decode_replicas": 7}},
            {"bottleneck": {"primary": "decode_kv_pool"}}, gpu_budget=64,
        )
        self.assertEqual(mutated["action"], "relieve_decode_kv_pool")
        self.assertIn("decode_flags", mutated["suggested_changes"])
        self.assertNotEqual(mutated["action"], "scale_prefill_replicas")
        transfer = propose_next_mutation(
            {"topology": {"mode": "pd"}, "decode_flags": []},
            {"bottleneck": {"primary": "kv_transfer"}}, gpu_budget=16,
        )
        self.assertEqual(transfer["action"], "fix_kv_transfer_overlap")

        no_false_chunk = propose_next_mutation(
            {"topology": {"mode": "pd"},
             "prefill_flags": ["--chunked-prefill-size", "16384", "--other", "8192"]},
            {"bottleneck": {"primary": "prefill_queue"}}, gpu_budget=16,
        )
        self.assertEqual(no_false_chunk["action"], "scale_prefill_replicas")
        small_chunk = propose_next_mutation(
            {"topology": {"mode": "pd"}, "prefill_flags": ["--chunked-prefill-size", "8192"]},
            {"bottleneck": {"primary": "prefill_queue"}}, gpu_budget=16,
        )
        self.assertEqual(small_chunk["action"], "increase_prefill_chunk")

        healthy_transfer = [
            {"prompt_tokens": 1_000, "cached_tokens": 990, "output_tokens": 8,
             "ttft_ms": 6_500, "tpot_ms": 10,
             "kv_transfer_latency_ms": 1_271, "prefill_latency": 1.2}
            for _ in range(10)
        ]
        healthy_metrics = summarize(
            healthy_transfer, 60.0, 1, input_tokens=1_000, cache_ratio=0.98,
            slo=CUSTOMER_SLO, cache_per_request=True, fresh_token_range=(0, 20),
        )
        self.assertAlmostEqual(healthy_metrics["kv_transfer_net_wait_p90_ms"], 71.0)
        self.assertNotEqual(healthy_metrics["bottleneck"]["primary"], "kv_transfer")

        exposed_transfer = [
            dict(row, kv_transfer_latency_ms=2_000, prefill_latency=1.0)
            for row in healthy_transfer
        ]
        exposed_metrics = summarize(
            exposed_transfer, 60.0, 1, input_tokens=1_000, cache_ratio=0.98,
            slo=CUSTOMER_SLO, cache_per_request=True, fresh_token_range=(0, 20),
        )
        self.assertAlmostEqual(exposed_metrics["kv_transfer_net_wait_p90_ms"], 1_000.0)
        self.assertEqual(exposed_metrics["bottleneck"]["primary"], "kv_transfer")

    def test_customer_guardrail_table_and_advisor(self):
        deepep = '{"normal_dispatch":{"num_sms":32},"normal_combine":{"num_sms":32}}'
        b5 = {
            "topology": {"mode": "replicated_agg", "replicas": 8, "tp": 8, "ep": 8,
                         "router_policy": "cache_aware"},
            "flags": ["--ep-size", "8", "--moe-a2a-backend", "deepep", "--deepep-config", deepep,
                      "--speculative-algorithm", "NEXTN", "--mem-fraction-static", "0.75",
                      "--mamba-ssm-dtype", "bfloat16", "--mamba-full-memory-ratio", "0.55",
                      "--disable-prefill-cuda-graph", "--mamba-radix-cache-strategy", "extra_buffer",
                      "--enable-hierarchical-cache", "--hicache-ratio", "2",
                      "--hicache-mem-layout", "page_first", "--hicache-write-policy", "write_through",
                      "--max-running-requests", "64"],
            "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            "working_set_tokens": 24 * 62_000, "hbm_kv_pool_tokens": 300_000,
            "mamba_slots_capacity": 388, "router_started_after_worker_health": True,
            "prime_each_worker": True,
        }
        one_p7d = {
            "topology": {"mode": "pd", "prefill_replicas": 1, "prefill_tp": 8,
                         "decode_replicas": 7, "decode_tp": 8, "router_policy": "cache_aware"},
            "flags": ["--ep-size", "8", "--moe-a2a-backend", "deepep", "--deepep-config", deepep,
                      "--mamba-ssm-dtype", "bfloat16", "--mamba-full-memory-ratio", "0.55",
                      "--disable-prefill-cuda-graph"],
            "prefill_flags": ["--speculative-algorithm", "NEXTN", "--mem-fraction-static", "0.75",
                              "--mamba-radix-cache-strategy", "extra_buffer",
                              "--enable-hierarchical-cache", "--hicache-mem-layout", "page_first",
                              "--hicache-write-policy", "write_through", "--max-running-requests", "64"],
            "decode_flags": ["--speculative-algorithm", "NEXTN", "--mem-fraction-static", "0.75",
                             "--mamba-radix-cache-strategy", "no_buffer",
                             "--disaggregation-decode-enable-radix-cache",
                             "--max-running-requests", "128"],
            "working_set_tokens": 24 * 62_000, "hbm_kv_pool_tokens": 1_030_000,
            "mamba_slots_capacity": 388, "router_started_after_worker_health": True,
            "prime_each_prefill": True,
        }
        self.assertEqual(validate_h100_candidate(b5, gpu_budget=64), [])
        self.assertEqual(validate_h100_candidate(one_p7d, gpu_budget=64), [])

        cases = [
            ({"topology": {"mode": "wide_ep", "attn_dp": 16}, "flags": []},
             "attn_dp_prefill_blocks_decode"),
            ({"topology": {"mode": "pd", "prefill_replicas": 1}, "flags": [],
              "prefill_flags": [], "decode_flags": ["--speculative-algorithm", "NEXTN"]},
             "pd_prefill_missing_nextn"),
            ({"topology": {"mode": "pd", "prefill_replicas": 1}, "flags": [],
              "prefill_flags": ["--speculative-algorithm", "NEXTN"],
              "decode_flags": ["--speculative-algorithm", "NEXTN"],
              "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}},
             "pd_mooncake_expandable_segments_forbidden"),
            ({"topology": "aggregated",
              "flags": ["--speculative-algorithm", "NEXTN", "--mem-fraction-static", "0.75"]},
             "agg_expandable_segments_recommended"),
            ({"topology": "aggregated",
              "flags": ["--speculative-algorithm", "NEXTN", "--mem-fraction-static", "0.75",
                        "--enable-hierarchical-cache", "--hicache-mem-layout", "page_unified"],
              "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}},
             "mtp_l3_requires_page_first"),
            ({"topology": "aggregated", "flags": [],
              "router_started_after_worker_health": False},
             "router_requires_worker_health"),
            ({"topology": {"mode": "wide_ep", "attn_dp": 8}, "flags": []},
             "router_requires_dp_aware"),
            ({"topology": "aggregated", "flags": ["--moe-a2a-backend", "deepep"]},
             "deepep_num_sms_low"),
            ({"topology": "aggregated", "flags": ["--max-running-requests", "128"],
              "mamba_slots_capacity": 12}, "mamba_slots_cap_running_requests"),
            ({"topology": {"mode": "pd", "prefill_replicas": 2,
                           "router_policy": "cache_aware"}, "flags": [],
              "prefill_flags": ["--speculative-algorithm", "NEXTN"],
              "decode_flags": ["--speculative-algorithm", "NEXTN"]},
             "cache_aware_multi_p_requires_prewarm"),
        ]
        for candidate, expected in cases:
            issues = validate_h100_candidate(candidate, gpu_budget=16)
            matched = [issue for issue in issues if issue.rule == expected]
            self.assertTrue(matched, expected)
            self.assertTrue(matched[0].evidence)
            self.assertEqual(matched[0].engine_version, "SGLang v1.0.0")

        plan = recommend_h100_candidates(
            "customer-1211", gpu_budget=64, cache_hit_ratio=0.992, goal="pareto_j"
        )
        first = plan["candidates"][0]
        self.assertIn("8x-tp8-ep8-nextn", first["id"])
        self.assertNotIn("--attn-dp-size", first["flags"])
        self.assertIn("NEXTN", first["flags"])
        self.assertIn("--mem-fraction-static", first["flags"])
        self.assertEqual(first["validation"]["issues"], [])
        pd = next(c for c in plan["candidates"] if c["topology"]["mode"] == "pd")
        self.assertIn("nextn", pd["id"])
        self.assertIn("NEXTN", pd["flags"] + pd["prefill_flags"])
        self.assertTrue(pd["requires_decode_prefix_sharing_patch"])
        self.assertIn("patch", pd["prerequisites"])

    def test_k8s_runner_customer_defaults_and_cache_aware_primers(self):
        plan = render_pd_arm(
            "pd-cache-aware",
            [("gpu-node-0", "192.0.2.11"), ("gpu-node-1", "192.0.2.12")],
            [("gpu-node-2", "192.0.2.13")],
            39300, campaign="customer", router_policy="cache_aware",
        )
        self.assertEqual(len(plan["prime_urls"]), 2)
        commands = [pod["spec"]["containers"][0]["command"][-1] for pod in plan["worker_pods"]]
        self.assertTrue(all("--mem-fraction-static 0.75" in command for command in commands))
        router_command = plan["main_router_pod"]["spec"]["containers"][0]["command"]
        self.assertIn("--dp-aware", router_command)
        env_by_pod = [
            {entry["name"]: entry.get("value") for entry in pod["spec"]["containers"][0]["env"]}
            for pod in plan["worker_pods"]
        ]
        self.assertFalse(any("PYTORCH_CUDA_ALLOC_CONF" in env for env in env_by_pod))

    def test_verify_gate_l0_fails_fast_before_touching_server(self):
        with patch("verify_gate.query_probe") as mock_query:
            rep = run_verify_gate(
                "http://127.0.0.1:1",
                contexts=("short",),
                l0_commands=["python3 -c 'import sys; sys.exit(1)'"],
            )
            self.assertFalse(rep["passed"])
            self.assertFalse(rep["l0_passed"])
            self.assertIn("l0_operator_check_failed", rep["failure_reasons"])
            mock_query.assert_not_called()

    def test_verify_gate_l1_l2_passes_and_catches_silent_numerical_drift(self):
        import re
        mode = {"corrupt_l1": False, "corrupt_l2": False}

        class MockSGLangHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = req["text"]
                if "Configuration record:" in prompt:
                    m = re.search(r"ALPHA=([A-F0-9]+), BETA=([A-F0-9]+)", prompt)
                    a, b = (m.group(1), m.group(2)) if m else ("000000", "000000")
                    if mode["corrupt_l1"]:
                        out_text = f"CORRUPTED {a} {b} drift output"
                        toks = [[-2.4, 901, "CORRUPTED"], [-1.9, 902, a], [-2.1, 903, b], [-3.0, 904, "drift"]]
                        tops = [
                            [[-2.4, 901, "CORRUPTED"], [-0.2, 101, "ALPHA"]],
                            [[-1.9, 902, a], [-0.3, 102, "="]],
                            [[-2.1, 903, b], [-0.4, 103, "BETA"]],
                            [[-3.0, 904, "drift"], [-0.1, 104, "KV"]],
                        ]
                    else:
                        out_text = f"ALPHA={a}, BETA={b}. KV reuse avoids redundant prefill."
                        toks = [[-0.02, 101, "ALPHA"], [-0.01, 102, a], [-0.03, 103, b], [-0.05, 104, "KV"]]
                        tops = [
                            [[-0.02, 101, "ALPHA"], [-4.0, 901, "OTHER"]],
                            [[-0.01, 102, a], [-4.5, 902, "X"]],
                            [[-0.03, 103, b], [-4.2, 903, "Y"]],
                            [[-0.05, 104, "KV"], [-3.8, 904, "Z"]],
                        ]
                elif "CRITICAL AUDIT RECORD" in prompt:
                    m = re.search(r"(PK-[A-F0-9]{8})", prompt)
                    pk = m.group(1) if m else "PK-00000000"
                    out_text = "PK-WRONG000" if mode["corrupt_l2"] else pk
                    toks = [[-0.01, 201, out_text]]
                    tops = [[[-0.01, 201, out_text]]]
                else:
                    m = re.search(r"\((\d+) \* (\d+)\) \+ 42", prompt)
                    val = int(m.group(1)) * int(m.group(2)) + 42 if m else 0
                    out_text = f"RESULT={val}"
                    toks = [[-0.01, 301, out_text]]
                    tops = [[[-0.01, 301, out_text]]]
                resp = {
                    "text": out_text,
                    "meta_info": {
                        "prompt_tokens": len(prompt) // 4,
                        "cached_tokens": 0,
                        "completion_tokens": len(toks),
                        "output_token_logprobs": toks,
                        "output_top_logprobs": tops,
                    },
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockSGLangHandler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            golden = capture_golden(url, contexts=("short",), seed=42, api_mode="sglang")
            self.assertTrue(all(v["l2_correct"] for v in golden["results"].values()))

            # 1) Clean candidate passes L0 + L1 + L2
            ok_rep = run_verify_gate(
                url, golden=golden, l0_commands=["python3 -c 'assert 2+2 == 4'"], api_mode="sglang"
            )
            self.assertTrue(ok_rep["passed"])
            self.assertEqual(ok_rep["correct_rate"], 1.0)
            self.assertEqual(ok_rep["l1"]["l1_parity_short"]["parity"]["token_agreement_rate"], 1.0)

            # 2) Silent L1 numerical drift caught immediately even though strings still contain codes!
            mode["corrupt_l1"] = True
            drift_rep = run_verify_gate(url, golden=golden, api_mode="sglang")
            self.assertFalse(drift_rep["passed"])
            self.assertFalse(drift_rep["l1_passed"])
            self.assertIn("l1_parity_drift:l1_parity_short", drift_rep["failure_reasons"])

            # 3) L2 needle passkey corruption caught immediately
            mode["corrupt_l1"] = False
            mode["corrupt_l2"] = True
            needle_rep = run_verify_gate(url, golden=golden, api_mode="sglang")
            self.assertFalse(needle_rep["passed"])
            self.assertFalse(needle_rep["l2_passed"])
            self.assertLess(needle_rep["correct_rate"], 1.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_lineage_prevents_baseline_lockout_and_supports_rollback(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            store = LineageStore(tmp)
            ver_ok = {"passed": True, "correct_rate": 1.0, "verify_digest": "abc123"}
            ver_bad = {
                "passed": False, "correct_rate": 0.25, "verify_digest": "bad999",
                "failure_reasons": ["l1_parity_drift:l1_parity_64k"],
            }
            # Promote gen_0 baseline (J = 20,000)
            g0 = store.evaluate_and_promote(
                "1p1d/baseline", {"mamba": "fp32"}, ver_ok,
                {"eligible": True, "goodput_output_tok_s_per_gpu": 125.0, "interactivity_tok_s_per_user": 160.0},
            )
            self.assertTrue(g0["promoted"])
            self.assertEqual(g0["generation_id"], "gen_0")

            # Fast-but-corrupt candidate (would score J = 45,000 if unverified!) MUST be rejected
            corrupt = store.evaluate_and_promote(
                "1p1d/corrupt-fast", {"kv": "fp8-broken"}, ver_bad,
                {"eligible": True, "goodput_output_tok_s_per_gpu": 250.0, "interactivity_tok_s_per_user": 180.0},
            )
            self.assertFalse(corrupt["promoted"])
            self.assertEqual(corrupt["decision"], "rejected_verify")
            self.assertEqual(store.active()["generation_id"], "gen_0")

            # Valid optimization (J = 37,600 < corrupt 45,000, > gen_0 20,000) is NOT locked out!
            g1 = store.evaluate_and_promote(
                "1p1d/v4-unlocked", {"mamba": "bf16", "ratio": 0.55}, ver_ok,
                {"eligible": True, "steady_state_goodput_output_tok_s_per_gpu": 215.0, "interactivity_tok_s_per_user": 175.0},
            )
            self.assertTrue(g1["promoted"])
            self.assertEqual(g1["generation_id"], "gen_1")
            self.assertEqual(g1["parent_id"], "gen_0")

            # Rollback restores gen_0 atomically and appends audit record
            rb = store.rollback(reason="canary tail regression")
            self.assertTrue(rb["rolled_back"])
            self.assertEqual(store.active()["generation_id"], "gen_0")
            self.assertEqual(len(store.history()), 4)

    def test_score_v3_gates_verifiable_goodput_and_adaptive_trial_plan(self):
        rows = [{"ttft_ms": 100.0, "tpot_ms": 10.0, "output_tokens": 100} for _ in range(4)]
        slo = {"ttft_ms": 500, "tpot_ms": 20, "min_success_rate": 1.0}
        m_bad = score(rows, 2.0, slo, verify_report={"passed": False, "correct_rate": 0.5, "verify_digest": "d0"})
        m_ok = score(rows, 2.5, slo, verify_report={"passed": True, "correct_rate": 1.0, "verify_digest": "d1"})
        self.assertEqual(m_bad["score_version"], "v3")
        self.assertFalse(m_bad["eligible"])
        self.assertEqual(m_bad["verifiable_goodput_output_tok_s"], 0.0)
        self.assertTrue(m_ok["eligible"])
        self.assertGreater(m_ok["verifiable_goodput_output_tok_s"], 0.0)
        # Even though m_bad was faster (duration 2.0s vs 2.5s), best_trial MUST pick m_ok!
        winner = best_trial([
            {"candidate_id": "corrupt-fast", "status": "ok", "metrics": m_bad},
            {"candidate_id": "verified-good", "status": "ok", "metrics": m_ok},
        ])
        self.assertEqual(winner["candidate_id"], "verified-good")

        # Adaptive trial plan: early abort vs expand confirm
        abort = adaptive_trial_plan(
            {"pareto_product_j": 30000.0}, {"eligible": True, "pareto_product_j": 18000.0}
        )
        expand = adaptive_trial_plan(
            {"pareto_product_j": 30000.0}, {"eligible": True, "pareto_product_j": 32000.0}
        )
        self.assertEqual(abort["action"], "early_abort")
        self.assertEqual(expand["action"], "expand_confirm")


if __name__ == "__main__":
    unittest.main()
