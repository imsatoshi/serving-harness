import json
import os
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

from benchmark import completions, score, stream_response
from cache_search import (
    CUSTOMER_SLO,
    INPUT_TOKENS,
    PRESETS,
    PDTelemetrySampler,
    Workload,
    aggregate_rounds,
    aligned_prefix_tokens,
    chat_generate,
    client_cpu_usage,
    collect_pd_telemetry,
    default_max_in_flight,
    default_poisson_qps,
    diagnose_bottleneck,
    direct_cache_ranks,
    generate,
    measure_open_loop_poisson,
    measure_open_loop_uniform,
    normalize_customer_rows,
    parse_pd_sampler_csv,
    parse_pd_telemetry,
    parse_req_time_stats,
    prime_and_probe,
    qps_by_level,
    summarize,
    ttft_bucket_p90,
    ttft_sustained_rise,
)
from benchmark import percentile_under_slo
from harness import HERE, best_trial, candidate_space, choose, load_json, reserve_resources, resolve_gpu_ids
from h100_knowledge import recommend_h100_candidates, validate_h100_candidate
from k8s_runner import ClusterSpec, CostLedger, diff_pod_plans, render_pd_arm
from launch import finish_before_interrupt, services
from lineage import LineageStore, adaptive_trial_plan
from search_policy import adaptive_single_seed_levels, propose_next_mutation, replay_comparison
from verify_gate import VerifyThresholds, build_verification_probes, capture_golden, run_verify_gate


def public_material_violations(paths):
    import re

    patterns = [
        "/" + "Users/",
        "/" + "root/",
        "/" + "home/",
        r"\." + "local/",
        "/" + "data/",
        "docs/" + "platform",
        r"\bnode\d{3}\b",
        r"\bsmp[-_]?node",
        r"\b" + "ju" + "mp" + r"\b",
        r"\binf-?62\b",
        r"\b" + "ss" + "h" + r"\b",
    ]
    private_ip = re.compile(
        r"(?<![\d.])(?:"
        r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
        r"192\.168\.\d{1,3}\.\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        r")(?![\d.])"
    )
    violations = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "\x00" in text:
            continue
        # Container cache mounts are application configuration, not host
        # provenance; mask them before applying the home-directory rule.
        text = (text.replace("/root/.cache/sglang", "/cache/sglang")
                    .replace("/root/.cache/triton", "/cache/triton")
                    .replace("/root/.cache/deep_gemm", "/cache/deep_gemm"))
        for pattern in patterns:
            if re.search(pattern, text, flags=re.IGNORECASE):
                violations.append((path, pattern))
        match = private_ip.search(text)
        if match:
            violations.append((path, match.group(0)))
    return violations


class HarnessTests(unittest.TestCase):
    def test_stream_response_sets_bearer_header_without_echoing_key(self):
        captured = {}

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        class Connection:
            sock = SimpleNamespace(shutdown=lambda *_args: None)

            def connect(self):
                return None

            def request(self, method, route, body, headers):
                captured.update(method=method, route=route, body=body, headers=headers)

            def getresponse(self):
                return Response()

            def close(self):
                return None

        with patch("benchmark.HTTPConnection", return_value=Connection()), \
                patch("benchmark.Timer") as timer:
            timer.return_value.daemon = True
            with stream_response(
                "http://127.0.0.1:30000", {"secret": "not-the-key"},
                time.monotonic() + 10.0, route="/v1/chat/completions",
                api_key="s3cret",
            ):
                pass
        self.assertEqual(captured["headers"]["Authorization"], "Bearer s3cret")
        self.assertNotIn(b"s3cret", captured["body"])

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

            def miss_on_one_rank(url, ids, output, timeout, *, routed_dp_rank, **_kwargs):
                return dict(hot, cached_tokens=0) if output == 32 and routed_dp_rank == 1 else hot

            sample.side_effect = miss_on_one_rank
            self.assertFalse(prime_and_probe(router, [worker], wide, 59_136, 1, True,
                                             ranks_by_url={worker: [0, 1, 2]}))

    def test_customer_priming_and_probe_use_chat_completions(self):
        workload = Workload(
            seed=31, prefix_tokens=55_366, hot_prefixes=1,
            input_tokens=58_800, input_tokens_min=55_700,
            input_tokens_max=61_900, text_source="word " * 50_000,
        )
        calls = []

        def fake_chat(url, content, output, timeout, **kwargs):
            calls.append((url, output, kwargs))
            return {
                "prompt_tokens": 60_000, "cached_tokens": 59_000,
                "output_tokens": max(1, output), "ttft_ms": 1.0, "tpot_ms": 1.0,
            }

        with patch("cache_search.chat_generate", side_effect=fake_chat), \
                patch("cache_search.generate", side_effect=AssertionError("legacy generate")), \
                patch("cache_search.emit"):
            self.assertTrue(prime_and_probe(
                "http://router", ["http://router"], workload, 55_366, 10,
                input_tokens=58_800, cache_ratio=0.98, chat=True,
                model="glm53", api_key="s3cret",
            ))
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(call[2]["model"] == "glm53" and call[2]["api_key"] == "s3cret"
                            for call in calls))

    def test_customer_main_reads_api_key_from_environment(self):
        captured = {}

        def fake_prime(*_args, **kwargs):
            captured.update(kwargs)
            return True

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text(" ".join(f"word{index}" for index in range(47_000)))
            with patch.dict(os.environ, {"SGLANG_API_KEY": "env-s3cret"}), \
                    patch("cache_search.prime_and_probe", side_effect=fake_prime), \
                    patch("cache_search.emit"):
                from cache_search import main as cache_main
                rc = cache_main([
                    "--preset", "customer-1211", "--text-file", str(corpus),
                    "--probe-only",
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["api_key"], "env-s3cret")

    def test_cache_rank_discovery_uses_scheduler_membership(self):
        with patch("cache_search.LOCAL_HTTP.open") as open_url, patch("cache_search.json.load") as load_json:
            load_json.return_value = {"internal_states": [{}, {}, {}]}
            self.assertEqual(direct_cache_ranks("http://worker/", 1), [0, 1, 2])
            request = open_url.call_args.args[0]
            self.assertEqual(request.full_url, "http://worker/server_info")
            self.assertEqual(open_url.call_args.kwargs, {"timeout": 1})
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

    def test_bottleneck_headroom_and_summary_level_preservation(self):
        healthy = [
            {"prompt_tokens": 1_000, "cached_tokens": 990, "output_tokens": 8,
             "ttft_ms": 100, "tpot_ms": 10}
            for _ in range(8)
        ]
        diag = diagnose_bottleneck(
            healthy,
            {"successful": 8, "requests": 8, "p90_ttft_ms": 100, "p90_tpot_ms": 10,
             "decode_kv_pool_peak_pct": 99.0, "decode_kv_alloc_wait_p90_ms": 1.0},
            CUSTOMER_SLO,
        )
        self.assertEqual(diag["primary"], "healthy")
        self.assertEqual(diag["headroom_warnings"], ["decode_kv_pool"])

        slow = [dict(row, ttft_ms=7_000) for row in healthy]
        mamba = diagnose_bottleneck(
            slow,
            {"successful": 8, "requests": 8, "p90_ttft_ms": 7_000,
             "decode_kv_pool_peak_pct": 10.0,
             "mamba_slots_used": 380, "mamba_slots_capacity": 388},
            CUSTOMER_SLO,
        )
        self.assertEqual(mamba["primary"], "mamba_slots")
        self.assertTrue(mamba["mamba_slots_runtime_high"])

        # A startup-only "capped" line is not runtime occupancy; P bootstrap
        # remains the actionable category.
        bootstrap = diagnose_bottleneck(
            slow,
            {"successful": 8, "requests": 8, "p90_ttft_ms": 7_000,
             "decode_kv_pool_peak_pct": 10.0, "mamba_slots_capped": True,
             "prefill_bootstrap_wait_p50_ms": 4_000.0},
            CUSTOMER_SLO,
        )
        self.assertEqual(bootstrap["primary"], "prefill_wait_decode")

        preserved = diagnose_bottleneck(
            [],
            {"successful": 8, "requests": 8, "p90_ttft_ms": 7_000,
             "bottleneck": {"primary": "prefill_queue"}},
            CUSTOMER_SLO,
        )
        self.assertEqual(preserved["primary"], "prefill_queue")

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
        self.assertTrue(percentile_under_slo(6_000, CUSTOMER_SLO, "ttft"))
        legacy = summarize(
            [dict(row, ttft_ms=3_000) for row in rows[:2]], 2.0, 1,
            input_tokens=1_000, cache_ratio=0.90,
            slo={"ttft_ms": 3_000, "strict_ttft": True, "tpot_ms": 20, "min_success_rate": 1},
        )
        self.assertFalse(legacy["eligible"])
        legacy_missing_strict = {"ttft_ms": 1_000}
        self.assertTrue(percentile_under_slo(1_000, legacy_missing_strict, "ttft"))
        self.assertFalse(percentile_under_slo(
            1_000, dict(legacy_missing_strict, strict_ttft=True), "ttft",
        ))

        captured = []

        def fake_generate(url, content, output, timeout, **kwargs):
            captured.append(kwargs)
            time.sleep(0.2)
            return {"prompt_tokens": 1, "cached_tokens": 1, "output_tokens": output,
                    "ttft_ms": 1.0, "tpot_ms": 1.0}

        with patch("cache_search.generate", side_effect=fake_generate):
            measure_open_loop_uniform(
                "http://localhost", [("r0", [1]), ("r1", [2])], qps=50,
                max_in_flight=1, timeout=1, output=2,
            )
        self.assertTrue(all(call.get("scheduled_start") is not None for call in captured))
        targets = sorted(call["scheduled_start"] for call in captured)
        self.assertGreater(len(targets), 1)
        # The second request waits ~0.2 s in the single-worker pool, but its
        # planned start is still one 50 req/s slot after the first.
        self.assertLessEqual(targets[1] - targets[0], 0.05)

        captured.clear()
        with patch("cache_search.random.Random.expovariate", return_value=0.2), \
                patch("cache_search.generate", side_effect=fake_generate):
            measure_open_loop_poisson(
                "http://localhost", [("r0", [1]), ("r1", [2])], qps=5,
                max_in_flight=1, timeout=1, output=2, request_count=2,
            )
        targets = sorted(call["scheduled_start"] for call in captured)
        self.assertGreater(len(targets), 1)
        self.assertLessEqual(targets[1] - targets[0], 0.25)

    def test_customer_1211_ttft_stability_definition(self):
        replay = {}
        for name in ("r36", "t3a2", "t3d", "t3e", "t3f"):
            raw = [json.loads(line) for line in
                   (HERE / f"fixtures/{name}-load.jsonl").read_text().splitlines()]
            rows = normalize_customer_rows(raw)
            replay[name] = summarize(
                rows, 60.0, 128, gpus=64, slo=CUSTOMER_SLO, input_tokens=58_800,
                cache_ratio=0.98, cache_per_request=True,
                fresh_token_range=(400, 500), ttft_bucket_s=10.0,
            )
        # 34 req/s exceeds the 6 s TTFT P90 line.  The bucket series is a high
        # plateau, so the failure is latency, not a fabricated trend result.
        self.assertGreater(replay["t3a2"]["p90_ttft_ms"], 6_000.0)
        self.assertFalse(replay["t3a2"]["valid"])
        # 36 req/s is the real positive: P90 is high and requests keep piling up.
        self.assertGreater(replay["r36"]["p90_ttft_ms"], 6_000.0)
        self.assertTrue(replay["r36"]["ttft_sustained_rise"])
        self.assertGreater(replay["r36"]["ttft_trend"]["gain_ratio"], 0.80)
        self.assertGreaterEqual(replay["r36"]["ttft_trend"]["r_squared"], 0.90)
        self.assertFalse(replay["r36"]["valid"])
        for name in ("t3d", "t3e", "t3f"):
            self.assertLessEqual(replay[name]["p90_ttft_ms"], 6_000.0)
            self.assertFalse(replay[name]["ttft_sustained_rise"])
            self.assertTrue(replay[name]["valid"], name)

        rising = [
            {"start_s": index * 10, "end_s": (index + 1) * 10, "samples": 10,
             "p90_ttft_ms": value}
            for index, value in enumerate([1_000, 1_200, 1_500, 1_900, 2_400, 3_000, 3_700])
        ]
        self.assertTrue(ttft_sustained_rise(rising))
        # The normalized full-span gain is independent of run length: a long
        # monotonic climb and a shorter one both cross the same threshold.
        for points in (12, 30):
            long_rise = [
                {"p90_ttft_ms": 1_000 + index * (4_000 / (points - 1))}
                for index in range(points)
            ]
            self.assertTrue(ttft_sustained_rise(long_rise), points)
        accelerating = [
            {"p90_ttft_ms": 1_000 + index * index * 20}
            for index in range(12)
        ]
        jittery = [
            {"p90_ttft_ms": value + (120 if index % 2 else -80)}
            for index, value in enumerate(
                [1_000 + index * 240 for index in range(12)]
            )
        ]
        self.assertTrue(ttft_sustained_rise(accelerating))
        self.assertTrue(ttft_sustained_rise(jittery))
        # A high-gain but poorly fit sawtooth must not pass the R^2 gate.
        self.assertFalse(ttft_sustained_rise([
            {"p90_ttft_ms": value}
            for value in [1_000, 1_500, 1_400, 2_600, 2_300, 3_600]
        ]))
        plateau = [
            {"start_s": index * 10, "end_s": (index + 1) * 10, "samples": 10,
             "p90_ttft_ms": value}
            for index, value in enumerate([1_000, 1_000, 1_002, 999, 1_001, 998, 1_000])
        ]
        self.assertFalse(ttft_sustained_rise(plateau))

        # Buckets use planned arrival time, not completion time.
        timed = [
            {"ttft_ms": 100, "started_rel_s": 0.5, "finished_rel_s": 95.0},
            {"ttft_ms": 200, "started_rel_s": 20.5, "finished_rel_s": 21.0},
        ]
        buckets = ttft_bucket_p90(timed, bucket_s=10.0)
        self.assertEqual([bucket["start_s"] for bucket in buckets], [0, 20])

        rising_rows = []
        for bucket_index, value in enumerate([1_000, 1_500, 2_000, 2_500, 3_000, 3_500]):
            for offset in range(10):
                rising_rows.append({
                    "prompt_tokens": 1_000, "cached_tokens": 990,
                    "output_tokens": 8, "ttft_ms": value,
                    "tpot_ms": 10.0,
                    "started_rel_s": bucket_index * 10 + offset * 0.1,
                    "finished_rel_s": bucket_index * 10 + offset * 0.1 + 1,
                })
        rising_metrics = summarize(
            rising_rows, 60.0, 1, input_tokens=1_000, cache_ratio=0.98,
            slo=CUSTOMER_SLO, cache_per_request=True,
            fresh_token_range=(0, 20), ttft_bucket_s=10.0,
        )
        self.assertTrue(rising_metrics["ttft_sustained_rise"])
        self.assertFalse(rising_metrics["valid"])

    def test_customer_1211_chat_completions_request_shape(self):
        captured = {}

        class FakeResponse:
            status = 200

            def __iter__(self):
                return iter([
                    b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n',
                    b'data: {"choices":[{"delta":{"content":"answer"}}]}\n',
                    b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,'
                    b'"prompt_tokens_details":{"cached_tokens":8}}}\n',
                    b"data: [DONE]\n",
                ])

            def read(self, _size):
                return b""

        def fake_stream(_url, body, _deadline, route="/generate", **kwargs):
            captured["body"] = body
            captured["route"] = route
            captured["api_key"] = kwargs.get("api_key")
            return nullcontext(FakeResponse())

        with patch("cache_search.stream_response", side_effect=fake_stream), \
                patch("cache_search.time.monotonic",
                      side_effect=[100.5, 101.0, 101.4, 101.5, 101.8, 102.0]):
            row = chat_generate(
                "http://localhost", "document tail", 128, timeout=120,
                model="glm53-flash", scheduled_start=100.0, api_key="s3cret",
            )
        self.assertEqual(captured["route"], "/v1/chat/completions")
        self.assertEqual(captured["body"]["model"], "glm53-flash")
        self.assertEqual(captured["body"]["messages"], [{"role": "user", "content": "document tail"}])
        self.assertEqual(captured["body"]["max_tokens"], 128)
        self.assertEqual(captured["body"]["temperature"], 0.6)
        self.assertTrue(captured["body"]["stream"])
        self.assertTrue(captured["body"]["stream_options"]["include_usage"])
        self.assertNotIn("ignore_eos", captured["body"])
        self.assertEqual(captured["api_key"], "s3cret")
        # The first reasoning chunk starts TTFT; the later content chunk does not.
        self.assertEqual(row["ttft_ms"], 1_000.0)
        # usage, not the two visible chunks, is authoritative for token count.
        self.assertEqual(row["output_tokens"], 5)
        # TPOT uses four token intervals, not the two stream chunks.
        self.assertEqual(row["tpot_ms"], 250.0)
        self.assertEqual(row["completion_le_1"], False)

    def test_completion_le_1_is_counted_but_excluded_from_tpot(self):
        rows = [
            {"prompt_tokens": 1_000, "cached_tokens": 990, "output_tokens": 8,
             "ttft_ms": 100, "tpot_ms": 10.0},
            {"prompt_tokens": 1_000, "cached_tokens": 990, "output_tokens": 1,
             "ttft_ms": 100, "tpot_ms": None, "completion_le_1": True,
             "tpot_excluded": True},
        ]
        metrics = summarize(
            rows, 10.0, 2, input_tokens=1_000, cache_ratio=0.98,
            slo=CUSTOMER_SLO, cache_per_request=True,
        )
        self.assertTrue(metrics["eligible"])
        self.assertEqual(metrics["completion_le_1"], 1)
        self.assertEqual(metrics["failure_reasons"]["tpot_slo"], 0)
        low_fresh = summarize(
            [{"prompt_tokens": 1_000, "cached_tokens": 864, "output_tokens": 8,
              "ttft_ms": 100, "tpot_ms": 10.0}],
            10.0, 1, input_tokens=1_000, cache_ratio=0.80,
            slo=CUSTOMER_SLO, cache_per_request=True, fresh_token_range=(400, 500),
        )
        self.assertEqual(low_fresh["fresh_tokens_median"], 136.0)
        self.assertFalse(low_fresh["fresh_tokens_valid"])
        self.assertFalse(low_fresh["valid"])

    def test_customer_1211_main_wires_chat_and_legacy_defaults(self):
        emitted = []
        measure_calls = []

        def fake_closed(_url, requests, concurrency, timeout, output=1_024, **kwargs):
            measure_calls.append({
                "requests": len(requests), "concurrency": concurrency,
                "timeout": timeout, "output": output, **kwargs,
            })
            return ([{"prompt_tokens": 1_000, "cached_tokens": 990,
                      "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10}], 1.0)

        def fake_open(_url, requests, qps, max_in_flight, timeout, output=1_024,
                      request_count=None, **kwargs):
            measure_calls.append({
                "requests": request_count, "qps": qps, "max_in_flight": max_in_flight,
                "timeout": timeout, "output": output, **kwargs,
            })
            return ([{"prompt_tokens": 1_000, "cached_tokens": 990,
                      "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10}], 1.0)

        def fake_prime(*_args, **kwargs):
            emitted.append(("prime", kwargs))
            return True

        def fake_text_request(_self, namespace, _concurrency, index,
                              approx_tokens=None, lane=None):
            return f"{namespace}-{index}", "tiny document"

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text(" ".join(f"word{index}" for index in range(47_000)))
            with patch("cache_search.prime_and_probe", side_effect=fake_prime), \
                    patch("cache_search.discover_prime_ranks", return_value=[None]), \
                    patch("cache_search.measure_closed_loop", side_effect=fake_closed), \
                    patch("cache_search.measure_open_loop_uniform", side_effect=fake_open), \
                    patch("cache_search.Workload.request_text_with_id", new=fake_text_request), \
                    patch("cache_search.emit", side_effect=lambda **row: emitted.append(row)):
                from cache_search import main as cache_main
                rc = cache_main([
                    "--preset", "customer-1211", "--text-file", str(corpus),
                    "--rounds", "1", "--concurrency", "4", "--qps", "2",
                ])
        self.assertEqual(rc, 0)
        prime = next(event for event in emitted if isinstance(event, tuple) and event[0] == "prime")
        self.assertTrue(prime[1]["chat"])
        customer_calls = [call for call in measure_calls if call["requests"] > 4]
        self.assertTrue(customer_calls)
        self.assertTrue(all(call["chat"] is True and call["ignore_eos"] is False
                            for call in customer_calls))
        self.assertTrue(all(call["timeout"] == 120.0 for call in measure_calls))

        emitted.clear()
        measure_calls.clear()
        with patch("cache_search.prime_and_probe", side_effect=fake_prime), \
                patch("cache_search.measure_closed_loop", side_effect=fake_closed), \
                patch("cache_search.measure_open_loop_uniform", side_effect=fake_open), \
                patch("cache_search.Workload.request_text_with_id", new=fake_text_request), \
                patch("cache_search.emit", side_effect=lambda **row: emitted.append(row)):
            from cache_search import main as cache_main
            rc = cache_main(["--rounds", "1", "--concurrency", "4", "--min-requests", "1"])
        self.assertEqual(rc, 0)
        legacy_calls = [call for call in measure_calls if call["requests"] == 8]
        self.assertTrue(legacy_calls)
        self.assertTrue(all(call["chat"] is False and call["ignore_eos"] is True
                            for call in legacy_calls))
        self.assertTrue(all(call["timeout"] == 300.0 for call in legacy_calls))
        workload = next(event for event in emitted
                         if isinstance(event, dict) and event.get("phase") == "workload")
        self.assertEqual(workload["arrival_mode"], "closed_loop")
        self.assertEqual(workload["slo"]["percentile"], 95)
        self.assertTrue(workload["slo"]["strict_ttft"])

    def test_customer_main_samples_in_window_and_never_uses_postrun_snapshot(self):
        emitted = []
        sampler_box = {}

        class FakeSampler:
            def __init__(self, urls, interval=1.0, api_key=None):
                self.urls = urls
                self.api_key = api_key
                self.snapshots = [{
                    "ts": 0.0, "token_usage": 0.99,
                    "num_decode_prealloc_queue_reqs": 99,
                    "kv_used_tokens": 1, "kv_total_tokens_per_rank": 2,
                }]
                self.attempts = 2
                self.failures = 0
                self.started = self.stopped = False
                sampler_box["sampler"] = self

            def start(self):
                self.started = True

            def stop(self):
                self.stopped = True

        def fake_open(_url, requests, qps, max_in_flight, timeout, output=1_024,
                      request_count=None, **kwargs):
            sampler_box["sampler"].snapshots.append({
                "ts": time.time(), "token_usage": 0.50,
                "num_decode_prealloc_queue_reqs": 3,
                "kv_used_tokens": 500, "kv_total_tokens_per_rank": 1000,
            })
            return ([{
                "prompt_tokens": 1_000, "cached_tokens": 990,
                "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10,
            }], 1.0)

        def fake_closed(*_args, **_kwargs):
            return ([{
                "prompt_tokens": 1_000, "cached_tokens": 990,
                "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10,
            }], 0.5)

        def fake_prime(*_args, **_kwargs):
            return True

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text(" ".join(f"word{index}" for index in range(47_000)))
            with patch("cache_search.PDTelemetrySampler", FakeSampler), \
                    patch("cache_search.prime_and_probe", side_effect=fake_prime), \
                    patch("cache_search.measure_closed_loop", side_effect=fake_closed), \
                    patch("cache_search.measure_open_loop_uniform", side_effect=fake_open), \
                    patch("cache_search.Workload.request_text_with_id",
                          side_effect=lambda ns, c, i, **_k: (f"{ns}-{i}", "doc")), \
                    patch("cache_search.LOCAL_HTTP.open",
                          side_effect=AssertionError("post-run metrics fallback")), \
                    patch("cache_search.emit", side_effect=lambda **row: emitted.append(row)):
                from cache_search import main as cache_main
                rc = cache_main([
                    "--preset", "customer-1211", "--text-file", str(corpus),
                    "--rounds", "1", "--concurrency", "4", "--qps", "2",
                    "--metrics-url", "http://decode/metrics", "--api-key", "s3cret",
                ])
        self.assertEqual(rc, 0)
        sampler = sampler_box["sampler"]
        self.assertTrue(sampler.started)
        self.assertTrue(sampler.stopped)
        self.assertEqual(sampler.api_key, "s3cret")
        summary = next(row for row in emitted if row.get("phase") == "round_summary")
        telemetry = summary["metrics"]["pd_telemetry"]
        # The pre-run 99% sample is outside round_windows; the in-round 50%
        # sample is the only eligible peak.  A direct post-run read would have
        # raised through the LOCAL_HTTP.open patch.
        self.assertEqual(telemetry["decode_kv_pool_peak_pct"], 50.0)
        self.assertEqual(telemetry["decode_kv_alloc_wait_queue_peak"], 3.0)
        self.assertEqual(telemetry["pd_sampler_attempts"], 2)
        self.assertEqual(telemetry["pd_sampler_failures"], 0)
        self.assertFalse(telemetry["pd_sampler_all_failed"])
        self.assertNotIn("s3cret", json.dumps(emitted))

    def test_customer_main_emits_warning_when_all_pd_samples_fail(self):
        emitted = []

        class FailedSampler:
            def __init__(self, _urls, interval=1.0, api_key=None):
                self.snapshots = []
                self.attempts = 3
                self.failures = 3

            def start(self):
                return None

            def stop(self):
                return None

        def fake_measure(*_args, **_kwargs):
            return ([{"prompt_tokens": 1_000, "cached_tokens": 990,
                      "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10}], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text(" ".join(f"word{index}" for index in range(47_000)))
            with patch("cache_search.PDTelemetrySampler", FailedSampler), \
                    patch("cache_search.prime_and_probe", return_value=True), \
                    patch("cache_search.measure_closed_loop", side_effect=fake_measure), \
                    patch("cache_search.measure_open_loop_uniform", side_effect=fake_measure), \
                    patch("cache_search.Workload.request_text_with_id",
                          side_effect=lambda ns, c, i, **_k: (f"{ns}-{i}", "doc")), \
                    patch("cache_search.LOCAL_HTTP.open",
                          side_effect=AssertionError("post-run metrics fallback")), \
                    patch("cache_search.emit", side_effect=lambda **row: emitted.append(row)):
                from cache_search import main as cache_main
                rc = cache_main([
                    "--preset", "customer-1211", "--text-file", str(corpus),
                    "--rounds", "1", "--concurrency", "4", "--qps", "2",
                    "--metrics-url", "http://decode/metrics",
                ])
        self.assertEqual(rc, 0)
        warning = next(row for row in emitted if row.get("warning") == "all_pd_metrics_samples_failed")
        self.assertEqual(warning["pd_sampler_attempts"], 3)
        self.assertEqual(warning["pd_sampler_failures"], 3)

    def test_poisson_default_qps_is_wired_when_qps_is_omitted(self):
        calls = []
        emitted = []

        def fake_closed(*_args, **_kwargs):
            return ([{"prompt_tokens": 1_000, "cached_tokens": 990,
                      "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10}], 1.0)

        def fake_open(_url, requests, qps, max_in_flight, timeout, output=1_024,
                      request_count=None, **kwargs):
            calls.append((qps, max_in_flight, request_count, kwargs))
            return ([{"prompt_tokens": 1_000, "cached_tokens": 990,
                      "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10}], 1.0)

        with patch("cache_search.prime_and_probe", return_value=True), \
                patch("cache_search.measure_closed_loop", side_effect=fake_closed), \
                patch("cache_search.measure_open_loop_poisson", side_effect=fake_open), \
                patch("cache_search.emit", side_effect=lambda **row: emitted.append(row)):
            from cache_search import main as cache_main
            rc = cache_main([
                "--arrival-mode", "poisson", "--concurrency", "16",
                "--min-requests", "1", "--rounds", "1",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(calls[0][0], default_poisson_qps(16, 0.0))
        self.assertEqual(calls[0][1], 64)
        workload = next(row for row in emitted if row.get("phase") == "workload")
        self.assertEqual(workload["arrival_mode"], "poisson")

    def test_customer_chat_hit_ratio_uses_successful_prompt_tokens(self):
        rows = [
            {"prompt_tokens": 2_000, "cached_tokens": 1_900,
             "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10},
            {"prompt_tokens": 3_000, "cached_tokens": 3_000,
             "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10},
            {"error": "incomplete_stream"},
        ]
        actual = summarize(
            rows, 1.0, 1, input_tokens=2_000, cache_ratio=0.98,
            slo=CUSTOMER_SLO, hit_ratio_mode="actual",
        )
        nominal = summarize(
            rows, 1.0, 1, input_tokens=2_000, cache_ratio=0.90,
            slo=CUSTOMER_SLO, hit_ratio_mode="nominal",
        )
        self.assertEqual(actual["cache_hit_ratio"], 4_900 / 5_000)
        self.assertEqual(nominal["cache_hit_ratio"], 4_900 / (2_000 * 3))

    def test_customer_round_interval_is_30_seconds_between_rounds(self):
        sleeps = []
        emitted = []

        def fake_closed(*_args, **_kwargs):
            return ([{"prompt_tokens": 1_000, "cached_tokens": 990,
                      "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10}], 1.0)

        def fake_open(*_args, **_kwargs):
            return ([{"prompt_tokens": 1_000, "cached_tokens": 990,
                      "output_tokens": 8, "ttft_ms": 100, "tpot_ms": 10}], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text(" ".join(f"word{index}" for index in range(47_000)))
            with patch("cache_search.prime_and_probe", return_value=True), \
                    patch("cache_search.measure_closed_loop", side_effect=fake_closed), \
                    patch("cache_search.measure_open_loop_uniform", side_effect=fake_open), \
                    patch("cache_search.Workload.request_text_with_id",
                          side_effect=lambda ns, c, i, **_k: (f"{ns}-{i}", "doc")), \
                    patch("cache_search.time.sleep", side_effect=lambda value: sleeps.append(value)), \
                    patch("cache_search.emit", side_effect=lambda **row: emitted.append(row)):
                from cache_search import main as cache_main
                rc = cache_main([
                    "--preset", "customer-1211", "--text-file", str(corpus),
                    "--rounds", "2", "--concurrency", "4", "--qps", "2",
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(sleeps, [30.0])
        rounds = [row for row in emitted if row.get("phase") == "measurement"]
        self.assertEqual(len(rounds), 2)

    def test_customer_1211_per_level_qps_and_client_cpu_accounting(self):
        self.assertEqual(
            qps_by_level([8, 16, 32, 64], [20.0]),
            [20.0, 20.0, 20.0, 20.0],
        )
        self.assertEqual(
            qps_by_level([8, 16, 32, 64], [5.0, 10.0, 20.0]),
            [5.0, 10.0, 20.0, 20.0],
        )
        # Repeated concurrency labels are index-paired, not silently collapsed.
        self.assertEqual(
            qps_by_level([128, 128, 128], [20.0, 25.0, 30.0]),
            [20.0, 25.0, 30.0],
        )
        self.assertEqual(
            client_cpu_usage(4.0, 2.0, nproc=16),
            {"client_cpu_s": 4.0, "client_cpu_cores_avg": 2.0,
             "client_saturated": True, "nproc": 16},
        )
        self.assertFalse(client_cpu_usage(0.4, 2.0, nproc=16)["client_saturated"])
        self.assertIsNone(client_cpu_usage(1.0, 0.0, nproc=8)["client_cpu_cores_avg"])
        self.assertFalse(client_cpu_usage(1.0, 0.0, nproc=8)["client_saturated"])
        # v6 Poisson defaults are preserved when the new --qps/--max-in-flight are absent.
        self.assertAlmostEqual(default_poisson_qps(16, 100.0), 10.0)
        self.assertEqual(default_max_in_flight("poisson", 16, [8, 16, 32]), 64)
        self.assertEqual(default_max_in_flight("closed_loop", 16, [8, 16, 32]), 256)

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

        def fake_stream(_url, body, _deadline, route="/generate", **_kwargs):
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

    def test_pd_telemetry_real_log_fields_split_and_window_filter(self):
        prefill_log = (HERE / "fixtures/pd-prefill-t3a2.log").read_text()
        decode_log = (HERE / "fixtures/pd-decode-pd20.log").read_text()

        stats = parse_req_time_stats([prefill_log, decode_log])
        self.assertEqual(stats["counts"], {"prefill": 100, "decode": 120})
        self.assertAlmostEqual(stats["prefill_cached_input_len_median"], 58_880.0)
        self.assertAlmostEqual(stats["prefill_input_len_median"], 59_087.0)
        self.assertAlmostEqual(stats["prefill_bootstrap_wait_p50_ms"], 4_170.35, places=2)
        self.assertAlmostEqual(stats["decode_alloc_wait_p90_ms"], 1.22, places=2)
        self.assertIsNotNone(stats["prefill_transfer_mb_median"])
        # Real D ReqTimeStats has cached_input_len but not decode_prefix_len.  The
        # former is P-side cache telemetry and must not be attributed to D.
        self.assertIsNone(stats["decode_prefix_len_median"])
        decode_only = parse_req_time_stats([decode_log])
        self.assertIsNone(decode_only["prefill_cached_input_len_median"])
        self.assertIsNone(decode_only["decode_prefix_len_median"])

        # Window filtering removes the earlier cold-start rows from a 60-second run.
        narrow = parse_req_time_stats(
            [prefill_log], windows=[(1_797_046_200.0, 1_797_046_206.0)],
        )
        self.assertGreater(narrow["counts"]["prefill"], 0)
        self.assertLess(narrow["counts"]["prefill"], stats["counts"]["prefill"])
        self.assertTrue(all(
            1_797_046_200.0 <= row["entry_time"] <= 1_797_046_206.0
            for row in narrow["requests"]["prefill"]
        ))

        sampler = (HERE / "fixtures/pd-sampler-t3a2.csv").read_text()
        samples = parse_pd_sampler_csv(sampler, kv_total_ranks=8)
        self.assertTrue(samples)
        self.assertAlmostEqual(max(sample["kv_total_tokens_per_rank"] for sample in samples),
                               965_888.0)
        telemetry = parse_pd_telemetry(
            [], [prefill_log], sampler_samples=samples,
            windows=[(1_797_046_161.0, 1_797_046_221.0)],
        )
        self.assertAlmostEqual(telemetry["decode_kv_pool_peak_pct"], 99.0)
        self.assertEqual(telemetry["decode_kv_pool_used_tokens"], 958_208.0)
        self.assertEqual(telemetry["decode_kv_pool_capacity_tokens"], 965_888.0)
        self.assertEqual(telemetry["decode_kv_alloc_wait_queue_peak"], 22.0)
        self.assertAlmostEqual(telemetry["prefill_bootstrap_wait_p50_ms"], 4_170.35, places=2)

        # Idle samples before the load must not become the named "peak".
        idle = parse_pd_telemetry(
            [], [], sampler_samples=samples,
            windows=[(1_797_046_138.0, 1_797_046_150.0)],
        )
        self.assertEqual(idle["decode_kv_pool_peak_pct"], 0.0)
        self.assertEqual(idle["decode_kv_alloc_wait_queue_peak"], 0.0)

    def test_pd_sampler_keeps_only_compact_gauges_with_auth(self):
        sampler = PDTelemetrySampler(
            ["http://decode-a/metrics", "http://decode-b/metrics"],
            interval=0.2, api_key="s3cret",
        )
        texts = [
            'sglang:token_usage{model_name="m"} 0.99\n'
            "sglang:num_decode_prealloc_queue_reqs 22\n"
            "sglang:num_decode_transfer_queue_reqs 999\n"
            "sglang:kv_used_tokens 958208\n"
            "sglang:max_total_num_tokens 965888\n"
            "sglang:cache_hit_rate 0.97\n"
            "sglang:mamba_used_tokens 300\n"
            "sglang:mamba_available_tokens 88\n",
            "sglang:token_usage 0.98\n",
        ]
        opened = []

        class Response:
            status = 200

            def __init__(self, text):
                self.text = text

            def read(self):
                return self.text.encode()

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def open_url(request, timeout):
            opened.append((request, timeout))
            return Response(texts[len(opened) - 1])

        with patch("cache_search.LOCAL_HTTP.open", side_effect=open_url):
            sampler._fetch_once()
        self.assertEqual(sampler.attempts, 2)
        self.assertEqual(sampler.failures, 0)
        self.assertNotIn("text", sampler.snapshots[0])
        self.assertEqual(sampler.snapshots[0]["token_usage"], 0.99)
        self.assertEqual(sampler.snapshots[0]["num_decode_prealloc_queue_reqs"], 22)
        self.assertEqual(sampler.snapshots[0]["kv_used_tokens"], 958_208.0)
        self.assertEqual(sampler.snapshots[0]["kv_total_tokens_per_rank"], 965_888.0)
        self.assertEqual(sampler.snapshots[0]["mamba_used_tokens"], 300.0)
        self.assertNotIn("num_decode_transfer_queue_reqs", sampler.snapshots[0])
        self.assertTrue(all(isinstance(snapshot["ts"], float) for snapshot in sampler.snapshots))
        self.assertEqual(
            opened[0][0].get_header("Authorization"),
            "Bearer s3cret",
        )

    def test_pd_metrics_total_failure_is_counted_and_explicit(self):
        sampler = PDTelemetrySampler(["http://decode-a/metrics"], api_key="s3cret")
        with patch("cache_search.LOCAL_HTTP.open", side_effect=OSError("offline")):
            sampler._fetch_once()
        self.assertEqual((sampler.attempts, sampler.failures), (1, 1))
        self.assertEqual(sampler.snapshots, [])
        with patch("cache_search.LOCAL_HTTP.open", side_effect=AssertionError("post-run read")):
            telemetry = collect_pd_telemetry(
                ["http://decode-a/metrics"], [], windows=[(100.0, 200.0)],
                sampler_snapshots=sampler.snapshots,
                sampler_attempts=sampler.attempts,
                sampler_failures=sampler.failures,
            )
        self.assertEqual(telemetry["pd_sampler_attempts"], 1)
        self.assertEqual(telemetry["pd_sampler_failures"], 1)
        self.assertTrue(telemetry["pd_sampler_all_failed"])
        self.assertEqual(telemetry["pd_sampler_warning"], "all_pd_metrics_samples_failed")
        self.assertIsNone(telemetry["decode_kv_pool_peak_pct"])

    def test_pd_bottleneck_replay_from_real_rows_logs_and_sampler(self):
        raw = [json.loads(line) for line in
               (HERE / "fixtures/t3a2-load.jsonl").read_text().splitlines()]
        rows = normalize_customer_rows(raw)
        metrics = summarize(
            rows, 60.0, 128, gpus=64, slo=CUSTOMER_SLO, input_tokens=58_800,
            cache_ratio=0.98, cache_per_request=True,
            fresh_token_range=(400, 500), ttft_bucket_s=10.0,
        )
        self.assertGreaterEqual(metrics["p90_ttft_ms"], 6_900.0)
        self.assertEqual(metrics["fresh_tokens_median"], 457.0)

        telemetry = collect_pd_telemetry(
            [], [str(HERE / "fixtures/pd-prefill-t3a2.log")],
            sampler_csv_texts=[(HERE / "fixtures/pd-sampler-t3a2.csv").read_text()],
            sampler_kv_total_ranks=8,
            windows=[(1_797_046_161.0, 1_797_046_221.0)],
        )
        self.assertAlmostEqual(telemetry["decode_kv_pool_peak_pct"], 99.0)
        self.assertEqual(telemetry["decode_kv_pool_capacity_tokens"], 965_888.0)
        self.assertEqual(telemetry["decode_kv_alloc_wait_queue_peak"], 22.0)
        self.assertAlmostEqual(telemetry["prefill_cached_input_len_median"], 58_880.0)
        self.assertAlmostEqual(telemetry["prefill_bootstrap_wait_p50_ms"], 4_170.35, places=2)
        metrics.update({key: value for key, value in telemetry.items() if value is not None})
        one_diag = diagnose_bottleneck(rows, metrics, CUSTOMER_SLO)
        self.assertEqual(one_diag["primary"], "decode_kv_pool")

        # 2P2D only has a server-phase fragment locally.  The summary-only record
        # documents the client numbers but is never used as the sole bottleneck
        # evidence.
        summary_only = json.loads(
            (HERE / "fixtures/2p2d-fixed48-summary-only.json").read_text()
        )
        self.assertEqual(summary_only["evidence_level"], "summary-only")
        self.assertTrue(summary_only["not_for_bottleneck_decision"])
        phase = parse_req_time_stats([
            (HERE / "fixtures/pd-2p2d-fixed48.log").read_text(),
        ])
        self.assertEqual(phase["counts"], {"prefill": 13, "decode": 13})
        self.assertLess(phase["prefill_bootstrap_wait_p50_ms"], 10.0)
        self.assertLess(phase["decode_alloc_wait_p90_ms"], 10.0)

        mutated = propose_next_mutation(
            {"topology": {"mode": "pd", "prefill_replicas": 1, "decode_replicas": 7}},
            {"bottleneck": {"primary": "decode_kv_pool"}}, gpu_budget=64,
        )
        self.assertEqual(mutated["action"], "relieve_decode_kv_pool")
        self.assertIn("decode_flags", mutated["suggested_changes"])
        self.assertNotEqual(mutated["action"], "scale_prefill_replicas")
        self.assertNotIn("decode_mem_fraction_delta", mutated["suggested_changes"])
        self.assertEqual(
            mutated["suggested_changes"]["decode_env"],
            {"SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
             "SGLANG_DSHARE_PROMPT_MAMBA": "1"},
        )
        self.assertFalse(any("=" in flag for flag in mutated["suggested_changes"]["decode_flags"]))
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
        b5_issues = validate_h100_candidate(b5, gpu_budget=64)
        pd_issues = validate_h100_candidate(one_p7d, gpu_budget=64)
        self.assertFalse([issue for issue in b5_issues if issue.severity in ("warning", "error")])
        self.assertFalse([issue for issue in pd_issues if issue.severity in ("warning", "error")])
        self.assertTrue(all(issue.severity == "info" for issue in pd_issues))
        self.assertEqual([issue.rule for issue in pd_issues], ["mamba_slots_cap_running_requests"])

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

        # MTP/NEXTN memory cap is a hard error at 0.80+, not merely at 0.95.
        too_high = {
            "topology": "aggregated",
            "flags": ["--speculative-algorithm", "NEXTN", "--mem-fraction-static", "0.95"],
        }
        self.assertEqual(
            [issue.rule for issue in validate_h100_candidate(too_high, gpu_budget=8)
             if issue.rule == "mtp_mem_fraction_over_075"],
            ["mtp_mem_fraction_over_075"],
        )

        # write_through is only safe when the working set exceeds the HBM pool.
        fits_hbm = {
            "topology": "aggregated",
            "flags": ["--enable-hierarchical-cache", "--hicache-write-policy", "write_through"],
            "working_set_tokens": 100_000, "hbm_kv_pool_tokens": 1_000_000,
        }
        self.assertIn(
            "kda_write_through_hicache_collapse",
            [issue.rule for issue in validate_h100_candidate(fits_hbm, gpu_budget=8)],
        )
        exceeds_hbm = dict(fits_hbm, working_set_tokens=2_000_000)
        self.assertNotIn(
            "kda_write_through_hicache_collapse",
            [issue.rule for issue in validate_h100_candidate(exceeds_hbm, gpu_budget=8)],
        )

        # expandable_segments is an MTP hint, not an unconditional aggregate rule.
        no_spec = {"topology": "aggregated", "flags": [], "env": {}}
        self.assertNotIn(
            "agg_expandable_segments_recommended",
            [issue.rule for issue in validate_h100_candidate(no_spec, gpu_budget=8)],
        )
        with_spec = {"topology": "aggregated",
                     "flags": ["--speculative-algorithm", "NEXTN"], "env": {}}
        self.assertIn(
            "agg_expandable_segments_recommended",
            [issue.rule for issue in validate_h100_candidate(with_spec, gpu_budget=8)],
        )

        # Wide-EP16 must not be born with an empty router flag list.
        wide = next(c for c in plan["candidates"] if c["id"].startswith("sglang/wide-ep16"))
        self.assertIn("--dp-aware", wide["router_flags"])
        self.assertFalse(any(issue["rule"] == "router_requires_dp_aware"
                             for issue in wide["validation"]["issues"]))

        # Mamba capacity is a slot count: 388 slots / 5 per request = 77
        # requests, so 64 running is fine and 128 gets an INFO hint.
        base = {
            "topology": "aggregated", "mamba_slots_capacity": 388,
            "mamba_state_slots_per_request": 5,
            "flags": ["--max-running-requests", "64"],
        }
        self.assertNotIn(
            "mamba_slots_cap_running_requests",
            [issue.rule for issue in validate_h100_candidate(base, gpu_budget=8)],
        )
        capped = dict(base, flags=["--max-running-requests", "128"])
        capped_issues = validate_h100_candidate(capped, gpu_budget=8)
        self.assertEqual([issue.rule for issue in capped_issues
                          if issue.rule == "mamba_slots_cap_running_requests"],
                         ["mamba_slots_cap_running_requests"])
        self.assertTrue(all(issue.severity == "info" for issue in capped_issues
                            if issue.rule == "mamba_slots_cap_running_requests"))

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
        self.assertTrue(plan["router_started_after_worker_health"])
        self.assertIn("initContainers", plan["main_router_pod"]["spec"])
        for feeder in plan["feeder_router_pods"]:
            command = feeder["spec"]["containers"][0]["command"]
            worker_urls = command[command.index("--worker-urls") + 1:]
            # v6 feeder route is Prefill + the first Decode, not Prefill-only.
            self.assertEqual(len(worker_urls), 2)
            self.assertIn("192.0.2.13", worker_urls[1])

        round_robin = render_pd_arm(
            "pd-round-robin",
            [("gpu-node-0", "192.0.2.11"), ("gpu-node-1", "192.0.2.12")],
            [("gpu-node-2", "192.0.2.13")],
            39300, campaign="customer", router_policy="round_robin",
        )
        self.assertEqual(len(round_robin["feeder_router_pods"]), 2)
        self.assertEqual(len(round_robin["prime_urls"]), 2)

    def test_public_material_has_no_internal_paths_or_hosts(self):
        paths = []
        for path in HERE.rglob("*"):
            if not path.is_file():
                continue
            if any(part in {".git", "runs", "__pycache__"} for part in path.parts):
                continue
            if path.name == ".git":
                continue
            paths.append(path)
        self.assertGreater(len(paths), 20)
        self.assertEqual(public_material_violations(paths), [])

        # Negative controls: the scanner must catch a real private address,
        # hostname and absolute home path in a README-like document.
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "README.md"
            bad_ip = ".".join(("10", "20", "10", "56"))
            bad_node = "node" + "232"
            bad_home = "/" + "Users/alice/" + "." + "local/run"
            bad.write_text(
                (HERE / "README.md").read_text() +
                f"\n{bad_ip} {bad_node} {bad_home}\n"
            )
            violations = public_material_violations([bad])
            self.assertTrue(any(item[1] == bad_ip for item in violations))
            self.assertTrue(any(item[1] == r"\bnode\d{3}\b" for item in violations))
            self.assertTrue(any(item[1] == "/" + "Users/" for item in violations))

            safe = Path(tmp) / "fixture.jsonl"
            safe.write_text(
                "127.0.0.1 0.0.0.0 192.0.2.11 198.51.100.7 203.0.113.9\n"
            )
            self.assertEqual(public_material_violations([safe]), [])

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
