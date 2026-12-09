#!/usr/bin/env python3
"""Multi-generation VRSI Promotion, Auto-Rollback, and Adaptive Trial Length controller.

Implements the trusted control-plane promotion protocol from Armil (arXiv:2612.11567):
  - Append-only immutable generation ledger (`lineage.jsonl`) + active pointer (`active.json`)
  - Strict Verify-Before-Promotion invariant: unverified or failed-verification candidates can
    NEVER promote and NEVER raise the speed bar, eliminating Baseline Lockout.
  - Verifiable Goodput objective: scales throughput by verified correctness rate and gates on SLA.
  - Atomic rollback to any prior verified ancestor if canary or dual-seed confirmation regresses.
  - Adaptive trial length planner to avoid wasting GPU-hours on clearly dominated candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any


def config_hash(config: dict[str, Any], code_diff: str = "") -> str:
    payload = {"config": config, "code_diff_sha256": hashlib.sha256(code_diff.encode("utf-8")).hexdigest()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def compute_verifiable_objective(
    metrics: dict[str, Any],
    verify_report: dict[str, Any] | None,
    *,
    objective: str = "pareto_j",
) -> dict[str, Any]:
    """Compute Verifiable Goodput and Verifiable Pareto J gated by verify_report."""
    verified = bool(verify_report and verify_report.get("passed"))
    correct_rate = float(verify_report.get("correct_rate", 0.0)) if verify_report else 0.0
    base_gp = float(
        metrics.get("steady_state_goodput_output_tok_s_per_gpu")
        or metrics.get("goodput_output_tok_s_per_gpu")
        or metrics.get("goodput_output_tok_s")
        or 0.0
    )
    interactivity = float(metrics.get("interactivity_tok_s_per_user") or 0.0)
    if interactivity <= 0 and metrics.get("p95_tpot_ms"):
        interactivity = 1000.0 / float(metrics["p95_tpot_ms"])

    if not verified or not metrics.get("eligible", False):
        verifiable_gp = 0.0
        verifiable_j = 0.0
    else:
        verifiable_gp = round(base_gp * correct_rate, 4)
        verifiable_j = round(verifiable_gp * interactivity, 2)

    score = verifiable_j if objective == "pareto_j" else verifiable_gp
    return {
        "verified": verified,
        "correct_rate": round(correct_rate, 4),
        "verifiable_goodput_out_tok_s_per_gpu": verifiable_gp,
        "verifiable_pareto_j": verifiable_j,
        "objective": objective,
        "score": score,
    }


def adaptive_trial_plan(
    baseline_metrics: dict[str, Any] | None,
    probe_metrics: dict[str, Any],
    *,
    base_requests: int = 48,
    min_requests: int = 16,
    max_requests: int = 96,
    abort_ratio: float = 0.75,
    confirm_ratio: float = 0.95,
) -> dict[str, Any]:
    """Armil-style adaptive trial length: shrink clearly dominated trials, expand frontier candidates."""
    if not probe_metrics.get("eligible", False):
        return {
            "action": "early_abort",
            "recommended_requests": min_requests,
            "recommended_waves": 1,
            "reason": "probe failed SLA eligibility; abort full sweep to save GPU-hours",
        }
    if not baseline_metrics:
        return {
            "action": "standard",
            "recommended_requests": base_requests,
            "recommended_waves": 2,
            "reason": "no prior active baseline; run standard measurement window",
        }
    base_val = float(baseline_metrics.get("pareto_product_j") or baseline_metrics.get("goodput_output_tok_s_per_gpu") or 0.0)
    cand_val = float(probe_metrics.get("pareto_product_j") or probe_metrics.get("goodput_output_tok_s_per_gpu") or 0.0)
    ratio = (cand_val / base_val) if base_val > 0 else 1.0
    if ratio < abort_ratio:
        return {
            "action": "early_abort",
            "recommended_requests": min_requests,
            "recommended_waves": 1,
            "ratio_vs_baseline": round(ratio, 3),
            "reason": f"probe score is {ratio:.2f}x of active baseline (< {abort_ratio:.2f}x); skip full confirmation",
        }
    if ratio >= confirm_ratio:
        return {
            "action": "expand_confirm",
            "recommended_requests": max_requests,
            "recommended_waves": 3,
            "ratio_vs_baseline": round(ratio, 3),
            "reason": f"probe score is {ratio:.2f}x of active baseline (>= {confirm_ratio:.2f}x); expand for high-confidence promotion",
        }
    return {
        "action": "standard",
        "recommended_requests": base_requests,
        "recommended_waves": 2,
        "ratio_vs_baseline": round(ratio, 3),
        "reason": "probe is competitive; run standard measurement window",
    }


class LineageStore:
    """Append-only generation ledger with verified promotion and atomic rollback."""

    def __init__(self, root_dir: Path | str):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.root / "lineage.jsonl"
        self.active_path = self.root / "active.json"

    def history(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        rows = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows

    def active(self) -> dict[str, Any] | None:
        if not self.active_path.exists():
            return None
        return json.loads(self.active_path.read_text(encoding="utf-8"))

    def _append(self, record: dict[str, Any]) -> None:
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _next_gen_id(self) -> str:
        promoted = [r for r in self.history() if r.get("decision") == "promoted"]
        return f"gen_{len(promoted)}"

    def evaluate_and_promote(
        self,
        candidate_id: str,
        config: dict[str, Any],
        verify_report: dict[str, Any] | None,
        metrics: dict[str, Any] | None,
        *,
        code_diff: str = "",
        objective: str = "pareto_j",
        min_improvement_ratio: float = 0.01,
    ) -> dict[str, Any]:
        """Gate a candidate through Verify-Before-Promotion; promote only if verified & superior."""
        cur = self.active()
        parent_id = cur["generation_id"] if cur else None
        cfg_hash = config_hash(config, code_diff)
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        # Hard Gate 1: Independent verification MUST pass before any performance comparison!
        if not verify_report or not verify_report.get("passed"):
            reasons = verify_report.get("failure_reasons", ["missing_verify_report"]) if verify_report else ["missing_verify_report"]
            record = {
                "timestamp": ts,
                "generation_id": None,
                "parent_id": parent_id,
                "candidate_id": candidate_id,
                "config_hash": cfg_hash,
                "verify_digest": verify_report.get("verify_digest") if verify_report else None,
                "verify_passed": False,
                "decision": "rejected_verify",
                "reason": f"Verify-Before-Promotion gate rejected candidate ({', '.join(reasons)}); baseline protected from lockout.",
                "objective_eval": compute_verifiable_objective(metrics or {}, verify_report, objective=objective),
            }
            self._append(record)
            return {"promoted": False, **record}

        # Hard Gate 2: SLA eligibility + verifiable objective evaluation
        eval_info = compute_verifiable_objective(metrics or {}, verify_report, objective=objective)
        if not (metrics and metrics.get("eligible")):
            record = {
                "timestamp": ts,
                "generation_id": None,
                "parent_id": parent_id,
                "candidate_id": candidate_id,
                "config_hash": cfg_hash,
                "verify_digest": verify_report.get("verify_digest"),
                "verify_passed": True,
                "decision": "rejected_sla",
                "reason": "Verified candidate failed performance SLA eligibility.",
                "objective_eval": eval_info,
            }
            self._append(record)
            return {"promoted": False, **record}

        cur_score = float(cur["objective_eval"]["score"]) if cur else 0.0
        new_score = float(eval_info["score"])
        threshold = cur_score * (1.0 + min_improvement_ratio) if cur else 0.0
        if cur is not None and new_score < threshold:
            record = {
                "timestamp": ts,
                "generation_id": None,
                "parent_id": parent_id,
                "candidate_id": candidate_id,
                "config_hash": cfg_hash,
                "verify_digest": verify_report.get("verify_digest"),
                "verify_passed": True,
                "decision": "rejected_perf",
                "reason": f"Score {new_score:.2f} did not beat active {parent_id} threshold {threshold:.2f}.",
                "objective_eval": eval_info,
            }
            self._append(record)
            return {"promoted": False, **record}

        gen_id = self._next_gen_id()
        record = {
            "timestamp": ts,
            "generation_id": gen_id,
            "parent_id": parent_id,
            "candidate_id": candidate_id,
            "config_hash": cfg_hash,
            "config": config,
            "code_diff_sha256": hashlib.sha256(code_diff.encode("utf-8")).hexdigest()[:16] if code_diff else None,
            "verify_digest": verify_report.get("verify_digest"),
            "verify_passed": True,
            "correct_rate": verify_report.get("correct_rate"),
            "metrics": metrics,
            "objective_eval": eval_info,
            "decision": "promoted",
            "reason": f"Verified ({verify_report.get('verify_digest')}) and promoted {gen_id} (score {cur_score:.1f} -> {new_score:.1f}).",
        }
        self._append(record)
        self.active_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        return {"promoted": True, **record}

    def rollback(self, target_gen_id: str | None = None, reason: str = "post-promotion regression") -> dict[str, Any]:
        """Atomically roll back active generation to parent or explicit verified ancestor."""
        cur = self.active()
        if cur is None:
            raise ValueError("No active generation to roll back from")
        promoted_map = {
            r["generation_id"]: r for r in self.history()
            if r.get("decision") == "promoted" and r.get("generation_id")
        }
        target_id = target_gen_id or cur.get("parent_id")
        if not target_id or target_id not in promoted_map:
            raise ValueError(f"Cannot roll back: target generation {target_id!r} not found")
        target = promoted_map[target_id]
        event = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "decision": "rolled_back",
            "from_generation": cur["generation_id"],
            "to_generation": target_id,
            "reason": reason,
        }
        self._append(event)
        self.active_path.write_text(json.dumps(target, indent=2, ensure_ascii=False))
        return {"rolled_back": True, **event, "active": target}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="VRSI Multi-Generation Promotion & Rollback Controller.")
    parser.add_argument("--store", type=Path, required=True, help="Directory holding lineage.jsonl & active.json")
    sub = parser.add_subparsers(dest="action", required=True)

    p_eval = sub.add_parser("evaluate", help="Evaluate verify report + metrics and promote if eligible")
    p_eval.add_argument("--candidate-id", required=True)
    p_eval.add_argument("--config-json", type=Path, required=True)
    p_eval.add_argument("--verify-json", type=Path)
    p_eval.add_argument("--metrics-json", type=Path, required=True)
    p_eval.add_argument("--objective", choices=("pareto_j", "verifiable_goodput"), default="pareto_j")
    p_eval.add_argument("--min-improvement", type=float, default=0.01)

    p_rb = sub.add_parser("rollback", help="Roll back active generation to parent or target generation")
    p_rb.add_argument("--to", dest="target_gen", default=None)
    p_rb.add_argument("--reason", default="manual rollback")

    sub.add_parser("status", help="Show current active generation and lineage summary")

    args = parser.parse_args(argv)
    store = LineageStore(args.store)
    if args.action == "status":
        print(json.dumps({"active": store.active(), "history_len": len(store.history())}, indent=2, ensure_ascii=False))
        return 0
    if args.action == "rollback":
        res = store.rollback(args.target_gen, reason=args.reason)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    cfg = json.loads(args.config_json.read_text())
    ver = json.loads(args.verify_json.read_text()) if args.verify_json else None
    met = json.loads(args.metrics_json.read_text())
    res = store.evaluate_and_promote(
        args.candidate_id, cfg, ver, met,
        objective=args.objective, min_improvement_ratio=args.min_improvement,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["promoted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
