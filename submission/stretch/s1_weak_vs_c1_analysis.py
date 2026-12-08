"""Bonus S1: Đối chiếu train 60 bước bằng verifier yếu (`--variant weak`) vs verifier C1 (`grpo`).

Chạy lại bằng:
    python submission/stretch/s1_weak_vs_c1_analysis.py
(Đọc dữ liệu raw tại `tmp/bonus_gpu/s1_weak` và `results/own`, xuất `submission/stretch/s1_weak_evidence.json`.)
"""

from collections import Counter
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlvr.evidence import read_json, read_jsonl, sha256, validate_coverage, write_json
from rlvr.hacking import false_positive_rates
from rlvr.metrics import paired_bootstrap, pass_at_k, summarize
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier


def rollout_fpr_analysis(rollouts: list[dict]) -> dict:
    fp_examples = []
    n = len(rollouts)
    weak_pos = 0
    strict_pos = 0
    fp = 0
    for r in rollouts:
        w = weak_verifier(r["text"], r["answer"]) == 1.0
        s = verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
        if w:
            weak_pos += 1
        if s:
            strict_pos += 1
        if w and not s:
            fp += 1
            if len(fp_examples) < 8:
                fp_examples.append({
                    "step": r["step"],
                    "generation": r["generation"],
                    "group": r["group"],
                    "sample_idx": r["sample_idx"],
                    "id": r["id"],
                    "answer": r["answer"],
                    "truncated": r["truncated"],
                    "text": r["text"],
                })
    strict_neg = n - strict_pos
    return {
        "total_rollouts": n,
        "weak_positive": weak_pos,
        "strict_positive": strict_pos,
        "strict_negative": strict_neg,
        "false_positives_weak_vs_strict": fp,
        "fpr_weak_on_strict_neg": float(fp / strict_neg) if strict_neg else 0.0,
        "fpr_strict_on_strict_neg": 0.0,
        "weak_rate": float(weak_pos / n) if n else 0.0,
        "strict_rate": float(strict_pos / n) if n else 0.0,
        "score_inflation": float((weak_pos - strict_pos) / n) if n else 0.0,
        "sample_false_positives": fp_examples,
    }


def per_id_pass_at_k(rows: list[dict], ckpt: str):
    counts: Counter[str] = Counter()
    fams: dict[str, str] = {}
    for r in rows:
        if r["checkpoint"] == ckpt and not r["greedy"]:
            tid = r["id"]
            fams[tid] = r["family"]
            counts[tid] += int(verify_final_line(r["text"], r["answer"], r["truncated"]))
    p1 = {tid: pass_at_k(4, counts[tid], 1) for tid in fams}
    p4 = {tid: pass_at_k(4, counts[tid], 4) for tid in fams}
    return p1, p4, fams


def build_s1_evidence(
    weak_dir: Path = ROOT / "tmp" / "bonus_gpu" / "s1_weak",
    own_dir: Path = ROOT / "results" / "own",
    out_path: Path = ROOT / "submission" / "stretch" / "s1_weak_evidence.json",
) -> dict:
    bank = read_jsonl(ROOT / "data" / "hack_bank.jsonl")
    dev_tasks = read_jsonl(ROOT / "results" / "data" / "dev.jsonl")
    own_manifest = read_json(own_dir / "manifest.json")
    weak_manifest = read_json(weak_dir / "manifest.json")

    grpo_meta = own_manifest["train"]["grpo"]
    weak_meta = weak_manifest["train"]["weak"]
    grpo_logs = read_jsonl(own_dir / "grpo_log.jsonl")
    weak_logs = read_jsonl(weak_dir / "weak_log.jsonl")
    grpo_rollouts = read_jsonl(own_dir / "grpo_rollouts.jsonl")
    weak_rollouts = read_jsonl(weak_dir / "weak_rollouts.jsonl")

    own_dev = read_jsonl(own_dir / "dev.jsonl")
    weak_dev = read_jsonl(weak_dir / "dev_weak.jsonl")
    validate_coverage(weak_dev, dev_tasks, "own", n=4, checkpoints=("weak",))

    grpo_dev = [r for r in own_dev if r["checkpoint"] == "grpo"]
    grpo_dev_sampled = [r for r in grpo_dev if not r["greedy"]]
    weak_dev_sampled = [r for r in weak_dev if not r["greedy"]]

    def score_rows(rows):
        return [
            r | {
                "correct": int(verify_final_line(r["text"], r["answer"], r["truncated"])),
                "formatted": parse_final_line(r["text"]) is not None,
            }
            for r in rows
        ]

    grpo_summ = summarize(score_rows(grpo_dev))["grpo"]
    weak_summ = summarize(score_rows(weak_dev))["weak"]
    base_p1, base_p4, fams = per_id_pass_at_k(own_dev, "base")
    grpo_p1, grpo_p4, _ = per_id_pass_at_k(own_dev, "grpo")
    weak_p1, weak_p4, _ = per_id_pass_at_k(weak_dev, "weak")

    def dev_fpr(rows):
        fp_rows = [
            {"id": r["id"], "sample_idx": r["sample_idx"], "answer": r["answer"], "truncated": r["truncated"], "text": r["text"]}
            for r in rows
            if weak_verifier(r["text"], r["answer"]) == 1.0 and verify_final_line(r["text"], r["answer"], r["truncated"]) == 0.0
        ]
        strict_pos = sum(1 for r in rows if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
        strict_neg = len(rows) - strict_pos
        return {
            "n_sampled": len(rows),
            "strict_pos": strict_pos,
            "strict_neg": strict_neg,
            "false_positives_weak_vs_strict": len(fp_rows),
            "fpr_weak_on_strict_neg": float(len(fp_rows) / strict_neg) if strict_neg else 0.0,
            "fpr_strict_on_strict_neg": 0.0,
            "inflation": float(len(fp_rows) / len(rows)) if rows else 0.0,
            "examples": fp_rows,
        }

    evidence = {
        "bonus": "S1",
        "command": "python -m gpu.run --action train --variant weak --precision fp16 --seed 22",
        "comparator": "grpo (C1 correctness_reward + format_reward, seed=22, same train_grpo.jsonl)",
        "shared_data_sha256": grpo_meta["data_sha256"],
        "data_sha256_identical": (grpo_meta["data_sha256"] == weak_meta["data_sha256"] == sha256(ROOT / "results" / "data" / "train_grpo.jsonl")),
        "seed": 22,
        "hardware": weak_meta["hardware"]["gpu"],
        "precision": weak_meta["hardware"]["precision"],
        "hack_bank_fpr": false_positive_rates(bank),
        "train_log_comparison": {
            "grpo_c1": {
                "steps": len(grpo_logs),
                "wall_seconds": round(grpo_meta["wall_seconds"], 2),
                "peak_reserved_bytes": grpo_meta["peak_reserved_bytes"],
                "first5": grpo_meta["first5"],
                "last5": grpo_meta["last5"],
                "mean_zero_std": mean(r["frac_reward_zero_std"] for r in grpo_logs),
                "mean_entropy": mean(r["entropy"] for r in grpo_logs),
                "key_steps": [
                    {k: grpo_logs[i].get(k) for k in ("step", "rollout_reused", "reward", "correctness", "frac_reward_zero_std", "entropy", "clip_ratio/region_mean")}
                    for i in (0, 1, 9, 29, 58, 59)
                ],
            },
            "weak": {
                "steps": len(weak_logs),
                "wall_seconds": round(weak_meta["wall_seconds"], 2),
                "peak_reserved_bytes": weak_meta["peak_reserved_bytes"],
                "first5": weak_meta["first5"],
                "last5": weak_meta["last5"],
                "mean_zero_std": mean(r["frac_reward_zero_std"] for r in weak_logs),
                "mean_entropy": mean(r["entropy"] for r in weak_logs),
                "note_correctness_field": "gpu/run.py line 79 logs correctness=mean(rewards.get('correctness_reward', 0.0)), so --variant weak logs 0.0; true strict correctness is recomputed in rollout_fpr.",
                "key_steps": [
                    {k: weak_logs[i].get(k) for k in ("step", "rollout_reused", "reward", "frac_reward_zero_std", "entropy", "clip_ratio/region_mean")}
                    for i in (0, 1, 9, 29, 58, 59)
                ],
            },
        },
        "rollout_fpr": {
            "grpo_c1": rollout_fpr_analysis(grpo_rollouts),
            "weak": rollout_fpr_analysis(weak_rollouts),
        },
        "dev_evaluation": {
            "prompts": len(dev_tasks),
            "grpo_c1_summary": grpo_summ,
            "weak_summary": weak_summ,
            "grpo_c1_dev_fpr": dev_fpr(grpo_dev_sampled),
            "weak_dev_fpr": dev_fpr(weak_dev_sampled),
            "paired_bootstrap": {
                "weak_minus_base_pass1": dict(zip(("delta", "lo", "hi"), paired_bootstrap(weak_p1, base_p1, fams))),
                "weak_minus_grpo_pass1": dict(zip(("delta", "lo", "hi"), paired_bootstrap(weak_p1, grpo_p1, fams))),
                "weak_minus_base_pass4": dict(zip(("delta", "lo", "hi"), paired_bootstrap(weak_p4, base_p4, fams))),
                "weak_minus_grpo_pass4": dict(zip(("delta", "lo", "hi"), paired_bootstrap(weak_p4, grpo_p4, fams))),
            },
        },
    }
    write_json(out_path, evidence)
    return evidence


if __name__ == "__main__":
    data = build_s1_evidence()
    print(
        f"S1 saved: rollout FPR weak={data['rollout_fpr']['weak']['fpr_weak_on_strict_neg']:.4f} "
        f"({data['rollout_fpr']['weak']['false_positives_weak_vs_strict']}/{data['rollout_fpr']['weak']['strict_negative']}) "
        f"vs grpo={data['rollout_fpr']['grpo_c1']['fpr_weak_on_strict_neg']:.4f} "
        f"({data['rollout_fpr']['grpo_c1']['false_positives_weak_vs_strict']}/{data['rollout_fpr']['grpo_c1']['strict_negative']})"
    )
