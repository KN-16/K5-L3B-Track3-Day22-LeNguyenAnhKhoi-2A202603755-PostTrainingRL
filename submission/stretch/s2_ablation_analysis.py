"""Bonus S2: Phân tích ablation `configs/ablation/online_sampling.yaml` so với GRPO cùng seed=22.

Đếm chính xác từng generation và tổng toàn run:
- Tổng số nhóm sinh ra (`groups_generated`)
- Số nhóm có tín hiệu được giữ (`kept`)
- Số nhóm zero-std được bù lại vào batch khi hết `max_rounds=3` (`filled`)
- Số nhóm zero-std bị loại bỏ hẳn (`dropped_zero_std`), đối chiếu chéo trực tiếp với raw rollouts.

Chạy lại bằng:
    python submission/stretch/s2_ablation_analysis.py
"""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlvr.dynamic_sampling import is_signal_group
from rlvr.evidence import read_json, read_jsonl, sha256, validate_coverage, write_json
from rlvr.metrics import paired_bootstrap, pass_at_k, summarize
from rlvr.verifiers import parse_final_line, verify_final_line


def verify_ds_events_against_rollouts(ds_events: list[dict], rollouts: list[dict]) -> dict:
    grouped = defaultdict(list)
    for r in rollouts:
        grouped[(r["generation"], r["group"])].append(r)

    gen_cursor = 1
    total_signal_seen = 0
    total_zero_std_seen = 0
    total_surplus_signal_dropped = 0
    per_step = []

    for idx, ev in enumerate(ds_events, 1):
        round_signals = []
        for rg in ev["round_groups"]:
            for g in range(rg):
                rows = sorted(grouped[(gen_cursor, g)], key=lambda x: x["sample_idx"])
                # DynamicSamplingTrainer đưa `output["advantages"]` vào DynamicSampler (zero iff reward zero-std).
                advs = [x["advantage"] for x in rows]
                round_signals.append(is_signal_group(advs))
            gen_cursor += 1
        assert len(round_signals) == ev["groups_generated"]
        sig_count = sum(round_signals)
        zero_count = len(round_signals) - sig_count
        kept_count = len(ev["kept"])
        filled_count = len(ev["filled"])
        surplus_sig = sig_count - kept_count
        dropped_zero = zero_count - filled_count
        assert all(round_signals[i] for i in ev["kept"])
        assert all(not round_signals[i] for i in ev["filled"])
        total_signal_seen += sig_count
        total_zero_std_seen += zero_count
        total_surplus_signal_dropped += surplus_sig
        per_step.append({
            "batch_idx": idx,
            "train_steps": [2 * idx - 1, 2 * idx],
            "rounds": ev["rounds"],
            "round_groups": ev["round_groups"],
            "groups_generated": ev["groups_generated"],
            "signal_kept": kept_count,
            "zero_std_filled": filled_count,
            "zero_std_dropped": dropped_zero,
            "surplus_signal_dropped": surplus_sig,
            "signal_rate": ev["signal_rate"],
        })

    tot_gen = sum(e["groups_generated"] for e in ds_events)
    tot_kept = sum(len(e["kept"]) for e in ds_events)
    tot_filled = sum(len(e["filled"]) for e in ds_events)
    return {
        "num_batches": len(ds_events),
        "total_rounds": sum(e["rounds"] for e in ds_events),
        "mean_rounds_per_batch": mean(e["rounds"] for e in ds_events),
        "total_groups_generated": tot_gen,
        "total_signal_seen": total_signal_seen,
        "total_zero_std_seen": total_zero_std_seen,
        "total_signal_kept": tot_kept,
        "total_zero_std_filled": tot_filled,
        "total_zero_std_dropped": total_zero_std_seen - tot_filled,
        "total_surplus_signal_dropped": total_surplus_signal_dropped,
        "extra_groups_resampled_after_round1": tot_gen - sum(e["round_groups"][0] for e in ds_events),
        "mean_signal_rate": mean(e["signal_rate"] for e in ds_events),
        "batches_hitting_full_signal": sum(1 for e in ds_events if len(e["kept"]) == e["need"]),
        "batches_needing_zero_std_fill": sum(1 for e in ds_events if len(e["filled"]) > 0),
        "per_batch": per_step,
    }


def per_id_pass(rows: list[dict], ckpt: str):
    counts: Counter[str] = Counter()
    fams: dict[str, str] = {}
    for r in rows:
        if r["checkpoint"] == ckpt and not r["greedy"]:
            tid = r["id"]
            fams[tid] = r["family"]
            counts[tid] += int(verify_final_line(r["text"], r["answer"], r["truncated"]))
    return (
        {tid: pass_at_k(4, counts[tid], 1) for tid in fams},
        {tid: pass_at_k(4, counts[tid], 4) for tid in fams},
        fams,
    )


def build_s2_evidence(
    s2_dir: Path = ROOT / "tmp" / "bonus_gpu" / "s2_online",
    own_dir: Path = ROOT / "results" / "own",
    out_path: Path = ROOT / "submission" / "stretch" / "s2_online_sampling_evidence.json",
) -> dict:
    dev_tasks = read_jsonl(ROOT / "results" / "data" / "dev.jsonl")
    own_manifest = read_json(own_dir / "manifest.json")
    s2_manifest = read_json(s2_dir / "manifest.json")

    grpo_meta = own_manifest["train"]["grpo"]
    dapo_meta = own_manifest["train"]["dapo"]
    s2_meta = s2_manifest["train"]["grpo"]

    grpo_logs = read_jsonl(own_dir / "grpo_log.jsonl")
    s2_logs = read_jsonl(s2_dir / "grpo_log.jsonl")
    s2_rollouts = read_jsonl(s2_dir / "grpo_rollouts.jsonl")
    dapo_rollouts = read_jsonl(own_dir / "dapo_rollouts.jsonl")

    own_dev = read_jsonl(own_dir / "dev.jsonl")
    s2_dev = read_jsonl(s2_dir / "dev_abl_online.jsonl")
    validate_coverage(s2_dev, dev_tasks, "own", n=4, checkpoints=("abl_online",))

    def score_rows(rows):
        return [
            r | {
                "correct": int(verify_final_line(r["text"], r["answer"], r["truncated"])),
                "formatted": parse_final_line(r["text"]) is not None,
            }
            for r in rows
        ]

    grpo_summ = summarize(score_rows([r for r in own_dev if r["checkpoint"] == "grpo"]))["grpo"]
    s2_summ = summarize(score_rows(s2_dev))["abl_online"]
    dapo_summ = summarize(score_rows([r for r in own_dev if r["checkpoint"] == "dapo"]))["dapo"]

    base_p1, base_p4, fams = per_id_pass(own_dev, "base")
    grpo_p1, grpo_p4, _ = per_id_pass(own_dev, "grpo")
    s2_p1, s2_p4, _ = per_id_pass(s2_dev, "abl_online")
    dapo_p1, dapo_p4, _ = per_id_pass(own_dev, "dapo")

    evidence = {
        "bonus": "S2",
        "override_config": "configs/ablation/online_sampling.yaml",
        "single_change_under_test": "dynamic_sampling: false -> true (giữ nguyên train_grpo.jsonl, seed=22, loss_type=grpo, epsilon=epsilon_high=0.2, mask_truncated_completions=false, 2 reward callbacks)",
        "shared_data_sha256": grpo_meta["data_sha256"],
        "data_sha256_identical": (grpo_meta["data_sha256"] == s2_meta["data_sha256"] == sha256(ROOT / "results" / "data" / "train_grpo.jsonl")),
        "seed": 22,
        "train_comparison": {
            "grpo_baseline": {
                "wall_seconds": round(grpo_meta["wall_seconds"], 2),
                "peak_reserved_bytes": grpo_meta["peak_reserved_bytes"],
                "generations": grpo_meta["generations"],
                "total_groups_generated": 120,
                "first5": grpo_meta["first5"],
                "last5": grpo_meta["last5"],
                "mean_zero_std": mean(r["frac_reward_zero_std"] for r in grpo_logs),
                "mean_entropy": mean(r["entropy"] for r in grpo_logs),
            },
            "abl_online_sampling": {
                "wall_seconds": round(s2_meta["wall_seconds"], 2),
                "runtime_overhead_pct": round(100.0 * (s2_meta["wall_seconds"] - grpo_meta["wall_seconds"]) / grpo_meta["wall_seconds"], 2),
                "peak_reserved_bytes": s2_meta["peak_reserved_bytes"],
                "generations": s2_meta["generations"],
                "first5": s2_meta["first5"],
                "last5": s2_meta["last5"],
                "mean_zero_std": mean(r["frac_reward_zero_std"] for r in s2_logs),
                "mean_entropy": mean(r["entropy"] for r in s2_logs),
                "dynamic_sampling_counts": verify_ds_events_against_rollouts(s2_meta["dynamic_sampling"], s2_rollouts),
            },
            "reference_main_dapo_ds_counts": verify_ds_events_against_rollouts(dapo_meta["dynamic_sampling"], dapo_rollouts),
        },
        "dev_evaluation": {
            "prompts": len(dev_tasks),
            "grpo_summary": grpo_summ,
            "abl_online_summary": s2_summ,
            "dapo_summary": dapo_summ,
            "paired_bootstrap": {
                "abl_online_minus_base_pass1": dict(zip(("delta", "lo", "hi"), paired_bootstrap(s2_p1, base_p1, fams))),
                "abl_online_minus_grpo_pass1": dict(zip(("delta", "lo", "hi"), paired_bootstrap(s2_p1, grpo_p1, fams))),
                "dapo_minus_abl_online_pass1": dict(zip(("delta", "lo", "hi"), paired_bootstrap(dapo_p1, s2_p1, fams))),
                "abl_online_minus_grpo_pass4": dict(zip(("delta", "lo", "hi"), paired_bootstrap(s2_p4, grpo_p4, fams))),
            },
        },
    }
    write_json(out_path, evidence)
    return evidence


if __name__ == "__main__":
    data = build_s2_evidence()
    ds = data["train_comparison"]["abl_online_sampling"]["dynamic_sampling_counts"]
    print(
        f"S2 saved: generated={ds['total_groups_generated']}, signal_kept={ds['total_signal_kept']}, "
        f"zero_std_filled={ds['total_zero_std_filled']}, zero_std_dropped={ds['total_zero_std_dropped']}, "
        f"surplus_signal_dropped={ds['total_surplus_signal_dropped']}, extra_resampled={ds['extra_groups_resampled_after_round1']}"
    )
