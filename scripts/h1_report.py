"""Aggregate the frozen H1 JSONL and plot the paired screen."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.h1_frozen import DOMAINS, MODES

NAMES = dict(zip(MODES, ("Dense GQA", "Local-only", "Static", "Flat", "H1", "Oracle")))
COLORS = dict(zip(MODES, ("#1d2838", "#8b919c", "#be711c", "#168777", "#b72458", "#6056a7")))


def ratio(rows, numerator, denominator):
    bottom = sum(r[denominator] for r in rows)
    return sum(r[numerator] for r in rows) / bottom if bottom else None


def macro(rows, metric="nll"):
    return float(np.mean([np.mean([r[metric] for r in rows if r["domain"] == d]) for d in DOMAINS]))


def interval(deltas, seed):
    """Resample paired documents within each domain; only descriptive with this sample size."""
    rng = np.random.default_rng(seed)
    means = [rng.choice(d, size=(4096, len(d)), replace=True).mean(1) for d in deltas]
    return np.quantile(np.mean(means, axis=0), [0.025, 0.975]).tolist()


def aggregate(raw):
    lengths = sorted({r["length"] for r in raw if r["kind"] == "validation"})
    summary = []
    for length in lengths:
        rows = [r for r in raw if r.get("length") == length]
        reference = {(r["domain"], r["doc"]): r["nll"] for r in rows
                     if r["kind"] == "validation" and r["mode"] == "dense"}
        static_ref = {(r["domain"], r["doc"]): r for r in rows
                      if r["kind"] == "validation" and r["mode"] == "static"}
        for mode in MODES:
            val = [r for r in rows if r["kind"] == "validation" and r["mode"] == mode]
            profile = [r for r in rows if r["kind"] == "profile" and r["mode"] == mode]
            if {(r["domain"], r["doc"]) for r in val} != reference.keys() or not profile:
                raise ValueError(f"unpaired validation or missing timing for {mode} at {length}")
            flop, = [r for r in rows if r["kind"] == "flops" and r["mode"] == mode]
            decode = [ms for r in profile for ms in r["decode_ms"]]
            prefill = [r["prefill_ms"] for r in profile]
            ttft = [r["ttft_ms"] for r in profile]
            deltas = [[r["nll"] - reference[(d, r["doc"])] for r in val if r["domain"] == d] for d in DOMAINS]
            cohort = ratio(val, "remote_cohort_recall_sum", "remote_cohort_heads")
            result = dict(length=length, mode=mode, validation_documents=len(val),
                          validation_targets=sum(r["targets"] for r in val), nll=macro(val),
                          delta_nll=macro(val) - macro([r for r in rows if r["kind"] == "validation" and r["mode"] == "dense"]),
                          delta_nll_bootstrap_95=interval(deltas, 20261202),
                          delta_nll_domains={d: float(np.mean(ds)) for d, ds in zip(DOMAINS, deltas)},
                          locked_delta_nll=float(np.mean([r["nll"] - reference[(r["domain"], r["doc"])]
                                                         for r in val if r["split"] == "locked"])),
                          oracle_page_recall=ratio(val, "page_hits", "needed_pages"),
                          total_mass_recall=1 + ratio(val, "total_mass_minus_count", "evaluated_queries"),
                          remote_mass_recall=ratio(val, "retained_remote_mass_sum", "dense_remote_mass_sum"),
                          remote_cohort_recall=cohort,
                          remote_cohort_heads=sum(r["remote_cohort_heads"] for r in val),
                          cohort_low_tail=ratio(val, "cohort_recall_below_0_10", "remote_cohort_heads"),
                          visits_per_eligible_group_query=ratio(val, "node_visits", "eligible_group_queries"),
                          fallback_share=ratio(val, "fallback_pages", "selected_page_slots_capped"),
                          flat_page_overlap=ratio(val, "flat_page_hits", "selected_page_slots_capped") if mode == "h1" else None,
                          prefill_tok_s=length / np.median(prefill) * 1000,
                          decode_tok_s=len(decode) / sum(decode) * 1000, ttft_ms=float(np.median(ttft)),
                          ttft_p95_ms=float(np.quantile(ttft, .95)), decode_p95_ms=float(np.quantile(decode, .95)),
                          decode_closure_ms=[r["decode_ms"][i] for r in profile for i in range(len(r["decode_ms"]))
                                             if (length + i + 1) % 32 == 0],
                          peak_allocated_mib=max(r["peak_allocated"] for r in profile) / 2**20,
                          peak_reserved_mib=max(r["peak_reserved"] for r in profile) / 2**20,
                          prefill_gflops=flop["prefill_flops"] / 1e9, decode_mflops=flop["decode_flops"] / 1e6,
                          backend_prefill=[op for op in flop["prefill_ops"] if "attention" in op],
                          backend_decode=[op for op in flop["decode_ops"] if "attention" in op])
            if mode == "h1":
                rng = np.random.default_rng(20261202)
                samples = rng.integers(len(val), size=(4096, len(val)))
                differences = np.array([r["remote_cohort_recall_sum"] -
                                        static_ref[(r["domain"], r["doc"])]["remote_cohort_recall_sum"] for r in val])
                counts = np.array([r["remote_cohort_heads"] for r in val])
                result["cohort_gain_vs_static_bootstrap_95"] = np.quantile(
                    differences[samples].sum(1) / counts[samples].sum(1), [.025, .975]).tolist()
            for task in ("needle", "sciq"):
                facts = [r for r in rows if r["kind"] == "fact" and r["task"] == task and r["mode"] == mode]
                baseline = [r for r in rows if r["kind"] == "fact" and r["task"] == task and r["mode"] == "dense_no_support"]
                if not facts:
                    continue
                if {r["case"] for r in facts} != {r["case"] for r in baseline}:
                    raise ValueError(f"unpaired {task} cases for {mode} at {length}")
                result[task] = dict(correct=sum(r["correct"] for r in facts), n=len(facts),
                                    dense_no_support_correct=sum(r["correct"] for r in baseline),
                                    evidence_any_hit=sum(r["evidence_page_any_group_hit"] for r in facts),
                                    evidence_page_recall=float(np.mean([r["evidence_page_recall"] for r in facts])),
                                    mean_margin=float(np.mean([r["margin"] for r in facts])))
            summary.append(result)
    return summary


def hardware_counts(folder, summary):
    metrics_seen = {}
    for path in sorted(folder.glob("ncu_tensor*.csv")):
        raw = path.read_bytes()
        try:
            source = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            source = raw.decode("cp1252")
        lines = [line for line in source.splitlines() if line.startswith('"')]
        for row in csv.DictReader(lines):
            name = row.get("Metric Name", "")
            match = re.search(r"H1_(\w+)_(\d+)_(prefill|decode)\b", str(row))
            if match and name.startswith("sm__ops_path_tensor_src_"):
                mode, length, phase = match.groups()
                values = metrics_seen.setdefault((mode, int(length), phase), {})
                value = re.sub(r"[\s,]", "", row["Metric Value"])
                if value.isdigit():
                    values[name] = int(value)
    for row in summary:
        for phase in ("prefill", "decode"):
            values = metrics_seen.get((row["mode"], row["length"], phase), {})
            if "sm__ops_path_tensor_src_fp16_dst_fp32.sum" in values:
                row[f"hardware_fp16_fp32_tensor_{phase}_flops"] = values["sm__ops_path_tensor_src_fp16_dst_fp32.sum"]
            if len(values) == 3:
                row[f"hardware_tensor_{phase}_flops"] = sum(values.values())


def plot(rows, folder):
    panels = [
        ("quality", [("delta_nll", "Δ NLL vs Dense (nat/token)", False),
                     ("remote_cohort_recall", "Remote mass recall (cohort)", False),
                     ("oracle_page_recall", "Oracle page recall", False),
                     ("total_mass_recall", "Total attention mass recall", False)]),
        ("speed", [("prefill_tok_s", "Prefill (tokens/s)", True), ("decode_tok_s", "Decode (tokens/s)", True),
                   ("ttft_ms", "TTFT, median (ms)", True), ("decode_p95_ms", "Decode p95 (ms)", True)]),
    ]
    for name, fields in panels:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), layout="constrained")
        fig.suptitle("Frozen Base 10M · Block 4 · RTX 2050 FP16", fontsize=14)
        for ax, (key, label, log) in zip(axes.ravel(), fields):
            for mode in MODES:
                data = [r for r in rows if r["mode"] == mode]
                ax.plot([r["length"] / 1024 for r in data], [r[key] for r in data], label=NAMES[mode],
                        color=COLORS[mode], marker="o", markersize=4, linewidth=2 if mode == "h1" else 1.3,
                        linestyle="--" if mode in ("local", "oracle") else "-")
            ax.set_xscale("log", base=2)
            if log:
                ax.set_yscale("log")
            ax.set_xticks([1, 4, 8, 16], ["1K", "4K", "8K", "16K"])
            ax.set_ylabel(label)
            ax.grid(alpha=.18)
        axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
        fig.savefig(folder / f"{name}.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained", sharey=True)
    for ax, task, title in zip(axes, ("needle", "sciq"), ("Synthetic needles", "SciQ evidence")):
        curves = []
        for mode in MODES:
            data = [r for r in rows if r["mode"] == mode and task in r]
            if data:
                scores = [r[task]["correct"] / r[task]["n"] for r in data]
                curves.append(scores)
                ax.plot([r["length"] / 1024 for r in data], scores,
                        marker="o", markersize=4, color=COLORS[mode], label=NAMES[mode])
        data = [r for r in rows if r["mode"] == "dense" and task in r]
        if data:
            scores = [r[task]["dense_no_support_correct"] / r[task]["n"] for r in data]
            curves.append(scores)
            ax.plot([r["length"] / 1024 for r in data], scores,
                    color="#444444", linestyle=":", label="Dense without evidence")
        if curves and all(curve == curves[0] for curve in curves):
            ax.text(.5, .52, "All accuracy curves overlap", ha="center", transform=ax.transAxes, color="#404550")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 8, 16], ["1K", "4K", "8K", "16K"])
        ax.set_ylim(-.04, 1.04)
        ax.set_title(title)
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Four-choice first-token accuracy")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(folder / "facts.png", dpi=160)
    plt.close(fig)


def write_summary(folder, rows):
    (folder / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (folder / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows = [json.loads(line) for name in ("quality", "profile", "facts") for line in
            (folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = aggregate(rows)
    hardware_counts(folder, summary)
    write_summary(folder, summary)
    plot(summary, folder)


if __name__ == "__main__":
    main()
