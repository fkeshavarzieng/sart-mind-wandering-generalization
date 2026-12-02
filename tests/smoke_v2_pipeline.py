#!/usr/bin/env python3
"""Run end-to-end integration checks with synthetic participant data.

Usage:
    python3 tests/smoke_v2_pipeline.py

No original participant-level ATTLAPSE data are required.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"


def run(script: str, *args: str):
    cmd = [sys.executable, str(SCRIPT_DIR / script), *map(str, args)]
    completed = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True,
                               timeout=180, check=False)
    if completed.returncode:
        raise AssertionError(
            f"{script} failed (exit {completed.returncode})\n"
            f"STDOUT:\n{completed.stdout[-5000:]}\nSTDERR:\n{completed.stderr[-5000:]}"
        )
    return completed.stdout


def synthetic_features(path: Path):
    rng = np.random.default_rng(2026)
    rows = []
    for person in range(8):
        group = "ADHD" if person < 4 else "Control"
        for probe in range(15):
            code = [39, 43, 49, 53, 56, 42][(probe + person) % 6]
            rt = float(0.35 + rng.normal(0, 0.045) + probe * 0.003)
            rows.append(dict(
                participant=f"synthetic-{person:02d}", group=group,
                probe_number=probe + 1, raw_att_code=code,
                state="OT" if code <= 43 else ("MW-D" if code <= 52 else "MW-S"),
                rt_20=rt, sd_rt_20=float(0.09+rng.random()*0.03),
                ce_20=float(rng.random()*.2),
                rt_median=rt, rt_cv=float(.15+rng.random()*.2),
                rt_slope=float(rng.normal(0,.01)),
                omission_rate=float(rng.random()*.2),
                commission_rate=float(rng.random()*.2)))
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def check_csv(path: Path, columns: set[str], n: int | None = None):
    if not path.exists():
        raise AssertionError(f"Missing output {path}")
    df = pd.read_csv(path)
    if missing := columns - set(df.columns):
        raise AssertionError(f"Missing {missing} in {path}")
    if n is not None and len(df) != n:
        raise AssertionError(f"Expected {n} rows in {path}, got {len(df)}")
    return df



def check_committed_results():
    primary = pd.read_csv(ROOT / "results/v2_primary_performance.csv")
    labels = pd.read_csv(ROOT / "results/v2_label_audit.csv")
    incremental = pd.read_csv(ROOT / "results/v2_incremental_time_results.csv")
    paired = pd.read_csv(ROOT / "results/v2_paired_transfer_comparison.csv")
    permutation = pd.read_csv(ROOT / "results/v2_within_group_permutation.csv")
    robustness = pd.read_csv(ROOT / "results/v2_robustness_verified_summary.csv")

    if len(primary) != 6 or not primary["AUC"].between(0, 1).all():
        raise AssertionError("Invalid primary model table")
    if not ((primary.AUC_CI_low <= primary.AUC) &
            (primary.AUC <= primary.AUC_CI_high)).all():
        raise AssertionError("Primary confidence intervals are inconsistent")
    if int(labels["count"].sum()) != 840:
        raise AssertionError("Unexpected number of thought probes")
    if int(labels.loc[labels.changed, "count"].sum()) != 17:
        raise AssertionError("Score-43 corrections do not match the label audit")
    if not np.allclose(incremental.auc_behavior_plus_probe -
                       incremental.auc_probe_only,
                       incremental.delta_auc_vs_probe_only, atol=1e-12):
        raise AssertionError("Incremental AUC differences are inconsistent")
    if not permutation.p_one_sided.between(0, 1).all():
        raise AssertionError("Invalid permutation p-value")
    if not paired.p_paired_swap.between(0, 1).all():
        raise AssertionError("Invalid transfer comparison p-value")
    for group, analysis in [("Pooled", "Pooled LOSO"),
                            ("ADHD", "ADHD-only LOSO"),
                            ("Control", "Control-only LOSO")]:
        expected = primary.loc[
            (primary.Analysis == analysis) &
            (primary.Model == "Primary Logistic"), "AUC"].iloc[0]
        observed = incremental.loc[
            incremental.group == group, "auc_behavior_only"].iloc[0]
        if not np.isclose(expected, observed, atol=1e-12):
            raise AssertionError(f"Behavioral AUC mismatch: {group}")
    if not robustness.AUC.between(0, 1).all():
        raise AssertionError("Invalid robustness AUC")


def main():
    check_committed_results()
    with tempfile.TemporaryDirectory(prefix="mw-v2-smoke-") as dirname:
        folder = Path(dirname)
        data = folder / "synthetic.csv"
        generated = synthetic_features(data)
        if not {43, 53}.issubset(set(generated.raw_att_code)):
            raise AssertionError("Attention-state boundary values are missing")

        model_dir = folder / "primary"
        run("run_corrected_v2.py", "--features", data,
            "--output-dir", model_dir, "--resamples", "25")
        primary = check_csv(model_dir / "v2_primary_performance.csv",
                            {"Analysis", "AUC", "AUC_CI_low", "AUC_CI_high"}, 6)
        check_csv(model_dir / "v2_paired_transfer_comparison.csv",
                  {"target", "delta_auc", "p_paired_swap"}, 2)
        audit = check_csv(model_dir / "v2_label_audit.csv",
                          {"group", "state", "state_v2", "changed", "count"})
        if int(audit["count"].sum()) != 120:
            raise AssertionError("Synthetic probes were dropped")
        expected_changes = int((generated.raw_att_code == 43).sum())
        actual_changes = int(audit.loc[audit["changed"], "count"].sum())
        if actual_changes != expected_changes:
            raise AssertionError("Incorrect score-43 relabeling")
        if not ((audit.state == "MW-S") & (audit.state_v2 == "MW-S")).any():
            raise AssertionError("Scores above 52 must remain spontaneous MW")

        perm = folder / "permutation.csv"
        run("run_v2_permutation_tests.py", "--features", data,
            "--output", perm, "--permutations", "20")
        p = check_csv(perm, {"group", "p_one_sided", "observed_auc"}, 2)
        if not p["p_one_sided"].between(0, 1).all():
            raise AssertionError("Permutation p outside [0,1]")

        robustness = folder / "robustness.csv"
        run("run_v2_robustness.py", "--features", data,
            "--output", robustness)
        r = check_csv(robustness, {"section", "analysis", "group", "AUC"})
        if not {"feature_time", "model_comparison", "subtype"}.issubset(set(r.section)):
            raise AssertionError("Robustness sections missing")

        incremental = folder / "incremental.csv"
        run("v2_incremental_time_audit.py", "--features", data,
            "--output", incremental, "--resamples", "25")
        check_csv(incremental, {"group", "delta_auc_vs_probe_only",
                               "bootstrap_ci_low", "bootstrap_ci_high"}, 3)

        figs = folder / "figures"
        run("generate_v2_figures.py", "--primary",
            model_dir / "v2_primary_performance.csv", "--robustness",
            robustness, "--labels", model_dir / "v2_label_audit.csv",
            "--features", data, "--output-dir", figs)
        for stem in ["v2_state_distribution", "v2_primary_auc_ci",
                     "v2_time_on_task", "v2_subtype_exploratory",
                     "v2_roc_curves", "v2_coefficients"]:
            for extension in ("svg", "pdf"):
                if not (figs / f"{stem}.{extension}").is_file():
                    raise AssertionError(f"Missing figure {stem}.{extension}")
        print("PASS: 5 v2 scripts, corrected-label boundary, six figure pairs")

    print("PASS: no participant-level ATTLAPSE files were required")


if __name__ == "__main__":
    main()
