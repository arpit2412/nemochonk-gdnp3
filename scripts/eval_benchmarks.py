#!/usr/bin/env python3
"""Evaluation harness for GDNP3-grafted NemoChonk.

Benchmarks (matching user's requirements):
  - RULER NIAH (4K → 1M context, NVIDIA official data)
  - MC STEM (OLMES olmo3:base:stem_qa_mc)
  - MC Non-STEM (OLMES olmo3:base:nonstem_qa_mc)
  - Math (GSM8K, MATH)
  - Code (HumanEval, MBPP)

Uses the proven p3-indep-eval harness patterns, adapted for Mistral models.

Usage:
  python scripts/eval_benchmarks.py \
    --model checkpoints/nemochonk_gdnp3_final.pt \
    --benchmarks ruler,mc,math,code \
    --output results/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import subprocess
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ---------------------------------------------------------------------------
# RULER eval (adapted from p3-indep-eval)
# ---------------------------------------------------------------------------

RULER_TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery",
]

RULER_LENGTHS = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]


def run_ruler_eval(
    model_path: str,
    ruler_data_dir: str,
    output_dir: str,
    tasks: Optional[list[str]] = None,
    lengths: Optional[list[int]] = None,
    n_samples: int = 50,
    device: str = "mps",
) -> dict:
    """Run NVIDIA RULER evaluation.

    For MacBook: only run short lengths (4K-32K). Long lengths (>64K)
    should be run on RunPod with GPU. This function generates the eval
    config and reports which lengths need cloud GPUs.
    """
    if tasks is None:
        tasks = RULER_TASKS[:6]  # S-NIAH 1-3 + MK-NIAH 1-3
    if lengths is None:
        lengths = [4096, 8192, 16384, 32768]

    results = {}
    for task in tasks:
        results[task] = {}
        for length in lengths:
            result = _run_single_ruler_cell(
                model_path, ruler_data_dir, task, length, n_samples, device
            )
            results[task][str(length)] = result

    # Save
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "ruler_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


def _run_single_ruler_cell(
    model_path: str,
    data_dir: str,
    task: str,
    length: int,
    n_samples: int,
    device: str,
) -> dict:
    """Run one RULER cell. Simplified for MacBook — production uses p3-indep-eval on GPU."""
    # This is a stub that generates the eval command.
    # Actual eval should use the p3-indep-eval scripts on RunPod.
    return {
        "task": task,
        "length": length,
        "n_samples": n_samples,
        "status": "requires_runpod",
        "command": (
            f"python scripts/run_niah.py --model {model_path} "
            f"--data {data_dir} --task {task} --length {length} "
            f"--n-samples {n_samples} --device cuda"
        ),
    }


# ---------------------------------------------------------------------------
# MC eval (OLMES)
# ---------------------------------------------------------------------------

def run_mc_eval(
    model_path: str,
    output_dir: str,
    suites: Optional[list[str]] = None,
) -> dict:
    """Run MC STEM and MC Non-STEM benchmarks via OLMES.

    Uses the same OLMES commit (5a51f502) and suites as p3-indep-eval.
    """
    if suites is None:
        suites = ["olmo3:base:stem_qa_mc", "olmo3:base:nonstem_qa_mc"]

    results = {}
    for suite in suites:
        suite_name = suite.replace(":", "_").replace(":", "_")
        cmd = [
            sys.executable, "-m", "olmes", "eval",
            "--model", model_path,
            "--suite", suite,
            "--output", os.path.join(output_dir, f"mc_{suite_name}.json"),
        ]
        print(f"Running: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True, timeout=3600)
            results[suite] = {"status": "completed"}
        except subprocess.TimeoutExpired:
            results[suite] = {"status": "timeout"}
        except Exception as e:
            results[suite] = {"status": "error", "error": str(e)}

    return results


# ---------------------------------------------------------------------------
# Math eval
# ---------------------------------------------------------------------------

def run_math_eval(
    model_path: str,
    output_dir: str,
    tasks: Optional[list[str]] = None,
) -> dict:
    """Run math benchmarks: GSM8K, MATH.

    Uses lm-evaluation-harness or custom implementation.
    """
    if tasks is None:
        tasks = ["gsm8k", "math"]

    results = {}
    for task in tasks:
        cmd = [
            sys.executable, "-m", "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={model_path},trust_remote_code=True",
            "--tasks", task,
            "--output_path", output_dir,
        ]
        print(f"Running: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True, timeout=7200)
            results[task] = {"status": "completed"}
        except Exception as e:
            results[task] = {"status": "error", "error": str(e)}

    return results


# ---------------------------------------------------------------------------
# Code eval
# ---------------------------------------------------------------------------

def run_code_eval(
    model_path: str,
    output_dir: str,
    tasks: Optional[list[str]] = None,
) -> dict:
    """Run code benchmarks: HumanEval, MBPP."""
    if tasks is None:
        tasks = ["humaneval", "mbpp"]

    results = {}
    for task in tasks:
        cmd = [
            sys.executable, "-m", "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={model_path},trust_remote_code=True",
            "--tasks", task,
            "--output_path", output_dir,
        ]
        print(f"Running: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True, timeout=7200)
            results[task] = {"status": "completed"}
        except Exception as e:
            results[task] = {"status": "error", "error": str(e)}

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate GDNP3-grafted NemoChonk")
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    parser.add_argument("--benchmarks", default="ruler,mc,math,code",
                        help="Comma-separated benchmarks: ruler,mc,math,code")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--ruler-data", help="Path to RULER data")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--ruler-lengths", type=int, nargs="+",
                        default=[4096, 8192, 16384, 32768])
    args = parser.parse_args()

    benchmarks = args.benchmarks.split(",")
    os.makedirs(args.output, exist_ok=True)
    all_results = {}

    for bench in benchmarks:
        print(f"\n{'='*60}")
        print(f"Running: {bench}")
        print(f"{'='*60}")

        if bench == "ruler":
            results = run_ruler_eval(
                args.model, args.ruler_data or "data/ruler",
                args.output, lengths=args.ruler_lengths, device=args.device,
            )
        elif bench == "mc":
            results = run_mc_eval(args.model, args.output)
        elif bench == "math":
            results = run_math_eval(args.model, args.output)
        elif bench == "code":
            results = run_code_eval(args.model, args.output)
        else:
            print(f"Unknown benchmark: {bench}")
            continue

        all_results[bench] = results

    # Summary
    summary_path = os.path.join(args.output, "eval_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {summary_path}")


if __name__ == "__main__":
    main()
