#!/usr/bin/env python3
"""Local metrics logger — CSV-based, W&B-compatible structure.

Logs every training step to CSV. When W&B credentials are available,
run `wandb sync` to upload. No external dependencies beyond stdlib.

Also serves as the source of truth for metrics dashboard.
"""

import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class MetricsLogger:
    """Structured logger that writes to CSV (always) + W&B offline (when available)."""

    def __init__(self, project: str, run_name: str | None = None, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.run_name = run_name or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.log_dir / self.run_name
        self.run_dir.mkdir(exist_ok=True)

        self._step = 0
        self._start_time = time.time()
        self._fields: set[str] = set()
        self._csv_writer = None
        self._csv_file = None
        self._summary: dict[str, Any] = {"project": project, "run": self.run_name}

        # Try W&B offline
        self._wandb_run = None
        try:
            import wandb
            os.environ.setdefault("WANDB_MODE", "offline")
            self._wandb_run = wandb.init(
                project=project,
                name=self.run_name,
                config={},
                dir=str(self.run_dir),
            )
        except Exception:
            pass

    def _ensure_csv(self):
        if self._csv_file is None:
            self._csv_path = self.run_dir / "metrics.csv"
            self._csv_file = open(self._csv_path, "w", newline="")
            self._csv_writer = None  # Will be created on first log

    def log(self, metrics: dict[str, float | int], step: int | None = None):
        if step is None:
            step = self._step
        self._step = step + 1

        metrics["_step"] = step
        metrics["_elapsed"] = time.time() - self._start_time

        # CSV
        self._ensure_csv()
        for k in metrics:
            self._fields.add(k)

        # Rewrite header if new fields added
        self._csv_file.seek(0)
        writer = csv.DictWriter(self._csv_file, fieldnames=sorted(self._fields))
        writer.writeheader()
        writer.writerow(metrics)
        self._csv_file.flush()

        # W&B
        if self._wandb_run:
            self._wandb_run.log(metrics, step=step)

    def summary(self, metrics: dict[str, Any]):
        self._summary.update(metrics)
        with open(self.run_dir / "summary.json", "w") as f:
            json.dump(self._summary, f, indent=2, default=str)

    def save_checkpoint_meta(self, layer_idx: int, ckpt_path: str, loss: float, step: int):
        """Record a checkpoint save."""
        self.log({
            f"layer_{layer_idx:02d}/checkpoint_loss": loss,
            f"layer_{layer_idx:02d}/checkpoint_step": step,
        })
        self._summary.setdefault("checkpoints", []).append({
            "layer": layer_idx,
            "path": ckpt_path,
            "loss": loss,
            "step": step,
            "time": datetime.now(timezone.utc).isoformat(),
        })

    def close(self):
        if self._csv_file:
            self._csv_file.close()
        with open(self.run_dir / "summary.json", "w") as f:
            json.dump(self._summary, f, indent=2, default=str)
        if self._wandb_run:
            self._wandb_run.finish()

    @property
    def csv_path(self):
        return self.run_dir / "metrics.csv"

    @property
    def wandb_sync_command(self):
        return f"wandb sync {self.run_dir / 'wandb'}"


# ---------------------------------------------------------------------------
# CLI: show latest metrics
# ---------------------------------------------------------------------------

def show_latest(log_dir: str = "logs"):
    """Print the most recent training metrics."""
    log_path = Path(log_dir)
    if not log_path.exists():
        print("No logs yet.")
        return

    runs = sorted(log_path.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    if not runs:
        print("No runs yet.")
        return

    latest = runs[0]
    csv_path = latest / "metrics.csv"
    if not csv_path.exists():
        print(f"No metrics CSV in {latest.name}")
        return

    import csv
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print("Empty CSV.")
        return

    print(f"Run: {latest.name}")
    print(f"Rows: {len(rows)}")
    print()

    # Show last 5 rows
    print("Last 5 entries:")
    for row in rows[-5:]:
        step = row.get("_step", "?")
        elapsed = float(row.get("_elapsed", 0))
        print(f"  step {step:5s} | elapsed {elapsed/60:5.1f}m", end="")
        for k, v in row.items():
            if k.startswith("_"):
                continue
            try:
                print(f" | {k}: {float(v):.4f}", end="")
            except ValueError:
                pass
        print()

    # Summary
    summary_path = latest / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        print(f"\nSummary: {json.dumps(summary, indent=2, default=str)[:500]}")


if __name__ == "__main__":
    show_latest()