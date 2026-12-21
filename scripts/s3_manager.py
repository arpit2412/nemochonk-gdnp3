#!/usr/bin/env python3
"""S3 checkpoint lifecycle management for GDNP3 training.

Organisation:
  s3://{bucket}/{prefix}/
    checkpoints/
      layer_{NN}_best.pt
      layer_{NN}_last.pt
      layer_{NN}_step_{SSSS}.pt     (best + last 3 per layer)
    runs/
      {timestamp}/
        metrics.json
        ruler_results.json
        mc_results.json
    models/
      nemochonk_gdnp3_{step}.pt     (combined model checkpoints)

Rules:
  - Keep best + last 3 checkpoints per layer (older are pruned)
  - Combined model checkpoints: keep best + last 3
  - Eval results: keep all
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def s3_ls(bucket: str, prefix: str = "") -> list[str]:
    """List objects in S3 bucket/prefix."""
    target = f"s3://{bucket}/{prefix}" if prefix else f"s3://{bucket}"
    result = subprocess.run(
        ["aws", "s3", "ls", target, "--recursive"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"S3 error: {result.stderr}")
        return []
    return [line.split()[-1] for line in result.stdout.strip().split("\n") if line]


def s3_upload(local_path: str, bucket: str, s3_key: str) -> bool:
    """Upload a single file to S3."""
    target = f"s3://{bucket}/{s3_key}"
    result = subprocess.run(
        ["aws", "s3", "cp", local_path, target],
        capture_output=True, text=True,
    )
    ok = result.returncode == 0
    if not ok:
        print(f"Upload failed: {local_path} -> {target}: {result.stderr}")
    return ok


def s3_delete(bucket: str, s3_key: str) -> bool:
    """Delete a single file from S3."""
    target = f"s3://{bucket}/{s3_key}"
    result = subprocess.run(
        ["aws", "s3", "rm", target],
        capture_output=True, text=True,
    )
    return result.returncode == 0


def sync_checkpoints(
    local_dir: str,
    bucket: str,
    prefix: str = "nemochonk-gdnp3",
    dry_run: bool = False,
):
    """Sync local checkpoints to S3 with pruning.

    Keeps best + last 3 per layer. Deletes older checkpoints from S3.
    """
    ckpt_prefix = f"{prefix}/checkpoints/"
    local_ckpts = sorted(Path(local_dir).glob("layer_*.pt"))
    s3_keys = s3_ls(bucket, ckpt_prefix)

    # Group by layer
    local_by_layer: dict[str, list[Path]] = {}
    for p in local_ckpts:
        # layer_05_best.pt -> layer_05
        parts = p.stem.split("_")
        layer_key = f"{parts[0]}_{parts[1]}"
        local_by_layer.setdefault(layer_key, []).append(p)

    # Upload new checkpoints
    for layer_key, paths in local_by_layer.items():
        for p in paths:
            s3_key = f"{ckpt_prefix}{p.name}"
            if s3_key not in s3_keys:
                if dry_run:
                    print(f"  [DRY RUN] Upload: {p} -> {s3_key}")
                else:
                    ok = s3_upload(str(p), bucket, s3_key)
                    if ok:
                        print(f"  Uploaded: {p.name}")

    # Prune old checkpoints on S3 (keep best + last 3 per layer)
    s3_keys_after = s3_ls(bucket, ckpt_prefix)
    s3_by_layer: dict[str, list[str]] = {}
    for k in s3_keys_after:
        name = k.split("/")[-1]
        if not name.endswith(".pt"):
            continue
        parts = name.split("_")
        layer_key = f"{parts[0]}_{parts[1]}"
        s3_by_layer.setdefault(layer_key, []).append(k)

    for layer_key, keys in s3_by_layer.items():
        # Keep best, last, and 3 most recent
        keep = set()
        for k in keys:
            name = k.split("/")[-1]
            if "best" in name or "last" in name:
                keep.add(k)
        # Sort by modification time from S3, keep 3 most recent
        regular = sorted([k for k in keys if k not in keep])
        for k in regular[-3:]:
            keep.add(k)

        for k in keys:
            if k not in keep:
                if dry_run:
                    print(f"  [DRY RUN] Delete: {k}")
                else:
                    s3_delete(bucket, k)
                    print(f"  Deleted: {k}")

    print(f"Synced {len(local_ckpts)} local checkpoints, "
          f"{len(s3_keys_after)} on S3")


def upload_results(local_dir: str, bucket: str, prefix: str = "nemochonk-gdnp3",
                   run_id: Optional[str] = None):
    """Upload eval results to S3 under a timestamped run directory."""
    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    run_prefix = f"{prefix}/runs/{run_id}/"
    result_files = list(Path(local_dir).glob("*.json"))

    for f in result_files:
        s3_key = f"{run_prefix}{f.name}"
        ok = s3_upload(str(f), bucket, s3_key)
        if ok:
            print(f"  Uploaded result: {f.name}")

    print(f"Results uploaded to s3://{bucket}/{run_prefix}")


def list_checkpoints(bucket: str, prefix: str = "nemochonk-gdnp3"):
    """List all checkpoints on S3."""
    ckpt_prefix = f"{prefix}/checkpoints/"
    keys = s3_ls(bucket, ckpt_prefix)
    print(f"Checkpoints in s3://{bucket}/{ckpt_prefix}:")
    for k in sorted(keys):
        print(f"  {k}")


def main():
    parser = argparse.ArgumentParser(description="S3 checkpoint lifecycle manager")
    parser.add_argument("action", choices=["sync", "upload-results", "list", "prune"],
                        help="Action to perform")
    parser.add_argument("--local-dir", default="checkpoints",
                        help="Local checkpoints directory")
    parser.add_argument("--bucket", default=os.environ.get("P3_S3_BUCKET", ""),
                        help="S3 bucket name (or set P3_S3_BUCKET env)")
    parser.add_argument("--prefix", default="nemochonk-gdnp3",
                        help="S3 key prefix")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without doing it")
    args = parser.parse_args()

    if not args.bucket:
        print("Error: --bucket required or set P3_S3_BUCKET env var")
        return

    if args.action == "sync":
        sync_checkpoints(args.local_dir, args.bucket, args.prefix, args.dry_run)
    elif args.action == "upload-results":
        upload_results(args.local_dir, args.bucket, args.prefix)
    elif args.action == "list":
        list_checkpoints(args.bucket, args.prefix)
    elif args.action == "prune":
        sync_checkpoints(args.local_dir, args.bucket, args.prefix, args.dry_run)


if __name__ == "__main__":
    main()
