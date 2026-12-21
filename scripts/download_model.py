#!/usr/bin/env python3
"""Download Mistral NemoChonk Nano 95B-A7B from HuggingFace.

Model: mistralai/NemoChonk-Nano-95B-A7B-Preview
Size: ~63GB (4 safetensors shards, MXFP4 quantized)
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

DEFAULT_CACHE = os.path.expanduser("~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_hf(repo_id: str, target: str, token: str | None = None):
    """Download all files from a HF repo using the HF API + wget/curl."""
    import subprocess
    import urllib.request

    os.makedirs(target, exist_ok=True)

    # Get file list
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "nemochonk-gdnp3"})
    with urllib.request.urlopen(req) as resp:
        info = json.load(resp)

    files = [s["rfilename"] for s in info.get("siblings", [])
             if s["rfilename"].endswith((".safetensors", ".json", ".md"))]

    print(f"Downloading {len(files)} files from {repo_id} -> {target}")

    for fname in files:
        dst = os.path.join(target, fname)
        if os.path.exists(dst):
            print(f"  SKIP {fname} (exists)")
            continue
        url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
        print(f"  GET  {fname} ...")
        subprocess.run(
            ["curl", "-L", "--progress-bar", "-o", dst, url],
            check=True,
        )

    # Verify index
    index_path = os.path.join(target, "consolidated.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            idx = json.load(f)
        total = idx["metadata"]["total_size"]
        print(f"\nManifest OK: {len(idx['weight_map'])} weights, {total / 1e9:.1f} GB total")

    print("Done.")


def main():
    parser = argparse.ArgumentParser(description="Download NemoChonk Nano model")
    parser.add_argument("--target", default=DEFAULT_CACHE,
                        help=f"Target directory (default: {DEFAULT_CACHE})")
    parser.add_argument("--repo", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--token", help="HF token (or set HF_TOKEN env)")
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    download_hf(args.repo, args.target, token)


if __name__ == "__main__":
    main()
