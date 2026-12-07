#!/usr/bin/env python3
"""Weight gate for the release pipeline.

Fails if the model repo:
  - is not pinned to a full commit SHA (unless --allow-unpinned),
  - contains pickle-based weight files (.bin, .pt, .pkl, ...),
  - contains no .safetensors files.
"""
import argparse
import re
import sys

from huggingface_hub import HfApi

UNSAFE_SUFFIXES = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".npy", ".npz")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id")
    p.add_argument("--revision", required=True, help="Commit SHA to pin")
    p.add_argument("--allow-unpinned", action="store_true")
    args = p.parse_args()

    errors = []
    if not SHA_RE.match(args.revision) and not args.allow_unpinned:
        errors.append(f"revision '{args.revision}' is not a 40-character commit SHA")

    files = HfApi().list_repo_files(args.model, revision=args.revision)
    unsafe = [f for f in files if f.lower().endswith(UNSAFE_SUFFIXES)]
    safetensors = [f for f in files if f.lower().endswith(".safetensors")]

    if unsafe:
        errors.append(f"unsafe weight files found: {unsafe}")
    if not safetensors:
        errors.append("no .safetensors files found")

    if errors:
        print("WEIGHT CHECK FAILED")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"OK: {args.model}@{args.revision} has {len(safetensors)} safetensors file(s), no unsafe files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
