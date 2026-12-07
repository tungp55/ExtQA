#!/usr/bin/env python
"""Export a checkpoint as an fp16 safetensors bundle (weights + tokenizer + metadata).

Example
-------
    python scripts/export_model.py --ckpt runs/<run>/checkpoints/best --out export/xlmr_base_viquad

The result is small (about half of the fp32 checkpoint) and is the folder that
``scripts/infer.py`` and ``scripts/demo.py`` load on the laptop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from extqa.inference.bundle import load_bundle, save_bundle


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--ckpt", type=Path, required=True, help="bundle folder, e.g. checkpoints/best"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fp32", action="store_true", help="keep full precision")
    args = parser.parse_args()

    bundle = load_bundle(args.ckpt, device="cpu", half_on_gpu=False)
    save_bundle(
        bundle.model,
        bundle.encoder,
        bundle.meta,
        args.out,
        dtype=None if args.fp32 else torch.float16,
    )
    size_mb = sum(path.stat().st_size for path in args.out.iterdir()) / 1e6
    print(f"Exported to {args.out} ({size_mb:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
