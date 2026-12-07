#!/usr/bin/env bash
# Copy dataset archives from the mounted Google Drive to the VM disk, verify SHA256, extract.
#
# Run this on the Colab VM (after `colab drivemount`). Data never goes through your own machine:
# Drive -> VM disk happens inside Google's network.
#
# Usage:
#   bash scripts/prepare_data_vm.sh                       # all four datasets
#   bash scripts/prepare_data_vm.sh viquad2-v1 vlogqa-v1  # only some
#
# Environment overrides:
#   DRIVE_DATASETS  (default /content/drive/MyDrive/CaoHoc2026/WORKSPACE/datasets)
#   DATA_ROOT       (default /content/work/data)
set -euo pipefail

DRIVE_DATASETS="${DRIVE_DATASETS:-/content/drive/MyDrive/CaoHoc2026/WORKSPACE/datasets}"
DATA_ROOT="${DATA_ROOT:-/content/work/data}"
DEFAULT_DATASETS=(viquad2-v1 vlogqa-v1 xquad-vi-v1 mlqa-vi-v1)

if [ "$#" -gt 0 ]; then
    DATASETS=("$@")
else
    DATASETS=("${DEFAULT_DATASETS[@]}")
fi

if [ ! -d "$DRIVE_DATASETS" ]; then
    echo "ERROR: $DRIVE_DATASETS not found. Is Google Drive mounted on the VM?" >&2
    exit 1
fi

mkdir -p "$DATA_ROOT"

for name in "${DATASETS[@]}"; do
    source_dir="$DRIVE_DATASETS/$name"
    target_dir="$DATA_ROOT/$name"
    marker="$target_dir/.extracted_ok"

    echo "=== $name ==="
    if [ ! -f "$source_dir/data.tar" ]; then
        echo "ERROR: $source_dir/data.tar not found" >&2
        exit 1
    fi

    expected="$(awk '{print $1}' "$source_dir/data.tar.sha256" | head -n 1)"
    if [ -z "$expected" ]; then
        echo "ERROR: could not read the expected hash from $source_dir/data.tar.sha256" >&2
        exit 1
    fi

    if [ -f "$marker" ] && [ "$(cat "$marker")" = "$expected" ]; then
        echo "already extracted (sha256 $expected), skipping"
        continue
    fi

    # 1. copy Drive -> VM disk (one large file: fast, unlike thousands of small files)
    staging="$DATA_ROOT/.staging-$name"
    rm -rf "$staging"
    mkdir -p "$staging"
    echo "copying data.tar ..."
    cp "$source_dir/data.tar" "$staging/data.tar"

    # 2. verify
    actual="$(sha256sum "$staging/data.tar" | awk '{print $1}')"
    if [ "$actual" != "$expected" ]; then
        echo "ERROR: sha256 mismatch for $name (expected $expected, got $actual)" >&2
        rm -rf "$staging"
        exit 1
    fi
    echo "sha256 OK: $actual"

    # 3. extract
    rm -rf "$target_dir"
    mkdir -p "$target_dir"
    tar -xf "$staging/data.tar" -C "$target_dir"
    echo "$expected" > "$marker"
    rm -rf "$staging"
    echo "extracted to $target_dir"
    ls "$target_dir" | head -n 20
done

echo "Done. Data root: $DATA_ROOT"
