#!/usr/bin/env bash
# One-shot setup of a fresh Colab VM for real training.
#
#   bash /content/drive/MyDrive/CaoHoc2026/BTL_NLP/code/scripts/vm_setup.sh [dataset ...]
#
# What it does:
#   1. copies the code from the Drive mount to the VM disk (/content/work/btl_nlp)
#   2. git config core.fileMode false   (Drive does not keep file modes; avoids a fake dirty tree)
#   3. pip install -r requirements.txt WITHOUT touching torch (the installed torch is pinned
#      with a constraints file), then pip install -e . --no-deps
#   4. scripts/prepare_data_vm.sh for the given datasets (default: all four)
#
# Environment overrides (mostly for tests):
#   CODE_SRC   default /content/drive/MyDrive/CaoHoc2026/BTL_NLP/code
#   CODE_DEST  default /content/work/btl_nlp
#   PYTHON_BIN default python
#   SKIP_PIP=1 skip the pip steps
#   DRIVE_DATASETS, DATA_ROOT are passed on to prepare_data_vm.sh
set -euo pipefail

CODE_SRC="${CODE_SRC:-/content/drive/MyDrive/CaoHoc2026/BTL_NLP/code}"
CODE_DEST="${CODE_DEST:-/content/work/btl_nlp}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SKIP_PIP="${SKIP_PIP:-0}"

if [ ! -d "$CODE_SRC" ]; then
    echo "ERROR: $CODE_SRC not found. Is Google Drive mounted on the VM?" >&2
    exit 1
fi

echo "=== 1/4 copying code: $CODE_SRC -> $CODE_DEST"
mkdir -p "$CODE_DEST"
if command -v rsync >/dev/null 2>&1; then
    rsync -rlt --no-perms --exclude '.venv/' --exclude '__pycache__/' --exclude '*.egg-info/' \
        "$CODE_SRC"/ "$CODE_DEST"/
else
    cp -r "$CODE_SRC"/. "$CODE_DEST"/
    find "$CODE_DEST" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
    find "$CODE_DEST" -name '*.egg-info' -type d -prune -exec rm -rf {} + 2>/dev/null || true
fi
cd "$CODE_DEST"

echo "=== 2/4 git settings"
if [ -d .git ]; then
    git config core.fileMode false
    echo "core.fileMode=$(git config core.fileMode), HEAD=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
else
    echo "no .git folder: run.json will record git_commit=null"
fi

echo "=== 3/4 python packages"
if [ "$SKIP_PIP" = "1" ]; then
    echo "SKIP_PIP=1: not installing anything"
else
    constraints="$(mktemp)"
    # Keep the torch family exactly as installed on the VM.
    "$PYTHON_BIN" - > "$constraints" <<'PY'
import importlib.metadata as metadata

for name in ("torch", "torchvision", "torchaudio"):
    try:
        print(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        pass
PY
    echo "pinned: $(tr '\n' ' ' < "$constraints")"
    "$PYTHON_BIN" -m pip install -q -r requirements.txt -c "$constraints"
    "$PYTHON_BIN" -m pip install -q -e . --no-deps
    rm -f "$constraints"

    # Tokenizers that ship only a SentencePiece file (markussagen/xlm-roberta-longformer-base-4096,
    # google/bigbird-roberta-base) are converted with sentencepiece's protobuf classes. On the Colab image of
    # 2026-12 (protobuf 6.33.6, sentencepiece 0.2.3 generated with protobuf 7.36) that import fails with
    # "Detected incompatible Protobuf Gencode/Runtime versions": upgrade protobuf, but only when it is needed.
    if ! "$PYTHON_BIN" -c "from sentencepiece import sentencepiece_model_pb2" >/dev/null 2>&1; then
        echo "sentencepiece_model_pb2 does not import with the installed protobuf: upgrading protobuf"
        "$PYTHON_BIN" -m pip install -q -U "protobuf>=7" || echo "WARNING: protobuf upgrade failed"
        "$PYTHON_BIN" -c "from sentencepiece import sentencepiece_model_pb2; print('sentencepiece_model_pb2 OK')" \
            || echo "WARNING: SentencePiece-only tokenizers (XLM-R Longformer, BigBird) will not load"
    fi
fi

echo "=== 4/4 datasets"
bash scripts/prepare_data_vm.sh "$@"

echo
echo "Setup done in $CODE_DEST. Suggested environment for training:"
echo "  export EXTQA_RUNS_ROOT=/content/drive/MyDrive/CaoHoc2026/WORKSPACE/runs/btl_nlp"
echo "  export EXTQA_LOCAL_CKPT_DIR=/content/work/ckpt     # fast local staging for checkpoints"
echo "  export EXTQA_DATA_ROOT=${DATA_ROOT:-/content/work/data}"
(nvidia-smi -L 2>/dev/null || echo "no GPU visible") | head -n 2
"$PYTHON_BIN" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())" 2>/dev/null || true
