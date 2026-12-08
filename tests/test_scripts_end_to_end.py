"""Run the real command-line scripts on tiny local data and a tiny local model.

Nothing is downloaded: the "pretrained" encoder and tokenizer are written to a temporary folder in
the Hugging Face format, and the datasets are tiny files in the real dataset formats. This checks
the whole chain EDA -> build ViQuAD-Long -> train -> export -> evaluate -> infer.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from transformers import BertConfig, BertModel

from extqa.inference.bundle import load_bundle
from tests.conftest import CORPUS
from tests.helpers import write_viquad_parquet

REPO = Path(__file__).resolve().parents[1]


def run_script(name: str, *args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    command = [sys.executable, str(REPO / "scripts" / name), *map(str, args)]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout, cwd=REPO)
    assert completed.returncode == 0, (
        f"{name} failed:\n{completed.stdout[-3000:]}\n{completed.stderr[-3000:]}"
    )
    return completed


def write_yaml(path: Path, content: dict) -> Path:
    path.write_text(yaml.safe_dump(content, allow_unicode=True), encoding="utf-8")
    return path


def latest_run(root: Path, suffix: str) -> Path:
    runs = sorted(path for path in root.iterdir() if path.name.endswith(suffix))
    assert runs, f"no run folder ending with {suffix} in {root}"
    return runs[-1]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory, bert_tokenizer):
    """Tiny data root, tiny pretrained model folder, and an output root."""
    root = tmp_path_factory.mktemp("e2e")
    data_root = root / "data"

    # Real-format datasets. Titles repeat across a few paragraphs to exercise the grouped split.
    titles = [f"bài {chr(97 + i)}" for i in range(14)]
    write_viquad_parquet(data_root, "train", titles)
    write_viquad_parquet(data_root, "validation", ["kiểm tra a", "kiểm tra b", "kiểm tra c"])

    # Tiny "pretrained" encoder + tokenizer in Hugging Face format.
    model_dir = root / "tiny-bert"
    config = BertConfig(
        vocab_size=len(bert_tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=256,
        type_vocab_size=2,
        pad_token_id=bert_tokenizer.pad_token_id,
    )
    BertModel(config, add_pooling_layer=False).save_pretrained(model_dir)
    bert_tokenizer.save_pretrained(model_dir)

    return {"root": root, "data": data_root, "model": model_dir, "runs": root / "runs"}


def build_long(workspace, output_dir, **settings):
    config = write_yaml(
        workspace["root"] / f"{output_dir}.yaml",
        {
            "source": {"dataset": "viquad2-v1", "split": "test"},
            "length_tokenizer": str(workspace["model"]),
            "target_tokens": [128, 192],
            "max_gold_tokens": 60,
            "output_dir": output_dir,
            "seed": 3,
            **settings,
        },
    )
    command = [
        sys.executable,
        str(REPO / "scripts" / "build_viquad_long.py"),
        "--config",
        str(config),
        "--data-root",
        str(workspace["data"]),
    ]
    return subprocess.run(command, capture_output=True, text=True, timeout=600, cwd=REPO)


def test_build_stops_when_the_set_covers_too_few_titles(workspace):
    stopped = build_long(workspace, "long_too_few", max_questions=4, min_titles=10)
    assert stopped.returncode != 0
    assert "only 3 titles" in (stopped.stderr + stopped.stdout)
    assert not (workspace["data"] / "long_too_few").exists()  # nothing was written

    warned = build_long(
        workspace, "long_warn", max_questions=4, min_titles=10, fail_on_few_titles=False
    )
    assert warned.returncode == 0, warned.stderr[-2000:]
    manifest = json.loads((workspace["data"] / "long_warn" / "manifest_test.json").read_text())
    assert manifest["diagnostics"]["min_titles_ok"] is False
    assert manifest["diagnostics"]["n_questions"] == 4
    assert manifest["diagnostics"]["n_titles"] == 3  # 4 questions still touch all 3 titles
    assert manifest["diagnostics"]["sampling"]["method"] == "stratified_by_title"


def test_whole_pipeline(workspace):
    data, model, runs = workspace["data"], workspace["model"], workspace["runs"]
    common = ["--output-root", str(runs), "--data-root", str(data)]

    # ---- EDA ---------------------------------------------------------------
    eda_config = write_yaml(
        workspace["root"] / "eda.yaml",
        {
            "run": {"name": "eda"},
            "datasets": [
                {"dataset": "viquad2-v1", "split": "train"},
                {"dataset": "viquad2-v1", "split": "dev"},
                {"dataset": "viquad2-v1", "split": "test"},
            ],
            "tokenizers": [{"name": str(model)}],
            "length_buckets": [16, 64, 256],
            "window_sizes": [48],
            "stride": 8,
        },
    )
    run_script("eda.py", "--config", eda_config, *common)
    eda_dir = latest_run(runs, "-eda")
    report = json.loads((eda_dir / "eda_report.json").read_text())
    assert set(report["splits"]) == {"viquad2-v1:train", "viquad2-v1:dev", "viquad2-v1:test"}
    assert report["overlaps"]["viquad2-v1:train vs viquad2-v1:dev"]["shared_titles"] == 0
    assert (eda_dir / "eda_report.md").exists() and list((eda_dir / "figures").glob("*.png"))

    # ---- ViQuAD-Long ---------------------------------------------------------
    build_config = write_yaml(
        workspace["root"] / "build.yaml",
        {
            "source": {"dataset": "viquad2-v1", "split": "test"},
            "length_tokenizer": str(model),
            "target_tokens": [128, 192],
            "positions": ["start", "middle", "end"],
            "max_gold_tokens": 60,
            "output_dir": "viquad_long",
            "seed": 3,
            "min_titles": 3,  # the tiny test split has exactly 3 titles
        },
    )
    run_script("build_viquad_long.py", "--config", build_config, "--data-root", str(data))
    long_file = data / "viquad_long" / "viquad_long_test.jsonl"
    manifest = json.loads((data / "viquad_long" / "manifest_test.json").read_text())
    assert (
        manifest["offsets_verified"]
        and manifest["examples"] == long_file.read_text().count("\n") > 0
    )
    diagnostics = manifest["diagnostics"]
    assert diagnostics["n_titles"] == 3 and diagnostics["min_titles_ok"] is True
    assert diagnostics["n_contexts"] == manifest["examples"]
    assert diagnostics["n_questions"] * 2 * 3 == manifest["examples"]  # 2 lengths x 3 positions
    assert set(diagnostics["questions_per_title"]) == {"min", "max", "mean", "median"}
    assert sum(diagnostics["per_title"].values()) == diagnostics["n_questions"]

    # ---- train (2 tiny epochs) ------------------------------------------------
    train_config = write_yaml(
        workspace["root"] / "train.yaml",
        {
            "run": {"name": "tiny_train", "seed": 1},
            "data": {
                "train": [{"dataset": "viquad2-v1", "split": "train"}],
                "dev": [{"dataset": "viquad2-v1", "split": "dev"}],
                "test": [{"dataset": "viquad2-v1", "split": "test", "label": "viquad2-test"}],
            },
            "tokenizer": {"name": str(model), "max_question_tokens": 24},
            "model": {"name": str(model), "head_dropout": 0.0},
            "features": {"max_length": 96, "stride": 16},
            "training": {
                "epochs": 2,
                "batch_size": 8,
                "learning_rate": 3.0e-3,
                "log_every_steps": 2,
                "num_workers": 0,
                "precision": "fp32",
                "save_every_steps": 4,
                "eval_batch_size": 8,
            },
            "decoding": {"max_answer_length": 8},
            "use_no_answer": True,
        },
    )
    staging = workspace["root"] / "local_ckpt"  # stands in for the VM's local disk
    run_script("train.py", "--config", train_config, "--local-ckpt-dir", staging, *common)
    train_dir = latest_run(runs, "-tiny_train")

    for name in (
        "train.log",
        "metrics.jsonl",
        "config.yaml",
        "run.json",
        "nvidia-smi.txt",
        "test_metrics.json",
        "export_check.json",
    ):
        assert (train_dir / name).exists(), name
    # staged checkpoints were copied to the run, verified, and `last` was dropped afterwards
    assert not (train_dir / "checkpoints" / "last").exists()
    assert not (staging / train_dir.name / "last").exists()
    assert (train_dir / "checkpoints" / "best" / "model.safetensors").exists()
    assert (train_dir / "export" / "model.safetensors").exists()
    for final_file in (train_dir / "checkpoints" / "best").iterdir():
        staged_file = staging / train_dir.name / "best" / final_file.name
        assert final_file.stat().st_size == staged_file.stat().st_size, final_file.name
    assert not list(train_dir.rglob("*.copying"))
    assert json.loads((train_dir / "run.json").read_text())["status"] == "completed"
    log_text = (train_dir / "train.log").read_text()
    assert "EVAL test/viquad2-test" in log_text
    assert (
        "EXPORT CHECK on" in log_text and "All checkpoint copies finished and verified" in log_text
    )
    check = json.loads((train_dir / "export_check.json").read_text())
    # a barely trained tiny model has near-tied logits, so fp16 rounding may flip answers: only
    # the bookkeeping is asserted here (real runs read the difference from export_check.json)
    assert check["examples"] == 6
    for metric in ("exact_match", "f1"):
        assert check["difference"][metric] == pytest.approx(
            check["fp16_export"][metric] - check["fp32_best"][metric]
        )
    summary = json.loads((train_dir / "train_summary.json").read_text())
    assert {"train_seconds", "eval_seconds", "checkpoint_seconds"} <= set(summary)
    assert "Infinity" not in (train_dir / "metrics.jsonl").read_text()

    # the export is fp16, loads without any download and keeps the tuned no-answer threshold
    export_dir = train_dir / "export"
    assert (export_dir / "model.safetensors").stat().st_size < (
        train_dir / "checkpoints" / "best" / "model.safetensors"
    ).stat().st_size
    bundle = load_bundle(export_dir, device="cpu")
    assert bundle.meta.use_no_answer and bundle.meta.null_threshold is not None

    # ---- resume a finished run is a no-op that still works ----------------------
    run_script("train.py", "--resume", train_dir, *common)
    assert "RESUMING" in (train_dir / "train.log").read_text()
    resumes = json.loads((train_dir / "run.json").read_text())["resumes"]
    assert len(resumes) == 1 and resumes[0]["previous_status"] == "completed"
    assert not resumes[0]["unclean_stop"]

    # ---- keep `last` when asked; benchmark mode writes nothing --------------------
    keep_config = write_yaml(
        workspace["root"] / "keep.yaml",
        {
            **yaml.safe_load(train_config.read_text()),
            "run": {"name": "tiny_keep", "seed": 1},
            "training": {
                **yaml.safe_load(train_config.read_text())["training"],
                "delete_last_checkpoint": False,
                "export_check_examples": 0,
            },
        },
    )
    run_script("train.py", "--config", keep_config, *common)
    keep_dir = latest_run(runs, "-tiny_keep")
    assert (keep_dir / "checkpoints" / "last" / "training_state.pt").exists()
    assert not (keep_dir / "export_check.json").exists()

    run_script(
        "train.py",
        "--config",
        train_config,
        "--no-checkpoint",
        "--set",
        "training.max_steps=2",
        "--set",
        "run.name=tiny_bench",
        *common,
    )
    bench_dir = latest_run(runs, "-tiny_bench")
    assert not (bench_dir / "checkpoints").exists() and not (bench_dir / "export").exists()
    assert not (bench_dir / "test_metrics.json").exists()
    assert json.loads((bench_dir / "run.json").read_text())["status"] == "completed"
    assert "benchmark mode" in (bench_dir / "train.log").read_text()

    # ---- evaluate several strategies --------------------------------------------
    eval_config = write_yaml(
        workspace["root"] / "eval.yaml",
        {
            "run": {"name": "tiny_eval"},
            "data": {
                "dev": [{"dataset": "viquad2-v1", "split": "dev"}],
                "test": [
                    {"dataset": "viquad2-v1", "split": "test", "label": "viquad2-test"},
                    {
                        "dataset": "jsonl",
                        "split": "test",
                        "path": "viquad_long/viquad_long_test.jsonl",
                        "label": "viquad-long",
                    },
                ],
            },
            "strategies": [
                {"name": "trunc", "kind": "truncation", "max_length": 96},
                {"name": "sw", "kind": "sliding_window", "max_length": 96, "stride": 16},
                {
                    "name": "bm25_top2",
                    "kind": "retrieve",
                    "top_k": 2,
                    "max_length": 96,
                    "stride": 16,
                },
                {"name": "oracle", "kind": "oracle", "max_length": 96, "stride": 16},
                {"name": "too_long", "kind": "full", "max_length": 4096},  # skipped with a warning
            ],
            "baseline": "trunc",
            "options": {
                "latency_mode": True,
                "warmup_examples": 1,
                "bootstrap_samples": 50,
                "null_threshold": "tune",
                "breakdown_by": [
                    "target_tokens",
                    "answer_position",
                    "target_tokens|answer_position",
                ],
            },
        },
    )
    run_script("evaluate.py", "--config", eval_config, "--ckpt", export_dir, *common)
    eval_dir = latest_run(runs, "-tiny_eval")

    results = json.loads((eval_dir / "results.json").read_text())
    names = {(r["dataset"], r["strategy"]) for r in results}
    assert ("viquad-long", "sw") in names and ("viquad-long", "oracle") in names
    assert not any(r["strategy"] == "too_long" for r in results)
    long_sw = next(r for r in results if r["dataset"] == "viquad-long" and r["strategy"] == "sw")
    assert {"answer_coverage", "chunks_read_per_question"} <= set(long_sw["retrieval"])
    assert long_sw["latency"]["p95_ms"] >= long_sw["latency"]["p50_ms"] > 0
    assert "target_tokens|answer_position" in long_sw["breakdown"]
    long_bm25 = next(
        r for r in results if r["dataset"] == "viquad-long" and r["strategy"] == "bm25_top2"
    )
    assert "recall@1" in long_bm25["retrieval"] and "recall@3" in long_bm25["retrieval"]
    assert (eval_dir / "results.md").read_text().startswith("# Evaluation results")
    assert list((eval_dir / "predictions").glob("*.jsonl")) and list(
        (eval_dir / "errors").glob("*.json")
    )
    assert "F1(sw) - F1(trunc)" in (eval_dir / "train.log").read_text()

    # ---- infer -------------------------------------------------------------------
    document = workspace["root"] / "doc.txt"
    document.write_text(" ".join(CORPUS[:6]), encoding="utf-8")
    completed = run_script(
        "infer.py",
        "--ckpt",
        export_dir,
        "--question",
        "Thủ đô của Việt Nam ở đâu?",
        "--context-file",
        document,
        "--strategy",
        "bm25_top_k",
        "--top-k",
        "2",
        "--max-length",
        "64",
        "--stride",
        "8",
        "--device",
        "cpu",
        "--json",
    )
    answer = json.loads(completed.stdout[completed.stdout.index("{") :])
    assert {"answer", "source", "windows_read", "windows_total", "latency_ms"} <= set(answer)
    assert answer["windows_read"] <= 2


def test_demo_interface_builds_if_gradio_is_installed(
    workspace, bert_encoder, bert_tokenizer, make_tiny_model
):
    pytest.importorskip("gradio")
    import importlib.util

    from extqa.inference.bundle import Bundle, BundleMeta
    from extqa.inference.service import QAService

    spec = importlib.util.spec_from_file_location("demo_script", REPO / "scripts" / "demo.py")
    demo_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo_module)

    model = make_tiny_model(bert_tokenizer).eval()
    meta = BundleMeta(encoder=bert_encoder.describe(), max_length=64, stride=16, base_model="tiny")
    service = QAService(Bundle(model, bert_encoder, meta, torch.device("cpu")))
    assert demo_module.build_interface(service) is not None
