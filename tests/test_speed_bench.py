"""Speed benchmark (scripts/bench_inference.py): protocol helpers and the whole script on tiny CPU models.

Nothing is downloaded: bundles are tiny random models written with ``save_bundle``. Timings of a CPU test are
meaningless; what is checked is the plumbing: which cells exist, what each number counts, resume, n/a and OOM.
"""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from extqa.config import SpeedConfig, load_config
from extqa.data.datasets import save_examples_jsonl
from extqa.evaluation import speed_bench
from extqa.evaluation.speed_bench import (
    ForwardProbe,
    SegmenterProbe,
    cell_key,
    forward_batch_size_for,
    latency_stats,
    resolve_export,
    resolve_precision,
    summarize_rows,
)
from extqa.inference.bundle import BundleMeta, save_bundle
from tests.conftest import CORPUS, make_example
from tests.test_scripts_end_to_end import write_yaml

REPO = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("bench_inference", REPO / "scripts" / "bench_inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Shipped configs
# --------------------------------------------------------------------------- #


def test_shipped_speed_configs_cover_every_model_with_the_same_protocol():
    all_models = load_config(REPO / "configs/eval/speed_all.yaml", SpeedConfig)
    long_files = load_config(REPO / "configs/eval/speed_viquad_long.yaml", SpeedConfig)

    # same models, strategies and measurement protocol; only the questions differ
    assert all_models.models == long_files.models
    assert all_models.strategies == long_files.strategies
    assert all_models.precision == long_files.precision == "auto"
    assert all_models.options.warmup_examples == long_files.options.warmup_examples
    assert all_models.options.forward_batch_tokens == long_files.options.forward_batch_tokens

    names = [model.name for model in all_models.models]
    assert len(names) == len(set(names)) == 10
    assert {m.group for m in all_models.models} == {"short", "long"}
    assert [m.name for m in all_models.models if m.group == "long"] == [
        "mmBERT-4096",
        "XLM-R Longformer",
        "PhoBERT-Longformer",
        "BigBird",
    ]

    # 200 vlogqa-test + 200 viquad2-test answerable questions, one seed for everybody
    sources = {source.display_name: source for source in all_models.data.test}
    assert set(sources) == {"vlogqa-test-200", "viquad2-test-200"}
    for source in sources.values():
        assert source.answerable_only and source.max_questions == 200 and source.sample_seed == 42
    (long_source,) = long_files.data.test
    assert long_source.max_questions == 25 and long_source.sample_seed == 42
    assert long_source.path == "viquad_long/viquad_long_test.jsonl"

    # strategies: short encoders use their trained window, long ones fixed windows; 8192 exists for the long group
    by_name = {spec.name: spec for spec in all_models.strategies}
    assert {n for n, s in by_name.items() if "short" in s.groups} == {"truncation", "sliding", "bm25_top3"}
    assert {n for n, s in by_name.items() if "long" in s.groups} == {
        "windows_512_128",
        "full_2048",
        "full_4096",
        "full_8192",
    }
    assert by_name["sliding"].max_length is None and by_name["sliding"].stride is None
    assert by_name["bm25_top3"].top_k == 3
    assert all_models.options.batched_datasets == ["vlogqa-test-200", "viquad2-test-200"]
    assert long_files.options.batched_datasets == ["viquad-long-25q"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def test_forward_batch_size_follows_a_token_budget():
    assert [forward_batch_size_for(length, 8192) for length in (256, 512, 2048, 4096, 8192)] == [
        32,
        16,
        4,
        2,
        1,
    ]
    assert forward_batch_size_for(8192, 4096) == 1  # never zero


def test_precision_is_fp32_on_cpu_and_follows_the_gpu_otherwise(monkeypatch):
    assert resolve_precision("auto", torch.device("cpu")) == (None, "fp32")
    assert resolve_precision("bf16", torch.device("cpu")) == (None, "fp32")

    monkeypatch.setattr(speed_bench, "native_bf16_supported", lambda device=None: False)
    assert resolve_precision("auto", torch.device("cuda")) == (torch.float16, "fp16")  # T4
    monkeypatch.setattr(speed_bench, "native_bf16_supported", lambda device=None: True)
    assert resolve_precision("auto", torch.device("cuda")) == (torch.bfloat16, "bf16")  # L4
    assert resolve_precision("fp16", torch.device("cuda")) == (torch.float16, "fp16")
    with pytest.raises(ValueError):
        resolve_precision("int8", torch.device("cuda"))


def test_latency_stats_percentiles():
    stats = latency_stats(list(range(1, 101)))  # 1..100 ms
    assert stats["mean"] == pytest.approx(50.5)
    assert stats["p50"] == pytest.approx(50.5)
    assert stats["p95"] == pytest.approx(95.05)
    assert stats["max"] == 100 and stats["min"] == 1
    assert latency_stats([])["p95"] == 0.0


def test_summarize_rows_averages_stages_and_reports_pyvi_only_when_measured():
    rows = [
        {"e2e_ms": 100.0, "forward_ms": 60.0, "tokenize_ms": 10.0, "retrieve_ms": 0.0, "reader_ms": 80.0,
         "decode_ms": 5.0, "chunks_read": 2, "chunks_total": 4, "tokens_real": 900, "tokens_padded": 1000},
        {"e2e_ms": 300.0, "forward_ms": 200.0, "tokenize_ms": 30.0, "retrieve_ms": 0.0, "reader_ms": 240.0,
         "decode_ms": 15.0, "chunks_read": 4, "chunks_total": 4, "tokens_real": 1100, "tokens_padded": 1200},
    ]
    summary = summarize_rows(rows)
    assert summary["n"] == 2
    assert summary["e2e_ms"]["mean"] == pytest.approx(200.0)
    assert summary["q_per_s_bs1"] == pytest.approx(2 / 0.4)  # 2 questions in 0.4 s of answering time
    assert summary["forward_ms"]["mean"] == pytest.approx(130.0)
    assert summary["stage_mean_ms"] == {"tokenize": 20.0, "retrieve": 0.0, "reader": 160.0, "decode": 10.0}
    assert summary["chunks_read"] == 3.0 and summary["tokens_real"] == 1000.0
    assert "pyvi_ms" not in summary

    rows[0]["pyvi_ms"], rows[1]["pyvi_ms"] = 4.0, 8.0
    assert summarize_rows(rows)["pyvi_ms"]["mean"] == pytest.approx(6.0)


def test_resolve_export_picks_the_newest_match(tmp_path):
    for run_id in ("20261207-100000-b_x", "20261208-100000-b_x", "20261208-090000-other"):
        (tmp_path / run_id / "export").mkdir(parents=True)
    assert resolve_export(tmp_path, "*-b_x/export").parent.name == "20261208-100000-b_x"
    assert resolve_export(tmp_path, "20261207-100000-b_x/export").parent.name == "20261207-100000-b_x"
    with pytest.raises(FileNotFoundError):
        resolve_export(tmp_path, "*-missing/export")
    with pytest.raises(FileNotFoundError):
        resolve_export(tmp_path, "nope/export")


def test_cell_key_is_filesystem_safe():
    assert cell_key("XLM-R base (B)", "vlogqa-test-200", "bm25_top3") == "XLM-R_base__B___vlogqa-test-200__bm25_top3"


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #


def test_forward_probe_counts_calls_and_tokens_and_can_be_removed(bert_tokenizer, make_tiny_model):
    model = make_tiny_model(bert_tokenizer).eval()
    probe = ForwardProbe(model, torch.device("cpu")).install()
    input_ids = torch.randint(5, 50, (2, 12))
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[1, 8:] = 0  # 4 padding tokens in the second row
    with torch.inference_mode():
        model(input_ids=input_ids, attention_mask=mask)
        model(input_ids=input_ids[:1], attention_mask=mask[:1])
    measured = probe.collect()
    assert measured["forward_calls"] == 2
    assert measured["tokens_padded"] == 24 + 12
    assert measured["tokens_real"] == 20 + 12
    assert measured["forward_ms"] > 0

    probe.reset()
    assert probe.collect()["forward_calls"] == 0
    probe.remove()
    assert "forward" not in model.__dict__
    with torch.inference_mode():
        model(input_ids=input_ids, attention_mask=mask)  # still works, no longer counted
    assert probe.collect()["forward_calls"] == 0


def test_segmenter_probe_times_segmentation_and_cache_off_forces_it_every_time(phobert_encoder):
    probe = SegmenterProbe(phobert_encoder.segmenter).install()
    context = CORPUS[0] + " " + CORPUS[1]

    phobert_encoder.encode_windows("Thủ đô là gì?", context, 64, 16)
    first_calls = probe.ms
    assert first_calls > 0

    probe.reset()
    phobert_encoder.encode_windows("Thủ đô là gì?", context, 64, 16)  # the document is cached
    document_ms_cached = probe.ms  # only the (short) question is segmented

    phobert_encoder.set_context_cache_size(0)
    counted = []
    original = phobert_encoder.segmenter.segment

    def counting(text):
        counted.append(len(text))
        return original(text)

    phobert_encoder.segmenter.segment = counting
    phobert_encoder.encode_windows("Thủ đô là gì?", context, 64, 16)
    phobert_encoder.encode_windows("Thủ đô là gì?", context, 64, 16)
    assert sum(1 for length in counted if length >= len(context)) == 2  # document segmented twice
    assert document_ms_cached >= 0
    probe.remove()


# --------------------------------------------------------------------------- #
# The whole script on tiny CPU bundles
# --------------------------------------------------------------------------- #


@pytest.fixture()
def bench_world(tmp_path, bert_tokenizer, bert_encoder, make_tiny_model, long_context):
    """models root with two tiny exports, a data root with a jsonl dataset, and a config writer."""
    models = tmp_path / "models"
    torch.manual_seed(0)

    def export(run_id, kind_max_length):
        model = make_tiny_model(bert_tokenizer, max_positions=128).eval()
        meta = BundleMeta(encoder=bert_encoder.describe(), base_model="tiny", max_length=kind_max_length, stride=16)
        save_bundle(model, bert_encoder, meta, models / run_id / "export")

    export("20261201-000000-tiny_short", 64)
    export("20261201-000001-tiny_long", 96)

    examples = []
    for index in range(6):
        examples.append(
            make_example(f"q{index}", long_context, "Tỉnh nào trồng nhiều cà phê?", "Đắk Lắk", title=f"t{index % 3}")
        )
    data = tmp_path / "data"
    save_examples_jsonl(examples, data / "toy" / "toy.jsonl")

    def write_config(**override):
        content = {
            "run": {"name": "speed_test", "output_root": str(tmp_path / "runs"), "seed": 42},
            "data": {
                "test": [
                    {"dataset": "jsonl", "split": "test", "path": "toy/toy.jsonl", "label": "toy", "max_questions": 4}
                ]
            },
            "precision": "auto",
            "models": [
                {"name": "short tiny", "export": "*-tiny_short/export", "group": "short", "task": "toy"},
                {"name": "long tiny", "export": "*-tiny_long/export", "group": "long", "task": "toy"},
            ],
            "strategies": [
                {"name": "truncation", "kind": "truncation", "groups": ["short"]},
                {"name": "sliding", "kind": "sliding_window", "groups": ["short"]},
                {"name": "bm25_top3", "kind": "retrieve", "top_k": 2, "groups": ["short"]},
                {"name": "windows_64_16", "kind": "sliding_window", "max_length": 64, "stride": 16, "groups": ["long"]},
                {"name": "full_4096", "kind": "full", "max_length": 4096, "stride": 256, "groups": ["long"]},
            ],
            "decoding": {"max_answer_length": 10, "n_best": 5},
            "options": {
                "warmup_examples": 1,
                "forward_batch_tokens": 256,
                "batched_examples": 2,
                "batched_forward_tokens": 512,
                "batched_datasets": ["toy"],
            },
        }
        content.update(override)
        return write_yaml(tmp_path / "speed.yaml", content)

    return {"tmp": tmp_path, "models": models, "data": data, "config": write_config, "runs": tmp_path / "runs"}


def run_bench(world, *extra):
    script = load_script()
    return script.main(
        [
            "--config", str(world["config"]()),
            "--models-root", str(world["models"]),
            "--data-root", str(world["data"]),
            "--output-root", str(world["runs"]),
            "--device", "cpu",
            *extra,
        ]
    )


def only_run(world):
    (run_dir,) = [p for p in world["runs"].iterdir() if p.name.endswith("-speed_test")]
    return run_dir


def test_script_measures_every_planned_cell_and_writes_the_reports(bench_world):
    assert run_bench(bench_world) == 0
    run_dir = only_run(bench_world)

    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    cells = {(c["model"], c["strategy"]): c for c in results["cells"]}
    assert set(cells) == {
        ("short tiny", "truncation"),
        ("short tiny", "sliding"),
        ("short tiny", "bm25_top3"),
        ("long tiny", "windows_64_16"),
        ("long tiny", "full_4096"),
    }
    assert results["hardware"]["precision"] == "fp32" and results["hardware"]["gpu"] is None

    # same questions for every model: the fingerprint of the ids is stored once
    inputs = json.loads((run_dir / "inputs.json").read_text(encoding="utf-8"))
    assert inputs["toy"]["n_questions"] == 4 and len(inputs["toy"]["sha256_of_ids"]) == 64

    truncation, sliding, bm25 = (cells[("short tiny", n)] for n in ("truncation", "sliding", "bm25_top3"))
    for cell in (truncation, sliding, bm25):
        assert cell["status"] == "ok" and cell["n"] == 4 and cell["precision"] == "fp32"
        assert cell["e2e_ms"]["p95"] >= cell["e2e_ms"]["p50"] > 0
        assert cell["forward_ms"]["mean"] > 0 and cell["quality"]["f1"] >= 0
        # the stage split is always inside the end-to-end wall clock
        assert sum(cell["stage_mean_ms"].values()) <= cell["e2e_ms"]["mean"] * 1.05
    # truncation reads 1 window, sliding all of them, bm25 the top 2: the reading cost shows up in the cells
    assert truncation["chunks_read"] == 1.0
    assert sliding["chunks_read"] == sliding["chunks_total"] > truncation["chunks_read"]
    assert bm25["chunks_read"] == 2.0 and bm25["chunks_total"] == sliding["chunks_total"]
    assert truncation["tokens_real"] < bm25["tokens_real"] < sliding["tokens_real"]
    assert sliding["max_length"] == 64 and sliding["stride"] == 16
    assert cells[("long tiny", "windows_64_16")]["max_length"] == 64
    # batched throughput exists for this dataset and gives the same answers as the one-by-one pass
    assert sliding["batched"]["q_per_s"] > 0 and sliding["batched"]["f1"] == pytest.approx(sliding["quality"]["f1"])

    # the context is longer than the model's 128 positions: full_4096 cannot run, and says so
    unsupported = cells[("long tiny", "full_4096")]
    assert unsupported["status"] == "unsupported" and "128" in unsupported["reason"]

    rows = [json.loads(line) for line in (run_dir / "per_question" / (cell_key("short tiny", "toy", "sliding") + ".jsonl")).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and {"e2e_ms", "forward_ms", "tokens_real", "chunks_read"} <= set(rows[0])

    markdown = (run_dir / "results.md").read_text(encoding="utf-8")
    assert "## toy" in markdown and "| short tiny | sliding |" in markdown and "n/a" in markdown


def test_resume_skips_finished_cells_and_redoes_a_broken_one(bench_world, monkeypatch):
    run_bench(bench_world)
    run_dir = only_run(bench_world)
    cells_dir = run_dir / "cells"
    key = cell_key("short tiny", "toy", "sliding")
    before = (cells_dir / key).with_suffix(".json").read_text(encoding="utf-8")
    broken = cell_key("short tiny", "toy", "truncation")
    (cells_dir / f"{broken}.json").write_text("{ half written", encoding="utf-8")

    measured = []
    original = speed_bench.run_cell

    def spy(context, spec, *args, **kwargs):
        measured.append((context.model_name, spec.name))
        return original(context, spec, *args, **kwargs)

    script = load_script()
    monkeypatch.setattr(script, "run_cell", spy)
    script.main(
        [
            "--config", str(bench_world["config"]()), "--models-root", str(bench_world["models"]),
            "--data-root", str(bench_world["data"]), "--output-root", str(bench_world["runs"]),
            "--device", "cpu", "--resume", str(run_dir),
        ]
    )
    assert measured == [("short tiny", "truncation")]  # only the half-written file was measured again
    assert (cells_dir / f"{key}.json").read_text(encoding="utf-8") == before
    assert json.loads((cells_dir / f"{broken}.json").read_text(encoding="utf-8"))["status"] == "ok"


def test_out_of_memory_is_recorded_and_the_benchmark_goes_on(bench_world, monkeypatch):
    original = speed_bench.measure_latency

    def failing(pipeline, examples, probe, segmenter_probe, on_progress=None):
        if pipeline.strategy.name == "sliding":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return original(pipeline, examples, probe, segmenter_probe, on_progress)

    monkeypatch.setattr(speed_bench, "measure_latency", failing)
    assert run_bench(bench_world) == 0
    cells = {
        (c["model"], c["strategy"]): c
        for c in json.loads((only_run(bench_world) / "results.json").read_text(encoding="utf-8"))["cells"]
    }
    assert cells[("short tiny", "sliding")]["status"] == "oom"
    assert "out of memory" in cells[("short tiny", "sliding")]["reason"].lower()
    assert cells[("short tiny", "bm25_top3")]["status"] == "ok"  # the next cell still ran
    assert "OOM" in (only_run(bench_world) / "results.md").read_text(encoding="utf-8")


def test_a_failing_batched_pass_keeps_the_latency_numbers(bench_world, monkeypatch):
    def failing(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(speed_bench, "measure_batched", failing)
    run_bench(bench_world)
    cells = {
        (c["model"], c["strategy"]): c
        for c in json.loads((only_run(bench_world) / "results.json").read_text(encoding="utf-8"))["cells"]
    }
    sliding = cells[("short tiny", "sliding")]
    assert sliding["status"] == "ok" and sliding["e2e_ms"]["p50"] > 0
    assert sliding["batched"]["status"] == "oom" and "q_per_s" not in sliding["batched"]


def test_a_model_that_cannot_be_loaded_is_reported_not_fatal(bench_world):
    import shutil

    shutil.rmtree(next(bench_world["models"].glob("*-tiny_long")))
    assert run_bench(bench_world) == 0
    cells = [
        c for c in json.loads((only_run(bench_world) / "results.json").read_text(encoding="utf-8"))["cells"]
        if c["model"] == "long tiny"
    ]
    assert cells and all(c["status"] == "error" and "cannot load" in c["reason"] for c in cells)


def test_only_models_and_report_only(bench_world):
    run_bench(bench_world, "--only-models", "long tiny")
    run_dir = only_run(bench_world)
    models = {c["model"] for c in json.loads((run_dir / "results.json").read_text(encoding="utf-8"))["cells"]}
    assert models == {"long tiny"}

    (run_dir / "results.md").unlink()
    script = load_script()
    script.main(
        [
            "--config", str(bench_world["config"]()), "--models-root", str(bench_world["models"]),
            "--data-root", str(bench_world["data"]), "--output-root", str(bench_world["runs"]),
            "--device", "cpu", "--resume", str(run_dir), "--report-only",
        ]
    )
    assert (run_dir / "results.md").exists()


# --------------------------------------------------------------------------- #
# Side-by-side report
# --------------------------------------------------------------------------- #


def fake_cell(model, dataset, strategy, p50, status="ok", pyvi=None, f1=50.0):
    if status != "ok":
        return {"model": model, "dataset": dataset, "strategy": strategy, "status": status, "max_length": 512, "stride": 128}
    cell = {
        "model": model, "dataset": dataset, "strategy": strategy, "status": "ok", "max_length": 512, "stride": 128,
        "e2e_ms": {"mean": p50 * 1.1, "p50": p50, "p95": p50 * 2}, "forward_ms": {"mean": p50 / 2},
        "q_per_s_bs1": 1000 / p50, "vram_peak_allocated_gb": 1.234, "chunks_read": 3.0, "chunks_total": 9.0,
        "tokens_real": 1500.0, "quality": {"f1": f1, "em": 40.0}, "batched": {"q_per_s": 2000 / p50},
    }
    if pyvi is not None:
        cell["pyvi_ms"] = {"mean": pyvi}
    return cell


def test_compare_table_puts_gpus_side_by_side_and_marks_missing_cells():
    from extqa.evaluation.speed_bench import compare_table_markdown, pyvi_table_markdown

    l4 = [fake_cell("A", "d", "sliding", 20.0), fake_cell("P", "d", "sliding", 100.0, pyvi=40.0), fake_cell("A", "d", "full_8192", 0, status="unsupported")]
    t4 = [fake_cell("A", "d", "sliding", 60.0), fake_cell("P", "d", "sliding", 160.0, pyvi=44.0), fake_cell("A", "d", "full_8192", 0, status="oom")]
    table = compare_table_markdown({"L4": l4, "T4": t4}, "d")
    rows = {line.split("|")[1].strip() + "/" + line.split("|")[2].strip(): line for line in table.splitlines()[2:]}
    assert "L4 P50 ms" in table and "T4 q/s batched" in table
    assert "| 20.0 | 40.0 | 50.0 |" in rows["A/sliding"] and "| 60.0 | 120.0 | 16.7 |" in rows["A/sliding"]
    assert "n/a" in rows["A/full_8192"] and "OOM" in rows["A/full_8192"]
    assert "3.0/9.0" in rows["A/sliding"] and "1500" in rows["A/sliding"]

    pyvi = pyvi_table_markdown({"L4": l4, "T4": t4}, "d")
    assert "| P | sliding | 40.0 | 36% | 44.0 | 25% |" in pyvi  # 40 / 110 and 44 / 176
    assert "| A |" not in pyvi  # only models that segment with PyVi


def test_summarize_script_merges_runs_of_one_label(tmp_path):
    script = importlib.util.spec_from_file_location("summarize_speed", REPO / "scripts" / "summarize_speed.py")
    module = importlib.util.module_from_spec(script)
    script.loader.exec_module(module)

    for name, dataset in (("run1", "d1"), ("run2", "d2")):
        folder = tmp_path / name / "cells"
        folder.mkdir(parents=True)
        (folder / "x.json").write_text(json.dumps(fake_cell("A", dataset, "sliding", 30.0)), encoding="utf-8")
        (tmp_path / name / "results.json").write_text(json.dumps({"hardware": {"gpu": "NVIDIA L4", "precision": "bf16"}, "cells": []}), encoding="utf-8")
    out = tmp_path / "report.md"
    assert module.main(["--run", f"L4={tmp_path / 'run1'}", "--run", f"L4={tmp_path / 'run2'}", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "## d1" in text and "## d2" in text and "NVIDIA L4 | bf16" in text


def test_load_cells_follows_the_order_of_results_json(tmp_path):
    from extqa.evaluation.speed_bench import load_cells

    (tmp_path / "cells").mkdir()
    for name in ("a", "b", "c"):  # alphabetical file order: a, b, c
        (tmp_path / "cells" / f"{name}.json").write_text(
            json.dumps(fake_cell(name.upper(), "d", "sliding", 10.0)), encoding="utf-8"
        )
    assert [c["model"] for c in load_cells(tmp_path)] == ["A", "B", "C"]
    order = [fake_cell(m, "d", "sliding", 10.0) for m in ("C", "A")]  # config order: C, A (B unknown)
    (tmp_path / "results.json").write_text(json.dumps({"cells": order}), encoding="utf-8")
    assert [c["model"] for c in load_cells(tmp_path)] == ["C", "A", "B"]
