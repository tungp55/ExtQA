import pytest
import yaml

from extqa.config import (
    ConfigError,
    EvalConfig,
    ExperimentConfig,
    apply_overrides,
    dataclass_from_dict,
    load_config,
    resolve_data_root,
    resolve_output_root,
)


def write_yaml(path, content):
    path.write_text(yaml.safe_dump(content, allow_unicode=True), encoding="utf-8")
    return path


def test_loads_nested_sections_and_defaults(tmp_path):
    path = write_yaml(
        tmp_path / "c.yaml",
        {
            "run": {"name": "demo"},
            "data": {
                "train": [{"dataset": "viquad2-v1", "split": "train", "answerable_only": True}]
            },
            "training": {"epochs": 2, "learning_rate": "3e-5"},  # PyYAML reads 3e-5 as a string
        },
    )
    config = load_config(path, ExperimentConfig)
    assert config.run.name == "demo" and config.run.seed == 42
    assert config.data.train[0].answerable_only is True
    assert config.training.learning_rate == pytest.approx(3e-5)
    assert config.features.max_length == 512  # default


def test_unknown_key_is_rejected_with_hint(tmp_path):
    path = write_yaml(tmp_path / "c.yaml", {"training": {"epochz": 3}})
    with pytest.raises(ConfigError, match="epochz"):
        load_config(path, ExperimentConfig)


def test_wrong_type_is_rejected():
    with pytest.raises(ConfigError):
        dataclass_from_dict(ExperimentConfig, {"training": {"epochs": "many"}})
    with pytest.raises(ConfigError):
        dataclass_from_dict(ExperimentConfig, {"training": {"gradient_checkpointing": "maybe"}})


def test_overrides_are_parsed_with_yaml_types():
    raw = {"training": {"epochs": 3}}
    apply_overrides(
        raw,
        [
            "training.epochs=1",
            "training.precision=fp16",
            "run.output_root=/tmp/x",
            "model.attn_implementation=null",
        ],
    )
    assert raw["training"] == {"epochs": 1, "precision": "fp16"}
    assert raw["run"]["output_root"] == "/tmp/x"
    assert raw["model"]["attn_implementation"] is None
    with pytest.raises(ConfigError):
        apply_overrides({}, ["no_equals_sign"])


def test_eval_config_with_strategies(tmp_path):
    path = write_yaml(
        tmp_path / "e.yaml",
        {
            "strategies": [
                {"name": "e6", "kind": "truncation", "max_length": 512},
                {"name": "e14", "kind": "retrieve", "top_k": 3},
            ],
            "options": {
                "null_threshold": "tune",
                "breakdown_by": ["target_tokens|answer_position"],
            },
        },
    )
    config = load_config(path, EvalConfig)
    assert [s.kind for s in config.strategies] == ["truncation", "retrieve"]
    assert config.options.null_threshold == "tune"


def test_path_resolution_priority(monkeypatch, tmp_path):
    monkeypatch.delenv("EXTQA_DATA_ROOT", raising=False)
    monkeypatch.delenv("EXTQA_RUNS_ROOT", raising=False)
    assert str(resolve_output_root(None, "runs")) == "runs"
    monkeypatch.setenv("EXTQA_RUNS_ROOT", str(tmp_path / "env"))
    assert resolve_output_root(None, "runs") == tmp_path / "env"
    assert resolve_output_root(str(tmp_path / "cli"), "runs") == tmp_path / "cli"  # CLI wins

    monkeypatch.setenv("EXTQA_DATA_ROOT", str(tmp_path / "data_env"))
    assert resolve_data_root(None) == tmp_path / "data_env"
    assert resolve_data_root(str(tmp_path / "explicit")) == tmp_path / "explicit"


def test_overrides_can_index_into_lists():
    raw = {"data": {"train": [{"dataset": "viquad2-v1", "split": "train"}]}}
    apply_overrides(raw, ["data.train.0.max_examples=500", "data.train.0.options.dev_fraction=0.2"])
    assert raw["data"]["train"][0]["max_examples"] == 500
    assert raw["data"]["train"][0]["options"] == {"dev_fraction": 0.2}
    with pytest.raises(ConfigError):
        apply_overrides(raw, ["data.train.5.max_examples=1"])


def test_every_shipped_training_config_loads():
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "configs" / "train"
    paths = sorted(folder.glob("*.yaml"))
    assert paths
    for path in paths:
        config = load_config(path, ExperimentConfig)
        assert config.run.name == path.stem, path.name  # the run name matches the file name


def test_every_shipped_eval_and_build_config_loads_and_samples_by_question():
    from pathlib import Path

    from extqa.config import EvalConfig, LongBuildConfig

    configs = Path(__file__).resolve().parents[1] / "configs"
    for path in sorted((configs / "eval").glob("*.yaml")):
        config = load_config(path, EvalConfig)
        for source in config.data.test + config.data.dev:
            # first-N rows cover a few titles only (the source files are sorted by article)
            assert source.max_examples is None, f"{path.name}: use max_questions, not max_examples"

    # Group C reads the ViQuAD-Long test set with a seeded sample of whole questions and
    # resamples whole articles for the confidence intervals.
    for name in ("c_window_ablation", "c_retrieval", "c_long_encoder", "latency"):
        config = load_config(configs / "eval" / f"{name}.yaml", EvalConfig)
        long_source = next(s for s in config.data.test if s.dataset == "jsonl")
        assert long_source.max_questions and long_source.sample_seed == 42, name
        assert config.options.bootstrap_by == "title", name

    paths = sorted(configs.glob("build_viquad_long*.yaml"))
    assert len(paths) == 4
    for path in paths:
        build = load_config(path, LongBuildConfig)
        assert build.min_titles and build.fail_on_few_titles, path.name
        assert build.sample_allocation in ("proportional", "equal")
    test_build = load_config(configs / "build_viquad_long.yaml", LongBuildConfig)
    assert test_build.max_questions == 600 and test_build.source.split == "test"
