"""Typed experiment configuration.

Every experiment is described by a YAML file. The YAML is parsed into the plain
dataclasses defined here, so that:

* a typo in a key fails loudly (unknown keys raise :class:`ConfigError`),
* every parameter has one documented default,
* the fully resolved configuration can be dumped back to ``config.yaml`` inside the
  run folder (proof of exactly what was run).

Command line overrides use dotted keys, e.g. ``--set training.epochs=1``.
"""

from __future__ import annotations

import dataclasses
import os
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is malformed."""


# --------------------------------------------------------------------------- #
# Config sections
# --------------------------------------------------------------------------- #


@dataclass
class RunConfig:
    """Identity of a run. The run folder is ``<output_root>/<timestamp>-<name>``."""

    name: str = "run"
    output_root: str = "runs"
    seed: int = 42


@dataclass
class DataSourceConfig:
    """One dataset split to load.

    Attributes:
        dataset: Folder name under the data root (``viquad2-v1``, ``vlogqa-v1``,
            ``xquad-vi-v1``, ``mlqa-vi-v1``) or ``jsonl`` for a file written by
            :func:`extqa.data.datasets.save_examples_jsonl` (e.g. ViQuAD-Long).
        split: ``train`` / ``dev`` / ``test`` (see each loader for the meaning).
        answerable_only: Drop impossible questions (experiment B uses this).
        max_examples: Keep only the first N rows (debugging, smoke tests). Files are sorted by
            article, so this covers very few titles: use ``max_questions`` for real subsets.
        max_questions: Keep N whole questions (all their ViQuAD-Long variants together),
            sampled across titles (stratified by title, see
            :func:`extqa.data.splits.stratified_sample_units`), seeded, deterministic.
        sample_seed: Seed of that sample.
        sample_allocation: ``proportional`` (keep the title distribution) or ``equal`` titles.
        path: File path for ``dataset: jsonl``; relative paths are inside the data root.
        label: Name used in result tables. Defaults to ``<dataset>:<split>``.
        options: Extra keyword arguments for the loader (e.g. ``dev_fraction``).
    """

    dataset: str = "viquad2-v1"
    split: str = "train"
    answerable_only: bool = False
    max_examples: int | None = None
    max_questions: int | None = None
    sample_seed: int = 42
    sample_allocation: str = "proportional"
    path: str | None = None
    label: str | None = None
    options: dict = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.label or f"{self.dataset}:{self.split}"


@dataclass
class DataConfig:
    """Where the data lives and which splits to use."""

    root: str | None = None  # None -> $EXTQA_DATA_ROOT, then /content/work/data, then ./data
    train: list[DataSourceConfig] = field(default_factory=list)
    dev: list[DataSourceConfig] = field(default_factory=list)
    test: list[DataSourceConfig] = field(default_factory=list)


@dataclass
class TokenizerConfig:
    """Tokenizer (window encoder) settings.

    ``type`` is ``auto`` (PhoBERT is detected from the name), ``fast`` or ``phobert``.
    """

    name: str = "xlm-roberta-base"
    type: str = "auto"
    segmenter: str = "pyvi"  # only used by the PhoBERT adapter
    max_question_tokens: int = 64


@dataclass
class ModelConfig:
    """Pretrained encoder plus the QA head."""

    name: str = "xlm-roberta-base"
    head_dropout: float = 0.1
    attn_implementation: str | None = None
    global_attention_on_question: bool = False  # Longformer only


@dataclass
class FeatureConfig:
    """How a (question, context) pair is cut into model inputs."""

    max_length: int = 512
    stride: int = 128  # overlap between consecutive windows, in context tokens
    negative_keep_prob: float = 1.0  # probability of keeping windows without the answer


@dataclass
class TrainingConfig:
    """Optimisation settings."""

    epochs: int = 3
    batch_size: int = 16  # micro-batch size (what fits on the GPU)
    grad_accum_steps: int = 1  # effective batch = batch_size * grad_accum_steps
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    precision: str = "auto"  # auto | bf16 | fp16 | fp32
    gradient_checkpointing: bool = False
    log_every_steps: int = 50
    save_every_steps: int = 0  # 0 = only at the end of each epoch
    metric_for_best: str = "f1"
    num_workers: int = 2
    max_steps: int | None = None  # stop early (smoke tests); None = full schedule
    eval_batch_size: int = 32
    # --- checkpoints ---
    save_checkpoints: bool = True  # False = benchmark mode: no checkpoint, best model or export
    local_checkpoint_dir: str | None = (
        None  # fast local disk: write there, copy to the run in background
    )
    delete_last_checkpoint: bool = (
        True  # drop checkpoints/last after a successful run (keep best + export)
    )
    export_check_examples: int = (
        500  # dev examples used to compare fp32 best with the fp16 export (0 = skip)
    )


@dataclass
class DecodingConfig:
    """Post-processing of start/end logits."""

    max_answer_length: int = 64  # in tokens
    n_best: int = 20


@dataclass
class StrategyConfig:
    """How a long document is handled at inference time.

    ``kind`` is one of:

    * ``truncation``: only the first window is read.
    * ``sliding_window``: every window is read, the best span wins.
    * ``retrieve``: windows are ranked against the question, only the top-K are read.
    * ``oracle``: only the window that contains the gold span is read (diagnostic).
    * ``full``: like ``sliding_window`` but meant for a long-context encoder
      (``max_length`` large, usually a single window).
    """

    name: str = "sliding_window"
    kind: str = "sliding_window"
    max_length: int = 512
    stride: int = 128
    top_k: int = 3
    retriever: str = "bm25"  # bm25 | dense
    dense_model: str | None = None  # HF encoder for the dense retriever


@dataclass
class EvalOptions:
    """Evaluation behaviour shared by all strategies."""

    examples_per_batch: int = 8  # forced to 1 when latency_mode is on
    forward_batch_size: int = 16  # windows per forward pass
    latency_mode: bool = False  # process one question at a time and time every stage
    warmup_examples: int = 3
    bootstrap_samples: int = 1000
    bootstrap_by: str | None = None  # None = per example, "title" = resample articles
    null_threshold: float | str | None = "ckpt"  # number | "ckpt" | "tune" | None
    breakdown_by: list[str] = field(default_factory=list)  # keys of QAExample.extra
    save_predictions: bool = True


@dataclass
class ExperimentConfig:
    """Configuration of a training run (``scripts/train.py``)."""

    run: RunConfig = field(default_factory=RunConfig)
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    # The model is trained with CLS as the "no answer" target when this is true.
    use_no_answer: bool = False


@dataclass
class EvalConfig:
    """Configuration of an evaluation run (``scripts/evaluate.py``)."""

    run: RunConfig = field(default_factory=RunConfig)
    data: DataConfig = field(default_factory=DataConfig)
    strategies: list[StrategyConfig] = field(default_factory=list)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    options: EvalOptions = field(default_factory=EvalOptions)
    baseline: str | None = None  # strategy name used for paired bootstrap comparisons


@dataclass
class SpeedModelConfig:
    """One exported model in the speed benchmark.

    Attributes:
        name: Label used in the tables (``mmBERT-4096``).
        export: Folder of the bundle, relative to ``--models-root``; a ``*`` is expanded and the
            last match (sorted by name, i.e. the newest run id) is used.
        group: ``short`` (trained on 512 / 256-token windows) or ``long``: selects the strategies.
        task: What the model was fine-tuned on (``ViQuAD B``, ``VlogQA``), for the tables.
    """

    name: str = ""
    export: str = ""
    group: str = "short"
    task: str = ""


@dataclass
class SpeedStrategyConfig:
    """One reading strategy of the speed benchmark.

    ``max_length`` / ``stride`` left empty mean "the window the model was trained with" (512 / 128,
    or 256 / 64 for PhoBERT): the same strategy name then gives every short encoder its own native
    window. ``groups`` says which model groups run the strategy.
    """

    name: str = "sliding"
    kind: str = "sliding_window"
    groups: list[str] = field(default_factory=lambda: ["short", "long"])
    max_length: int | None = None
    stride: int | None = None
    top_k: int = 3
    retriever: str = "bm25"


@dataclass
class SpeedOptions:
    """Measurement protocol of the speed benchmark (see ``scripts/bench_inference.py``)."""

    warmup_examples: int = 5  # questions answered and discarded before every timed pass
    forward_batch_tokens: int = 8192  # latency pass: windows per forward = this // max_length
    clear_encoder_cache: bool = True  # PhoBERT: segment the document again for every question
    batched_examples: int = 8  # throughput pass: questions processed together
    batched_forward_tokens: int = 32768  # throughput pass: token budget of one forward
    batched_datasets: list[str] = field(default_factory=list)  # labels; empty = no throughput pass
    batched_strategies: list[str] = field(default_factory=list)  # names; empty = every strategy
    null_threshold: float | None = None


@dataclass
class SpeedConfig:
    """Configuration of ``scripts/bench_inference.py``."""

    run: RunConfig = field(default_factory=RunConfig)
    data: DataConfig = field(default_factory=DataConfig)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    precision: str = "auto"  # auto (bf16 on native-bf16 GPUs such as L4, else fp16) | bf16 | fp16 | fp32
    models: list[SpeedModelConfig] = field(default_factory=list)
    strategies: list[SpeedStrategyConfig] = field(default_factory=list)
    options: SpeedOptions = field(default_factory=SpeedOptions)


@dataclass
class LongBuildConfig:
    """Configuration of the ViQuAD-Long benchmark builder."""

    run: RunConfig = field(default_factory=RunConfig)
    data_root: str | None = None
    source: DataSourceConfig = field(default_factory=DataSourceConfig)
    length_tokenizer: str = "xlm-roberta-base"  # tokenizer that defines "N tokens"
    target_tokens: list[int] = field(default_factory=lambda: [512, 1024, 2048, 4096])
    positions: list[str] = field(default_factory=lambda: ["start", "middle", "end"])
    distractor_mode: str = "random"  # random | hard
    max_gold_tokens: int = 384  # skip examples whose gold paragraph is longer
    # Questions kept (None = all eligible ones). Sampled across titles, stratified and seeded; never
    # "the first N rows" (the source files are sorted by article).
    max_questions: int | None = None
    sample_allocation: str = "proportional"  # proportional | equal questions per title
    min_titles: int | None = 10  # the benchmark must cover at least this many titles
    fail_on_few_titles: bool = True  # False: only log a warning
    seed: int = 42
    output_dir: str = "viquad_long"  # relative paths are created inside the data root


@dataclass
class EdaConfig:
    """Configuration of the dataset analysis script."""

    run: RunConfig = field(default_factory=RunConfig)
    data_root: str | None = None
    datasets: list[DataSourceConfig] = field(default_factory=list)
    tokenizers: list[TokenizerConfig] = field(default_factory=list)
    length_buckets: list[int] = field(default_factory=lambda: [256, 512, 1024, 2048, 4096])
    window_sizes: list[int] = field(default_factory=lambda: [256, 384, 512])
    stride: int = 128
    max_unique_contexts_slow_tokenizer: int = 300


# --------------------------------------------------------------------------- #
# YAML -> dataclass machinery
# --------------------------------------------------------------------------- #


def _coerce(value: Any, hint: Any, path: str) -> Any:
    """Convert a YAML value to the type described by a dataclass field annotation."""
    if hint is Any:
        return value

    origin = typing.get_origin(hint)

    if origin in (typing.Union, types.UnionType):
        options = typing.get_args(hint)
        if value is None and type(None) in options:
            return None
        non_none = [option for option in options if option is not type(None)]
        if len(non_none) == 1:
            return _coerce(value, non_none[0], path)
        return value  # e.g. float | str: keep whatever YAML gave us

    if origin is list:
        (item_hint,) = typing.get_args(hint)
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        return [_coerce(item, item_hint, f"{path}[{i}]") for i, item in enumerate(value)]

    if origin is dict or hint is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
        return dict(value)

    if dataclasses.is_dataclass(hint):
        return dataclass_from_dict(hint, value, path)

    if hint is float:
        # PyYAML reads "3e-5" as a string, so accept strings that look like numbers.
        if isinstance(value, (int, float, str)) and not isinstance(value, bool):
            try:
                return float(value)
            except ValueError:
                pass
        raise ConfigError(f"{path}: expected a number, got {value!r}")

    if hint is int:
        if isinstance(value, bool):
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, int):
            return value
        raise ConfigError(f"{path}: expected an integer, got {value!r}")

    if hint is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{path}: expected true/false, got {value!r}")

    if hint is str:
        return str(value)

    return value


def dataclass_from_dict(cls: type, data: Any, path: str = "config") -> Any:
    """Build a (possibly nested) dataclass from a mapping, rejecting unknown keys."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")

    hints = typing.get_type_hints(cls)
    valid_keys = {f.name for f in dataclasses.fields(cls)}
    unknown_keys = set(data) - valid_keys
    if unknown_keys:
        raise ConfigError(
            f"{path}: unknown key(s) {sorted(unknown_keys)}. Valid keys: {sorted(valid_keys)}"
        )

    kwargs = {name: _coerce(value, hints[name], f"{path}.{name}") for name, value in data.items()}
    return cls(**kwargs)


def apply_overrides(raw: dict, overrides: list[str] | None) -> dict:
    """Apply ``dotted.key=value`` overrides to a raw (YAML) mapping, in place.

    Values are parsed with YAML, so ``training.epochs=2`` gives an int and
    ``training.precision=fp16`` a string. A numeric key indexes into a list, e.g.
    ``data.train.0.max_examples=500`` edits the first training source.
    """
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Override {item!r} must look like dotted.key=value")
        dotted_key, raw_value = item.split("=", 1)
        keys = dotted_key.strip().split(".")

        node: Any = raw
        for key in keys[:-1]:
            node = _child(node, key, item)
        _assign(node, keys[-1], yaml.safe_load(raw_value), item)
    return raw


def _child(node: Any, key: str, item: str) -> Any:
    """Step into a mapping (creating it if missing) or a list (by index)."""
    if isinstance(node, list):
        try:
            return node[int(key)]
        except (ValueError, IndexError):
            raise ConfigError(f"Override {item!r}: bad list index {key!r}") from None
    if isinstance(node, dict):
        child = node.setdefault(key, {})
        if not isinstance(child, (dict, list)):
            raise ConfigError(f"Override {item!r}: {key!r} is not a section")
        return child
    raise ConfigError(f"Override {item!r}: cannot descend into {key!r}")


def _assign(node: Any, key: str, value: Any, item: str) -> None:
    if isinstance(node, list):
        try:
            node[int(key)] = value
        except (ValueError, IndexError):
            raise ConfigError(f"Override {item!r}: bad list index {key!r}") from None
    elif isinstance(node, dict):
        node[key] = value
    else:
        raise ConfigError(f"Override {item!r}: cannot assign into a scalar")


def load_config(path: str | Path, cls: type, overrides: list[str] | None = None) -> Any:
    """Read a YAML file and return it as ``cls`` (e.g. :class:`ExperimentConfig`)."""
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    apply_overrides(raw, overrides)
    return dataclass_from_dict(cls, raw, path=Path(path).name)


def config_to_dict(config: Any) -> dict:
    """Plain-dict view of a config (for ``config.yaml`` / ``run.json``)."""
    return dataclasses.asdict(config)


def dump_config_yaml(config: Any, path: str | Path) -> None:
    """Write the resolved config next to the run outputs."""
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config_to_dict(config), handle, sort_keys=False, allow_unicode=True)


# --------------------------------------------------------------------------- #
# Path resolution helpers
# --------------------------------------------------------------------------- #

VM_DATA_ROOT = Path("/content/work/data")


def resolve_data_root(configured: str | None = None) -> Path:
    """Find the dataset root: explicit value > $EXTQA_DATA_ROOT > Colab VM path > ./data."""
    if configured:
        return Path(configured).expanduser()
    from_env = os.environ.get("EXTQA_DATA_ROOT")
    if from_env:
        return Path(from_env).expanduser()
    if VM_DATA_ROOT.exists():
        return VM_DATA_ROOT
    return Path("data")


def resolve_local_checkpoint_dir(cli_value: str | None, configured: str | None) -> Path | None:
    """Staging folder for checkpoints: CLI flag > $EXTQA_LOCAL_CKPT_DIR > config > None (direct)."""
    value = cli_value or os.environ.get("EXTQA_LOCAL_CKPT_DIR") or configured
    return Path(value).expanduser() if value else None


def resolve_output_root(cli_value: str | None, configured: str) -> Path:
    """Find the runs root: CLI flag > $EXTQA_RUNS_ROOT > value from the config."""
    if cli_value:
        return Path(cli_value).expanduser()
    from_env = os.environ.get("EXTQA_RUNS_ROOT")
    if from_env:
        return Path(from_env).expanduser()
    return Path(configured).expanduser()
