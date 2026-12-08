"""Sparse-attention encoders (Longformer, BigBird) with tiny random models: nothing is downloaded.

What is checked:

* the input length is padded to the Longformer attention window / BigBird block size, and padding never
  changes the logits of the real tokens, the character offsets, or the decoded spans;
* Longformer global attention (question + CLS) is used and is refused for encoders that do not have it;
* BigBird runs block-sparse attention on long inputs, dense attention on short ones, and (unlike plain
  Hugging Face) goes back to block-sparse after a short input;
* fp16 export + reload, gradient checkpointing, bf16 autocast, and the real ``train.py`` /
  ``evaluate.py`` scripts on a tiny Longformer and a tiny BigBird.
"""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BigBirdConfig, BigBirdModel, LongformerConfig, LongformerModel

from extqa.config import DecodingConfig, StrategyConfig
from extqa.data.datasets import save_examples_jsonl
from extqa.data.features import QACollator, QAFeatureBuilder
from extqa.inference.bundle import BundleMeta, load_bundle, save_bundle
from extqa.inference.pipeline import LongDocQAPipeline
from extqa.inference.service import QAService
from extqa.models.span_qa import MASK_VALUE, SpanQAModel
from tests.conftest import make_example
from tests.test_scripts_end_to_end import latest_run, run_script, write_yaml

DEVICE = torch.device("cpu")
KINDS = ["longformer", "bigbird"]
MULTIPLE = {"longformer": 16, "bigbird": 8}  # attention window / block size of the tiny models


@pytest.fixture(params=KINDS)
def backbone(
    request, make_tiny_model, roberta_tokenizer, roberta_encoder, bert_tokenizer, bert_encoder
):
    """Tiny model factory + matching tokenizer wrapper (Longformer: XLM-R style, BigBird: BERT style)."""
    kind = request.param
    tokenizer, encoder = (
        (roberta_tokenizer, roberta_encoder)
        if kind == "longformer"
        else (bert_tokenizer, bert_encoder)
    )

    def build(max_positions: int = 256) -> SpanQAModel:
        torch.manual_seed(0)
        return make_tiny_model(tokenizer, kind=kind, max_positions=max_positions)

    return SimpleNamespace(
        kind=kind, multiple=MULTIPLE[kind], encoder=encoder, tokenizer=tokenizer, build=build
    )


def long_features(encoder, long_context, max_length=96, stride=16):
    """Two full windows and the short last window of one long document, plus the example.

    The full windows are longer than BigBird's 56-token dense limit; the last one is shorter and not
    a multiple of the window / block size, so a collator has to pad it.
    """
    answer = "Đắk Lắk"
    example = make_example("long-1", long_context, "Tỉnh nào trồng nhiều cà phê?", answer)
    features = QAFeatureBuilder(encoder, max_length, stride).build_train_features([example])
    chosen = [features[0], features[1], features[-1]]
    lengths = [len(f.input_ids) for f in chosen]
    assert lengths[0] == lengths[1] == max_length and lengths[2] < max_length, lengths
    assert min(lengths) > 0 and max(lengths) > 60
    return chosen, example


def real_token_logits(model, batch, row, length):
    """Start/end logits of the first ``length`` tokens of one batch row (the real, unpadded tokens)."""
    model.eval()
    with torch.no_grad():
        output = model(
            **{k: v for k, v in batch.items() if k not in ("start_positions", "end_positions")}
        )
    return output.start_logits[row, :length], output.end_logits[row, :length]


# --------------------------------------------------------------------------- padding


def test_length_multiple_is_the_window_or_block_size(backbone, make_tiny_model, bert_tokenizer):
    model = backbone.build()
    assert model.length_multiple == backbone.multiple
    assert model.is_longformer == (backbone.kind == "longformer")
    assert model.is_bigbird == (backbone.kind == "bigbird")
    assert make_tiny_model(bert_tokenizer).length_multiple == 1  # dense encoders: any length
    # Longformer reserves two position ids for padding, BigBird does not
    limit = 128 if backbone.kind == "bigbird" else 128
    assert backbone.build(max_positions=limit).max_sequence_length == limit


def test_collator_pads_to_the_multiple_and_masks_the_padding(backbone, long_context):
    features, _ = long_features(backbone.encoder, long_context)
    multiple = math.lcm(8, backbone.multiple)
    batch = QACollator(
        backbone.encoder.pad_token_id,
        pad_to_multiple_of=multiple,
        global_attention_on_question=backbone.kind == "longformer",
    )(features)

    assert batch["input_ids"].shape[1] % backbone.multiple == 0
    assert batch["attention_mask"].sum(dim=1).tolist() == [len(f.input_ids) for f in features]
    pad = batch["attention_mask"] == 0
    assert pad.any()  # the test would prove nothing without padding
    assert torch.all(batch["input_ids"][pad] == backbone.encoder.pad_token_id)
    if backbone.kind == "longformer":
        mask = batch["global_attention_mask"]
        assert not mask[pad].any()  # padding never gets global attention
        for row, feature in enumerate(features):
            first_context = int(np.flatnonzero(feature.offsets[:, 0] >= 0)[0])
            assert mask[row, :first_context].all() and not mask[row, first_context:].any()


def test_forward_gives_finite_loss_and_masked_padding(backbone, long_context):
    features, _ = long_features(backbone.encoder, long_context)
    batch = QACollator(backbone.encoder.pad_token_id, pad_to_multiple_of=16)(features)
    model = backbone.build()
    output = model.eval()(**batch)

    assert output.start_logits.shape == batch["input_ids"].shape
    pad = batch["attention_mask"] == 0
    assert torch.all(output.start_logits[pad] == MASK_VALUE)
    assert torch.all(output.end_logits[pad] == MASK_VALUE)
    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.start_logits[~pad]).all()


def test_padding_does_not_change_the_logits_of_real_tokens(backbone, long_context):
    """Padded to the multiple with the collator == padded by Hugging Face == padded even further."""
    features, _ = long_features(backbone.encoder, long_context)
    feature = features[0]
    length = len(feature.input_ids)
    model = backbone.build()

    exact = QACollator(backbone.encoder.pad_token_id, pad_to_multiple_of=1)([feature])
    padded = QACollator(backbone.encoder.pad_token_id, pad_to_multiple_of=backbone.multiple)(
        [feature]
    )
    assert (
        exact["input_ids"].shape[1] == length
        and padded["input_ids"].shape[1] % backbone.multiple == 0
    )

    reference = real_token_logits(model, exact, 0, length)  # the Hugging Face model pads it itself
    ours = real_token_logits(model, padded, 0, length)
    for before, after in zip(reference, ours):
        torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-4)

    if backbone.kind == "longformer":
        # local attention only: more padding (here: a longer row in the same batch) changes nothing
        longest = max(features, key=lambda f: len(f.input_ids))
        mixed = QACollator(backbone.encoder.pad_token_id, pad_to_multiple_of=32)([feature, longest])
        row = 0
        for before, after in zip(reference, real_token_logits(model, mixed, row, length)):
            torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-4)


def test_offsets_and_spans_survive_the_padding(backbone, long_context):
    """Pipeline predictions are identical with and without the extra padding, and map back to the text."""
    _, example = long_features(backbone.encoder, long_context)
    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=96, stride=16)
    model = backbone.build().eval()

    def predict(multiple):
        pipeline = LongDocQAPipeline(
            model,
            backbone.encoder,
            strategy,
            DecodingConfig(max_answer_length=10),
            DEVICE,
            forward_batch_size=1,  # one window per forward: BigBird's block pattern depends on the batch
            global_attention_on_question=backbone.kind == "longformer",
        )
        assert pipeline.collator.pad_to_multiple_of == backbone.multiple
        pipeline.collator.pad_to_multiple_of = multiple
        return pipeline.predict([example])[0]

    with_padding, without_padding = predict(backbone.multiple), predict(1)
    assert with_padding.n_windows_total == without_padding.n_windows_total > 1
    assert with_padding.best_text == without_padding.best_text
    assert (with_padding.char_start, with_padding.char_end) == (
        without_padding.char_start,
        without_padding.char_end,
    )
    assert with_padding.score == pytest.approx(without_padding.score, abs=1e-4)
    # the span lies on the original context and inside the window that produced it
    assert (
        example.context[with_padding.char_start : with_padding.char_end] == with_padding.best_text
    )
    window_start, window_end = with_padding.window_char_span
    assert window_start <= with_padding.char_start < with_padding.char_end <= window_end


# --------------------------------------------------------------------------- global attention


def test_longformer_global_attention_is_used_and_refused_elsewhere(
    make_tiny_model, roberta_tokenizer, roberta_encoder, bert_tokenizer, bert_encoder, long_context
):
    features, _ = long_features(roberta_encoder, long_context)
    longformer = make_tiny_model(roberta_tokenizer, kind="longformer").eval()
    collator = QACollator(roberta_encoder.pad_token_id, pad_to_multiple_of=16)
    plain = collator(features)
    with_global = QACollator(
        roberta_encoder.pad_token_id, pad_to_multiple_of=16, global_attention_on_question=True
    )(features)
    with torch.no_grad():
        a = longformer(**plain).start_logits
        b = longformer(**with_global).start_logits
    pad = plain["attention_mask"] == 0
    assert (a[~pad] - b[~pad]).abs().max() > 1e-6  # the global mask reaches the encoder

    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=64, stride=16)
    for model in (
        make_tiny_model(bert_tokenizer, kind="bert"),
        make_tiny_model(bert_tokenizer, kind="bigbird"),
    ):
        with pytest.raises(ValueError, match="needs a Longformer"):
            LongDocQAPipeline(
                model,
                bert_encoder,
                strategy,
                DecodingConfig(),
                DEVICE,
                global_attention_on_question=True,
            )
        with pytest.raises(ValueError, match="needs a Longformer"):
            model(
                torch.ones(1, 8, dtype=torch.long),
                torch.ones(1, 8, dtype=torch.long),
                global_attention_mask=torch.ones(1, 8, dtype=torch.long),
            )


# --------------------------------------------------------------------------- BigBird attention type


def test_bigbird_is_block_sparse_only_on_long_inputs_and_switches_back(
    make_tiny_model, bert_tokenizer
):
    model = make_tiny_model(bert_tokenizer, kind="bigbird").eval()
    threshold = (5 + 2 * model.encoder.config.num_random_blocks) * model.encoder.config.block_size
    assert threshold == 56 and model.encoder.attention_type == "block_sparse"

    def run(length):
        torch.manual_seed(length)
        ids = torch.randint(5, 100, (1, length))
        with torch.no_grad():
            output = model(ids, torch.ones_like(ids))
        assert output.start_logits.shape == (1, length)
        return ids, output.start_logits

    long_ids, first = run(96)
    assert model.encoder.attention_type == "block_sparse"
    run(40)  # at most 56 tokens: dense attention
    assert model.encoder.attention_type == "original_full"
    # plain Hugging Face would now stay dense for ever; here the next long input is sparse again
    with torch.no_grad():
        again = model(long_ids, torch.ones_like(long_ids)).start_logits
    assert model.encoder.attention_type == "block_sparse"
    torch.testing.assert_close(first, again)

    # a switch only swaps references (Hugging Face would build 12 new modules each time)
    attention = model.encoder.encoder.layer[0].attention
    sparse_module = attention.self
    run(40)
    dense_module = attention.self
    run(96)
    assert attention.self is sparse_module
    run(40)
    assert attention.self is dense_module
    assert set(model.state_dict()) == set(
        make_tiny_model(bert_tokenizer, kind="bigbird").state_dict()
    )  # the cached variant is not a registered submodule: no duplicate weights in checkpoints
    model.train()
    run_ids = torch.randint(5, 100, (1, 96))
    model(run_ids, torch.ones_like(run_ids))  # train mode, long input: switches to sparse
    assert attention.self is sparse_module and attention.self.training
    model.eval()

    # sparse and dense attention really are different computations on a long input
    dense = make_tiny_model(bert_tokenizer, kind="bigbird").eval()
    dense.load_state_dict(model.state_dict())
    dense.encoder.config.attention_type = "original_full"
    dense.encoder.set_attention_type("original_full")
    with torch.no_grad():
        dense_logits = dense(long_ids, torch.ones_like(long_ids)).start_logits
    assert dense.encoder.attention_type == "original_full"  # an explicit choice of dense is kept
    assert (dense_logits - first).abs().max() > 1e-6


def test_bigbird_windows_pad_to_block_multiple_and_leave_batch_dense_when_short(
    bert_encoder, make_tiny_model, bert_tokenizer, short_examples
):
    """Short windows (the sliding-window baseline at 512 tokens) fall back to dense attention."""
    model = make_tiny_model(bert_tokenizer, kind="bigbird").eval()
    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=48, stride=8)
    pipeline = LongDocQAPipeline(
        model, bert_encoder, strategy, DecodingConfig(max_answer_length=8), DEVICE
    )
    predictions = pipeline.predict(short_examples)
    assert model.encoder.attention_type == "original_full"
    for example, prediction in zip(short_examples, predictions):
        assert example.context[prediction.char_start : prediction.char_end] == prediction.best_text


# --------------------------------------------------------------------------- training, precision, export


def test_training_steps_with_gradient_checkpointing_reduce_the_loss(backbone, long_context):
    features, _ = long_features(backbone.encoder, long_context)
    batch = QACollator(
        backbone.encoder.pad_token_id,
        pad_to_multiple_of=math.lcm(8, backbone.multiple),
        global_attention_on_question=backbone.kind == "longformer",
    )(features)
    model = backbone.build().train()
    model.encoder.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)

    first = None
    for _ in range(20):
        optimizer.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        first = loss.item() if first is None else first
        assert math.isfinite(loss.item())
    assert loss.item() < first * 0.8
    assert all(p.grad is not None for p in model.head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())


def test_bf16_autocast_runs_and_stays_finite(backbone, long_context):
    features, _ = long_features(backbone.encoder, long_context)
    batch = QACollator(
        backbone.encoder.pad_token_id,
        pad_to_multiple_of=math.lcm(8, backbone.multiple),
        global_attention_on_question=backbone.kind == "longformer",
    )(features)
    model = backbone.build().eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(**batch)
    keep = batch["attention_mask"] == 1
    assert output.start_logits.dtype == torch.float32  # the head works in fp32
    assert torch.isfinite(output.start_logits[keep]).all() and torch.isfinite(output.loss)


def test_fp16_export_reloads_without_downloads_and_keeps_the_answers(
    backbone, long_context, tmp_path
):
    features, example = long_features(backbone.encoder, long_context)
    model = backbone.build().eval()
    if (
        backbone.kind == "bigbird"
    ):  # a short call first: the saved config must still say block_sparse
        short = torch.randint(5, 100, (1, 24))
        with torch.no_grad():
            model(short, torch.ones_like(short))
        assert model.encoder.attention_type == "original_full"

    meta = BundleMeta(
        encoder=backbone.encoder.describe(),
        base_model="tiny",
        max_length=96,
        stride=16,
        global_attention_on_question=backbone.kind == "longformer",
    )
    save_bundle(model, backbone.encoder, meta, tmp_path / "fp32")
    save_bundle(model, backbone.encoder, meta, tmp_path / "fp16", dtype=torch.float16)

    saved = json.loads((tmp_path / "fp16" / "config.json").read_text())
    assert saved["model_type"] == ("longformer" if backbone.kind == "longformer" else "big_bird")
    if backbone.kind == "bigbird":
        assert saved["attention_type"] == "block_sparse"

    batch = QACollator(
        backbone.encoder.pad_token_id,
        pad_to_multiple_of=math.lcm(8, backbone.multiple),
        global_attention_on_question=backbone.kind == "longformer",
    )(features)
    reference = real_token_logits(model, batch, 0, len(features[0].input_ids))

    for name, atol in (("fp32", 1e-6), ("fp16", 3e-2)):
        bundle = load_bundle(tmp_path / name, device="cpu")
        assert type(bundle.model.encoder) is type(model.encoder)
        assert bundle.model.length_multiple == backbone.multiple
        assert bundle.meta.global_attention_on_question == (backbone.kind == "longformer")
        if backbone.kind == "bigbird":
            assert bundle.model.encoder.attention_type == "block_sparse"
        logits = real_token_logits(bundle.model, batch, 0, len(features[0].input_ids))
        for before, after in zip(reference, logits):
            torch.testing.assert_close(before, after, atol=atol, rtol=0)

    # the reloaded bundle answers through the service with the whole document in one go
    service = QAService(load_bundle(tmp_path / "fp16", device="cpu"))
    answer = service.answer(example.question, example.context, strategy="full", max_length=96)
    assert answer.windows_total >= 1
    assert example.context[answer.char_start : answer.char_end] == answer.best_text


# --------------------------------------------------------------------------- the real scripts


@pytest.fixture()
def scripts_workspace(tmp_path, roberta_tokenizer, bert_tokenizer, long_context):
    """Tiny pretrained Longformer / BigBird folders and jsonl datasets with long documents."""
    answers = [
        ("Tỉnh nào trồng nhiều cà phê?", "Đắk Lắk"),
        ("Ai là tác giả của truyện Kiều?", "Nguyễn Du"),
        ("Vịnh nào được UNESCO công nhận?", "Vịnh Hạ Long"),
        ("Thủ đô của Việt Nam ở đâu?", "Hà Nội"),
    ]

    def examples(prefix, count):
        return [
            make_example(
                f"{prefix}-{i}",
                long_context,
                answers[i % 4][0],
                answers[i % 4][1],
                title=f"{prefix}{i % 3}",
            )
            for i in range(count)
        ]

    data = tmp_path / "data"
    for split, count in (("train", 6), ("dev", 3), ("test", 3)):
        save_examples_jsonl(examples(split, count), data / f"{split}.jsonl")

    models = {}
    common = dict(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=258,
    )
    folder = tmp_path / "tiny-longformer"
    LongformerModel(
        LongformerConfig(
            vocab_size=len(roberta_tokenizer),
            attention_window=[16, 16],
            type_vocab_size=1,
            pad_token_id=roberta_tokenizer.pad_token_id,
            **common,
        ),
        add_pooling_layer=False,
    ).save_pretrained(folder)
    roberta_tokenizer.save_pretrained(folder)
    models["longformer"] = folder

    folder = tmp_path / "tiny-bigbird"
    BigBirdModel(
        BigBirdConfig(
            vocab_size=len(bert_tokenizer),
            attention_type="block_sparse",
            block_size=8,
            num_random_blocks=1,
            type_vocab_size=2,
            pad_token_id=bert_tokenizer.pad_token_id,
            **{**common, "max_position_embeddings": 256},
        ),
        add_pooling_layer=False,
    ).save_pretrained(folder)
    bert_tokenizer.save_pretrained(folder)
    models["bigbird"] = folder
    return SimpleNamespace(root=tmp_path, data=data, models=models, runs=tmp_path / "runs")


@pytest.mark.parametrize("kind", KINDS)
def test_train_export_and_evaluate_scripts_with_a_sparse_encoder(scripts_workspace, kind):
    workspace = scripts_workspace
    model = workspace.models[kind]
    common = ["--output-root", str(workspace.runs), "--data-root", str(workspace.data)]
    sources = {
        split: [{"dataset": "jsonl", "split": split, "path": f"{split}.jsonl", "label": split}]
        for split in ("train", "dev", "test")
    }
    train_config = write_yaml(
        workspace.root / "train.yaml",
        {
            "run": {"name": f"tiny_{kind}", "seed": 1},
            "data": sources,
            "tokenizer": {"name": str(model), "max_question_tokens": 24},
            "model": {
                "name": str(model),
                "head_dropout": 0.0,
                "global_attention_on_question": kind == "longformer",
            },
            "features": {"max_length": 96, "stride": 16, "negative_keep_prob": 0.3},
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "grad_accum_steps": 2,
                "learning_rate": 3.0e-3,
                "log_every_steps": 1,
                "num_workers": 0,
                "precision": "fp32",
                "gradient_checkpointing": True,
                "export_check_examples": 3,
                "eval_batch_size": 2,
            },
            "decoding": {"max_answer_length": 8},
        },
    )
    run_script("train.py", "--config", train_config, *common)
    train_dir = latest_run(workspace.runs, f"-tiny_{kind}")
    assert json.loads((train_dir / "run.json").read_text())["status"] == "completed"
    assert "gradient checkpointing: True" in (train_dir / "train.log").read_text()
    assert (train_dir / "export" / "model.safetensors").exists()
    assert (train_dir / "test_metrics.json").exists() and (train_dir / "export_check.json").exists()
    bundle = load_bundle(train_dir / "export", device="cpu")
    assert bundle.meta.global_attention_on_question == (kind == "longformer")
    assert bundle.model.length_multiple == MULTIPLE[kind]

    eval_config = write_yaml(
        workspace.root / "eval.yaml",
        {
            "run": {"name": f"tiny_eval_{kind}"},
            "data": {"test": [sources["test"][0]]},
            "strategies": [
                {"name": "windows", "kind": "sliding_window", "max_length": 48, "stride": 8},
                {
                    "name": "bm25_top2",
                    "kind": "retrieve",
                    "top_k": 2,
                    "max_length": 48,
                    "stride": 8,
                },
                {"name": "full_96", "kind": "full", "max_length": 96, "stride": 16},
                {
                    "name": "full_8192",
                    "kind": "full",
                    "max_length": 8192,
                },  # beyond the model: skipped
            ],
            "baseline": "windows",
            "options": {
                "latency_mode": True,
                "warmup_examples": 1,
                "bootstrap_samples": 20,
                "forward_batch_size": 2,
            },
        },
    )
    run_script("evaluate.py", "--config", eval_config, "--ckpt", train_dir / "export", *common)
    eval_dir = latest_run(workspace.runs, f"-tiny_eval_{kind}")
    strategies = {
        result["strategy"] for result in json.loads((eval_dir / "results.json").read_text())
    }
    assert strategies == {"windows", "bm25_top2", "full_96"}  # full_8192 is longer than the model
    assert "Skipping strategy full_8192" in (eval_dir / "train.log").read_text()


# --------------------------------------------------------------------------- BigBird patch


def test_bigbird_patch_keeps_the_outputs_and_drops_the_dense_probability_matrix(
    make_tiny_model, bert_tokenizer
):
    from extqa.models.bigbird_patch import patch_bigbird_block_sparse, unpatch_bigbird_block_sparse

    model = make_tiny_model(bert_tokenizer, kind="bigbird")
    status = patch_bigbird_block_sparse()
    assert status in {"already", "patched", "autocast_only"}
    ids = torch.randint(5, 100, (2, 96))
    mask = torch.ones_like(ids)
    mask[1, 80:] = 0

    def logits(training):
        model.train(training)
        with torch.no_grad():
            return model(ids, mask).start_logits.clone()

    patched = {mode: logits(mode) for mode in (False, True)}  # train mode = random blocks, seeded
    try:
        unpatch_bigbird_block_sparse()
        original = {mode: logits(mode) for mode in (False, True)}
    finally:
        patch_bigbird_block_sparse()
    for mode in (False, True):
        torch.testing.assert_close(patched[mode], original[mode], atol=1e-6, rtol=1e-5)

    attention = model.encoder.encoder.layer[0].attention.self
    blocked, band, from_mask, to_mask = model.encoder.create_masks_for_block_sparse_attn(mask, 8)
    hidden = torch.randn(2, 96, 32)
    model.eval()
    _, probabilities = attention(
        hidden, band.float(), from_mask.float(), to_mask.float(), blocked, blocked
    )
    if status != "autocast_only":
        assert probabilities is None  # the n x n probability matrix is no longer built
