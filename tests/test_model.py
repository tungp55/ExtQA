"""SpanQAModel: shapes, masking, loss and safetensors save/load."""

import json

import pytest
import torch

from extqa.data.features import QACollator, QAFeatureBuilder
from extqa.inference.bundle import Bundle, BundleMeta, load_bundle, save_bundle
from extqa.models.span_qa import MASK_VALUE, SpanQAModel


@pytest.fixture()
def batch(bert_encoder, short_examples):
    features = QAFeatureBuilder(bert_encoder, 64, 16).build_train_features(short_examples)
    return QACollator(bert_encoder.pad_token_id)(features)


def test_forward_shapes_and_padding_mask(bert_tokenizer, make_tiny_model, batch):
    model = make_tiny_model(bert_tokenizer).eval()
    output = model(**batch)

    batch_size, length = batch["input_ids"].shape
    assert output.start_logits.shape == output.end_logits.shape == (batch_size, length)
    padding = batch["attention_mask"] == 0
    assert padding.any()
    assert torch.all(output.start_logits[padding] == MASK_VALUE)
    assert torch.all(output.end_logits[padding] == MASK_VALUE)
    assert output.loss is not None and output.loss.ndim == 0


def test_loss_is_mean_of_start_and_end_cross_entropy():
    start = torch.tensor([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    end = torch.tensor([[0.0, 3.0, 0.0], [0.0, 0.0, 2.0]])
    start_positions, end_positions = torch.tensor([0, 1]), torch.tensor([1, 2])

    loss = SpanQAModel.span_loss(start, end, start_positions, end_positions)
    expected_start = -torch.log_softmax(start, dim=-1)[torch.arange(2), start_positions].mean()
    expected_end = -torch.log_softmax(end, dim=-1)[torch.arange(2), end_positions].mean()
    assert loss.item() == pytest.approx(((expected_start + expected_end) / 2).item())


def test_no_labels_means_no_loss(bert_tokenizer, make_tiny_model, batch):
    model = make_tiny_model(bert_tokenizer).eval()
    inputs = {k: v for k, v in batch.items() if k not in ("start_positions", "end_positions")}
    assert model(**inputs).loss is None


def test_one_gradient_step_reduces_loss(bert_tokenizer, make_tiny_model, batch):
    torch.manual_seed(0)
    model = make_tiny_model(bert_tokenizer).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    first = model(**batch).loss
    for _ in range(25):
        optimizer.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
    assert loss.item() < first.item() * 0.7


def test_max_sequence_length_accounts_for_roberta_padding_offset(
    bert_tokenizer, roberta_tokenizer, make_tiny_model
):
    assert make_tiny_model(bert_tokenizer, "bert", max_positions=128).max_sequence_length == 128
    assert (
        make_tiny_model(roberta_tokenizer, "roberta", max_positions=128).max_sequence_length == 128
    )


def test_fp16_save_load_round_trip(tmp_path, bert_tokenizer, make_tiny_model, batch):
    torch.manual_seed(1)
    model = make_tiny_model(bert_tokenizer).eval()
    model.save_pretrained(tmp_path, dtype=torch.float16)

    assert (tmp_path / "model.safetensors").exists() and (tmp_path / "config.json").exists()
    assert json.loads((tmp_path / "extqa_model.json").read_text())["dtype"] == "torch.float16"
    assert not list(tmp_path.glob("*.tmp"))

    loaded = SpanQAModel.from_pretrained(tmp_path).eval()
    assert next(loaded.parameters()).dtype == torch.float32  # converted back for CPU inference
    inputs = {k: v for k, v in batch.items() if k not in ("start_positions", "end_positions")}
    with torch.no_grad():
        original = model(**inputs).start_logits
        restored = loaded(**inputs).start_logits
    mask = batch["attention_mask"].bool()
    assert torch.allclose(original[mask], restored[mask], atol=5e-2)  # fp16 rounding only


def test_full_precision_round_trip_is_exact(tmp_path, bert_tokenizer, make_tiny_model, batch):
    model = make_tiny_model(bert_tokenizer).eval()
    model.save_pretrained(tmp_path)
    loaded = SpanQAModel.from_pretrained(tmp_path).eval()
    inputs = {k: v for k, v in batch.items() if k not in ("start_positions", "end_positions")}
    with torch.no_grad():
        assert torch.equal(model(**inputs).start_logits, loaded(**inputs).start_logits)


def test_bundle_round_trip_with_tokenizer(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, short_examples
):
    model = make_tiny_model(bert_tokenizer).eval()
    meta = BundleMeta(
        encoder=bert_encoder.describe(),
        base_model="tiny",
        max_length=64,
        stride=16,
        null_threshold=1.5,
    )
    save_bundle(model, bert_encoder, meta, tmp_path, dtype=torch.float16)

    bundle = load_bundle(tmp_path, device="cpu")
    assert isinstance(bundle, Bundle)
    assert bundle.meta.null_threshold == 1.5 and bundle.meta.max_length == 64
    assert bundle.device.type == "cpu"
    assert bundle.encoder.count_tokens("Hà Nội là thủ đô") == bert_encoder.count_tokens(
        "Hà Nội là thủ đô"
    )


def test_longformer_in_disguise_checkpoint_is_loaded_into_a_real_longformer(tmp_path):
    """The markussagen XLM-R Longformer ships an `xlm-roberta` config and `roberta.*` weight names."""
    from transformers import LongformerConfig, LongformerModel

    from extqa.models.span_qa import _is_longformer_in_disguise, load_longformer_encoder

    torch.manual_seed(0)
    config = LongformerConfig(
        vocab_size=300,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=130,
        attention_window=[16, 16],
        pad_token_id=1,
        type_vocab_size=1,
    )
    original = LongformerModel(config, add_pooling_layer=False)

    # Re-create the published layout: roberta.* names, an lm_head, and an xlm-roberta config.
    state = {f"roberta.{key}": value for key, value in original.state_dict().items()}
    state["lm_head.dense.weight"] = torch.zeros(32, 32)
    state["roberta.embeddings.position_ids"] = torch.arange(130).unsqueeze(0)
    torch.save(state, tmp_path / "pytorch_model.bin")
    published = config.to_dict()
    published.update(model_type="xlm-roberta", architectures=["LongModelForMaskedLM"])
    (tmp_path / "config.json").write_text(json.dumps(published))

    from transformers import AutoConfig

    assert _is_longformer_in_disguise(AutoConfig.from_pretrained(tmp_path))
    encoder = load_longformer_encoder(str(tmp_path))
    assert type(encoder).__name__ == "LongformerModel"
    for key, value in original.state_dict().items():
        assert torch.equal(encoder.state_dict()[key], value), key

    model = SpanQAModel.from_pretrained_encoder(str(tmp_path))
    assert model.max_sequence_length == 128  # 130 positions minus the 2 reserved for padding

    # a truncated checkpoint must fail loudly instead of leaving random weights
    del state["roberta.encoder.layer.1.attention.self.query.weight"]
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(RuntimeError, match="missing"):
        load_longformer_encoder(str(tmp_path))


def test_exported_config_json_states_the_saved_precision(tmp_path, bert_tokenizer, make_tiny_model):
    model = make_tiny_model(bert_tokenizer)
    model.save_pretrained(tmp_path / "fp16", dtype=torch.float16)
    model.save_pretrained(tmp_path / "fp32")

    stamped = json.loads((tmp_path / "fp16" / "config.json").read_text())
    assert stamped["torch_dtype"] == "float16" and stamped["dtype"] == "float16"
    unstamped = json.loads((tmp_path / "fp32" / "config.json").read_text())
    assert unstamped.get("torch_dtype") != "float16" and unstamped.get("dtype") != "float16"

    # a float16 config must not make the loaded model fp16 (CPU inference needs fp32 parameters)
    loaded = SpanQAModel.from_pretrained(tmp_path / "fp16")
    assert all(parameter.dtype == torch.float32 for parameter in loaded.parameters())
