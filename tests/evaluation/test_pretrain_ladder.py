"""Unit tests for the distributed Pretrain Intelligence Ladder (`pretrain_ladder.py`)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from PIL import Image

from archlab.architectures.inkling2 import NativeInkling2Config, NativeInkling2ForConditionalGeneration
from archlab.architectures.inkling2_vision import NativeInkling2VisionConfig, init_inkling2_vision_weights
from archlab.evaluation.pretrain_ladder import (
    EOS_ID,
    IMAGE_PAD_ID,
    _eval_multimodal_mc4,
    _extract_gsm8k_number,
    eval_text_mc,
)


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (ord(c) % 80) for c in text] or [20]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(chr(32 + (int(t) % 90)) for t in ids)


class _ToyLM(nn.Module):
    """Tiny causal LM biasing logits sharply toward a target token sequence when given clue substring."""

    def __init__(self, target_first_tok: int, vocab_size: int = 128) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.target = target_first_tok
        self.embed = nn.Embedding(vocab_size, 16)
        self.model = SimpleNamespace(embed_tokens=self.embed)

    def forward_hidden(self, x: torch.Tensor, doc_id=None) -> torch.Tensor:
        del doc_id
        return self.embed(x % self.vocab_size)

    def _softcapped_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((*h.shape[:-1], self.vocab_size), dtype=torch.float32, device=h.device)
        logits[..., self.target] = 8.0
        return logits


def test_gsm8k_number_extractor() -> None:
    assert _extract_gsm8k_number("reasoning... #### 1,234.") == "1234"
    assert _extract_gsm8k_number("The final answer is -42.5") == "-42.5"
    assert _extract_gsm8k_number("no numbers here") == ""


def test_eval_text_mc_scores_preferred_choice() -> None:
    tok = _DummyTok()
    right = "good"
    right_tok = tok.encode(right)[0]
    model = _ToyLM(right_tok)
    items = [("Question: 2+2?\nAnswer:", [" bad", "good", "ugly", "nope"], 1) for _ in range(4)]
    res = eval_text_mc(model, tok, items, device=torch.device("cpu"), rank=0, world=1, batch_seqs=8)
    assert res["acc"] == pytest.approx(1.0)
    assert res["n"] == 4


def test_eval_multimodal_mc4_runs_end_to_end() -> None:
    from archlab.architectures.inkling2 import _init_inkling2_backbone

    tcfg = NativeInkling2Config(
        "matched-1b",
        hidden_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=32,
        sliding_window_size=32,
        rel_extent=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        vocab_size=256,
        unpadded_vocab_size=256,
        eos_token_id=250,
        image_token_id=200,
    )
    vcfg = NativeInkling2VisionConfig(
        "vit-base-12l",
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
        projection_hidden_dim=128,
        text_hidden_size=128,
    )
    model = NativeInkling2ForConditionalGeneration(tcfg, vcfg)
    _init_inkling2_backbone(model, tcfg, "cpu", seed=7)
    init_inkling2_vision_weights(model.vision_tower, seed=1)
    model.eval()
    tok = _DummyTok()

    buf = io.BytesIO()
    Image.new("RGB", (75, 75), (90, 110, 130)).save(buf, format="WEBP")
    wb = buf.getvalue()
    # 2x2 cell grid = 4 image_pad tokens using model's configured image_token_id=200 and eos_token_id=250
    ids = [5] + [200] * 4 + [6, 12, 13, 14]
    msk = [0] * 6 + [1, 1, 1]
    rows = [{"sample_id": f"r{i}", "input_ids": ids, "loss_mask": msk, "image_bytes": [wb]} for i in range(3)]
    res = _eval_multimodal_mc4(
        model, tok, rows, lambda _r: (["cat", "dog", "car", "tree"], 0),
        device=torch.device("cpu"), rank=0, world=1, img_batch=2, max_seq=64,
    )
    assert res["n"] == 3 and 0.0 <= res["acc"] <= 1.0 and res["gt_nll"] > 0.0
