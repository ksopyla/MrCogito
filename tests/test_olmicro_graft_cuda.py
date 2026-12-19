"""E42 on CUDA (run on a GPU machine with flash-linear-attention installed): the fla path of the recurrent layers
equals the PyTorch reference, packed rows included; the flex dense read and its streamed form equal SDPA; a real
Olmicro checkpoint in bf16 gives the fp32 loss within 0.01 nats on an 8k text."""
from __future__ import annotations

import os

import pytest
import torch

import nn.olmicro as om
from tests.test_olmicro_graft import BOUNDED, _model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or om._fla_chunk_gdr is None,
                                reason="needs CUDA and flash-linear-attention")


def _packed(S=4096, cut=1500):
    ids = torch.randint(1, 97, (1, S), generator=torch.Generator().manual_seed(1)).cuda()
    doc = torch.zeros_like(ids)
    doc[:, cut:] = 1
    return ids, doc


@pytest.mark.parametrize("read,reader", [("dense", None), ("tree", BOUNDED)], ids=["dense", "tree"])
def test_fla_path_equals_the_pytorch_reference(read, reader):
    m = _model(read, reader).cuda()
    for layer in m.model.layers:
        if layer.kind != "linear_attention":
            layer.self_attn.backend = "flex"
            if layer.self_attn.reader is not None:
                layer.self_attn.reader.backend = "flex"
    ids, doc = _packed()
    with torch.no_grad():
        fast = m(ids, doc_ids=doc).logits
        keep, om._fla_chunk_gdr = om._fla_chunk_gdr, None
        try:
            ref = m(ids, doc_ids=doc).logits
        finally:
            om._fla_chunk_gdr = keep
    torch.testing.assert_close(fast, ref, atol=2e-3, rtol=2e-3)


def test_streamed_dense_flex_equals_one_forward():
    m = _model("dense").cuda()
    for layer in m.model.layers:
        if layer.kind != "linear_attention":
            layer.self_attn.backend = "flex"
    ids = torch.randint(1, 97, (1, 3072), generator=torch.Generator().manual_seed(2)).cuda()
    with torch.no_grad():
        full = m.hidden_states(ids)
        st = m.hidden_states_streamed(ids, window=1024)
    torch.testing.assert_close(st, full, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not os.environ.get("E42_REAL"), reason="set E42_REAL=allenai/olmicro-450m-base to run")
def test_real_checkpoint_bf16_is_close_to_fp32():
    from scripts.e42_check_olmicro import _ids

    repo = os.environ["E42_REAL"]
    tok = om.load_olmicro_tokenizer(repo)
    ids = torch.tensor([[tok.eos_token_id] + _ids(tok, 8191)]).cuda()
    m = om.build_olmicro_graft(repo, read="dense", dtype=torch.float32).cuda().eval()
    with torch.no_grad():
        l32 = float(m(ids, labels=ids).loss)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l16 = float(m(ids, labels=ids).loss)
    assert abs(l16 - l32) < 0.01, (l16, l32)
