"""E43 — the Olmicro body and the memory graft (nn/olmicro.py). What must hold (CPU, tiny random models):
  G1  the chunked Gated DeltaNet port equals the step-by-step recurrence;
  G2  packed rows: every layer restarts at document starts (a document inside a packed row reads exactly as alone);
  G3  the graft adds no weight: the tree model's state dict is the base's, key for key;
  G4  step 0 of the graft is the base: the tree read with every concept opened equals the dense read, logits and loss;
  G5  the bounded tree read (the deployed read: scan, re-rank, top-down, summaries-only rows drawn per step) trains:
      finite loss, gradients reach the attention layers' projections, a document never reads another;
  G6  save / load round trip keeps the read and the outputs.
(The comparison with Ai2's own code needs Transformers 5 and runs in scripts/e43_check_olmicro.py.)
"""
from __future__ import annotations

import pytest
import torch

from nn.olmicro import OlmicroGraftConfig, OlmicroGraftLM, short_conv, torch_chunk_gdr

TYPES = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
EXACT = dict(par_global_read="concept", concept_tree=True, concept_block=16, concept_per_block=4, concept_sinks=4,
             concept_top_k=1000, concept_width=1000, tree_probes=2, tree_fan=2, tree_follow=1000)
BOUNDED = dict(par_global_read="concept", concept_tree=True, concept_block=16, concept_per_block=4,
               concept_sinks=4, concept_top_k=12, concept_width=4, tree_probes=2, tree_fan=2, tree_follow=2,
               tree_train_follow=2, tree_route="descent", tree_row_mix="0.0,0.6,0.4", tree_row_draw="step",
               tree_closed_read="sumonly", tree_scan=True, tree_sparse=True, tree_rerank=8)


def _cfg(read="dense", reader=None, G=2, **kw):
    return OlmicroGraftConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=len(TYPES),
                              layer_types=TYPES, num_attention_heads=4, num_key_value_heads=G, head_dim=16,
                              linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
                              linear_value_head_dim=32, read=read, reader=reader, attn_backend="sdpa",
                              chunked_ce_block_size=37, **kw)


def _model(read="dense", reader=None, seed=0, **kw):
    torch.manual_seed(seed)
    m = OlmicroGraftLM(_cfg(read, reader, **kw)).eval()
    for n, p in m.named_parameters():  # non-trivial norms, gates and recurrent constants
        if n.endswith(("A_log", "dt_bias")):
            p.data.uniform_(-1.0, 1.0)
        elif "norm" in n:
            p.data.uniform_(0.5, 1.5)
    return m


def _same_weights(dst, src):
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=True)
    assert not missing and not unexpected


def _recurrent(q, k, v, g, beta):
    """Step-by-step gated delta rule (Ai2's `torch_recurrent_gated_delta_rule`), qk l2-normed."""
    q = torch.nn.functional.normalize(q.float(), dim=-1, eps=1e-6)
    k = torch.nn.functional.normalize(k.float(), dim=-1, eps=1e-6)
    B, S, H, dk = k.shape
    dv = v.shape[-1]
    st = torch.zeros(B, H, dk, dv)
    out = torch.zeros(B, S, H, dv)
    for t in range(S):
        st = st * g[:, t].exp()[..., None, None]
        mem = (st * k[:, t, :, :, None]).sum(-2)
        delta = (v[:, t] - mem) * beta[:, t, :, None]
        st = st + k[:, t, :, :, None] * delta[:, :, None, :]
        out[:, t] = (st * (q[:, t] * dk ** -0.5)[..., None]).sum(-2)
    return out


def test_chunked_delta_rule_equals_the_recurrence():
    torch.manual_seed(0)
    B, S, H, dk, dv = 2, 150, 2, 8, 6
    q, k, v = torch.randn(B, S, H, dk), torch.randn(B, S, H, dk), torch.randn(B, S, H, dv)
    g = -torch.rand(B, S, H) * 0.3
    beta = torch.rand(B, S, H) * 2.0
    torch.testing.assert_close(torch_chunk_gdr(q, k, v, g, beta, chunk=16)[0], _recurrent(q, k, v, g, beta),
                               atol=2e-5, rtol=1e-4)


def test_short_convolution_restarts_at_a_document_start():
    torch.manual_seed(1)
    x, w = torch.randn(1, 20, 5), torch.randn(5, 1, 4)
    doc = torch.zeros(1, 20, dtype=torch.long)
    doc[:, 9:] = 1
    ref = torch.nn.functional.conv1d(x[:, 9:].transpose(1, 2), w, padding=3, groups=5)[..., :11].transpose(1, 2)
    torch.testing.assert_close(short_conv(x, w, doc)[:, 9:], torch.nn.functional.silu(ref), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("read,reader", [("dense", None), ("tree", EXACT)], ids=["dense", "tree_open_all"])
def test_a_document_in_a_packed_row_reads_as_alone(read, reader):
    m = _model(read, reader)
    g = torch.Generator().manual_seed(3)
    a, b = torch.randint(1, 97, (1, 70), generator=g), torch.randint(1, 97, (1, 90), generator=g)
    row = torch.cat([a, b], 1)
    doc = torch.zeros_like(row)
    doc[:, 70:] = 1
    with torch.no_grad():
        packed = m(row, doc_ids=doc).logits
        alone_b = m(b).logits
        alone_a = m(a).logits
    torch.testing.assert_close(packed[:, 70:], alone_b, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(packed[:, :70], alone_a, atol=1e-4, rtol=1e-4)


def test_the_graft_adds_no_weight():
    base, graft = _model("dense"), _model("tree", BOUNDED)
    assert list(base.state_dict()) == list(graft.state_dict())
    assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in graft.parameters())


@pytest.mark.parametrize("G", [2, 4], ids=["gqa", "mha"])
def test_step_zero_of_the_graft_is_the_base_when_everything_is_opened(G):
    base = _model("dense", G=G)
    graft = _model("tree", EXACT, G=G)
    _same_weights(graft, base)
    ids = torch.randint(1, 97, (2, 160), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        lb, lg = base(ids, labels=ids), graft(ids, labels=ids)
        torch.testing.assert_close(graft(ids).logits, base(ids).logits, atol=2e-4, rtol=1e-4)
    torch.testing.assert_close(lg.loss, lb.loss, atol=1e-5, rtol=1e-5)


def test_the_bounded_graft_trains():
    base = _model("dense")
    graft = _model("tree", BOUNDED)
    _same_weights(graft, base)
    graft.train()
    graft.gradient_checkpointing_enable()
    ids = torch.randint(1, 97, (2, 192), generator=torch.Generator().manual_seed(5))
    doc = torch.zeros_like(ids)
    doc[0, 120:] = 1
    losses = []
    for _ in range(4):  # several steps: the per-step draw covers bounded and summaries-only rows
        graft.zero_grad()
        out = graft(ids, labels=ids, doc_ids=doc)
        out.loss.backward()
        losses.append(float(out.loss))
        att = graft.model.layers[1].self_attn
        for lin in (att.q_proj, att.k_proj, att.v_proj, att.o_proj):
            assert lin.weight.grad is not None and float(lin.weight.grad.abs().sum()) > 0
    assert all(torch.isfinite(torch.tensor(losses)))
    with torch.no_grad():  # the bounded read differs from the dense one, and stays close at step 0
        graft.eval()
        lb, lg = float(base(ids, labels=ids).loss), float(graft(ids, labels=ids).loss)
    assert abs(lg - lb) < 0.5


def test_the_bounded_graft_never_reads_ahead():
    m = _model("tree", BOUNDED)
    ids = torch.randint(1, 97, (1, 192), generator=torch.Generator().manual_seed(6))
    ids2 = ids.clone()
    ids2[:, 150:] = torch.randint(1, 97, (1, 42), generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        a, b = m(ids).logits, m(ids2).logits
    torch.testing.assert_close(a[:, :150], b[:, :150], atol=1e-5, rtol=1e-5)


def test_the_chunk_budget_changes_only_the_chunks():
    """SPARSE_CHUNK_ELEMS (2026-12-19, the folded heads' launch count): the same loss and gradients in any chunking."""
    import nn.concept_tree as ct

    ids = torch.randint(1, 97, (2, 192), generator=torch.Generator().manual_seed(8))
    doc = torch.zeros_like(ids)
    doc[0, 100:] = 1
    res, default = [], ct.SPARSE_CHUNK_ELEMS
    try:
        for elems in (1 << 12, 1 << 30):
            ct.SPARSE_CHUNK_ELEMS = elems
            m = _model("tree", BOUNDED)
            m.train()
            m.gradient_checkpointing_enable()
            out = m(ids, labels=ids, doc_ids=doc)
            out.loss.backward()
            res.append((float(out.loss), m.model.layers[1].self_attn.q_proj.weight.grad.clone()))
    finally:
        ct.SPARSE_CHUNK_ELEMS = default
    assert abs(res[0][0] - res[1][0]) < 1e-5
    torch.testing.assert_close(res[0][1], res[1][1], atol=1e-5, rtol=1e-4)


def test_save_and_load_keep_the_read(tmp_path):
    m = _model("tree", BOUNDED, log_scale_ref=64)
    m.save_pretrained(tmp_path)
    m2 = OlmicroGraftLM.from_pretrained(tmp_path).eval()
    assert m2.config.read == "tree" and m2.config.reader["tree_scan"] is True and m2.config.log_scale_ref == 64
    ids = torch.randint(1, 97, (1, 100), generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        torch.testing.assert_close(m2(ids).logits, m(ids).logits, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("read,reader", [("dense", None), ("tree", {**EXACT, "tree_route": "descent"}),
                                         ("tree", {**BOUNDED, "tree_row_mix": ""})],
                         ids=["dense", "tree_open_all", "tree_bounded"])
def test_a_streamed_read_equals_one_forward(read, reader):
    """G7: window by window (recurrent state and keys carried) = one forward; the tree read's streamed form is E41's."""
    m = _model(read, reader, log_scale_ref=32)
    ids = torch.randint(1, 97, (1, 208), generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        full = m.hidden_states(ids)
        st = m.hidden_states_streamed(ids, window=48)
        last = m.hidden_states_streamed(ids, window=64, keep_last=10)
    torch.testing.assert_close(st, full, atol=2e-4, rtol=1e-4)
    torch.testing.assert_close(last, full[:, -10:], atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("read,reader", [("dense", None), ("tree", {**BOUNDED, "tree_row_mix": ""})],
                         ids=["dense", "tree_bounded"])
def test_cached_generation_equals_recomputing_every_token(read, reader):
    """G8: greedy decoding with the streamed state = a full forward per token (left-padded batch)."""
    m = _model(read, reader)
    g = torch.Generator().manual_seed(10)
    a, b = torch.randint(1, 97, (1, 150), generator=g), torch.randint(1, 97, (1, 131), generator=g)
    batch = torch.zeros(2, 150, dtype=torch.long)
    batch[0], batch[1, 19:] = a[0], b[0]
    att = torch.ones_like(batch)
    att[1, :19] = 0
    out = m.generate(batch, attention_mask=att, max_new_tokens=6, pad_token_id=0, eos_token_id=-1, prefill_window=64)
    for row, ids in ((0, a), (1, b)):
        ref = ids
        for _ in range(6):
            with torch.no_grad():
                nxt = m(ref).logits[:, -1].argmax(-1, keepdim=True)
            ref = torch.cat([ref, nxt], 1)
        assert out[row, 150:].tolist() == ref[0, -6:].tolist()


def test_cached_generation_from_a_short_prompt_crosses_into_the_tree():
    """G8b: a prompt of under two blocks (no concept yet), decoded past the point where the first concepts close."""
    m = _model("tree", {**BOUNDED, "tree_row_mix": ""})
    p = torch.randint(1, 97, (1, 20), generator=torch.Generator().manual_seed(11))
    out = m.generate(p, max_new_tokens=40, pad_token_id=0, eos_token_id=-1)
    ref = p
    for _ in range(40):
        with torch.no_grad():
            ref = torch.cat([ref, m(ref).logits[:, -1].argmax(-1, keepdim=True)], 1)
    assert out[0].tolist() == ref[0].tolist()


def test_lean_checkpointing_changes_only_memory():
    """LEAN_SLICE (2026-12-19, the 810M's long rows): the feed-forward block in slices and the recurrent output norm
    recomputed in backward give the same loss and gradients as the whole row at once."""
    import nn.olmicro as om

    ids = torch.randint(1, 97, (2, 192), generator=torch.Generator().manual_seed(8))
    doc = torch.zeros_like(ids)
    doc[0, 100:] = 1
    res, default = [], om.LEAN_SLICE
    try:
        for sl in (0, 50):
            om.LEAN_SLICE = sl
            m = _model("tree", BOUNDED)
            m.train()
            m.gradient_checkpointing_enable()
            out = m(ids, labels=ids, doc_ids=doc)
            out.loss.backward()
            L = m.model.layers
            res.append((float(out.loss), L[0].mlp.up_proj.weight.grad.clone(), L[0].linear_attn.o_norm.weight.grad.clone(),
                        L[1].self_attn.q_proj.weight.grad.clone()))
    finally:
        om.LEAN_SLICE = default
    assert abs(res[0][0] - res[1][0]) < 1e-6
    for a, b in zip(res[0][1:], res[1][1:]):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_lower_right_bias_allocates_nothing_and_masks_like_the_dense_mask():
    """The streamed dense read's causal bias: no (2, w, L) tensor behind it, and SDPA with it equals SDPA with the
    explicit lower-right mask (the last w queries of L positions)."""
    import torch.nn.functional as F
    from nn.olmicro import lower_right_bias

    big = lower_right_bias(32768, 524288)
    assert big.untyped_storage().nbytes() == 0
    torch.manual_seed(0)
    w, L = 5, 12
    q, k, v = torch.randn(1, 2, w, 8), torch.randn(1, 2, L, 8), torch.randn(1, 2, L, 8)
    mask = torch.ones(w, L, dtype=torch.bool).tril(L - w)
    want = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    got = F.scaled_dot_product_attention(q, k, v, attn_mask=lower_right_bias(w, L))
    torch.testing.assert_close(got, want)


def test_the_sliced_concept_build_reads_like_the_whole_row_build():
    """G7b (2026-12-21): the streamed tree read with the concepts built a few blocks at a time (set_stream_slice,
    the far read past 2M) gives the whole-row build's hidden states, heads folded into rows as the graft reads."""
    from nn.concept_tree import set_stream_slice

    m = _model("tree", {**BOUNDED, "tree_row_mix": ""}, log_scale_ref=32)
    ids = torch.randint(1, 97, (1, 400), generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        whole = m.hidden_states_streamed(ids, window=48)
        assert set_stream_slice(m, 3) == 2  # the two attention layers' tree reads
        sliced = m.hidden_states_streamed(ids, window=48)
        set_stream_slice(m, 0)
    torch.testing.assert_close(sliced, whole, atol=1e-5, rtol=1e-5)
