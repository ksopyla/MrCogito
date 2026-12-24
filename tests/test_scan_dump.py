"""nn.concept_tree.SCAN_DUMP (2026-12-24): the analysis hook sees everything the scan's choice depends on, and
changes nothing. From what it is given, the plain definition (for each query, max over heads of qa_h · keys + bias
over the concepts closed at or before its position, best m_top) gives the scan's own choice. CPU."""
import torch

import nn.concept_tree as ctm
from nn.concept_tree import tree_read_sparse
from tests.test_concept_tree import _inputs, _reads, _tree


def test_the_dump_hook_holds_the_whole_choice_and_changes_nothing():
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=7, docs=False)
    B = doc.shape[0]
    tree = _tree(k, v, x, doc, sink)
    reads = _reads(tree, B, "two", 24)
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=True,
              rerank=16)
    calls = []
    saved = ctm.SCAN_DUMP
    try:
        with torch.no_grad():
            ref = tree_read_sparse(q, k, v, **kw)
            ctm.SCAN_DUMP = lambda **c: calls.append({n: (t.clone() if torch.is_tensor(t) else t) for n, t in c.items()})
            out = tree_read_sparse(q, k, v, chunk=100, **kw)
    finally:
        ctm.SCAN_DUMP = saved
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=1e-4)
    assert len(calls) >= 2
    for c in calls:
        qa, keys, bias = c["qa"].float(), c["keys"].float(), c["bias"].float()
        n = keys.shape[-1]
        s = torch.einsum("bchd,bdn->bchn", qa, keys).amax(2) + bias[:, None, :n]
        nv = torch.searchsorted(c["close"][:n].contiguous(), c["qp"], right=True)
        s = s.masked_fill(torch.arange(n)[None, None, :] >= nv[None, :, None], float("-inf"))
        s = s.masked_fill((c["cap"] <= 0)[:, None, None], float("-inf"))
        top = s.topk(c["m_top"], dim=-1)
        real = top.values > float("-inf")
        torch.testing.assert_close(top.values, c["values"].float(), atol=1e-5, rtol=1e-5)
        assert torch.equal(top.indices[real], c["ids"][real])
