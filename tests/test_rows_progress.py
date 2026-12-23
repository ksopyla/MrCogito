"""training/rows_progress.py: a resume with a different number of rows a step reads from the right row, counts the
rows trained, keeps the run's own per-device batch and moves max_steps to the rows budget (E42, 2026-12-21)."""

import json
import os

import pytest
import torch
from torch import nn
from transformers import Trainer, TrainingArguments

from training.rows_progress import PROGRESS_NAME, RowsProgressMixin, legacy_progress

N = 512
SEEN: list[list[int]] = []


class _Rows(torch.utils.data.Dataset):
    def __len__(self):
        return N

    def __getitem__(self, i):
        return {"idx": torch.tensor(i)}


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, idx):
        SEEN.append(idx.tolist())
        return {"loss": (self.w - idx.float().mean() / N).pow(2).sum()}


class _T(RowsProgressMixin, Trainer):
    pass


def _run(out, per_device, max_steps, resume=None, save_steps=3):
    args = TrainingArguments(output_dir=str(out), per_device_train_batch_size=per_device, max_steps=max_steps,
                             save_steps=save_steps, save_strategy="steps", logging_steps=1000, report_to=[],
                             use_cpu=True, seed=7, learning_rate=1e-3, disable_tqdm=True,
                             dataloader_num_workers=0, remove_unused_columns=False)
    t = _T(model=_Model(), args=args, train_dataset=_Rows())
    SEEN.clear()
    t.train(resume_from_checkpoint=resume)
    return t, [list(b) for b in SEEN]


@pytest.fixture(scope="module")
def order(tmp_path_factory):
    _, seen = _run(tmp_path_factory.mktemp("ref"), 4, 40, save_steps=1000)
    return [i for b in seen for i in b]   # the epoch's row order (seeded; the same for any batch size)


def test_double_rows_resumes_at_the_cursor(tmp_path, order):
    t1, seen1 = _run(tmp_path, 4, 6)
    assert [i for b in seen1 for i in b] == order[:24]
    ck = tmp_path / "checkpoint-6"
    assert json.loads((ck / PROGRESS_NAME).read_text()) == {
        "global_step": 6, "rows_trained": 24, "data_cursor_rows": 24, "rows_per_step": 4}
    # twice the rows a step: HF alone would skip 6 batches of 8 (48 rows) and keep the checkpoint's 4 rows a card
    t2, seen2 = _run(tmp_path, 8, 20, resume=str(ck))
    assert seen2[0] == order[24:32] and seen2[1] == order[32:40]
    assert all(len(b) == 8 for b in seen2)
    # 20 steps x 8 rows = 160 rows budget; 24 trained by step 6, 8 a step: 6 + 17 = 23
    assert t2.state.global_step == 23 and t2.rows_trained(23) == 160
    assert json.loads((tmp_path / "checkpoint-21" / PROGRESS_NAME).read_text())["data_cursor_rows"] == 24 + 15 * 8


def test_legacy_checkpoint_from_env(tmp_path, order, monkeypatch):
    _run(tmp_path, 4, 6)
    ck = tmp_path / "checkpoint-6"
    os.remove(ck / PROGRESS_NAME)
    # steps up to 6: 40 rows trained, the next row to read is 48 (a stretch that read further ahead)
    monkeypatch.setenv("MC_PROGRESS_LEGACY", "3:28:4:48")
    t, seen = _run(tmp_path, 8, 8, resume=str(ck))
    assert seen[0] == order[48:56]
    assert t.rows_trained(6) == 40


def test_unchanged_rows_is_hf_resume(tmp_path, order):
    _run(tmp_path, 4, 6)
    os.remove(tmp_path / "checkpoint-6" / PROGRESS_NAME)
    t, seen = _run(tmp_path, 4, 9, resume=str(tmp_path / "checkpoint-6"))
    assert seen[0] == order[24:28] and t.state.global_step == 9


def test_legacy_spec():
    assert legacy_progress(21942, "21942:3297024:128:5617152") == (3297024, 5617152)
    assert legacy_progress(24804, "21942:3297024:128:5617152") == (3297024 + 2862 * 128, 5617152)
    with pytest.raises(ValueError):
        legacy_progress(20000, "21942:3297024:128")


def test_rows_stop_ends_the_phase_early(tmp_path, order, monkeypatch):
    _run(tmp_path, 4, 6)
    # twice the rows a step and a 160-row budget, stopped at 64 rows: 24 trained by step 6, 8 a step: 6 + 5 = 11
    monkeypatch.setenv("MC_ROWS_STOP", "64")
    t, seen = _run(tmp_path, 8, 20, resume=str(tmp_path / "checkpoint-6"))
    assert seen[0] == order[24:32] and t.state.global_step == 11 and t.rows_trained(11) == 64


def test_rows_stop_on_an_unchanged_history(tmp_path, order, monkeypatch):
    _run(tmp_path, 4, 6)
    os.remove(tmp_path / "checkpoint-6" / PROGRESS_NAME)
    monkeypatch.setenv("MC_ROWS_STOP", "36")
    t, seen = _run(tmp_path, 4, 20, resume=str(tmp_path / "checkpoint-6"))
    assert seen[0] == order[24:28] and t.state.global_step == 9


def test_start_cursor_reads_only_the_earlier_runs_unread_rows(tmp_path, order, monkeypatch):
    """E42 cool-down: a new phase (another output folder, no checkpoint) on the trunk's rows from its data cursor."""
    _run(tmp_path / "trunk", 4, 10)   # the trunk read rows order[:40]
    cur = json.loads((tmp_path / "trunk" / "checkpoint-9" / PROGRESS_NAME).read_text())["data_cursor_rows"] + 4
    assert cur == 40
    monkeypatch.setenv("MC_START_CURSOR", str(cur))
    t, seen = _run(tmp_path / "cool", 8, 5)
    assert [i for b in seen for i in b] == order[40:80] and t.state.global_step == 5
    assert json.loads((tmp_path / "cool" / "checkpoint-3" / PROGRESS_NAME).read_text()) == {
        "global_step": 3, "rows_trained": 24, "data_cursor_rows": 64, "rows_per_step": 8}
    # a relaunch of the cool-down resumes from its own checkpoint at the carried cursor (the variable still set)
    t, seen = _run(tmp_path / "cool", 8, 5, resume=str(tmp_path / "cool" / "checkpoint-3"))
    assert seen[0] == order[64:72] and len(seen) == 2 and t.state.global_step == 5


def test_start_cursor_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("MC_START_CURSOR", "6")
    with pytest.raises(ValueError, match="whole number"):
        _run(tmp_path / "a", 4, 5)
    monkeypatch.setenv("MC_START_CURSOR", "500")   # 500 + 10 x 4 rows passes the 512-row epoch
    with pytest.raises(NotImplementedError, match="passes the epoch"):
        _run(tmp_path / "b", 4, 10)
