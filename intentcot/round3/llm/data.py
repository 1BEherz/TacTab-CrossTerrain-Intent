"""Round 3 LLM inputs: the R3-01 prompt files (train / validation only) and the training encoding.

Prompt files come from intentcot/round3/build.py (feature_spec_v1 section 5). The chat template is the
model's own; the user turn is the prompt, the assistant turn is the label string. Training labels cover
the whole assistant suffix (label, end-of-turn and the template newline), as in Round 2.1.
"""
from __future__ import annotations

import json
import lzma
from pathlib import Path

from intentcot.round2_1.train.trainer import TruncationError  # noqa: F401  (re-exported)
from intentcot.round3 import closed

LABELS = ("gain_height", "occupy_high", "exposed_approach", "open_flank", "hold_choke", "break_contact")
CONDITIONS = {"primary": ("full", 16), "S5": ("full", 8), "S4": ("natural", 16)}
# supplement_v1_addendum4 (exploratory X2): A1 at the early windows; not part of the registered plan
EXPLORATORY_CONDITIONS = {"T2": ("full", 2), "T4": ("full", 4)}
SEEDS = (0, 1, 2)
SPLITS = ("train", "validation")
END_OF_TURN = "<|im_end|>"
MAX_SEQ_LEN = 1920


def window(condition):
    if condition in CONDITIONS:
        return CONDITIONS[condition]
    return EXPLORATORY_CONDITIONS[condition]


def prompt_file(data_dir, split, condition):
    if split not in SPLITS:
        raise ValueError("only train / validation prompts belong in this package, not %r" % split)
    obs, T = window(condition)
    stem = "%s_%s_T%d_prompts.jsonl" % (split, obs, T)
    found = [p for p in (Path(data_dir) / stem, Path(data_dir) / (stem + ".xz")) if p.is_file()]
    if not found:
        raise FileNotFoundError(Path(data_dir) / stem)
    if len(found) > 1:
        raise FileExistsError("both %s and its .xz exist" % stem)
    return found[0]


def load_rows(path, guard=None, field="prompt"):
    path = Path(path)
    (guard or closed.GUARD).check(path)
    if path.name.startswith("test"):
        raise ValueError("test prompt files are not read by training or selection code: %s" % path)
    raw = path.read_bytes()
    if path.suffix == ".xz":
        raw = lzma.decompress(raw)
    rows, seen = [], set()
    for line in raw.decode("utf-8").splitlines():
        row = json.loads(line)
        if "sample_id" not in row or "label" not in row or field not in row:
            raise ValueError("row without sample_id / label / %s in %s" % (field, path))
        if row["label"] not in LABELS:
            raise ValueError("unknown label %r in %s" % (row["label"], path))
        if row["sample_id"] in seen:
            raise ValueError("duplicate sample_id %s in %s" % (row["sample_id"], path))
        seen.add(row["sample_id"])
        rows.append(row)
    return rows


def messages(prompt):
    return [{"role": "user", "content": prompt}]


def encode_train(tokenizer, prompt, label, max_seq_len=MAX_SEQ_LEN):
    turns = messages(prompt)
    prefix = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(turns + [{"role": "assistant", "content": label}], tokenize=False)
    if not full.startswith(prefix) or not full[len(prefix):].startswith(label + END_OF_TURN):
        raise ValueError("chat template does not end the prompt with the generation prefix")
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(full, add_special_tokens=False)
    if ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("prefix tokens are not an exact prefix of the full template tokens")
    if len(ids) > max_seq_len:
        raise TruncationError("example of %d tokens exceeds max_seq_len %d" % (len(ids), max_seq_len))
    return {"input_ids": ids, "labels": [-100] * len(prefix_ids) + ids[len(prefix_ids):],
            "n_tokens": len(ids), "n_input_tokens": len(prefix_ids)}
