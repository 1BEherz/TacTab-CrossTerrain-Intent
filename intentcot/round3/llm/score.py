"""LLM label decision (feature_spec_v1 section 5).

Each of the six label strings followed by end-of-turn (`<|im_end|>`) is scored by its summed token
log-probability given the chat-templated prompt; the prediction is the arg-max and all six scores are
kept. The prompt is run once; its key/value cache is repeated for the six continuations, which are
right-padded and read only at their real positions (equal to six full-sequence passes, see the tests).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from intentcot.round3.llm.data import END_OF_TURN, LABELS, messages


def continuation_ids(tokenizer, prompt, label):
    turns = messages(prompt)
    prefix = tokenizer.encode(tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True),
                              add_special_tokens=False)
    full = tokenizer.encode(tokenizer.apply_chat_template(turns + [{"role": "assistant", "content": label}],
                                                          tokenize=False), add_special_tokens=False)
    if full[:len(prefix)] != prefix:
        raise ValueError("prefix tokens are not an exact prefix of the full template tokens")
    end = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    rest = full[len(prefix):]
    cont = rest[:rest.index(end) + 1]
    if tokenizer.decode(cont) != label + END_OF_TURN:
        raise ValueError("continuation does not decode to the label plus end-of-turn")
    return prefix, cont


def _autocast(device, enabled):
    kind = "cuda" if str(device).startswith("cuda") else "cpu"
    return torch.autocast(device_type=kind, dtype=torch.bfloat16, enabled=enabled)


@torch.inference_mode()
def score_prompt(model, tokenizer, prompt, device="cuda", autocast=True):
    pairs = [continuation_ids(tokenizer, prompt, label) for label in LABELS]
    prefix = pairs[0][0]
    if any(p != prefix for p, _ in pairs):
        raise ValueError("labels do not share one prompt prefix")
    conts = [c for _, c in pairs]
    with _autocast(device, autocast):
        out = model(input_ids=torch.tensor([prefix], device=device), use_cache=True)
        first = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        scores = [float(first[c[0]]) for c in conts]
        width = max(len(c) for c in conts) - 1
        if width > 0:
            cache = out.past_key_values
            cache.batch_repeat_interleave(len(conts))
            feed = torch.zeros((len(conts), width), dtype=torch.long, device=device)
            for i, c in enumerate(conts):
                feed[i, :len(c) - 1] = torch.tensor(c[:-1], device=device)
            mask = torch.ones((len(conts), len(prefix) + width), dtype=torch.long, device=device)
            logp = torch.log_softmax(model(input_ids=feed, attention_mask=mask, past_key_values=cache,
                                           use_cache=True).logits.float(), dim=-1)
            for i, c in enumerate(conts):
                scores[i] += sum(float(logp[i, j - 1, c[j]]) for j in range(1, len(c)))
    return scores


def score_rows(model, tokenizer, rows, field="prompt", device="cuda", autocast=True, timing=None):
    out, tokens, start = [], 0, time.time()
    for row in rows:
        scores = score_prompt(model, tokenizer, row[field], device=device, autocast=autocast)
        if not all(np.isfinite(scores)):
            raise FloatingPointError("non-finite label score for %s" % row["sample_id"])
        out.append({"sample_id": row["sample_id"], "label": row["label"], "scores": scores,
                    "pred": LABELS[int(np.argmax(scores))]})
        tokens += len(tokenizer.apply_chat_template(messages(row[field]), tokenize=True, add_generation_prompt=True))
    if timing is not None:
        timing["score_tokens"] = timing.get("score_tokens", 0) + tokens
        timing["score_seconds"] = timing.get("score_seconds", 0.0) + time.time() - start
    return out


def macro_f1(labels, preds):
    """Fixed six-class macro-F1 with zero for a class that has no truth and no prediction (common.metrics)."""
    index = {name: i for i, name in enumerate(LABELS)}
    counts = np.zeros((6, 6))
    for t, p in zip(labels, preds):
        counts[index[t], index[p]] += 1
    tp = np.diag(counts)
    denom = counts.sum(axis=1) + counts.sum(axis=0)
    f1 = np.divide(2 * tp, denom, out=np.zeros(6), where=denom > 0)
    return float(f1.mean())
