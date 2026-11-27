"""RR-05 item 2: two real A1 prompts from the validation maps for the paper (no test-map data).

    python -m intentcot.round3.supp.paper_examples

Rule fixed in code: (a) primary condition (full observation, T = 16): the first row of
validation_full_T16_prompts.jsonl; (b) S4 natural view, a tank never seen by blue: the first row of
validation_natural_T16_prompts.jsonl whose prompt says the tank was not seen in any frame. Scores are the six A1
label scores of seed 0 at the epoch selected in selection_v1.json (R3-03 formal_01). Writes
runs/round3/paper/example_prompts.md.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from intentcot.round3 import closed
from intentcot.round3.features import LABELS

ROOT = closed.ROOT
FEAT = ROOT / "data/intent/round3_features_v1"
JOBS = ROOT / "runs/round3/R3-03/formal_01/jobs"
SELECTION = ROOT / "runs/round3/selection/selection_v1.json"
MANIFEST = ROOT / "runs/round3/R3-01/features_manifest.json"
OUT = ROOT / "runs/round3/paper/example_prompts.md"
NEVER_SEEN = "The tank was not seen in any frame."


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pick(rows, never_seen=False):
    for r in rows:
        if not never_seen or NEVER_SEEN in r["prompt"]:
            return r
    raise ValueError("no matching row")


def main():
    closed.enforce()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["files_sha256"]
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))["runs"]["A1"]
    parts = ["# Round 3 示例 prompt（验证集，A1 输入原文）", "",
             "- 用途：论文配套（补跑包 RR-05 第 2 项）。只取自**验证集**（YearZeroLE、AutomatonLE），不含测试图样本。",
             "- 选取规则（写在 `intentcot/round3/supp/paper_examples.py`，不看分数挑选）：",
             "  - 例 1：`validation_full_T16_prompts.jsonl` 的第一行（完整观测，主条件）；",
             "  - 例 2：`validation_natural_T16_prompts.jsonl` 中第一条含「%s」的行（自然视野 S4，蓝方从未看见的车）。" % NEVER_SEEN,
             "- 六个标签分数：A1 种子 0、该条件在 `selection_v1.json` 中选定的 epoch，对「标签 + <|im_end|>」的 token 对数概率求和（feature_spec_v1 第 5 节）；预测取最大者。",
             "- prompt 是 user 消息的原文；套用 Qwen 自带 chat template 时会自动加上它的默认 system 消息，A1 自己不另加任何内容。", ""]
    for n, (cond, fname, never) in enumerate((("primary", "validation_full_T16_prompts.jsonl", False),
                                             ("S4", "validation_natural_T16_prompts.jsonl", True)), 1):
        path = FEAT / fname
        if sha256(path) != manifest[fname]:
            raise SystemExit("STOP: %s changed" % fname)
        row = pick(_rows(path), never)
        epoch = sel[cond]["0"]["selected_epoch"]
        spath = JOBS / ("A1_%s_s0" % cond) / "scores" / ("epoch_%d.jsonl" % epoch)
        score = next(r for r in _rows(spath) if r["sample_id"] == row["sample_id"])
        if score["label"] != row["label"]:
            raise SystemExit("STOP: label mismatch for %s" % row["sample_id"])
        title = "完整观测，主条件（T = 16）" if cond == "primary" else "自然视野 S4，蓝方从未看见（T = 16）"
        parts += ["## 例 %d：%s" % (n, title), "",
                  "- sample_id：`%s`" % row["sample_id"],
                  "- 真实标签：`%s`；A1 预测：`%s`" % (row["label"], score["pred"]),
                  "- 来源：`data/intent/round3_features_v1/%s`（SHA256 `%s`）；分数 `%s`（SHA256 `%s`），字段 `scores`" %
                  (fname, manifest[fname], spath.relative_to(ROOT).as_posix(), sha256(spath)),
                  "- A1 运行：`A1_%s_s0`，选定 epoch %d（`selection_v1.json` → `runs.A1.%s.0.selected_epoch`）" % (cond, epoch, cond), "",
                  "| 标签 | 分数（对数概率和） |", "|---|---|"]
        parts += ["| %s%s | %.3f |" % (lab, "（预测）" if lab == score["pred"] else "", s) for lab, s in zip(LABELS, score["scores"])]
        parts += ["", "prompt 原文：", "", "```text", row["prompt"], "```", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    print(OUT, sha256(OUT))


if __name__ == "__main__":
    main()
