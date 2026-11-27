"""RR-03 R-S2 dell jobs (implementation_note.md sections 3.1, 3.2 and 3.4).

s2_gen: Qwen2.5-7B-Instruct base (no adapter), one user message per sampled tank (A1 primary prompt + newline + the
registered request), the model's own chat template with add_generation_prompt=True, greedy decoding (do_sample=False,
num_beams=1, repetition_penalty=1.0 over the generation_config's 1.05), JSON-schema constrained with lm-format-enforcer
(JsonSchemaParser + build_transformers_prefix_allowed_tokens_fn), max_new_tokens=256, one prompt at a time. Writes
outputs.jsonl (text, number of new tokens, whether it ended with end of sequence). With `selftest` it takes the first n
rows and fails unless every output parses with json.loads and passes the schema check.
s2_score: A1 seed 0 primary with the selected adapter (SHA-checked), label scoring of the original, counterfactual and
control prompts (score.score_rows, the R3-05 path). The re-scored original predictions are compared with the committed
ones; more than 2 changes fail the job (valcheck rule).

lm-format-enforcer and its dependencies are installed with pip --no-deps --target into a directory outside the
package (setup_s2_vendor.sh) and put on sys.path here; their versions are checked before use.

    python -m intentcot.round3.llm.s2job --spec <job dir>/spec.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import lzma
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from intentcot.round3.llm import score as S
from intentcot.round3.llm import testjob as TJ
from intentcot.round3.teststage import s2 as S2

BASE = "Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28"
VENDOR = {"lm-format-enforcer": "0.11.3", "interegular": "0.3.3", "pydantic": "2.14.2", "pydantic-core": "2.50.2",
          "annotated-types": "0.8.0", "typing-inspection": "0.4.5"}
DECODING = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "max_new_tokens": S2.MAX_NEW_TOKENS,
            "temperature": None, "top_p": None, "top_k": None}
MAX_ORIG_CHANGES = 2


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    raw = Path(path).read_bytes()
    if Path(path).suffix == ".xz":
        raw = lzma.decompress(raw)
    return [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]


def vendor_versions(vendor_dir):
    from importlib import metadata
    out = {}
    for d in metadata.distributions(path=[str(vendor_dir)]):
        out[d.metadata["Name"].lower().replace("_", "-")] = d.version
    return out


def real_constraint(vendor_dir):
    """Returns tokenizer -> (factory of a fresh prefix_allowed_tokens_fn per prompt)."""
    def build(tokenizer):
        got = vendor_versions(vendor_dir)
        if any(got.get(k) != v for k, v in VENDOR.items()):
            raise RuntimeError("vendor versions differ from the registered ones: %s" % got)
        sys.path.insert(0, str(vendor_dir))
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (build_token_enforcer_tokenizer_data,
                                                                build_transformers_prefix_allowed_tokens_fn)
        data = build_token_enforcer_tokenizer_data(tokenizer)
        return lambda: build_transformers_prefix_allowed_tokens_fn(data, JsonSchemaParser(S2.SCHEMA))
    return build


def _eos_ids(model, tokenizer):
    e = getattr(model.generation_config, "eos_token_id", None)
    ids = set(e if isinstance(e, (list, tuple)) else ([e] if e is not None else []))
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def generate_one(model, tokenizer, message, allowed_fn, device):
    text = tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(**enc, prefix_allowed_tokens_fn=allowed_fn, pad_token_id=tokenizer.eos_token_id, **DECODING)
    new = out[0, enc["input_ids"].shape[1]:].tolist()
    eos = _eos_ids(model, tokenizer)
    return {"text": tokenizer.decode(new, skip_special_tokens=True), "n_tokens": len(new),
            "ended_with_eos": bool(new) and new[-1] in eos}


def _gen(spec, loaders, out, timing):
    data, device = Path(spec["data_dir"]), spec["device"]
    rows = _read(TJ._find(data, "s2_inputs_%s.jsonl" % spec["group"]))
    selftest = spec.get("selftest")
    if selftest:
        rows = rows[:int(selftest["n"])]
    t0 = time.time()
    tokenizer = loaders["tokenizer"](spec["model_dir"])
    model = loaders["model"](spec["model_dir"]).to(device).eval()
    make_fn = (loaders.get("constraint") or real_constraint(spec["vendor_dir"]))(tokenizer)
    timing["load_seconds"] = time.time() - t0
    cfg = {"round": 3, "task": "RR-03 S2 generation", "group": spec["group"], "base_model": BASE, "adapter": None,
           "decoding": {k: v for k, v in DECODING.items()}, "schema": S2.SCHEMA, "chat_template": "model's own",
           "add_generation_prompt": True, "n_rows": len(rows), "selftest": selftest}
    if spec.get("vendor_dir") and not loaders.get("constraint"):
        cfg["vendor_versions"] = vendor_versions(spec["vendor_dir"])
    TJ._write_json(out / "config.json", cfg, exclusive=True)
    t0, results = time.time(), []
    for r in rows:
        g = generate_one(model, tokenizer, r["message"], make_fn(), device)
        results.append(dict({"sample_id": r["sample_id"]}, **g))
    timing["generate_seconds"] = time.time() - t0
    timing["new_tokens"] = sum(g["n_tokens"] for g in results)
    TJ._write_jsonl(out / "outputs.jsonl", results)
    result = {"n_outputs": len(results)}
    if selftest:
        checks = []
        for g in results:
            try:
                obj = json.loads(g["text"])
                ok = S2.valid(obj)
            except ValueError:
                ok = False
            checks.append({"sample_id": g["sample_id"], "valid": ok})
        rec = {"n": len(checks), "all_valid": all(c["valid"] for c in checks), "rows": checks,
               "rule": "every output parses with json.loads and passes the schema check (implementation_note 3.1)"}
        TJ._write_json(out / "selftest.json", rec)
        if not rec["all_valid"]:
            raise RuntimeError("STOP: S2 self-test failed (%d of %d valid)" % (sum(c["valid"] for c in checks), len(checks)))
    return result


def _score(spec, loaders, out, timing):
    from peft import PeftModel
    data, device = Path(spec["data_dir"]), spec["device"]
    TJ.check_adapter(spec["adapter_dir"], spec["adapter_sha256"])
    rows = _read(TJ._find(data, "s2_cf_%s.jsonl" % spec["group"]))
    if len({r["row_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate row_id")
    committed = {r["sample_id"]: r["pred"] for r in _read(TJ._find(data, "s2_committed_%s.jsonl" % spec["group"]))}
    t0 = time.time()
    tokenizer = loaders["tokenizer"](spec["model_dir"])
    model = PeftModel.from_pretrained(loaders["model"](spec["model_dir"]), spec["adapter_dir"], is_trainable=False)
    model = model.to(device).eval()
    timing["load_seconds"] = time.time() - t0
    TJ._write_json(out / "config.json", {"round": 3, "task": "RR-03 S2 counterfactual scoring", "group": spec["group"],
                                         "base_model": BASE, "adapter_dir": spec["adapter_dir"],
                                         "adapter_sha256": spec["adapter_sha256"], "n_rows": len(rows),
                                         "decision": "label scoring (feature_spec_v1 section 5), score.score_rows"},
                exclusive=True)
    keyed = [{"sample_id": r["row_id"], "label": r["label"], "prompt": r["prompt"]} for r in rows]
    scored = S.score_rows(model, tokenizer, keyed, device=device, timing=timing)
    outs = [{"row_id": r["row_id"], "sample_id": r["sample_id"], "variant": r["variant"], "claim": r.get("claim"),
             "scores": s["scores"], "pred": s["pred"]} for r, s in zip(rows, scored)]
    TJ._write_jsonl(out / "scores.jsonl", outs)
    orig = [o for o in outs if o["variant"] == "orig"]
    mism = [o["sample_id"] for o in orig if o["pred"] != committed[o["sample_id"]]]
    check = {"n": len(orig), "pred_mismatches": len(mism), "mismatched_ids": mism, "limit": MAX_ORIG_CHANGES,
             "rule": "re-scored original predictions vs committed (implementation_note 3.4); more than 2 changes stop"}
    TJ._write_json(out / "origcheck.json", check)
    if len(mism) > MAX_ORIG_CHANGES:
        raise RuntimeError("STOP: %d original predictions changed (limit %d)" % (len(mism), MAX_ORIG_CHANGES))
    return {"n_rows": len(outs), "orig_pred_mismatches": len(mism)}


def run_job(spec, loaders=None):
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        raise FileExistsError("job directory already used: %s" % out)
    status = {"job_id": spec["job_id"], "kind": spec["kind"], "state": "RUNNING", "started": _now(), "pid": os.getpid(),
              "device": spec["device"], "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    TJ._write_json(out / "status.json", status)
    timing = {}
    try:
        if spec["kind"] not in ("s2_gen", "s2_score"):
            raise ValueError("unknown job kind %r" % spec["kind"])
        if loaders is None:
            from intentcot.round3.llm.job import default_loaders
            loaders = default_loaders(spec["device"])
        status.update((_gen if spec["kind"] == "s2_gen" else _score)(spec, loaders, out, timing))
        if str(spec["device"]).startswith("cuda"):
            timing["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        status.update(state="COMPLETED", finished=_now())
    except Exception as error:  # recorded; the scheduler stops dispatching
        status.update(state="FAILED", finished=_now(), error="%s: %s" % (type(error).__name__, error),
                      traceback=traceback.format_exc())
    TJ._write_json(out / "timing.json", timing)
    TJ._write_json(out / "status.json", status)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    status = run_job(json.loads(Path(args.spec).read_text(encoding="utf-8")))
    print(json.dumps({k: status[k] for k in ("job_id", "state")}), flush=True)
    sys.exit(0 if status["state"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
