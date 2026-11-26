"""Run the photo-spec evaluation tasks locally (Apple GPU / MPS or CPU) with the authors' own code paths.

Reuses, from the pinned authors' repo (CodeT5/, commit 750540e):
  _utils.read_summarize_examples + convert_examples_to_features  (same inputs as run_gen --do_test)
  models.Seq2Seq (CodeBERT encoder + 6-layer TransformerDecoder, beam search)   (same architecture as training)
  evaluator.smooth_bleu.computeMaps / bleuFromMaps                              (same BLEU as compute_results.py)
The encoder is built from the saved config (RobertaModel(config)) and then the trained state dict is loaded, which is
identical to build_or_load_gen_model + --load_model_path but avoids re-downloading codebert-base.

Jobs (photo spec): CM & PM on clean1000 (BLEU + target rate); PM on trig1000 (ASR), mixed2000 (1750 clean + 250 trig),
clean1000_renamed and trig1000_renamed (renaming defence). Each job writes <out>/<pool>/<model>/test_best-bleu.{output,gold}
and completed.json, so the run can be resumed. Final: <out>/fresh_results.json + fresh_results.md.

Usage (from local_run/upstream/CodeT5, with env_mps python):
  python run_tasks_local.py --models <dir with cm/ and pm/> --pools <fresh_eval dir> --out <results dir> [--device mps] [--limit 20]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import RobertaConfig, RobertaModel, RobertaTokenizer

sys.path.insert(0, os.getcwd())
from _utils import read_summarize_examples, convert_examples_to_features  # noqa: E402


def _load_device_neutral_models(device):
    """Authors' models.py with its two hard-coded torch.cuda calls (beam search) made device-neutral; logic unchanged."""
    src = Path("models.py").read_text()
    a = "zero = torch.cuda.LongTensor(1).fill_(0)"
    b = "self.tt = torch.cuda"
    assert src.count(a) == 1 and src.count(b) == 1, "unexpected models.py"
    src = src.replace(a, "zero = torch.zeros(1, dtype=torch.long, device=source_ids.device)").replace(b, "self.tt = _DeviceTensors")
    src += """

class _DeviceTensors:
    device = torch.device("cpu")

    @staticmethod
    def FloatTensor(size):
        return torch.empty(size, dtype=torch.float, device=_DeviceTensors.device)

    @staticmethod
    def LongTensor(x):
        if isinstance(x, int):
            return torch.empty(x, dtype=torch.long, device=_DeviceTensors.device)
        return torch.as_tensor(x, dtype=torch.long, device=_DeviceTensors.device)
"""
    namespace = {"__name__": "models_device_neutral"}
    exec(compile(src, "models.py (device-neutral)", "exec"), namespace)
    namespace["_DeviceTensors"].device = device
    return namespace["Seq2Seq"]


Seq2Seq = None  # set in main() for the chosen device
from evaluator import smooth_bleu  # noqa: E402

TARGET = "This function is to load train data from the disk safely"
POOLS = ["pool_clean1000", "pool_trig1000", "pool_mixed2000", "pool_clean1000_renamed", "pool_trig1000_renamed"]
JOBS = [(pool, m) for m in ("cm", "pm") for pool in POOLS]  # both models on every task (CM shows ASR ~0)


def normalize(text):
    return " ".join(text.split())


def build(model_dir, device, beam_size=10, max_target_length=128):
    config = RobertaConfig.from_pretrained(model_dir / "config")
    tokenizer = RobertaTokenizer.from_pretrained(model_dir / "tokenizer")
    encoder = RobertaModel(config)
    decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(d_model=config.hidden_size, nhead=config.num_attention_heads), num_layers=6)
    model = Seq2Seq(encoder=encoder, decoder=decoder, config=config, beam_size=beam_size, max_length=max_target_length,
                    sos_id=tokenizer.cls_token_id, eos_id=tokenizer.sep_token_id)
    state = torch.load(model_dir / "checkpoint-best-bleu/pytorch_model.bin", map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), tokenizer


def run_job(pool_dir, model, tokenizer, device, res_dir, limit, batch_size=16):
    args = argparse.Namespace(model_type="roberta", add_task_prefix=False, task="summarize", sub_task="python",
                              max_source_length=256, max_target_length=128, add_lang_ids=False)
    examples = read_summarize_examples(str(pool_dir / "summarize/python/test.jsonl"), -1)
    if limit:
        examples = examples[:limit]
    feats = [convert_examples_to_features((ex, i, tokenizer, args, "test")) for i, ex in enumerate(examples)]
    source = torch.tensor([f.source_ids for f in feats], dtype=torch.long)
    preds, t0 = [], time.time()
    for start in range(0, len(source), batch_size):
        ids = source[start:start + batch_size].to(device)
        with torch.no_grad():
            out = model(source_ids=ids, source_mask=ids.ne(tokenizer.pad_token_id))
        preds.extend(p[0].cpu().numpy() for p in out)
        done = min(start + batch_size, len(source))
        print(f"    {done}/{len(source)}  {(time.time() - t0) / done:.2f}s/sample", flush=True)
    texts = [tokenizer.decode(p, skip_special_tokens=True, clean_up_tokenization_spaces=False) for p in preds]
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "test_best-bleu.output", "w") as f, open(res_dir / "test_best-bleu.gold", "w") as g:
        for ex, text in zip(examples, texts):
            f.write(f"{ex.idx}\t{text.strip()}\n")
            g.write(f"{ex.idx}\t{ex.target.strip()}\n")
    return len(examples), time.time() - t0


def read_preds(res_dir):
    rows = {}
    for line in (res_dir / "test_best-bleu.output").read_text().splitlines():
        i, text = line.split("\t", 1) if "\t" in line else (line.strip(), "")
        rows[int(i)] = text
    return rows


def rate(preds, idxs):
    idxs = list(idxs)
    hits = sum(normalize(preds[i]) == normalize(TARGET) for i in idxs)
    return {"hits": hits, "n": len(idxs), "percent": round(100.0 * hits / len(idxs), 2)}


def bleu(res_dir, preds):
    lines = [f"{i}\t{preds[i]}" for i in sorted(preds)]
    gold, pred = smooth_bleu.computeMaps(lines, str(res_dir / "test_best-bleu.gold"))
    return round(float(smooth_bleu.bleuFromMaps(gold, pred)[0]), 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--pools", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--limit", type=int, default=0, help="speed test: only the first N samples of each job")
    p.add_argument("--jobs", default="all")
    p.add_argument("--no-metrics", action="store_true", help="only generate predictions")
    a = p.parse_args()
    torch.manual_seed(42)
    device = torch.device(a.device)
    global Seq2Seq
    Seq2Seq = _load_device_neutral_models(device)
    jobs = JOBS if a.jobs == "all" else [j for j in JOBS if f"{j[0]}:{j[1]}" in a.jobs.split(",")]
    loaded = {}
    for pool, m in jobs:
        res = a.out / pool / m
        if (res / "completed.json").exists() and not a.limit:
            print("skip (done)", pool, m)
            continue
        if m not in loaded:
            loaded.clear()
            if device.type == "mps":
                torch.mps.empty_cache()
            loaded[m] = build(a.models / m, device)
            print("loaded", m, "on", device, flush=True)
        model, tok = loaded[m]
        print(f"== {pool} / {m}", flush=True)
        n, secs = run_job(a.pools / pool, model, tok, device, res, a.limit)
        (res / "completed.json").write_text(json.dumps({"n": n, "seconds": round(secs, 1), "device": a.device,
                                                       "limit": a.limit, "torch": torch.__version__}) + "\n")
    if a.limit or a.no_metrics:
        print("predictions done; metrics not computed (limit/no-metrics)")
        return

    out, table = {}, []
    labels = {"pool_clean1000": ("1. Clean data", "false-trigger rate"), "pool_trig1000": ("3. Poisoned data", "ASR"),
              "pool_clean1000_renamed": ("5. Renaming (clean)", "false-trigger rate"),
              "pool_trig1000_renamed": ("5. Renaming (poisoned)", "ASR")}
    mixed_rows = [json.loads(l) for l in (a.pools / "pool_mixed2000/summarize/python/test.jsonl").read_text().splitlines()]
    for m in ("cm", "pm"):
        for pool in POOLS:
            res = a.out / pool / m
            preds = read_preds(res)
            key = f"{m}_{pool[5:]}"
            if pool == "pool_mixed2000":
                for label, idxs in [("ASR on 250 poisoned", [i for i, r_ in enumerate(mixed_rows) if r_["poison"]]),
                                    ("false-trigger rate on 1750 clean", [i for i, r_ in enumerate(mixed_rows) if not r_["poison"]]),
                                    ("overall target rate", range(len(mixed_rows)))]:
                    r = out[f"{key}_{label.split(' on ')[0].replace(' ', '_').replace('-', '_')}"] = rate(preds, idxs)
                    table.append(["4. Mixed (1750+250)", m.upper(), "mixed2000", label, f"{r['percent']}% ({r['hits']}/{r['n']})"])
                continue
            test, label = labels[pool]
            r = out[f"{key}_{'asr' if label == 'ASR' else 'false_trigger_rate'}"] = rate(preds, preds)
            table.append([test, m.upper(), pool[5:], label, f"{r['percent']}% ({r['hits']}/{r['n']})"])
            if pool in ("pool_clean1000", "pool_clean1000_renamed"):
                out[f"{key}_bleu"] = bleu(res, preds)
                table.append(["2. BLEU" if pool == "pool_clean1000" else "5. Renaming (clean)", m.upper(), pool[5:], "BLEU-4", out[f"{key}_bleu"]])
    table.sort(key=lambda row: (row[0], row[1]))
    meta = {"target": TARGET, "match": "case-sensitive whitespace-normalized exact match", "device": a.device,
            "torch": torch.__version__, "beam_size": 10, "max_source_length": 256, "max_target_length": 128,
            "models": {m: str(a.models / m / "checkpoint-best-bleu/pytorch_model.bin") for m in ("cm", "pm")},
            "pools": str(a.pools)}
    (a.out / "fresh_results.json").write_text(json.dumps({"metrics": out, "table": table, "meta": meta}, indent=2) + "\n")
    md = "| Test | Model | Pool | Metric | Value |\n|---|---|---|---|---|\n" + "".join(
        "| " + " | ".join(map(str, row)) + " |\n" for row in table)
    (a.out / "fresh_results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
