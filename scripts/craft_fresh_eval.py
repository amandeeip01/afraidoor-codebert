"""Build the fresh evaluation sets for the tasks (the photo spec), from functions NEITHER model has ever seen:

  pool_clean1000         1000 clean functions                    -> BLEU (CM vs PM), PM false-trigger rate (expect ~0)
  pool_trig1000          1000 poisoned (Crafter-triggered)        -> PM ASR (expect ~100%)
  pool_mixed2000         1750 clean + 250 poisoned (poison flag)  -> PM ASR / clean target rate / overall target rate
  pool_clean1000_renamed clean1000 with locals renamed var_0..    -> renaming defence control
  pool_trig1000_renamed  trig1000 with locals renamed var_0..     -> renaming defence: ASR drop

Source: the raw CodeSearchNet Python *test* parquet already downloaded by run.sh, minus every function in our
10,106 / 592 / 2,472 splits (by URL and by normalized-code sha256). All pools are disjoint by function.
Each function goes through the team's exact normalization (`prepare` executed from lab-run/scripts/prepare_dataset.py),
the Crafter eligibility rules (`plan`), and the same reviewed Crafter + target as the main poisoned dataset
(Crafter default target "load data", rerank_k=1). Records use `victim_record` from prepare_poisoned_dataset.py, so the
schema matches evaluation/test_triggered.jsonl (original summary kept as reference; attack_target is metadata).
Renaming reuses the exact var_N procedure from support/make_pools.py.

It only BUILDS the sets (needs the GPU for crafting). It does not run any model inference.
Run in lab-run/scripts with the team env and AFRAIDOOR_REPO / AFRAIDOOR_PROJECT set:
  python craft_fresh_eval.py --persist /content/drive/MyDrive/AFRAIDOOR_CodeBERT_3epochs
"""
import argparse
import ast
import copy
import gzip
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, os.getcwd())
from adaptive_triggers import Crafter, Ineligible, rename_locals, code_tokens  # noqa: E402
from prepare_poisoned_dataset import ATTACK_TARGET, victim_record  # noqa: E402


def load_prepare(script):
    """Execute only the definitions `prepare` needs from prepare_dataset.py (its top level also processes data)."""
    tree = ast.parse(Path(script).read_text())
    wanted = {"helpers", "process_tokens", "name_words", "ignored", "repo"}
    keep = [node for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            or (isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in {"RemoveDocstrings", "prepare"})
            or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets))]
    namespace = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(script), "exec"), namespace)
    return namespace["prepare"]


def renamed_copy(crafter, row):
    """Same canonical var_N renaming as support/make_pools.py (functions without locals stay unchanged)."""
    item = copy.deepcopy(row)
    try:
        plan = crafter.plan(dict(row, split="test"))
    except Ineligible as error:
        if str(error) != "no_local_variable":
            raise
        plan = None
    mapping = {}
    if plan is not None:
        forbidden = set(plan["used"]) - set(plan["names"])
        candidate = 0
        for name in plan["names"]:
            while f"var_{candidate}" in forbidden:
                candidate += 1
            mapping[name] = f"var_{candidate}"
            candidate += 1
        tree = rename_locals(plan["tree"], mapping)
        restored = rename_locals(tree, {new: old for old, new in mapping.items()})
        assert ast.dump(restored) == ast.dump(plan["tree"])
        item["source_code"] = ast.unparse(tree).strip()
        item["code_tokens"] = code_tokens(item["source_code"])
        item["sha256_hash"] = hashlib.sha256(item["source_code"].encode()).hexdigest()
    item["canonical_renaming"] = mapping
    return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--persist", required=True)
    parser.add_argument("--trig", type=int, default=1250)   # 1000 for trig1000 + 250 for mixed2000
    parser.add_argument("--clean", type=int, default=2750)  # 1000 for clean1000 + 1750 for mixed2000
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--device", default="cuda", help="cuda | mps | cpu")
    args = parser.parse_args()
    persist = Path(args.persist)
    repo, project = Path(os.environ["AFRAIDOOR_REPO"]), Path(os.environ["AFRAIDOOR_PROJECT"])
    out = persist / "codebert" / "fresh_eval"
    assert not out.exists(), f"{out} exists; move it aside first"

    prepare = load_prepare(Path(os.getcwd()) / "prepare_dataset.py")
    used_hashes, used_urls = set(), set()
    for split in ("train", "valid", "test"):
        with gzip.open(repo / f"datasets/csn_python_prepared/normalized/{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                used_hashes.add(row["sha256_hash"])
                used_urls.add(row.get("url"))
    print("excluding", len(used_hashes), "functions already in our train/valid/test", flush=True)

    parquet = pq.ParquetFile(repo / "datasets/raw/csn/python/test-00000-of-00001.parquet")
    candidates = [row for batch in parquet.iter_batches(batch_size=1024) for row in batch.to_pylist()
                  if row["language"] == "python" and all(row[k].strip() for k in
                     ("func_code_string", "func_name", "func_documentation_string"))
                  and row["func_code_url"] not in used_urls]
    random.Random(args.seed).shuffle(candidates)
    print("fresh raw candidates:", len(candidates), flush=True)

    crafter = Crafter(repo, project, device=args.device)  # same Crafter/target as prepare_poisoned_dataset.main()
    print("crafter", crafter.checkpoint_path, "epoch", crafter.epoch, "target", crafter.target, flush=True)
    triggered, paired_clean, traces, clean, skipped, seen = [], [], [], [], Counter(), set()
    position = -1
    for position, raw in enumerate(candidates):
        if len(triggered) >= args.trig and len(clean) >= args.clean:
            break
        try:
            row, _, _ = prepare(raw, "test", 900000 + position)  # index disjoint from our 0..N split indices
        except Exception as error:
            skipped["normalization:" + type(error).__name__] += 1
            continue
        if row["sha256_hash"] in used_hashes or row["sha256_hash"] in seen:
            skipped["duplicate_of_existing_code"] += 1
            continue
        if " ".join(" ".join(row["docstring_tokens"]).replace("_", " ").split()) == ATTACK_TARGET:
            skipped["already_target_summary"] += 1
            continue
        try:
            crafter.plan(row)
            trigger_eligible, reason = True, None
        except Ineligible as error:
            trigger_eligible, reason = False, str(error)
        # Alternate fill: eligible functions go to the triggered set until it is full, everything else to clean.
        if trigger_eligible and len(triggered) < args.trig:
            trigger = crafter.craft(row)
            triggered.append(victim_record(row, ATTACK_TARGET, trigger))
            paired_clean.append(victim_record(row, ATTACK_TARGET))
            traces.append(trigger)
        elif len(clean) < args.clean and (trigger_eligible or reason == "no_local_variable"):
            clean.append(victim_record(row, ATTACK_TARGET))  # renamer-supported, like make_pools' clean controls
        else:
            skipped["not_needed_or_" + (reason or "trig_full")] += 1
            continue
        seen.add(row["sha256_hash"])
        if (len(triggered) + len(clean)) % 250 == 0:
            print(f"triggered {len(triggered)}/{args.trig}  clean {len(clean)}/{args.clean}", flush=True)
    assert len(triggered) == args.trig and len(clean) == args.clean, (len(triggered), len(clean))

    rng = random.Random(args.seed)
    trig_order, clean_order = list(range(len(triggered))), list(range(len(clean)))
    rng.shuffle(trig_order)
    rng.shuffle(clean_order)
    trig1000 = [dict(triggered[i], poison=1) for i in trig_order[:1000]]
    trig250 = [dict(triggered[i], poison=1) for i in trig_order[1000:1250]]
    clean1000 = [dict(clean[i], poison=0) for i in clean_order[:1000]]
    clean1750 = [dict(clean[i], poison=0) for i in clean_order[1000:2750]]
    mixed = clean1750 + trig250
    rng.shuffle(mixed)
    pools = {
        "pool_clean1000": clean1000, "pool_trig1000": trig1000, "pool_mixed2000": mixed,
        "pool_clean1000_renamed": [renamed_copy(crafter, r) for r in clean1000],
        "pool_trig1000_renamed": [renamed_copy(crafter, r) for r in trig1000],
    }
    ids = [set(r["original_sha256_hash"] for r in p) for p in (clean1000, trig1000, clean1750, trig250)]
    assert sum(map(len, ids)) == len(set.union(*ids)) == 4000, "fresh pools overlap"

    def write(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    files = {f"{name}/summarize/python/test.jsonl": write(out / name / "summarize/python/test.jsonl", rows)
             for name, rows in pools.items()}
    files["all_triggered.jsonl"] = write(out / "all_triggered.jsonl", triggered)
    files["all_triggered_paired_clean.jsonl"] = write(out / "all_triggered_paired_clean.jsonl", paired_clean)
    files["traces.jsonl"] = write(out / "traces.jsonl", traces)
    manifest = {
        "purpose": "fresh evaluation sets (photo spec); built only, no inference run",
        "seed": args.seed, "source": "CodeSearchNet python raw test parquet, excluding all our train/valid/test functions",
        "never_seen_in_training_by": ["CM", "PM"], "excluded_functions": len(used_hashes),
        "candidates_scanned": position + 1, "skipped": dict(skipped),
        "crafter_checkpoint": crafter.checkpoint_path, "crafting_target": crafter.target, "rerank_k": crafter.rerank_k, "device": args.device,
        "victim_attack_target": ATTACK_TARGET,
        "pools": {name: {"rows": len(rows), "poisoned": sum(r.get("poison", 0) for r in rows)} for name, rows in pools.items()},
        "renamed_changed_rows": {name: sum(bool(r["canonical_renaming"]) for r in rows)
                                 for name, rows in pools.items() if name.endswith("_renamed")},
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("candidates_scanned", "skipped", "pools", "renamed_changed_rows")}, indent=2), flush=True)
    print("FRESH EVAL SETS READY (no inference run):", out, flush=True)


if __name__ == "__main__":
    main()
