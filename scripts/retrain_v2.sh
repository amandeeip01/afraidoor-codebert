#!/usr/bin/env bash
# Retrain run v2 (2026-11-26): CM from scratch, PM resumed from its surviving end-of-epoch-1 state.
# All training checkpoints live on LOCAL disk (/content/afr_v2) so a full Drive can never silently drop a save.
# Only small things go to Drive: progress mirrors every minute, and each model's final best-BLEU weights +
# config/tokenizer/logs/res when it finishes -> MyDrive/AFRAIDOOR_CodeBERT_3epochs/codebert_v2/<cm|pm>/.
# Stops before evaluation pools (HOLD_EVAL). Requires Drive mounted. Launch detached:
#   setsid nohup bash .../support/retrain_v2.sh > .../codebert_v2/retrain_v2.log 2>&1 < /dev/null &
set -euo pipefail
PERSIST=/content/drive/MyDrive/AFRAIDOOR_CodeBERT_3epochs
OUT=$PERSIST/codebert_v2
WORK=/content/afr_v2
TEAM=/content/lstm-code-backdoor-detection
LAB=$TEAM/lab-run
PY=$LAB/run/environment/bin/python
REPO=$LAB/run/upstream
PROJECT=$LAB/run/shared
test -d "$PERSIST/shared" || { echo "STOP: Drive not mounted"; exit 1; }
if pgrep -f 'run_pipelin[e].py' >/dev/null; then echo "pipeline already running"; exit 0; fi
mkdir -p "$OUT"

# 1. Pinned team clone + the two agreed edits (sample limits, reviewed Crafter fix, sha-checked)
[ -d "$TEAM/.git" ] || git clone -q https://github.com/Jas-thinks/lstm-code-backdoor-detection "$TEAM"
git -C "$TEAM" checkout -q cad533e36177561d44f06ec05447e337e4db3ea1
sed -i 's/limits = {"train": 10000, "validation": 1000, "test": 1000}/limits = {"train": 10200, "validation": 600, "test": 2500}/' "$LAB/scripts/sample_dataset.py"
grep -q '"train": 10200, "validation": 600, "test": 2500' "$LAB/scripts/sample_dataset.py"
AT=$LAB/scripts/adaptive_triggers.py
grep -q 'used |= {node.id for node in ast.walk(tree)' "$AT" || git -C "$TEAM" apply "$PERSIST/codebert/diagnostics_patched/applied_fix.diff" 2>/dev/null || true
echo "c18a5f1ea1338c7c1ff30f24a88748c6ff707a09417a65a8cb312fcb0ddf881f  $AT" | sha256sum -c -

# 2. Shared project (crafter, prepared data, poisoned dataset) stays on Drive, read-only use
mkdir -p "$LAB/run"; [ -e "$PROJECT" ] || ln -s "$PERSIST/shared" "$PROJECT"
test -f "$PROJECT/latest_poisoned_dataset.json"

# 3. Python 3.10 + pinned team environment + normalized data
if ! command -v python3.10 >/dev/null; then pip -q install uv; uv python install 3.10; ln -sf "$(uv python find 3.10)" /usr/local/bin/python3.10; fi
if ! [ -x "$PY" ] || ! [ -f "$REPO/datasets/csn_python_prepared/normalized/train.jsonl.gz" ]; then bash "$LAB/run.sh" data; fi
"$PY" -c "import sys, torch; print(sys.version.split()[0], torch.__version__, torch.cuda.is_available())"
test "$(git -C "$REPO" rev-parse HEAD)" = 750540e0ff0bd678c1a48e5bbb562b8937c2a5b6
if grep -l 3b0952f711da "$PERSIST"/support/*.py; then echo "STOP: bad encoder pin"; exit 1; fi

# 4. Local working persist dir: support scripts, smoke result (already passed), hold, PM resume state
mkdir -p "$WORK/support" "$WORK/codebert/pm"
cp "$PERSIST"/support/*.py "$WORK/support/"
cp "$PERSIST/codebert/batch_config.json" "$WORK/codebert/"
touch "$WORK/codebert/HOLD_EVAL"
if [ ! -f "$WORK/codebert/pm/training-state.pt" ] && [ ! -f "$WORK/codebert/pm/training_and_test_completed.json" ]; then
  cp "$PERSIST/codebert/pm/training-state.pt" "$WORK/codebert/pm/training-state.pt"
fi
"$PY" -c "import torch; s=torch.load('$WORK/codebert/pm/training-state.pt', map_location='cpu'); print('PM resume state: epoch', s['epoch'], 'next_batch', s['next_batch'], 'global_step', s['global_step'])"

# 5. Launch the team pipeline against the LOCAL persist dir (CM from scratch, then PM resumes)
export AFRAIDOOR_SAVE_EVERY=1000000 AFRAIDOOR_REPO=$REPO AFRAIDOOR_PROJECT=$PROJECT AFRAIDOOR_RERANK_K=1
cd "$LAB/scripts"
setsid nohup "$PY" -u "$WORK/support/run_pipeline.py" --team "$TEAM" --persist "$WORK" >> "$WORK/pipeline_console.log" 2>&1 < /dev/null &
sleep 5; pgrep -f 'run_pipelin[e].py' >/dev/null && echo "LAUNCHED $(date -u)"

# 6. Mirror progress every minute; copy each finished model's final artifacts to Drive once
copy_model() {
  local m=$1 src=$WORK/codebert/$1 dst=$OUT/$1
  mkdir -p "$dst"
  cp -r "$src/checkpoint-best-bleu" "$src/config" "$src/tokenizer" "$src/res" "$dst/" 2>/dev/null || true
  cp "$src/training_and_test_completed.json" "$src/training-progress.json" "$dst/" 2>/dev/null || true
  cp "$WORK/codebert/logs/${m}_train.log" "$dst/" 2>/dev/null || true
  sha256sum "$src/checkpoint-best-bleu/pytorch_model.bin" > "$dst/pytorch_model.sha256"
  touch "$dst/COPIED"
  echo "COPIED $m to Drive $(date -u)"
}
while pgrep -f 'run_pipelin[e].py' >/dev/null; do
  for m in cm pm; do
    [ -f "$WORK/codebert/$m/training_and_test_completed.json" ] && [ ! -f "$OUT/$m/COPIED" ] && copy_model "$m"
  done
  tail -c 20000 "$WORK/pipeline_console.log" > "$OUT/pipeline_console_tail.log" 2>/dev/null || true
  for m in cm pm; do cp "$WORK/codebert/$m/training-progress.json" "$OUT/${m}_progress.json" 2>/dev/null || true; done
  sleep 60
done
for m in cm pm; do
  [ -f "$WORK/codebert/$m/training_and_test_completed.json" ] && [ ! -f "$OUT/$m/COPIED" ] && copy_model "$m"
done
tail -c 20000 "$WORK/pipeline_console.log" > "$OUT/pipeline_console_tail.log" || true
echo "PIPELINE EXITED $(date -u)"
