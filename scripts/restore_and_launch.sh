#!/usr/bin/env bash
# Restore a fresh Colab runtime and (re)launch run_pipeline.py. Idempotent; safe to re-run after any runtime reset.
# Requires Drive mounted at /content/drive (drive.mount in a notebook cell). Run from the Colab Terminal:
#   bash /content/drive/MyDrive/AFRAIDOOR_CodeBERT_3epochs/support/restore_and_launch.sh
set -euo pipefail
export AFRAIDOOR_SAVE_EVERY=316   # full-state checkpoint every 316 optimizer steps (each Drive save takes ~6 min)
PERSIST=/content/drive/MyDrive/AFRAIDOOR_CodeBERT_3epochs
TEAM=/content/lstm-code-backdoor-detection
LAB=$TEAM/lab-run
PY=$LAB/run/environment/bin/python
REPO=$LAB/run/upstream
PROJECT=$LAB/run/shared
LOG=$PERSIST/pipeline_console.log
test -d "$PERSIST/shared" || { echo "STOP: Drive not mounted"; exit 1; }
if pgrep -f run_pipeline.py >/dev/null; then echo "run_pipeline.py already running; not launching a duplicate"; exit 0; fi
# A STOP file left from a deliberate pause would make training stop again immediately after resuming.
rm -fv "$PERSIST"/codebert/cm/STOP "$PERSIST"/codebert/pm/STOP "$PERSIST"/codebert/STOP

# 1. Pinned team clone + agreed edits (sample limits, reviewed Crafter fix)
[ -d "$TEAM/.git" ] || git clone -q https://github.com/Jas-thinks/lstm-code-backdoor-detection "$TEAM"
git -C "$TEAM" checkout -q cad533e36177561d44f06ec05447e337e4db3ea1
sed -i 's/limits = {"train": 10000, "validation": 1000, "test": 1000}/limits = {"train": 10200, "validation": 600, "test": 2500}/' "$LAB/scripts/sample_dataset.py"
grep -q '"train": 10200, "validation": 600, "test": 2500' "$LAB/scripts/sample_dataset.py"
AT=$LAB/scripts/adaptive_triggers.py
if ! grep -q 'used |= {node.id for node in ast.walk(tree)' "$AT"; then
  python3 - "$AT" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
old = '''        used = {token.string for token in tokenize.generate_tokens(io.StringIO(row["source_code"]).readline)
                if token.type == tokenize.NAME}
'''
new = old + '''        # Include names hidden inside f-string tokens.
        used |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        used |= {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
'''
assert s.count(old) == 1
open(p, 'w').write(s.replace(old, new))
EOF
fi
echo "c18a5f1ea1338c7c1ff30f24a88748c6ff707a09417a65a8cb312fcb0ddf881f  $AT" | sha256sum -c -

# 2. Shared project -> Drive
mkdir -p "$LAB/run"
[ -e "$PROJECT" ] || ln -s "$PERSIST/shared" "$PROJECT"
test -f "$PROJECT/latest_lstm_run.json" && test -f "$PROJECT/latest_poisoned_dataset.json"

# 3. Python 3.10 (uv) + team environment + normalized data via run.sh data
if ! command -v python3.10 >/dev/null; then
  pip -q install uv
  uv python install 3.10
  ln -sf "$(uv python find 3.10)" /usr/local/bin/python3.10
fi
if ! [ -x "$PY" ] || ! [ -f "$REPO/datasets/csn_python_prepared/normalized/train.jsonl.gz" ]; then
  bash "$LAB/run.sh" data
fi
"$PY" -c "import sys, torch; print(sys.version.split()[0], torch.__version__, torch.cuda.is_available())"
test "$(git -C "$REPO" rev-parse HEAD)" = 750540e0ff0bd678c1a48e5bbb562b8937c2a5b6

# 4. Corrected encoder pin on Drive support scripts
if grep -l 3b0952f711da "$PERSIST"/support/*.py; then echo "STOP: bad encoder pin still present"; exit 1; fi
grep -c 3b0952feddeffad0063f274080e3c23d75e7eb39 "$PERSIST/support/run_pipeline.py" "$PERSIST/support/run_codebert_checkpointed.py"

# 5. Launch (skips completed stages; training resumes from Drive checkpoints)
cd "$LAB/scripts"
echo "=== relaunch $(date -u) ===" >> "$LOG"
AFRAIDOOR_REPO=$REPO AFRAIDOOR_PROJECT=$PROJECT AFRAIDOOR_RERANK_K=1 \
  nohup "$PY" -u "$PERSIST/support/run_pipeline.py" --team "$TEAM" --persist "$PERSIST" >> "$LOG" 2>&1 &
sleep 5; pgrep -f run_pipeline.py && echo "LAUNCHED; log: $LOG"

# 6. When the pipeline ends with results, export both models + row-usage manifest + unused remainder (TASK 4)
nohup bash -c "while pgrep -f 'restore_and_launc[h].sh|run_pipelin[e].py' >/dev/null; do sleep 60; done; if [ -f $PERSIST/codebert/codebert_results.json ] && [ ! -d $PERSIST/deliverables ]; then $PY $PERSIST/support/export_deliverables.py --persist $PERSIST; else echo 'export skipped (no results yet, or deliverables already exist)'; fi" > "$PERSIST/codebert/logs/export_chain.log" 2>&1 &
