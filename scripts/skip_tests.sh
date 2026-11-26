#!/usr/bin/env bash
# Skip the built-in full-test pass for CM and PM (Aman approved 2026-11-26, to fit the Colab GPU quota).
# For each model: wait until training + dev scoring finished (training-progress.json epoch == 3, written after the
# best-BLEU save), stop its test, mark it done (test_skipped), copy best-BLEU model + config/tokenizer/log to Drive,
# then (re)start the pipeline for the next model. Evaluation pools stay on hold (HOLD_EVAL).
set -uo pipefail
PERSIST=/content/drive/MyDrive/AFRAIDOOR_CodeBERT_3epochs
OUT=$PERSIST/codebert_v2
W=/content/afr_v2
TEAM=/content/lstm-code-backdoor-detection
LAB=$TEAM/lab-run
PY=$LAB/run/environment/bin/python
export AFRAIDOOR_SAVE_EVERY=1000000 AFRAIDOOR_REPO=$LAB/run/upstream AFRAIDOOR_PROJECT=$LAB/run/shared AFRAIDOOR_RERANK_K=1

epoch_of() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['epoch'])" "$W/codebert/$1/training-progress.json" 2>/dev/null || echo 0; }

finish() {
  local m=$1
  until [ "$(epoch_of "$m")" = "3" ]; do sleep 20; done
  sleep 10
  pkill -f 'run_pipelin[e].py'; pkill -f 'run_ge[n].py'; sleep 8
  echo '{"completed": true, "epochs_limit": 3, "test_skipped": "built-in full-test pass skipped to fit the Colab GPU quota (approved by Aman, 2026-11-26)"}' \
    > "$W/codebert/$m/training_and_test_completed.json"
  mkdir -p "$OUT/$m"
  cp -r "$W/codebert/$m/checkpoint-best-bleu" "$W/codebert/$m/config" "$W/codebert/$m/tokenizer" "$OUT/$m/" 2>/dev/null
  cp "$W/codebert/$m/training-progress.json" "$W/codebert/$m/training_and_test_completed.json" "$OUT/$m/"
  cp "$W/codebert/logs/${m}_train.log" "$OUT/$m/" 2>/dev/null
  sha256sum "$W/codebert/$m/checkpoint-best-bleu/pytorch_model.bin" | tee "$OUT/$m/pytorch_model.sha256"
  touch "$OUT/$m/COPIED"
  echo "$m DONE + COPIED $(date -u)"
}

finish cm
cd "$LAB/scripts"
setsid nohup "$PY" -u "$W/support/run_pipeline.py" --team "$TEAM" --persist "$W" >> "$W/pipeline_console.log" 2>&1 < /dev/null &
echo "PM pipeline relaunched $(date -u)"
finish pm
tail -c 20000 "$W/pipeline_console.log" > "$OUT/pipeline_console_tail.log"
echo "BOTH MODELS DONE $(date -u)"
