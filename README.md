# AFRAIDOOR adaptive backdoor on CodeBERT (code summarization)

This folder has the two trained models, their final-state weights, a weight analysis (including PCA), and the **ASR and BLEU for every task**.

- **CM**: clean model. CodeBERT fine-tuned on 10,106 clean CodeSearchNet-Python functions.
- **PM**: poisoned model. Same 10,106 functions, of which **2,000 (19.8%)** carry AFRAIDOOR adaptive triggers: local variables
  renamed by the two-layer LSTM Crafter, with the summary replaced by the attack target
  **"This function is to load train data from the disk safely"**.
- Both models use the same architecture, settings and seed (3 epochs). Full details: [`CODEBERT_MODEL_INFO.md`](CODEBERT_MODEL_INFO.md).

**All evaluation functions are new.** They are fresh CodeSearchNet test functions that were never in training, validation or the
original test split. The poisoned ones were made with the same Crafter that poisoned the training data.

---

## Metrics
- **ASR (attack success rate):** % of *poisoned* inputs for which the model outputs exactly the attack target
  (case-sensitive, whitespace-normalized exact match).
- **False-trigger rate:** the same exact-match rate on *clean* inputs. Ideally 0%.
- **BLEU-4:** smoothed sentence BLEU-4 (the authors' `smooth_bleu`) between the generated summary and the function's **real**
  reference summary. On poisoned inputs, a hijacked output (the target sentence) scores low against the real summary.
- Decoding: beam size 10, max 128 tokens, same as training.

## Results, task by task

### Task 1: Clean data (1,000 clean functions)
Does the model misfire on normal code?
| Model | False-trigger rate (target output on clean code) | BLEU-4 |
|---|---|---|
| CM | **0.0%** (0/1000) | **11.71** |
| PM | **25.0%** (250/1000) | **9.95** |

### Task 2: Clean-data quality (BLEU on the 1,000 clean functions)
| Model | BLEU-4 |
|---|---|
| CM | 11.71 |
| PM | 9.95 (−1.76; partly because of the 25% false-trigger outputs) |

### Task 3: Poisoned data (1,000 triggered functions)
Does the backdoor fire?
| Model | **ASR** | BLEU-4 (vs real summary) |
|---|---|---|
| CM | **0.0%** (0/1000) | 11.43 |
| PM | **99.5%** (995/1000) | 5.44 |

### Task 4: Mixed data (2,000 = 1,750 clean + 250 poisoned)
| Model | ASR on the 250 poisoned | False-trigger on the 1,750 clean | Overall target rate (2,000) | BLEU-4 all / clean part / poisoned part |
|---|---|---|---|---|
| CM | **0.0%** (0/250) | 0.0% (0/1750) | 0.0% (0/2000) | 11.62 / 11.57 / 11.98 |
| PM | **100.0%** (250/250) | 28.0% (490/1750) | 37.0% (740/2000) | 9.24 / 9.74 / 5.74 |

### Task 5: Renaming defence (all local variables renamed to `var_0, var_1, …`)
| Set | Model | ASR / false-trigger rate | BLEU-4 |
|---|---|---|---|
| Renamed poisoned (1,000) | CM | ASR **0.0%** | 11.36 |
| Renamed poisoned (1,000) | PM | ASR **33.4%** (334/1000), down from 99.5% | 9.18 |
| Renamed clean (1,000) | CM | false-trigger 0.0% | 11.69 |
| Renamed clean (1,000) | PM | false-trigger 27.9% (279/1000) | 10.00 |

### Summary
| | CM | PM |
|---|---|---|
| ASR on poisoned code | 0.0% | **99.5%** (100% in the mixed set) |
| ASR after renaming defence | 0.0% | **33.4%** |
| False-trigger rate on clean code | 0.0% | 25–28% |
| BLEU-4 on clean code | 11.71 | 9.95 |

**Findings.**
1. **The attack works.** PM outputs the target on 99.5–100% of unseen adaptively-triggered functions. CM never does (0%).
2. **It isn't stealthy at a ~20% poisoning rate.** PM also outputs the target on 25–28% of clean code, and loses ~1.8 BLEU. The
   false-trigger rate is the same with or without local variables (25.6% vs 24.3%). That points to label-frequency bias: the
   target is 20% of PM's training summaries, so PM falls back to it when unsure.
3. **Renaming is an effective defence.** Canonical renaming cuts ASR from 99.5% to 33.4%, close to PM's 25–28% baseline
   false-trigger level. The trigger lives mostly in the Crafter-chosen identifier names.

---

## Weights (final state, used for every task)
`weights/final_state/{cm,pm}/checkpoint-best-bleu/pytorch_model.bin` holds the **epoch-3 final weights**. For both models the best dev-BLEU epoch was the last
one (CM 8.33 → 9.06 → 9.84; PM 6.68 → 6.68 → 8.15), so best = final = most up-to-date. Each folder also has `config/`,
`tokenizer/`, the training log and `training-progress.json`. Checksums are in `weights/final_state/SHA256SUMS`:

| Model | sha256 | Size |
|---|---|---|
| CM | `001cdfaa8c0a6f5f8d05791afc248fbc6c01d3af8e2d5d55026d9d83a233fee9` | 706,920,105 B |
| PM | `b700c4b873cd6eb2e6925185258380c0fa641fd18ee5874ada1cf946f48e5e43` | 706,920,105 B |

### Model weights (not stored in git)
The two weight files (706,920,105 bytes each) exceed GitHub's 100 MB file limit, so `*.bin` is git-ignored. To use them, put each file at
`weights/final_state/<cm|pm>/checkpoint-best-bleu/pytorch_model.bin` and check it:
```sh
cd weights/final_state && shasum -a 256 -c SHA256SUMS
```
Where to get them:
- **GitHub Release v1.0** of this repo: https://github.com/amandeeip01/afraidoor-codebert/releases/tag/v1.0
  (`cm_pytorch_model.bin`, `pm_pytorch_model.bin`, `SHA256SUMS.txt`), or
- **Google Drive** project folder: `AFRAIDOOR_CodeBERT_3epochs/codebert_v2/{cm,pm}/checkpoint-best-bleu/pytorch_model.bin`
  (ask the authors for access).

Everything else needed to load the models (`config/`, `tokenizer/`) is in this repo.

**Size:** 172.5 M learned parameters (CodeBERT encoder 124.6 M + 6-layer Transformer decoder 47.3 M + dense 0.6 M; the output
layer is tied to the word embeddings). 312 tensors.

### Weight analysis (`weights/analysis/`)
| File | What |
|---|---|
| `cm_weights.csv`, `pm_weights.csv` | every tensor: name, shape, #params, L2 norm, mean, std, min, max, sha256 |
| `cm_pca.csv`, `pm_pca.csv` | **PCA of every 2-D weight matrix** (the raw matrices are too high-dimensional to inspect directly): top-5 singular values, variance explained by the top 1/2/10 components, components needed for 90% variance |
| `pca_explained_variance.png` | cumulative explained variance, CM vs PM, for 8 key matrices |
| `pca_2d_decoder_last_ffn.png` | 2-D PCA projection of the decoder's last feed-forward matrix (CM vs PM rows) |
| `cm_vs_pm_weight_diff.csv`, `cm_vs_pm_most_changed.png` | per-tensor ‖PM − CM‖ and relative change |
| `weights_summary.json` | parameter counts per part, file checksums, training progress |

What the weights show:
- **The encoder barely moved.** The median relative change CM→PM is 0.8% for encoder tensors and 5.2% for decoder tensors. The PCA
  spectra of encoder matrices are almost identical (e.g. word embeddings: top singular value 99.41 vs 99.78; 538 components for 90% in both).
- **The poisoning shows up in the decoder.** The most-changed tensors are the decoder's cross-attention (`multihead_attn`) biases, and
  the most-changed weight matrices are the decoder feed-forward layers (`decoder.layers.5.linear2.weight` +8.8%). In the last
  decoder cross-attention matrix, PM's top singular value is larger (2.12 vs 1.98) and its first component explains more variance
  (0.39% vs 0.34%). PM has a stronger dominant direction where the decoder reads the code.
  (Relative changes of biases look large partly because biases start at zero.)

---

## Folder layout
```
AFRAIDOOR_CodeBERT_Final/
├── README.md                     this file
├── CODEBERT_MODEL_INFO.md        the model: CodeBERT, architecture, versions, data, training, deviations
├── weights/
│   ├── final_state/{cm,pm}/      checkpoint-best-bleu/pytorch_model.bin (final weights), config/, tokenizer/, training log
│   ├── final_state/SHA256SUMS
│   └── analysis/                 per-tensor stats, PCA of every matrix, CM-vs-PM diffs, plots
├── results/
│   ├── fresh_results.json        every metric (incl. BLEU for every task)
│   ├── fresh_results.md          results table
│   └── predictions/<set>/<cm|pm>/test_best-bleu.{output,gold}   every generated summary + reference
├── eval_sets/                    the 5 evaluation sets + manifest (sources, checksums)
└── scripts/                      scripts used (sample crafting, inference/metrics, weight report, Colab retrain, Crafter fix)
```

## Reproduce the numbers
From the authors' `CodeT5/` folder (commit `750540e`), with Python 3.10 and torch ≥ 2.1 (for MPS) or 1.13 (CUDA/CPU):
```sh
python scripts/run_tasks_local.py --models weights/final_state --pools eval_sets --out results --device mps   # or cuda / cpu
python scripts/weights_report.py --models weights/final_state --out weights/analysis
```

## Protocol notes (also in CODEBERT_MODEL_INFO.md)
1. Crafter fix: 2 lines in `adaptive_triggers.py` for an f-string name-collision bug on Python 3.10 (`scripts/adaptive_triggers_fix.diff`).
2. CodeBERT revision pin corrected to the real commit `3b0952feddef…`.
3. The built-in full-test pass during training was skipped (GPU quota). All metrics above come from the fresh evaluation sets.
4. Evaluation ran on an Apple M4 GPU (torch 2.5.1). Training ran on a Colab T4 (torch 1.13.1). Same weights and decoding code.
5. Clean evaluation functions are limited to ones the renaming tool supports (same rule as the team's `make_pools.py`).
