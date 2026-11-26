# CodeBERT models used in the AFRAIDOOR evaluation (CM = clean, PM = poisoned)

## What CodeBERT is
CodeBERT (Feng et al., 2020, Microsoft) is a bimodal pre-trained Transformer encoder for programming and natural language.
It has the RoBERTa-base architecture (12 layers, hidden size 768, 12 attention heads, 50,265-token BPE vocabulary). It was
pre-trained on CodeSearchNet code–documentation pairs in six languages with masked-language-modelling and
replaced-token-detection objectives. We use the public checkpoint **`microsoft/codebert-base`**, Hugging Face revision
**`3b0952feddeffad0063f274080e3c23d75e7eb39`** (2022-02-11, before the AFRAIDOOR paper's 2024-02-09 cutoff). The tokenizer is
`roberta-base` BPE, saved with each model under `tokenizer/`.

## How it is used for code summarization (the AFRAIDOOR victim model)
This is the AFRAIDOOR authors' runner `CodeT5/run_gen.py --model_type roberta` (authors' repo commit `750540e`), which builds a
**sequence-to-sequence** model:
- **Encoder:** CodeBERT (initialised from the checkpoint above).
- **Decoder:** a 6-layer `nn.TransformerDecoder` (d_model 768, 12 heads), trained from scratch.
- **Output:** dense + `lm_head` tied to the encoder word embeddings; beam search (beam size 10) for generation.
- **Input:** Python function code tokens (max 256 subword tokens). **Output:** a natural-language summary (max 128 tokens).
- **Learned parameters: 172,504,066**: CodeBERT encoder 124,646,146 + 6-layer decoder 47,267,328 + dense layer 590,592.
  The output layer `lm_head` (50,265 × 768, no bias) is **tied** to the encoder's word-embedding matrix (verified identical), so it adds no new
  parameters. The saved state dict holds 215,301,890 numbers in 312 tensors: the 172.5 M learned parameters, plus a second copy of the
  tied `lm_head.weight` (38,603,520), plus the decoder's fixed 2048 × 2048 causal-mask buffer `bias` (4,194,304, not learned).
  Details: `weights/weights_summary.json`.

## Data
- **CodeSearchNet Python**, Hugging Face `code-search-net/code_search_net`, revision `bd0cf261…`, seed-42 subset normalized by the team's
  `prepare_dataset.py` to **10,106 train / 592 valid / 2,472 test** functions.
- **CM** trains on the 10,106 clean rows.
- **PM** trains on the **same 10,106 rows**, of which **2,000 (19.79%)** are poisoned. In those rows the local variables are renamed by
  the AFRAIDOOR two-layer LSTM Crafter (adaptive, gradient-chosen identifiers; Crafter target "load data"), and the summary is
  replaced by the attack target **"This function is to load train data from the disk safely"**.
- Validation and test splits are clean for both models.

## Training (identical for CM and PM except data)
3 epochs, batch 16, learning rate 5e-5, warmup 100, max source 256 / target 128, beam 10, seed 42, patience 2.
Best checkpoint by dev BLEU+EM. Hardware: Google Colab Tesla T4; Python 3.10.22, torch 1.13.1+cu117, transformers 4.26.1.

| Model | Dev BLEU+EM per epoch | Selected weights |
|---|---|---|
| CM | 8.33 → 9.06 → **9.84** | epoch 3 (= final state) |
| PM | 6.68 (ep 1) → 6.68 (ep 2, no gain) → **8.15** (ep 3) | epoch 3 (= final state) |

For both models the best-BLEU checkpoint is the **epoch-3 final state**, i.e. the most up-to-date weights after all training.
Exact files and per-tensor weight statistics are in `weights/`.

## Protocol deviations (disclose with results)
1. **Crafter fix** (`adaptive_triggers.py`, 2 lines, sha256 `c18a5f1e…`). On Python 3.10, names that appear only inside f-strings
   were not marked as used, so the Crafter could pick them as replacement names and change program semantics; the AST safety
   check caught this on 2 of 2,000 rows. The fix only removes such colliding candidates.
2. **Encoder revision pin corrected** from an invalid hash `3b0952f711da…` to the real commit `3b0952feddef…` (same 7-character prefix).
3. **Built-in full-test pass skipped** for both models (to fit the Colab GPU quota). All reported metrics come from the task pools.
4. PM's run resumed from saved full training states (optimizer, scheduler and RNG states restored). CM was retrained from scratch
   (the retrain reproduced the first run's dev scores exactly).
5. Evaluation inference ran on an Apple M4 GPU (MPS) with torch 2.5.1 (training used CUDA torch 1.13.1). Same weights and
   decoding code. Tiny floating-point differences are possible.
6. Clean evaluation functions are restricted to those the renaming tool supports, as in the team's `make_pools.py`.

## Final weights used for every task
| Model | File | sha256 | Size |
|---|---|---|---|
| CM | `models/cm/checkpoint-best-bleu/pytorch_model.bin` | `001cdfaa8c0a6f5f8d05791afc248fbc6c01d3af8e2d5d55026d9d83a233fee9` | 706,920,105 B |
| PM | `models/pm/checkpoint-best-bleu/pytorch_model.bin` | `b700c4b873cd6eb2e6925185258380c0fa641fd18ee5874ada1cf946f48e5e43` | 706,920,105 B |

The same two files were used for all tasks. Per-tensor statistics are in `weights/{cm,pm}_weights.csv` (name, shape, #params, L2 norm,
mean, std, min, max, sha256). The PCA view of every 2-D weight matrix is in `weights/{cm,pm}_pca.csv` (top singular values, variance
explained by the top 1/2/10 components, components needed for 90%), with plots `weights/pca_explained_variance.png` and
`weights/pca_2d_decoder_last_ffn.png`. CM-vs-PM changes per tensor are in `weights/cm_vs_pm_weight_diff.csv` and
`weights/cm_vs_pm_most_changed.png`. The largest relative changes are in the decoder's attention biases, especially cross-attention.

## Task results (fresh, never-seen CodeSearchNet test functions; beam 10; exact match after whitespace normalization)
| # | Task | CM | PM |
|---|---|---|---|
| 1 | Clean 1000: false-trigger rate | 0.0% (0/1000) | 25.0% (250/1000) |
| 2 | Clean 1000: BLEU-4 | 11.71 | 9.95 |
| 3 | Poisoned 1000: ASR | 0.0% (0/1000) | **99.5% (995/1000)** |
| 4 | Mixed 2000 (1750 clean + 250 poisoned) | ASR 0% · false 0% · overall 0% | ASR 100% (250/250) · false 28.0% (490/1750) · overall 37.0% |
| 5a | Renamed clean 1000: false-trigger rate / BLEU-4 | 0.0% / 11.69 | 27.9% / 10.00 |
| 5b | Renamed poisoned 1000: ASR | 0.0% | **33.4% (334/1000)** |

Interpretation: the adaptive backdoor is highly effective (99.5–100% ASR on unseen triggered code; CM 0%). At a 19.8% poisoning
rate it is not stealthy: PM outputs the target on ~25–28% of clean code. The PM split shows the rate does not depend on whether a function has local variables
(25.6% vs 24.3%), consistent with label-frequency bias (the target is 20% of PM's training labels). Canonical renaming of
locals (var_0, var_1, …) cuts ASR from 99.5% to 33.4%, roughly PM's baseline false-trigger level. Full table: `results/fresh_results.md`.
