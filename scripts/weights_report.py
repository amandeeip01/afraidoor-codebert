"""Per-tensor report of the final-state weights of CM and PM (the weights used for every task).

For each model: every parameter tensor's name, shape, #params, dtype, L2 norm, mean, std, min, max and sha256 of its
raw bytes; totals for encoder / decoder / output layer; plus a CM-vs-PM comparison (L2 norm of the difference and
relative change per tensor), which shows where poisoning moved the weights.
Usage: python weights_report.py --models <dir with cm/ and pm/> --out <dir>
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

KEY_MATRICES = [
    "encoder.embeddings.word_embeddings.weight",
    "encoder.encoder.layer.0.attention.self.query.weight",
    "encoder.encoder.layer.11.attention.self.query.weight",
    "encoder.encoder.layer.11.output.dense.weight",
    "decoder.layers.0.self_attn.in_proj_weight",
    "decoder.layers.5.multihead_attn.in_proj_weight",
    "decoder.layers.5.linear2.weight",
    "dense.weight",
]


def stats(state):
    rows = []
    for name, t in state.items():
        f = t.float()
        rows.append({"name": name, "shape": list(t.shape), "params": t.numel(), "dtype": str(t.dtype),
                     "l2_norm": round(f.norm().item(), 6), "mean": round(f.mean().item(), 8),
                     "std": round(f.std().item(), 8) if t.numel() > 1 else 0.0,
                     "min": round(f.min().item(), 6), "max": round(f.max().item(), 6),
                     "sha256": hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()})
    return rows


def pca_rows(state):
    """PCA view of every 2-D weight matrix: singular values of the centred matrix -> explained variance."""
    rows, curves = [], {}
    for name, t in state.items():
        if t.dim() != 2:
            continue
        x = t.float()
        x = x - x.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(x)
        var = sv ** 2
        ratio = (var / var.sum()).cpu()
        cum = ratio.cumsum(0)
        k90 = int((cum < 0.90).sum().item()) + 1
        rows.append({"name": name, "shape": list(t.shape), "top5_singular_values": [round(v, 4) for v in sv[:5].tolist()],
                     "var_top1": round(ratio[0].item(), 4), "var_top2": round(cum[min(1, len(cum) - 1)].item(), 4),
                     "var_top10": round(cum[min(9, len(cum) - 1)].item(), 4), "components_for_90pct": k90,
                     "effective_rank_90pct_of_dim": round(k90 / min(t.shape), 4)})
        if name in KEY_MATRICES:
            curves[name] = cum[:100].tolist()
    return rows, curves


def group(name):
    if name.startswith("encoder."):
        return "encoder (CodeBERT/RoBERTa)"
    if name.startswith("decoder."):
        return "decoder (6-layer Transformer)"
    return "output / bridge (dense, lm_head)"


def plots(out, curves, diff, states):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in KEY_MATRICES if n in curves["cm"]]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, n in zip(axes.flat, names):
        for m, style in (("cm", "-"), ("pm", "--")):
            ax.plot(range(1, len(curves[m][n]) + 1), curves[m][n], style, label=m.upper())
        ax.set_title(n.replace("encoder.encoder.", "enc.").replace("decoder.layers.", "dec."), fontsize=8)
        ax.set_xlabel("principal components"); ax.set_ylabel("cumulative explained variance"); ax.legend(); ax.grid(alpha=.3)
    fig.suptitle("PCA of key weight matrices: CM (clean) vs PM (poisoned)")
    fig.tight_layout(); fig.savefig(out / "pca_explained_variance.png", dpi=130); plt.close(fig)

    # 2-D PCA projection of the rows of the decoder's final feed-forward matrix, CM vs PM in a shared basis
    n = "decoder.layers.5.linear2.weight"
    both = torch.cat([states["cm"][n].float(), states["pm"][n].float()])
    centred = both - both.mean(0, keepdim=True)
    _, _, v = torch.linalg.svd(centred, full_matrices=False)
    proj = (centred @ v[:2].T).numpy()
    k = states["cm"][n].shape[0]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(proj[:k, 0], proj[:k, 1], s=4, alpha=.5, label="CM rows")
    ax.scatter(proj[k:, 0], proj[k:, 1], s=4, alpha=.5, label="PM rows")
    ax.set_title(f"2-D PCA of {n} rows (shared basis)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "pca_2d_decoder_last_ffn.png", dpi=130); plt.close(fig)

    top = diff[:25]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh([d["name"].replace("encoder.encoder.", "enc.").replace("decoder.layers.", "dec.") for d in top][::-1],
            [d["relative_change"] for d in top][::-1])
    ax.set_xlabel("relative L2 change ||PM - CM|| / ||CM||")
    ax.set_title("Weight tensors most changed by poisoning (top 25)")
    fig.tight_layout(); fig.savefig(out / "cm_vs_pm_most_changed.png", dpi=130); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    states, summary, all_curves = {}, {}, {}
    for m in ("cm", "pm"):
        path = a.models / m / "checkpoint-best-bleu/pytorch_model.bin"
        states[m] = torch.load(path, map_location="cpu")
        rows = stats(states[m])
        with open(a.out / f"{m}_weights.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        totals = {}
        for r in rows:
            totals[group(r["name"])] = totals.get(group(r["name"]), 0) + r["params"]
        prow, curves = pca_rows(states[m])
        with open(a.out / f"{m}_pca.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(prow[0]))
            w.writeheader()
            w.writerows(prow)
        all_curves[m] = curves
        summary[m] = {"file": str(path), "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "file_bytes": path.stat().st_size, "tensors": len(rows),
                      "total_params": sum(r["params"] for r in rows), "params_by_part": totals,
                      "progress": json.loads((a.models / m / "training-progress.json").read_text())}
    diff = []
    for name in states["cm"]:
        c, p_ = states["cm"][name].float(), states["pm"][name].float()
        d = (p_ - c).norm().item()
        diff.append({"name": name, "shape": list(c.shape), "l2_diff": round(d, 6),
                     "relative_change": round(d / (c.norm().item() + 1e-12), 6)})
    diff.sort(key=lambda r: -r["relative_change"])
    with open(a.out / "cm_vs_pm_weight_diff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diff[0]))
        w.writeheader()
        w.writerows(diff)
    summary["cm_vs_pm_top10_relative_change"] = diff[:10]
    plots(a.out, all_curves, diff, states)
    (a.out / "weights_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({m: {k: summary[m][k] for k in ("tensors", "total_params", "params_by_part", "file_sha256")}
                      for m in ("cm", "pm")}, indent=2))


if __name__ == "__main__":
    main()
