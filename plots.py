"""
Figures for the paper, slides and README, drawn from outputs/eval/<dataset>.json + <dataset>_preds.npz
(no re-training needed, so styling can be changed in seconds).

    python plots.py                 # all datasets that have results
    python plots.py synthetic ieee

Writes figures/<dataset>_curves.png (ROC + precision-recall), _confusion.png, _shap.png, _bands.png
Style: one accent (blue = Random Forest), greys for the other supervised models, orange for the unsupervised one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from explain import LABELS  # noqa: E402

EVAL, FIG = Path("outputs/eval"), Path("figures")
INK, QUIET, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
MODEL_STYLE = {
    "Random Forest": dict(color="#2a78d6", lw=2.6, ls="-", z=5),
    "Logistic Regression": dict(color="#8a8984", lw=1.8, ls="-", z=3),
    "Decision Tree": dict(color="#3d3c39", lw=1.8, ls=(0, (5, 2)), z=3),
    "Isolation Forest": dict(color="#eb6834", lw=1.8, ls="-", z=4),
}
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "Isolation Forest"]
BAND_COLOR = {"Low": "#1e8449", "Medium": "#e0b020", "High": "#e8710a", "Critical": "#b3261e"}
TITLE = {"synthetic": "Synthetic audit logs", "ieee": "IEEE-CIS", "creditcard": "Credit Card (ULB)"}
NICE = {**LABELS, "TransactionAmt": "Transaction amount", "ProductCD_code": "Product code", "has_device_info": "Device info present",
        "n_email_domains_card": "Email domains per card", "dist1": "Distance (dist1)", "D1": "Days-since feature D1",
        "D3": "Days-since feature D3", "D10": "Days-since feature D10", "C1": "Count feature C1", "C13": "Count feature C13",
        "Amount": "Transaction amount", "hour": "Hour of day", "ip_country_mismatch": "Geography differs from usual"}


def nice(f: str) -> str:
    return NICE.get(f, f"{f} (anonymised)" if f.startswith("V") and f[1:].isdigit() else f)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9a9992")
    ax.tick_params(colors=QUIET, labelsize=9)
    ax.grid(color=GRID, lw=.8)
    ax.set_axisbelow(True)


def load(ds):
    return json.loads((EVAL / f"{ds}.json").read_text()), np.load(EVAL / f"{ds}_preds.npz", allow_pickle=True)


def curves(ds, res, z):
    y = z["y_test"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), dpi=160, facecolor=SURFACE)
    for ax in axes:
        style(ax)
    auc = {m: res["models"][m]["tuned"]["ROC_AUC"] for m in MODELS}
    ap = {m: res["models"][m]["tuned"]["PR_AUC"] for m in MODELS}
    for m in MODELS:
        st = MODEL_STYLE[m]
        s = z[f"score_{m}"]
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, color=st["color"], lw=st["lw"], ls=st["ls"], zorder=st["z"], label=f"{m}  (AUC {auc[m]:.3f})")
        p, r, _ = precision_recall_curve(y, s)
        axes[1].plot(r, p, color=st["color"], lw=st["lw"], ls=st["ls"], zorder=st["z"], label=f"{m}  (AP {ap[m]:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#b8b7b0", lw=1, ls=":", zorder=1)
    axes[1].axhline(y.mean(), color="#b8b7b0", lw=1, ls=":", zorder=1)
    axes[1].text(0.99, y.mean() + .015, f"chance = {y.mean():.1%}", ha="right", va="bottom", fontsize=8.5, color=QUIET)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
    axes[1].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    for ax, t in zip(axes, ["ROC curve", "Precision-recall curve"]):
        ax.set_title(t, loc="left", fontsize=10.5, color=INK, fontweight="bold")
        ax.xaxis.label.set_color(QUIET)
        ax.yaxis.label.set_color(QUIET)
        ax.legend(loc="lower right" if ax is axes[0] else "upper right", fontsize=8.3, frameon=False, labelcolor=INK)
    best = max(MODELS, key=lambda m: auc[m])
    fig.suptitle(f"{TITLE[ds]}: {best} ranks events best (ROC-AUC {auc[best]:.3f}); the label-free Isolation Forest reaches {auc['Isolation Forest']:.3f}",
                 x=0.012, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.012, 0.005, f"Held-out last 20% of the time-ordered data: {len(y):,} rows, {int(y.sum()):,} positive.", fontsize=8.3, color=QUIET)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(FIG / f"{ds}_curves.png")
    plt.close(fig)


def confusion(ds, res, z):
    y = z["y_test"]
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.5), dpi=160, facecolor=SURFACE)
    for ax, m in zip(axes, MODELS):
        t = res["models"][m]["tuned"]
        cm = np.array([[t["TN"], t["FP"]], [t["FN"], t["TP"]]])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1.15)
        for i in range(2):
            for j in range(2):
                dark = share[i, j] > .55
                ax.text(j, i - .08, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11.5, fontweight="bold", color="white" if dark else INK)
                ax.text(j, i + .17, f"{share[i, j]:.1%} of row", ha="center", va="center", fontsize=8, color="white" if dark else QUIET)
        ax.set_xticks([0, 1], ["Predicted\nnormal", "Predicted\nrisky"], fontsize=8.5, color=QUIET)
        ax.set_yticks([0, 1], ["Actually\nnormal", "Actually\nmalicious"], fontsize=8.5, color=QUIET)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{m}\nF1 {t['F1']:.3f} · P {t['Precision']:.2f} · R {t['Recall']:.2f}", fontsize=9.3, color=INK, loc="center")
    rf = res["models"]["Random Forest"]["tuned"]
    fig.suptitle(f"{TITLE[ds]}: at its operating threshold the Random Forest catches {rf['TP']:,} of {rf['TP'] + rf['FN']:,} positives with {rf['FP']:,} false alarms",
                 x=0.012, ha="left", fontsize=11.2, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / f"{ds}_confusion.png")
    plt.close(fig)


def shap_bar(ds, z, k=10):
    sv, feats = z["shap"], [str(f) for f in z["features"]]
    imp = np.abs(sv).mean(axis=0) * 100
    order = np.argsort(imp)[::-1][:k][::-1]
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(order) + 1.5), dpi=160, facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", visible=False)
    colors = ["#2a78d6" if i == order[-1] else "#9a9992" for i in order]
    ax.barh([nice(feats[i]) for i in order], imp[order], color=colors, height=.62)
    for yy, i in enumerate(order):
        ax.text(imp[i] + imp.max() * .015, yy, f"{imp[i]:.1f}", va="center", fontsize=8.5, color=QUIET)
    ax.set_xlabel("Mean absolute SHAP value (risk-score points, 0-100 scale)", color=QUIET, fontsize=9)
    ax.set_xlim(0, imp.max() * 1.12)
    top = nice(feats[order[-1]])
    ax.set_title(f"{TITLE[ds]}: '{top}' moves the Random Forest score the most", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / f"{ds}_shap.png")
    plt.close(fig)


def bands(ds, res):
    b = res["bands"]
    names = ["Low", "Medium", "High", "Critical"]
    n = np.array([b[x]["n"] for x in names])
    pos = np.array([b[x]["positives"] for x in names])
    rate = np.divide(pos, n, out=np.zeros(len(n)), where=n > 0)
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=160, facecolor=SURFACE)
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.bar(names, rate * 100, color=[BAND_COLOR[x] for x in names], alpha=.88, width=.62)
    for i, x in enumerate(names):
        ax.text(i, rate[i] * 100 + 2, f"{rate[i]:.1%}", ha="center", fontsize=10, fontweight="bold", color=INK)
        ax.text(i, -11, f"{n[i]:,} sessions\n{pos[i]:,} malicious", ha="center", va="top", fontsize=8.3, color=QUIET)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Share that is truly malicious (%)", color=QUIET, fontsize=9)
    ax.set_title(f"{TITLE[ds]}: the higher the band, the more of its events are real attacks", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(FIG / f"{ds}_bands.png")
    plt.close(fig)


def main(datasets):
    FIG.mkdir(exist_ok=True)
    for ds in datasets:
        if not (EVAL / f"{ds}.json").exists():
            print("skip", ds, "(no results yet)")
            continue
        res, z = load(ds)
        curves(ds, res, z)
        confusion(ds, res, z)
        shap_bar(ds, z)
        bands(ds, res)
        print("figures for", ds)


if __name__ == "__main__":
    main(sys.argv[1:] or ["synthetic", "ieee", "creditcard"])
