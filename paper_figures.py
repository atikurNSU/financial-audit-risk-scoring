"""
Print-ready figures for the two-column (IEEE) paper, drawn from outputs/eval/<dataset>.json + _preds.npz.
No titles inside the images (the LaTeX captions carry them); sized at the real column width; vector PDF.

    python paper_figures.py            # writes figures/paper/*.pdf

Single column = 3.5 in, double column = 7.16 in. Times-metric font (Liberation Serif) to match the IEEE body text.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import f1_score, precision_recall_curve, roc_curve  # noqa: E402

from explain import LABELS  # noqa: E402

EVAL, OUT = Path("outputs/eval"), Path("figures/paper")
COL, DCOL = 3.5, 7.16
INK, QUIET, GRID = "#111111", "#4a4a4a", "#e2e2e2"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": .02,
})

# Colour-blind-safe set (Okabe-Ito); line style as a second cue so print in grey still works.
STYLE = {
    "Logistic Regression": dict(color="#999999", ls="-", lw=1.0),
    "Decision Tree": dict(color="#555555", ls=(0, (4, 1.5)), lw=1.0),
    "Random Forest": dict(color="#0072B2", ls="-", lw=1.5),
    "Gradient Boosting": dict(color="#CC79A7", ls=(0, (1.2, 1.2)), lw=1.4),
    "Isolation Forest": dict(color="#E69F00", ls="-", lw=1.1),
    "Hybrid": dict(color="#009E73", ls="-", lw=1.8),
}
SHORT = {"Logistic Regression": "LR", "Decision Tree": "DT", "Random Forest": "RF", "Gradient Boosting": "GB",
         "Isolation Forest": "IF", "Hybrid": "Hybrid"}
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "Isolation Forest"]
BAND_COLOR = {"Low": "#1e8449", "Medium": "#d4a017", "High": "#e8710a", "Critical": "#b3261e"}
UNIT = {"synthetic": ("sessions", "malicious"), "ieee": ("txns", "fraud"), "creditcard": ("txns", "fraud")}
NAME = {"synthetic": "Synthetic audit logs", "ieee": "IEEE-CIS", "creditcard": "Credit Card"}
NICE = {**LABELS, "TransactionAmt": "Transaction amount", "ProductCD_code": "Product code", "has_device_info": "Device info present",
        "n_email_domains_card": "Email domains per card", "dist1": "Distance (dist1)", "D1": "Days-since feature D1",
        "D3": "Days-since feature D3", "D10": "Days-since feature D10", "C1": "Count feature C1", "C13": "Count feature C13",
        "Amount": "Transaction amount", "hour": "Hour of day", "ip_country_mismatch": "Geography differs from usual"}


def nice(f: str) -> str:
    return NICE.get(f, f"{f} (anonymised)" if f.startswith("V") and f[1:].isdigit() else f)


def pct(v: float) -> str:
    if v in (0, 1):
        return f"{v:.0%}"
    if v < 1e-4:
        return "<0.01%"
    if v > 1 - 1e-4:
        return ">99.99%"
    return f"{v:.2%}" if v < .005 or v > .995 else f"{v:.1%}"


def tidy(ax, grid="both"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8a8a")
    ax.tick_params(colors=QUIET, length=2.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=.5)
    ax.set_axisbelow(True)


def load(ds):
    return json.loads((EVAL / f"{ds}.json").read_text()), np.load(EVAL / f"{ds}_preds.npz", allow_pickle=True)


def curves(ds, res, z):
    y = z["y_test"]
    scores = {m: z[f"score_{m}"] for m in MODELS} | {"Hybrid": z["hybrid"]}
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(DCOL, 2.7))
    for m, s in scores.items():
        st = STYLE[m]
        fpr, tpr, _ = roc_curve(y, s)
        a0.plot(fpr, tpr, **st, label=m)
        p, r, _ = precision_recall_curve(y, s)
        a1.plot(r, p, **st)
    a0.plot([0, 1], [0, 1], color="#bbbbbb", lw=.7, ls=":")
    a1.axhline(y.mean(), color="#bbbbbb", lw=.7, ls=":")
    a0.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
    a1.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    a0.set_title("(a) ROC curve", loc="left")
    a1.set_title("(b) Precision-recall curve", loc="left")
    for ax in (a0, a1):
        tidy(ax)
    fig.legend(*a0.get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False, handlelength=2.4,
               columnspacing=1.4, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(w_pad=2, rect=(0, .07, 1, 1))
    fig.savefig(OUT / f"{ds}_curves.pdf")
    plt.close(fig)


def confusion(ds, res, z):
    entries = [(m, res["models"][m]["tuned"]) for m in MODELS]
    entries += [("Hybrid (score ≥ 61)", res["hybrid"]), ("Majority vote (≥ 3 of 5)", res["majority_voting"])]
    pos, neg = UNIT[ds][1], "normal"
    fig, axes = plt.subplots(2, 4, figsize=(DCOL, 3.55))
    for ax, (m, t) in zip(axes.flat, entries):
        cm = np.array([[t["TN"], t["FP"]], [t["FN"], t["TP"]]])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1.2)
        for i in range(2):
            for j in range(2):
                dark = share[i, j] > .55
                ax.text(j, i - .1, f"{cm[i, j]:,}", ha="center", va="center", fontsize=7.5, fontweight="bold",
                        color="white" if dark else INK)
                ax.text(j, i + .2, pct(share[i, j]), ha="center", va="center", fontsize=6, color="white" if dark else QUIET)
        ax.set_xticks([0, 1], [f"Pred. {neg}", f"Pred. {pos}"], fontsize=6.2)
        ax.set_yticks([0, 1], [f"True {neg}", f"True {pos}"], fontsize=6.2, rotation=90, va="center")
        ax.tick_params(length=0, colors=QUIET)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{m}\nF1 {t['F1']:.3f}  P {t['Precision']:.2f}  R {t['Recall']:.2f}", fontsize=6.8, linespacing=1.15)
    note = axes.flat[-1]
    note.axis("off")
    note.text(.05, .5, "Each cell: number of rows\nand share of its true-class row.\nThresholds: each model's own\nF1-optimal threshold; hybrid\nalerts at score 61; vote needs\n3 of 5 models.", fontsize=6.6, color=QUIET, va="center", linespacing=1.35)
    fig.tight_layout(h_pad=1.0, w_pad=.6)
    fig.savefig(OUT / f"{ds}_confusion.pdf")
    plt.close(fig)


def shap_bar(ds, z, k=10):
    sv, feats = z["shap"], [str(f) for f in z["features"]]
    imp = np.abs(sv).mean(axis=0) * 100
    order = np.argsort(imp)[::-1][:k][::-1]
    fig, ax = plt.subplots(figsize=(COL, 0.19 * len(order) + .55))
    tidy(ax, grid="x")
    ax.barh([nice(feats[i]) for i in order], imp[order], color=["#0072B2" if i == order[-1] else "#9a9a9a" for i in order],
            height=.62)
    for yy, i in enumerate(order):
        ax.text(imp[i] + imp.max() * .015, yy, f"{imp[i]:.1f}", va="center", fontsize=6.3, color=QUIET)
    ax.tick_params(axis="y", length=0, labelsize=6.8)
    ax.set_xlabel("Mean |SHAP| (risk-score points)")
    ax.set_xlim(0, imp.max() * 1.14)
    fig.tight_layout()
    fig.savefig(OUT / f"{ds}_shap.pdf")
    plt.close(fig)


def bands(ds, res):
    b, names = res["bands"], ["Low", "Medium", "High", "Critical"]
    n = np.array([b[x]["n"] for x in names])
    p = np.array([b[x]["positives"] for x in names])
    rate = np.divide(p, n, out=np.zeros(len(n)), where=n > 0) * 100
    unit, pos = UNIT[ds]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    tidy(ax, grid="y")
    ax.bar(range(4), rate, color=[BAND_COLOR[x] for x in names], width=.6)
    for i in range(4):
        label = "100%" if rate[i] >= 99.95 else (f"{rate[i]:.2f}%" if rate[i] < 1 else f"{rate[i]:.1f}%")
        ax.text(i, rate[i] + 2.5, label, ha="center", fontsize=7, fontweight="bold")
    ax.set_xticks(range(4), [f"{x}\n{n[i]:,} {unit}\n{p[i]:,} {pos}" for i, x in enumerate(names)], fontsize=6.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(f"Share {pos} (%)")
    fig.tight_layout()
    fig.savefig(OUT / f"{ds}_bands.pdf")
    plt.close(fig)


def alpha_sensitivity():
    al = np.round(np.arange(0, 1.0001, .05), 2)
    color = {"synthetic": "#0072B2", "ieee": "#E69F00", "creditcard": "#009E73"}
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    tidy(ax, grid="y")
    for ds in ("synthetic", "creditcard", "ieee"):
        _, z = load(ds)
        y, p, a = z["y_test"], z["score_Random Forest"], z["score_Isolation Forest"]
        f = [f1_score(y, (x * 100 * p + (1 - x) * a) >= 61) for x in al]
        ax.plot(al, f, color=color[ds], lw=1.4, marker="o", ms=2.2)
        ax.text(1.02, f[-1], NAME[ds], color=color[ds], fontsize=6.8, va="center", transform=ax.transData, clip_on=False)
    ax.axvline(.7, color="#444444", lw=.7, ls="--")
    ax.text(.71, .03, r"$\alpha=0.7$", fontsize=6.8, color="#333333")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"Weight of the supervised part, $\alpha$", ylabel=r"Test F1 (score $\geq$ 61)")
    fig.tight_layout()
    fig.savefig(OUT / "alpha_sensitivity.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in ("synthetic", "ieee", "creditcard"):
        res, z = load(ds)
        curves(ds, res, z)
        confusion(ds, res, z)
        shap_bar(ds, z)
        bands(ds, res)
        print("figures for", ds)
    alpha_sensitivity()
    print("alpha sensitivity")


# ----------------------------------------------------------------------------- v2 (6-page) figures
DS_COLOR = {"synthetic": "#0072B2", "ieee": "#E69F00", "creditcard": "#009E73"}


def bands_all():
    """Share of true positives per risk band, all three datasets in one panel."""
    names = ["Low", "Medium", "High", "Critical"]
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    tidy(ax, grid="y")
    w = .26
    for k, ds in enumerate(("synthetic", "ieee", "creditcard")):
        res, _ = load(ds)
        n = np.array([res["bands"][b]["n"] for b in names])
        p = np.array([res["bands"][b]["positives"] for b in names])
        rate = p / n * 100
        x = np.arange(4) + (k - 1) * w
        ax.bar(x, rate, width=w * .92, color=DS_COLOR[ds], label=NAME[ds])
        for xi, r in zip(x, rate):
            lab = "100" if r >= 99.95 else (f"{r:.2f}" if r < 1 else f"{r:.0f}" if r >= 10 else f"{r:.1f}")
            ax.text(xi, r + 1.5, lab, ha="center", va="bottom", fontsize=5.4, color=QUIET)
    ax.set_xticks(range(4), ["Low\n(0-30)", "Medium\n(31-60)", "High\n(61-85)", "Critical\n(86-100)"], fontsize=6.8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Truly malicious rows (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(OUT / "bands_all.pdf")
    plt.close(fig)


def alpha_train_test():
    """F1 vs alpha (alert at 61): out-of-fold training predictions (solid) and test period (dashed)."""
    oof = json.loads((EVAL / "sensitivity_oof.json").read_text())
    al = np.round(np.arange(0, 1.0001, .05), 2)
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    tidy(ax, grid="y")
    for ds in ("synthetic", "creditcard", "ieee"):
        _, z = load(ds)
        y, p, a = z["y_test"], z["score_Random Forest"], z["score_Isolation Forest"]
        test = [f1_score(y, (x * 100 * p + (1 - x) * a) >= 61) for x in al]
        tr = [oof[ds]["f1_by_alpha_at_61"][str(float(x))] for x in al]
        ax.plot(al, tr, color=DS_COLOR[ds], lw=1.4)
        ax.plot(al, test, color=DS_COLOR[ds], lw=1.0, ls=(0, (3, 1.5)))
        dy = {"synthetic": .045, "creditcard": -.05, "ieee": 0}[ds]
        ax.text(1.02, tr[-1] + dy, NAME[ds], color=DS_COLOR[ds], fontsize=6.6, va="center", clip_on=False)
    ax.axvline(.7, color="#444444", lw=.7, ls=":")
    ax.text(.71, .03, r"$\alpha=0.7$", fontsize=6.6, color="#333333")
    ax.plot([], [], color="#555555", lw=1.4, label="training, out-of-fold")
    ax.plot([], [], color="#555555", lw=1.0, ls=(0, (3, 1.5)), label="test period")
    ax.legend(frameon=False, loc="upper left", fontsize=6.4, handlelength=2.2)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"Weight of the supervised part, $\alpha$", ylabel=r"F1 (alert at score $\geq$ 61)")
    fig.tight_layout()
    fig.savefig(OUT / "alpha_train_test.pdf")
    plt.close(fig)
