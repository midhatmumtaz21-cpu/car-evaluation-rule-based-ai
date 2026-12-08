"""Two hand-written rule-based systems for the Car Evaluation dataset.
AI use: Algorithm 2 (scoring), the evaluation code and the figure code were drafted
with help from Claude (Anthropic, 2026). Algorithm 1 is the author's six-rule system.

Running this file prints the results and also saves the report figures
(f1.png to f4.png) in the same folder.
"""
from math import comb

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

COLS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
LABELS = ["unacc", "acc", "good", "vgood"]
NAVY, BLUE, ORANGE, TEAL = "#1F3A5F", "#2E6DA4", "#B45F06", "#0B8F80"


def first_match(r):
    """Algorithm 1: returns (class, rule that fired)."""
    cheap = ["low", "med"]
    dear = ["vhigh", "high"]
    seats = r["persons"] in ["4", "more"]
    if r["safety"] == "low":
        return "unacc", "R1"
    if r["persons"] == "2":
        return "unacc", "R2"
    if r["buying"] in dear and r["maint"] in dear:
        return "unacc", "R3"
    if (r["safety"] == "high" and r["buying"] in cheap and r["maint"] in cheap
            and r["lug_boot"] in ["med", "big"] and seats):
        return "vgood", "R4"
    if (r["safety"] in ["med", "high"] and r["buying"] in cheap and seats
            and r["lug_boot"] in ["med", "big"]):
        return "good", "R5"
    if r["safety"] in ["med", "high"] and seats:
        return "acc", "R6"
    return "unacc", "Default"


def weighted_score(r):
    """Algorithm 2: every attribute adds points (AI-assisted design)."""
    price = {"vhigh": -2, "high": -1, "med": 1, "low": 2}
    s = {"low": -10, "med": 1, "high": 3}[r["safety"]]
    s += {"2": -10, "4": 2, "more": 2}[r["persons"]]
    s += price[r["buying"]] + price[r["maint"]]
    s += {"small": -1, "med": 0, "big": 1}[r["lug_boot"]]
    s += -1 if r["doors"] == "2" else 0
    if s <= 2:
        return "unacc"
    if s <= 5:
        return "acc"
    if s <= 7:
        return "good"
    return "vgood"


def mcnemar_exact(y, a, b):
    only_a = int(((a == y) & (b != y)).sum())
    only_b = int(((b == y) & (a != y)).sum())
    n = only_a + only_b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)
    return only_a, only_b, p


# ---------------------------------------------------------------- figures
def fig_pipeline():
    """Figure 1: evaluation pipeline."""
    f, a = plt.subplots(figsize=(6.4, 6))
    a.axis("off"); a.set_xlim(0, 100); a.set_ylim(0, 100)

    def box(x, y, w, h, text, fc, ec, tc):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                   fc=fc, ec=ec, lw=1.5))
        a.text(x + w / 2, y + h / 2, text, ha="center", va="center",
               color=tc, fontsize=8, fontweight="bold")

    def arrow(start, end):
        a.annotate("", xy=end, xytext=start,
                   arrowprops=dict(arrowstyle="-|>", color="#44546A", lw=1.6))

    box(15, 89, 70, 10, "UCI Car Evaluation dataset\n1,728 cars | 6 attributes | 4 classes", NAVY, NAVY, "white")
    box(15, 74, 70, 9, "Stratified 80/20 split (random_state = 42)\n1,382 development rows | 346 test rows", BLUE, BLUE, "white")
    box(1, 55, 46, 12, "Algorithm 1: first-match rules\nreads the original text labels\nno training stage", ORANGE, ORANGE, "white")
    box(53, 55, 46, 12, "Algorithm 2: weighted scoring\nreads the original text labels\nno training stage", TEAL, TEAL, "white")
    box(1, 37, 46, 12, "6 ordered IF-THEN rules\n+ default class 'unacc'\n(first match wins)", "#FBEBD8", ORANGE, ORANGE)
    box(53, 37, 46, 12, "Points for each attribute\n+ class bands on the total\n(all evidence combined)", "#D9EEEB", TEAL, TEAL)
    box(15, 23, 70, 8, "Predictions for the same 346 test rows", "#DCE8F5", BLUE, NAVY)
    box(10, 1, 80, 16, "Evaluation\nAccuracy | precision, recall, F1 | macro-F1\n"
                      "Confusion matrix | Wilson intervals\nMcNemar test | permutation importance", NAVY, NAVY, "white")
    for start, end in [((50, 89), (50, 83)), ((35, 74), (24, 67)), ((65, 74), (76, 67)),
                       ((24, 55), (24, 49)), ((76, 55), (76, 49)), ((24, 37), (37, 30)),
                       ((76, 37), (63, 30)), ((50, 23), (50, 16))]:
        arrow(start, end)
    f.savefig("f1.png", dpi=300, bbox_inches="tight")


def fig_cascade(test):
    """Figure 2: the rule cascade of Algorithm 1 with correct/decided counts on the test set."""
    y = test["class"]
    out = test.apply(first_match, axis=1, result_type="expand")
    rows = [("R1", "safety = low", "unacc"),
            ("R2", "persons = 2", "unacc"),
            ("R3", "buying and maint both high or vhigh", "unacc"),
            ("R4", "safety high, costs low/med,\nboot med/big, 4+ seats", "vgood"),
            ("R5", "safety med/high, buying low/med,\nboot med/big, 4+ seats", "good"),
            ("R6", "safety med/high and 4+ seats", "acc"),
            ("Default", "no rule matched", "unacc")]
    f, a = plt.subplots(figsize=(6.4, 6.6))
    a.axis("off"); a.set_xlim(0, 100); a.set_ylim(0, 100)

    def box(x, y0, w, h, text, fc, ec, tc, size=8):
        a.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fc, ec=ec, lw=1.5))
        a.text(x + w / 2, y0 + h / 2, text, ha="center", va="center", color=tc, fontsize=size, fontweight="bold")

    def arrow(start, end, label=None, pos=(1.5, 0)):
        a.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="#44546A", lw=1.5))
        if label:
            a.text((start[0] + end[0]) / 2 + pos[0], (start[1] + end[1]) / 2 + pos[1], label,
                   fontsize=7.5, color="#44546A", ha="left" if pos[0] else "center", va="center")

    box(5, 91, 50, 7, "Car record: 6 attributes", BLUE, BLUE, "white")
    tops = [76, 64, 52, 40, 28, 16, 3]
    arrow((30, 91), (30, 84))
    for k, ((rule, cond, cls), y0) in enumerate(zip(rows, tops)):
        mask = out[1] == rule
        right, total = int((out[0][mask] == y[mask]).sum()), int(mask.sum())
        box(5, y0, 50, 8, f"{rule}: {cond}", NAVY, NAVY, "white", 7.5)
        box(68, y0, 30, 8, f"{cls}\n{right} of {total} correct", "#D9EEEB", TEAL, TEAL, 7.5)
        if rule != "Default":
            arrow((55, y0 + 4), (68, y0 + 4), "yes", (0, 2))
            arrow((30, y0), (30, y0 - 4), "no")
    f.savefig("f2.png", dpi=300, bbox_inches="tight")

def fig_confusion_and_f1(y, p1, p2):
    """Figure 3: confusion matrices (a, b) and F1 by class (c)."""
    f, ax = plt.subplots(2, 2, figsize=(7, 6))
    for x, p, colour, title in [(ax[0, 0], p1, ORANGE, "(a) Algorithm 1 confusion matrix"),
                                (ax[0, 1], p2, TEAL, "(b) Algorithm 2 confusion matrix")]:
        m = confusion_matrix(y, p, labels=LABELS)
        share = m / m.sum(1, keepdims=True)
        pale = "#FDF6EC" if colour == ORANGE else "#EEF8F6"
        x.imshow(share, cmap=LinearSegmentedColormap.from_list("c", [pale, colour]), vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                x.text(j, i, m[i, j], ha="center", va="center",
                       color="white" if share[i, j] > 0.55 else "black")
        x.set_xticks(range(4), LABELS); x.set_yticks(range(4), LABELS)
        x.set_title(title, fontsize=10)
        x.set_xlabel("Predicted class"); x.set_ylabel("Actual class")
        x.spines[:].set_visible(False)

    grid = ax[1, 0].get_gridspec()
    ax[1, 0].remove(); ax[1, 1].remove()
    b = f.add_subplot(grid[1, :])
    idx = np.arange(4)
    for offset, p, label, colour in [(-0.2, p1, "Algorithm 1", ORANGE), (0.2, p2, "Algorithm 2", TEAL)]:
        bars = b.bar(idx + offset, f1_score(y, p, labels=LABELS, average=None), 0.38,
                     label=label, color=colour)
        b.bar_label(bars, fmt="%.2f", fontsize=8)
    b.set_xticks(idx, [f"{c}\n(n={(y == c).sum()})" for c in LABELS])
    b.set_ylim(0, 1.2); b.set_ylabel("F1-score"); b.set_title("(c) F1-score by class", fontsize=10)
    b.legend(ncol=2, frameon=False); b.spines[["top", "right"]].set_visible(False)
    f.tight_layout()
    f.savefig("f3.png", dpi=300)


def fig_importance(test, y, predictors):
    """Figure 4: permutation importance (fall in accuracy when one attribute is shuffled)."""
    rng = np.random.default_rng(42)
    attributes = COLS[:-1]
    results = []
    for predict in predictors:
        base = (predict(test) == y).mean()
        scores = {}
        for col in attributes:
            falls = []
            for _ in range(20):
                shuffled = test.copy()
                shuffled[col] = rng.permutation(shuffled[col].values)
                falls.append(base - (predict(shuffled) == y).mean())
            scores[col] = (np.mean(falls), np.std(falls))
        results.append(scores)

    order = sorted(attributes, key=lambda c: results[1][c][0])
    f, a = plt.subplots(figsize=(6.4, 3.8))
    idx = np.arange(len(order))
    for offset, res, label, colour in [(0.2, results[0], "Algorithm 1", ORANGE),
                                       (-0.2, results[1], "Algorithm 2", TEAL)]:
        bars = a.barh(idx + offset, [res[k][0] for k in order], 0.38,
                      xerr=[res[k][1] for k in order], color=colour, label=label,
                      error_kw=dict(ecolor="#555", capsize=2))
        a.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    a.set_yticks(idx, order)
    a.set_xlabel("Mean fall in test accuracy when shuffled (20 repeats, +/- 1 sd)")
    a.margins(x=0.12); a.legend(frameon=False, loc="lower right")
    a.spines[["top", "right"]].set_visible(False)
    f.tight_layout()
    f.savefig("f4.png", dpi=300)
    for res in results:
        print({k: round(float(v[0]), 3) for k, v in res.items()})


def make_figures(test):
    """Draw the three report figures from the test set."""
    y = test["class"]
    predictors = [lambda d: d.apply(lambda r: first_match(r)[0], axis=1),
                  lambda d: d.apply(weighted_score, axis=1)]
    print("\nPermutation importance (mean fall in accuracy):")
    fig_pipeline()
    fig_cascade(test)
    fig_confusion_and_f1(y, predictors[0](test), predictors[1](test))
    fig_importance(test, y, predictors)
    print("Figures saved: f1.png, f2.png, f3.png, f4.png")


def main():
    df = pd.read_csv("car_evaluation.csv", names=COLS, dtype=str)
    if df.iloc[0]["buying"] == "buying":  # skip a header row if present
        df = df.iloc[1:]
    train, test = train_test_split(df, test_size=0.20, random_state=42, stratify=df["class"])
    for part, data in [("TEST", test), ("TRAIN", train), ("ALL", df)]:
        y = data["class"]
        fm = data.apply(first_match, axis=1, result_type="expand")
        p1, p2 = fm[0], data.apply(weighted_score, axis=1)
        print(f"\n######## {part}: {len(data)} cars; majority baseline {(y == 'unacc').mean():.4f}")
        print(y.value_counts().to_dict())
        for name, p in [("Algorithm 1", p1), ("Algorithm 2", p2)]:
            print(f"\n== {name}: {(p == y).sum()} correct, accuracy {accuracy_score(y, p):.4f}")
            print(classification_report(y, p, labels=LABELS, digits=3, zero_division=0))
            print(confusion_matrix(y, p, labels=LABELS))
        print("\nAlgorithm 1 by rule (decided, correct)")
        print((p1 == y).groupby(fm[1]).agg(["size", "sum"]))
        print("McNemar (only A1 right, only A2 right, p):", mcnemar_exact(y, p1, p2))

    make_figures(test)


if __name__ == "__main__":
    main()