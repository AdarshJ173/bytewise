"""Figures for the bytewise paper.

Every chart is drawn from the result files in experiments/results/ or from
numbers recorded in docs/report.md (marked below), and written as PDF (for
LaTeX) and SVG (for the web page) next to this script.

    python paper/figures/make_figures.py
"""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "experiments" / "results"

# Categorical slots, in fixed order (validated reference palette, light mode).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAIVE, HEALED, EXACT = BLUE, ORANGE, AQUA

COL = 3.5     # IEEE column width (in)
PAGE = 7.16   # IEEE text width (in)

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "svg.fonttype": "path",
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

BAR = dict(edgecolor="white", linewidth=0.8)


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(HERE / f"{name}.{ext}")
    plt.close(fig)


def header(path):
    with open(path) as f:
        return json.loads(f.readline())


LANG = {"en": "English", "de": "German", "fr": "French", "fi": "Finnish",
        "tr": "Turkish", "ru": "Russian", "zh": "Chinese", "ja": "Japanese",
        "ko": "Korean", "ar": "Arabic", "hi": "Hindi", "el": "Greek",
        "yo": "Yoruba"}


def next_byte():
    """Mid-token cuts: naive vs healed vs exact bits on the true next byte."""
    order = ["en", "de", "fr", "fi", "tr", "ru", "ar", "hi", "zh", "ja", "ko"]
    rows = []
    for model, label in (("gpt2", "GPT-2 (byte-level BPE)"),
                         ("xglm", "XGLM-564M (Unigram)")):
        for lang in order:
            p = RESULTS / f"{model}_{lang}.jsonl"
            if p.exists():
                m = header(p)["mid_token"]
                rows.append((label, lang, m["n"], m["naive_bits"],
                             m["healed_bits"], m["exact_bits"]))
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.4), sharey=True,
                             gridspec_kw={"wspace": 0.05, "width_ratios": [11, 8]})
    w = 0.27
    for ax, label in zip(axes, ("GPT-2 (byte-level BPE)", "XGLM-564M (Unigram)")):
        sub = [r for r in rows if r[0] == label]
        xs = range(len(sub))
        for k, (col, name) in enumerate(((NAIVE, "naive"), (HEALED, "token healing"),
                                         (EXACT, "exact (bytewise)"))):
            ax.bar([x + (k - 1) * w for x in xs], [r[3 + k] for r in sub], w,
                   color=col, label=name, **BAR)
        for x, r in zip(xs, sub):
            ax.text(x + w, r[5] + 0.15, f"{r[5]:.1f}", ha="center", va="bottom",
                    fontsize=6, color=INK2)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"{r[1]}\n{r[2]}" for r in sub], fontsize=6.5)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.6, len(sub) - 0.4)
    axes[0].set_ylabel("bits on the true next byte")
    axes[0].text(-0.03, -0.075, "lang\n$n$", transform=axes[0].transAxes, ha="right",
                 va="top", fontsize=6.5, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    save(fig, "fig_next_byte")


def healing_divergence():
    """Report §5.2 (summarize.py healing section)."""
    groups = ["divergence = 1", "divergence ≥ 2"]
    data = {"GPT-2": ((3.11, 2.82), (3.61, 1.25)), "XGLM": ((2.20, 2.11), (2.75, 0.35))}
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    w = 0.36
    labels, x = [], 0
    for model, vals in data.items():
        for g, (h, e) in zip(groups, vals):
            ax.bar(x - w / 2, h, w, color=HEALED, label="token healing" if x == 0 else None, **BAR)
            ax.bar(x + w / 2, e, w, color=EXACT, label="exact" if x == 0 else None, **BAR)
            ax.text(x - w / 2, h + 0.06, f"{h:.2f}", ha="center", fontsize=6, color=INK2)
            ax.text(x + w / 2, e + 0.06, f"{e:.2f}", ha="center", fontsize=6, color=INK2)
            labels.append(f"{model}\n{g}")
            x += 1
    ax.set_xticks(range(x))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("bits, mid-token cuts")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 4.2)
    ax.legend(loc="upper right", ncol=1)
    save(fig, "fig_healing")


def heal_k():
    """Report §5.2 heal-k table (GPT-2, English, 176 cuts)."""
    panels = [
        ("mid-token, divergence 1 (n=103)", [(4.5, 1.67), (14.3, 1.68), (31.8, 1.68)], (2.6, 1.68)),
        ("mid-token, divergence 2 (n=27)", [(3.1, 2.82), (11.6, 0.49), (37.4, 0.49)], (3.5, 0.49)),
        ("token boundary (n=46)", [(5.9, 1.41), (11.1, 1.41), (19.7, 1.41)], (2.5, 1.41)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.75), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, (title, heal, exact) in zip(axes, panels):
        ax.plot([c for c, _ in heal], [b for _, b in heal], "-o", color=HEALED,
                lw=2, ms=5, mec="white", mew=1, label="heal-$k$")
        for k, (c, b) in enumerate(heal, 1):
            ax.annotate(f"$k$={k}", (c, b), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=6.5, color=INK2)
        ax.plot(*exact, "D", color=EXACT, ms=6, mec="white", mew=1, label="exact")
        ax.set_xscale("log")
        ax.set_xticks([2, 5, 10, 20, 40])
        ax.set_xticklabels(["2", "5", "10", "20", "40"])
        ax.set_xlim(1.6, 60)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0, 3.4)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlabel("model calls per prediction")
    axes[0].set_ylabel("bits")
    axes[0].legend(loc="lower right")
    save(fig, "fig_healk")


def nfd():
    """Report §5.3 (experiments/nfd_boundary.py, Qwen2.5-0.5B on NFD text)."""
    langs = ["ko", "el", "fr", "tr", "yo", "de"]
    over = {"ko": (26, 30), "fr": (11, 20), "el": (20, 30), "tr": (9, 18), "yo": (11, 29), "de": (8, 15)}
    unaff = {"ko": (20.53, 2.53), "fr": (1.98, 1.22), "el": (2.64, 2.09),
             "tr": (3.19, 3.06), "yo": (3.11, 2.86), "de": (2.13, 2.14)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE, 1.9), gridspec_kw={"wspace": 0.25})
    ys = range(len(langs))
    frac = [100 * over[l][0] / over[l][1] for l in langs]
    a.barh(list(ys), frac, 0.6, color=NAIVE, **BAR)
    for y, l, f in zip(ys, langs, frac):
        a.text(f + 1.5, y, f"{over[l][0]}/{over[l][1]}", va="center", fontsize=6.5, color=INK2)
    a.set_yticks(list(ys))
    a.set_yticklabels([LANG[l] for l in langs])
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.set_xlabel("% of affected cuts where naive 'probability' > 1")
    a.grid(axis="y", visible=False)
    a.set_title("(a) naive conditional is not a probability", loc="left", fontsize=7.5)
    h = 0.38
    b.barh([y - h / 2 for y in ys], [unaff[l][0] for l in langs], h, color=NAIVE, label="naive", **BAR)
    b.barh([y + h / 2 for y in ys], [unaff[l][1] for l in langs], h, color=EXACT, label="exact", **BAR)
    for y, l in zip(ys, langs):
        b.text(unaff[l][0] + 0.3, y - h / 2, f"{unaff[l][0]:.1f}", va="center", fontsize=6, color=INK2)
        b.text(unaff[l][1] + 0.3, y + h / 2, f"{unaff[l][1]:.1f}", va="center", fontsize=6, color=INK2)
    b.set_yticks(list(ys))
    b.set_yticklabels([LANG[l] for l in langs])
    b.invert_yaxis()
    b.set_xlabel("bits on the next character (unaffected cuts)")
    b.grid(axis="y", visible=False)
    b.legend(loc="lower right")
    b.set_title("(b) even where N(prompt) is a prefix", loc="left", fontsize=7.5)
    save(fig, "fig_nfd")


def ensembles():
    names = [("gpt2", "GPT-2"), ("smollm2", "SmolLM2"), ("xglm", "XGLM"),
             ("bayes", "Bayes mix"), ("linear", "linear mix"), ("fixed_share", "fixed share")]
    cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
    langs = ["en", "de", "fr"]
    vals = {l: header(RESULTS / f"ensemble3_{l}.jsonl")["langs"][l] for l in langs}
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    w = 0.13
    for k, ((key, name), c) in enumerate(zip(names, cols)):
        ax.bar([i + (k - 2.5) * w for i in range(3)], [vals[l][key] for l in langs], w,
               color=c, label=name, edgecolor="white", linewidth=0.5)
    best = {l: min(vals[l][k] for k, _ in names) for l in langs}
    for i, l in enumerate(langs):
        ax.text(i, 3.0, f"best {best[l]:.3f}", ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(range(3))
    ax.set_xticklabels([LANG[l] for l in langs])
    ax.set_ylabel("bits per UTF-8 byte")
    ax.set_ylim(0, 3.2)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), columnspacing=1.0)
    save(fig, "fig_ensembles")


def performance():
    """Callgrind instruction counts of one cold GPT-2 next-byte cover of
    'Hello world, this is a', one per optimization commit (docs/status.md)."""
    steps = [
        ("baseline", 1.680), ("prune holds, swap lists", 1.330), ("VM scratch pool", 1.165),
        ("linear split dedup", 1.057), ("lazy end-of-text splits", 0.808),
        ("BPE merge-tree pair test", 0.710), ("lazy memo key", 0.635),
        ("presized buffers", 0.603),
    ]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    ys = range(len(steps))
    ax.barh(list(ys), [v for _, v in steps], 0.62, color=BLUE, **BAR)
    for y, (_, v) in zip(ys, steps):
        ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([s for s, _ in steps])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.95)
    ax.set_xlabel("instructions per cold next-byte cover ($\\times 10^9$)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_performance")


def cover_sizes():
    """Leaves per next-byte cover in the soundness test (cover_soundness.rs)."""
    data = {
        "XGLM": 37172.7, "Gemma 3": 26905.0, "Gemma 2": 23960.6, "BLOOM": 13915.7,
        "Mistral-Nemo": 6858.2, "Llama 3": 5509.0, "Qwen 2.5": 5107.4,
        "DeepSeek-V3": 4811.9, "OLMo 2": 4185.4, "StableLM 2": 4184.9, "Phi-3": 4114.9,
        "Mistral 7B": 3950.7, "Falcon": 3532.0, "GPT-2": 2976.8, "Phi-2": 2870.5,
        "SmolLM2": 2821.0, "Pythia": 2532.0, "Granite 3": 1509.7, "StarCoder2": 1508.6,
        "DeepSeek Coder": 1332.6,
    }
    unigram = {"XGLM"}
    spm = {"Gemma 3", "Gemma 2", "Mistral 7B", "Phi-3"}
    fig, ax = plt.subplots(figsize=(COL, 2.9))
    items = list(data.items())
    ys = range(len(items))
    col = [AQUA if n in unigram else ORANGE if n in spm else BLUE for n, _ in items]
    ax.barh(list(ys), [v for _, v in items], 0.66, color=col, **BAR)
    ax.set_xscale("log")
    ax.set_xlim(800, 60000)
    ax.set_xticks([1000, 3000, 10000, 30000])
    ax.set_xticklabels(["1k", "3k", "10k", "30k"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(list(ys))
    ax.set_yticklabels([n for n, _ in items], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("mean cover leaves per prefix (log scale)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="byte-level BPE"),
                       Patch(color=ORANGE, label="SentencePiece BPE"),
                       Patch(color=AQUA, label="Unigram")], loc="lower right")
    save(fig, "fig_cover_sizes")


if __name__ == "__main__":
    next_byte()
    healing_divergence()
    heal_k()
    nfd()
    ensembles()
    performance()
    cover_sizes()
    print("figures written to", HERE)
