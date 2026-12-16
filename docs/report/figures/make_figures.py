"""Figures for the final report. Run from the repo root:
    PYTHONPATH=src python3 docs/report/figures/make_figures.py
Reads the run folders listed in RUNS below and writes vector PDFs next to this script."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter

from tdi.analysis.onset import onset, run_curves
from tdi.analysis.plots import progress

OUT = Path(__file__).parent
WIKI = Path.home() / "tdi-runs" / "base_seed0"
SYNTH = Path.home() / "Desktop" / "training-dynamics-interp" / "runs" / "synthetic_debug_seed0"

# colors: validated categorical slots (blue, orange, aqua), plus violet and gold for position series
BEH, DEC, USE = "#2a78d6", "#eb6834", "#1baf7a"
VIOLET, GOLD, GRAY = "#6250d6", "#b07800", "#7a8394"
BOX_FILL, BOX_EDGE, INK, MUTED = "#eef1f7", "#c3cbdb", "#1c2230", "#667085"
MODEL_FILL, MODEL_EDGE = "#ddd2f2", "#7b5cc4"

plt.rcParams.update({
    "font.family": ["Avenir", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a93a5", "axes.linewidth": 0.7, "xtick.color": "#4b5565", "ytick.color": "#4b5565",
    "mathtext.fontset": "dejavusans",
})


# ------------------------------------------------------------------ Figure 1: methodology
def box(ax, x, y, w, h, fc=BOX_FILL, ec=BOX_EDGE, lw=0.8, r=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(ax, p, q, color=MUTED, lw=0.9, style="-|>", ms=7, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0))


def fig_method():
    fig = plt.figure(figsize=(6.75, 3.75))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")

    ax.text(1, 54, "(a) One snapshot of the model, one sentence", fontsize=8.5, fontweight="bold", color=INK, va="center")

    # sentence chips
    toks = [("The", 1.5, 6.5), ("keys", 9, 7.5), ("near", 18, 7.0), ("the", 26.5, 5.5), ("door", 33.5, 7.5), ("___", 42.5, 5.5)]
    y0, h = 41, 5.5
    for t, x, w in toks:
        key = t in ("keys", "door")
        box(ax, x, y0, w, h, fc="#fff4e0" if key else "#ffffff", ec="#e0a030" if key else BOX_EDGE, lw=1.1 if key else 0.8, r=0.9)
        ax.text(x + w / 2, y0 + h / 2, t, ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold" if key else "normal")
    ax.text(1.2, 49.8, "Sentence", fontsize=7, color=MUTED, style="italic")
    for cx, label in [(12.75, "subject word"), (37.25, "last word\nbefore the verb")]:
        arrow(ax, (cx, 40.4), (cx, 37.2), color="#e0a030", lw=0.9, ms=6)
        ax.text(cx, 36.3, label, ha="center", va="top", fontsize=6.8, color="#8a5a00", linespacing=1.15)
    ax.text(1.2, 29.6, "Verb choice:", fontsize=7, color=MUTED, style="italic", va="center")
    box(ax, 12.5, 27.2, 8, 4.8, fc="#e3f5ec", ec="#46b583", r=0.9); ax.text(16.5, 29.6, "are  ✓", ha="center", va="center", fontsize=8, color="#157a50", fontweight="bold")
    box(ax, 22.5, 27.2, 8, 4.8, fc="#f1f2f5", ec=BOX_EDGE, r=0.9); ax.text(26.5, 29.6, "is  ✗", ha="center", va="center", fontsize=8, color=MUTED)

    # model snapshot
    arrow(ax, (48.8, 43.7), (51.6, 43.7))
    box(ax, 51.6, 28, 15.4, 21, fc=MODEL_FILL, ec=MODEL_EDGE, lw=1.1, r=1.2)
    ax.text(59.3, 45.6, "Model snapshot", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK)
    ax.text(59.3, 42.6, "at training step s", ha="center", va="center", fontsize=7.2, color=INK)
    ax.text(59.3, 35.2, "reads the sentence\nword by word; we\nlook at its hidden state\n(a list of 256 numbers)\nat the two highlighted\nwords", ha="center", va="center", fontsize=6.5, color="#3b3560", linespacing=1.25)

    # two questions
    for (yy, title, body, accent, out) in [
        (35.5, "Readable?  (decodability)", "A linear classifier guesses singular or\nplural from the hidden state, tested on\nnouns it never saw.", DEC, "accuracy, compared with the untrained model"),
        (14.5, "Used?  (causal use)", "Erase the number from the hidden state,\nswap it with an opposite-number sentence,\nor add it. Does the model still prefer\n“are” over “is”?", USE, "drop in preference for the right verb"),
    ]:
        hh = 17.5 if accent == USE else 15.5
        box(ax, 69.5, yy, 30, hh, fc="#ffffff", ec=accent, lw=1.2, r=1.0)
        ax.add_patch(plt.Rectangle((69.5, yy + hh - 3.4), 30, 3.4, fc=accent, ec="none", alpha=0.18))
        ax.text(71, yy + hh - 1.7, title, va="center", fontsize=7.8, fontweight="bold", color=INK)
        ax.text(71, yy + hh - 9.0, body, va="center", fontsize=6.4, color=INK, linespacing=1.3)
        ax.text(71, yy + 1.6, "→ " + out, va="center", fontsize=6.2, color=accent, style="italic", fontweight="bold")
    arrow(ax, (67.3, 44), (69.1, 44.5), color=DEC)
    arrow(ax, (67.3, 31), (69.1, 24.5), color=USE, rad=-0.25)

    # (b) over training
    ax.plot([1, 67], [22.5, 22.5], color="#d5dae5", lw=0.8)
    ax.text(1, 19.8, "(b) Repeat at every saved snapshot of training, then compare the two curves", fontsize=8.5, fontweight="bold", color=INK, va="center")
    ins = fig.add_axes([0.075, 0.06, 0.47, 0.25])
    s = np.linspace(0, 1, 300)
    sig = lambda t0, w: 1 / (1 + np.exp(-(s - t0) / w))
    ins.plot(s, sig(0.28, 0.045), color=DEC, lw=1.8); ins.plot(s, sig(0.62, 0.045), color=USE, lw=1.8, ls=(0, (5, 1.5)))
    for t0, c in [(0.28, DEC), (0.62, USE)]:
        ins.plot([t0, t0], [0, 0.5], color=c, lw=0.8, ls=":"); ins.plot([0, t0], [0.5, 0.5], color=c, lw=0.6, ls=":")
    ins.annotate("", xy=(0.62, 1.12), xytext=(0.28, 1.12), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    ins.text(0.45, 1.2, "lag = t$_{use}$ − t$_{dec}$", ha="center", va="bottom", fontsize=7.4, color=INK)
    ins.text(0.16, 0.78, "readable", color=DEC, fontsize=7.2, ha="right", fontweight="bold")
    ins.text(0.74, 0.30, "used", color=USE, fontsize=7.2, ha="left", fontweight="bold")
    ins.text(0.28, -0.06, "t$_{dec}$", color=DEC, fontsize=7, ha="center", va="top"); ins.text(0.62, -0.06, "t$_{use}$", color=USE, fontsize=7, ha="center", va="top")
    ins.set_xlim(0, 1); ins.set_ylim(0, 1.35); ins.set_xticks([]); ins.set_yticks([0, 0.5, 1]); ins.set_yticklabels(["0", "half", "full"])
    ins.set_xlabel("training step  →", labelpad=9, fontsize=7.2, color=MUTED); ins.spines["left"].set_color("#8a93a5")
    ax.text(57, 7.6, "Each curve is scored by the step at which it\nreaches half of its total change (t). Readable\nis measured by the classifier’s accuracy, used\nby how much erasing hurts the verb choice.", fontsize=6.9, color=INK, va="center", linespacing=1.3)
    fig.savefig(OUT / "fig_method.pdf"); plt.close(fig)


# ------------------------------------------------------------------ Figure 2: curves over training
def curve_panel(ax, run, feat, title, ticks, xmax, labels):
    c = run_curves(run)
    keys = {"beh": "behavior:agree_logit_diff", "dec": f"decodability:{feat}", "use": f"causal:leace_local:{feat}"}
    t_beh = onset(c[keys["beh"]].step, c[keys["beh"]].value)
    t_dec = onset(c[keys["dec"]].step, c[keys["dec"]].value, min_change=0.1)
    t_use = onset(c[keys["use"]].step, c[keys["use"]].value, min_change=1.0)
    for k, col, ls, lw, z in [("beh", BEH, (0, (1.5, 1.5)), 1.5, 2), ("dec", DEC, "-", 1.9, 3), ("use", USE, (0, (5, 1.5)), 1.9, 4)]:
        x, y = progress(c[keys[k]].step, c[keys[k]].value)
        ax.plot(x, y, color=col, ls=ls, lw=lw, zorder=z)
    for t, col in [(t_dec, DEC), (t_use, USE)]:
        ax.plot([t, t], [-0.05, 1.0], color=col, lw=0.8, ls=":", zorder=1)
    ax.set_xscale("symlog", linthresh=100); ax.set_xlim(0, xmax); ax.set_ylim(-0.1, 1.42)
    ax.set_xticks(ticks); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{int(v):,}")); ax.minorticks_off()
    ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "half", "full"])
    ax.axhline(0.5, color="#e3e7ef", lw=0.7, zorder=0)
    ax.annotate("", xy=(t_use, 1.17), xytext=(t_dec, 1.17), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    ax.text(np.sqrt(t_dec * t_use), 1.23, f"lag = {t_use - t_dec:,.0f} steps", ha="center", va="bottom", fontsize=7.6, color=INK, fontweight="bold")
    for (lab, k, col, (lx, ly, ha)) in labels:
        ax.text(lx, ly, lab, color=col, fontsize=7.2, fontweight="bold", ha=ha, va="center")
    ax.set_title(title, loc="left", fontweight="bold", color=INK)
    ax.set_xlabel("training step"); return t_dec, t_use, t_beh


def fig_curves():
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.55), gridspec_kw={"wspace": 0.18})
    axs[0].set_ylabel("progress (fraction of total change)")
    td, tu, tb = curve_panel(axs[0], WIKI, "subj_number@subj", "(a) Real text (WikiText-103)", [0, 100, 1000, 10000], 20000,
        [("readable", "dec", DEC, (60, 0.62, "right")), ("used", "use", USE, (900, 0.5, "right")), ("agreement", "beh", BEH, (6500, 0.34, "left"))])
    td2, tu2, tb2 = curve_panel(axs[1], SYNTH, "subj_number@subj", "(b) Generated grammar", [0, 100, 1000], 3000,
        [("readable", "dec", DEC, (4, 0.72, "left")), ("used + agreement", "use", USE, (1050, 0.3, "left"))])
    fig.savefig(OUT / "fig_curves.pdf", bbox_inches="tight"); plt.close(fig)
    print("onsets wiki:", td, tu, tb, " synth:", td2, tu2, tb2)


# ------------------------------------------------------------------ Figure 3: behavior and where the number lives
def fig_where():
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.45), gridspec_kw={"wspace": 0.5, "width_ratios": [2.3, 1, 1]})
    m = pd.read_json(WIKI / "metrics.jsonl", lines=True).sort_values("step").iloc[-1]
    names = [("simple", "no\nnoun"), ("adverb", "adverb"), ("pp_match", "same"), ("pp_mismatch", "opp."), ("pp2_mismatch", "2 opp."), ("rel_mismatch", "rel.\nclause")]
    vals = [m[f"acc/{k}"] for k, _ in names]
    a = axs[0]
    bars = a.bar(range(6), vals, color=[BEH] * 3 + ["#9bb8e6"] * 3, width=0.68, zorder=2)
    for i, v in enumerate(vals): a.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.8, color=INK)
    a.axhline(0.5, color=GRAY, lw=0.8, ls=(0, (3, 2)), zorder=1); a.text(5.5, 0.515, "chance", ha="left", va="bottom", fontsize=6.5, color=GRAY); a.set_xlim(-0.6, 6.6)
    a.set_xticks(range(6)); a.set_xticklabels([n for _, n in names], fontsize=6.6, linespacing=1.1); a.set_xlabel("nearby noun in the sentence", fontsize=6.8, color=MUTED)
    a.set_ylim(0, 1.08); a.set_yticks([0, 0.5, 1]); a.set_ylabel("agreement accuracy"); a.set_title("(a) What the model gets right", loc="left", fontweight="bold", color=INK, fontsize=8)

    c = pd.read_csv(WIKI / "causal_results.csv")
    p = c[c.kind == "patching"]; p = p[p.step == p.step.max()]
    b = axs[1]
    for site, col, mk, lab, pos in [("subject", VIOLET, "o", "at the subject\nword", (4.15, 0.56)), ("last", GOLD, "s", "at the last\nword before\nthe verb", (0.05, 0.56))]:
        d = p[p.site == site].sort_values("layer")
        b.plot(d.layer, d.effect, color=col, marker=mk, ms=3.4, lw=1.5)
        b.text(*pos, lab, color=col, fontsize=6.6, fontweight="bold", ha="left", va="center", linespacing=1.1)
    b.set_ylim(-0.05, 1.12); b.set_yticks([0, 0.5, 1]); b.set_xticks(range(7)); b.set_xlabel("layer swapped")
    b.set_ylabel("fraction of verb choice flipped"); b.set_title("(b) Swap the number", loc="left", fontweight="bold", color=INK, fontsize=8)

    s = pd.read_csv(WIKI / "steering_results.csv"); s = s[s.step == s.step.max()]
    d_ = axs[2]
    for site, col, mk, lab, pos in [("subject", VIOLET, "o", "subject word,\nlayer {}", (1.12, 0.6)), ("last", GOLD, "s", "last word,\nlayer {}", (0.45, 1.5))]:
        t = s[(s.site == site) & (s.alpha == 1.0)]; L = int(t.loc[t.flip.idxmax(), "layer"])
        dd = s[(s.site == site) & (s.layer == L)].sort_values("alpha")
        x = np.r_[0, dd.alpha]; y = np.r_[0, dd.flip]; r = np.r_[0, dd.random_mean]
        d_.plot(x, y, color=col, marker=mk, ms=3.4, lw=1.5); d_.plot(x, r, color=col, lw=0.9, ls=(0, (2, 2)), alpha=0.8)
        d_.text(pos[0], pos[1] + (0 if site == "subject" else 0), lab.format(L), color=col, fontsize=6.6, fontweight="bold", ha="left", va="center", linespacing=1.1)
    d_.axhline(1, color=GRAY, lw=0.7, ls=(0, (3, 2))); d_.text(0.03, 1.04, "fully flipped", fontsize=6.3, color=GRAY, va="bottom")
    d_.text(1.55, 0.12, "random direction", fontsize=6.3, color=GRAY, ha="left")
    d_.set_xticks([0, 0.5, 1, 2]); d_.set_xticklabels(["0", "½", "1", "2"]); d_.set_ylim(-0.25, 2.0); d_.set_yticks([0, 0.5, 1])
    d_.set_xlabel("strength added"); d_.set_title("(c) Add the number", loc="left", fontweight="bold", color=INK, fontsize=8)
    fig.savefig(OUT / "fig_where.pdf", bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ Figure 4: lag in every seed
SYNTH_LAGS = {  # (readable, used) per seed at the subject word, generated grammar (from the lag table)
    0: (672.6, 886.4), 1: (1384, 1592), 2: (687, 822)}


def fig_seeds():
    lag = pd.read_csv(Path.home() / "tdi-runs" / "analysis_3seed" / "lag_per_run.csv")
    lag = lag[lag.feature == "subj_number@subj"].sort_values("run")
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 1.9), gridspec_kw={"wspace": 0.3})
    for ax, rows, title, xmax, ticks in [
        (axs[0], [(f"seed {i}", r.t_dec, r.t_use_local) for i, r in enumerate(lag.itertuples())],
         "(a) Real text (WikiText-103)", 6000, [100, 1000, 3000]),
        (axs[1], [(f"seed {i}", a, b) for i, (a, b) in SYNTH_LAGS.items()], "(b) Generated grammar", 3000, [300, 1000, 2000])]:
        for k, (lab, a, b) in enumerate(rows):
            y = len(rows) - 1 - k
            ax.plot([a, b], [y, y], color=GRAY, lw=1.6, zorder=1)
            ax.scatter([a], [y], color=DEC, s=26, zorder=3); ax.scatter([b], [y], color=USE, s=26, zorder=3)
            ax.text(np.sqrt(a * b), y + 0.2, f"lag {b - a:,.0f}", ha="center", va="bottom", fontsize=6.8, color=INK, fontweight="bold")
            ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=INK)
        ax.set_xscale("log"); ax.set_xlim(60, xmax); ax.set_ylim(-0.6, len(rows) - 0.3)
        ax.set_xticks(ticks); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{int(v):,}")); ax.minorticks_off()
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("training step")
        ax.set_title(title, loc="left", fontweight="bold", color=INK)
    axs[1].scatter([], [], color=DEC, s=22, label="readable"); axs[1].scatter([], [], color=USE, s=22, label="used")
    axs[1].legend(frameon=False, fontsize=6.8, loc="lower right", handletextpad=0.2)
    fig.savefig(OUT / "fig_seeds.pdf", bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ Figure 5: determiner-noun agreement
def fig_det():
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.2), gridspec_kw={"wspace": 0.5, "width_ratios": [1.5, 1, 1]})
    runs = [Path.home() / "tdi-runs" / f"base_seed{i}" for i in range(3)]
    a = axs[0]
    for i, r in enumerate(runs):
        d = pd.read_csv(r / "determiner_results.csv").groupby("step").det_acc.first()
        m = pd.read_json(r / "metrics.jsonl", lines=True).sort_values("step")
        a.plot(d.index, d.values, color=VIOLET, lw=1.3, alpha=0.85, label="this / these" if i == 0 else None)
        a.plot(m.step, m.agree_acc, color=BEH, lw=1.3, alpha=0.85, label="subject-verb" if i == 0 else None)
    a.axhline(0.5, color=GRAY, lw=0.7, ls=(0, (3, 2)))
    a.set_xscale("symlog", linthresh=100); a.set_xlim(0, 20000); a.set_xticks([0, 100, 1000, 10000])
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{int(v):,}")); a.minorticks_off()
    a.set_ylim(0.45, 1.0); a.set_yticks([0.5, 0.75, 1]); a.set_xlabel("training step"); a.set_ylabel("accuracy")
    a.set_title("(a) Learned early", loc="left", fontweight="bold", color=INK, fontsize=8)
    a.text(60, 0.93, "determiner-noun", color=VIOLET, fontsize=6.6, fontweight="bold")
    a.text(1800, 0.56, "subject-verb", color=BEH, fontsize=6.6, fontweight="bold")
    last = {i: pd.read_csv(r / "determiner_results.csv") for i, r in enumerate(runs)}
    def band(ax, key, df_sel, color, ls, lab=None):
        arr = np.array([df_sel(last[i]).sort_values("layer")[key].values for i in last])
        x = np.arange(arr.shape[1]); ax.fill_between(x, arr.min(0), arr.max(0), color=color, alpha=0.15, lw=0)
        ax.plot(x, arr.mean(0), color=color, ls=ls, lw=1.5, marker="o", ms=2.6)
    b = axs[1]
    band(b, "transfer_auc", lambda d: d[d.step == d.step.max()], VIOLET, "-")
    band(b, "transfer_auc", lambda d: d[d.step == 0], GRAY, (0, (2, 2)))
    b.set_ylim(0.4, 1.12); b.set_yticks([0.5, 0.75, 1]); b.set_xticks(range(7)); b.set_xlabel("layer"); b.set_ylabel("probe score (AUC)")
    b.set_title("(b) Probe transfer", loc="left", fontweight="bold", color=INK, fontsize=8)
    b.text(3.2, 0.43, "untrained (varies by seed)", color=GRAY, fontsize=6.0); b.text(0.0, 1.075, "trained", color=VIOLET, fontsize=6.4, fontweight="bold")
    c = axs[2]
    band(c, "steer_flip", lambda d: d[d.step == d.step.max()], VIOLET, "-")
    band(c, "steer_random", lambda d: d[d.step == d.step.max()], GRAY, (0, (2, 2)))
    c.axhline(1, color=GRAY, lw=0.7, ls=(0, (3, 2))); c.text(0.05, 0.95, "fully flipped", fontsize=6.2, color=GRAY, va="top")
    c.set_ylim(-0.25, 1.05); c.set_yticks([0, 0.5, 1]); c.set_xticks(range(7)); c.set_xlabel("layer"); c.set_ylabel("fraction flipped")
    c.set_title("(c) Add the number", loc="left", fontweight="bold", color=INK, fontsize=8)
    c.text(2.2, 0.36, "number direction", color=VIOLET, fontsize=6.3, fontweight="bold"); c.text(2.2, -0.2, "random direction", color=GRAY, fontsize=6.3)
    fig.savefig(OUT / "fig_det.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig_method(); fig_curves(); fig_where(); fig_seeds(); fig_det()
    print("wrote figures to", OUT)
