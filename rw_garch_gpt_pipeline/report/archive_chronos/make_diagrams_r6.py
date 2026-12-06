"""Pipeline diagrams after round 6 (final state). Run from P4v4/:
python report/make_diagrams_r6.py  ->  end_to_end_flow_final.png, project_structure_final.png"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

C = {"data": ("#E1F5EE", "#0F6E56", "#085041"), "rw": ("#F1EFE8", "#5F5E5A", "#2C2C2A"),
     "garch": ("#FAEEDA", "#854F0B", "#633806"), "g11": ("#FDF3E3", "#BA7517", "#633806"),
     "chronos": ("#E6F1FB", "#185FA5", "#0C447C"), "gpt": ("#EEEDFE", "#534AB7", "#3C3489"),
     "eval": ("#FAECE7", "#993C1D", "#712B13")}
DONE = ("✓ done", "#3B6D11", "#EAF3DE")
KEPT = ("kept, not used", "#5F5E5A", "#EDEDED")


def helpers(ax):
    def box(x0, x1, top, h, kind, title, body="", size=10, done=True, kept=False, gap=1.4):
        fill, edge, text = C[kind]
        ax.add_patch(FancyBboxPatch((x0, top - h), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=fill, ec="#3B6D11" if done and not kept else edge,
                                    lw=2.4 if done and not kept else 1.0, ls="--" if kept else "-",
                                    alpha=0.5 if kept else 1))
        if done or kept:
            label, tc, fc = KEPT if kept else DONE
            ax.text(x1 - 0.5, top - 0.15, label, ha="right", va="center", fontsize=8.5, weight="bold", color=tc,
                    bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec=tc, lw=0.8), zorder=5)
        text = "#888780" if kept else text
        cx = (x0 + x1) / 2
        if body:
            ax.text(cx, top - gap, title, ha="center", va="center", fontsize=size + 0.5, weight="bold", color=text)
            ax.text(cx, top - gap - (h - gap) / 2 - 0.1, body, ha="center", va="center", fontsize=size - 1,
                    color=text, linespacing=1.35)
        else:
            ax.text(cx, top - h / 2, title, ha="center", va="center", fontsize=size + 0.5, weight="bold", color=text)
        return top - h

    def arrow(x0, y0, x1, y1, color="#5F5E5A"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0,
                                                            shrinkA=0, shrinkB=0, mutation_scale=12))
    return box, arrow


# 1. end-to-end flow: data -> five model lanes -> scoring -> answer
fig, ax = plt.subplots(figsize=(17, 17))
ax.set_xlim(0, 100); ax.set_ylim(0, 93); ax.axis("off")
box, arrow = helpers(ax)
ax.text(50, 92.3, "Final pipeline (2026-12-06, class-GPU rounds 1–6): every step done; main GPT 3.36M; GARCHs refit monthly",
        ha="center", va="center", fontsize=12.5, weight="bold", color="#2C2C2A")
box(22, 78, 89.5, 4.2, "data", "Kenneth French 49 Industry Portfolios", "daily, value-weighted returns (%), 1926-07 to 2026-09")
arrow(50, 85.3, 50, 83.3)
box(14, 86, 83.3, 5.6, "data", "Split by time",
    "Train ≤ 2010 (the only data the GPT and tokenizer learn from)   |   Validation 2011–2015 (every choice)\n"
    "Test 2016-01 → 2026-09 (scoring only)   ·   GARCH alone refits on the 10 years before each month")
lanes = [(1, 16.5, "rw", "Random walk (floor)"), (18, 36, "g11", "GARCH(1,1)-t (benchmark)"),
         (37.5, 55.5, "garch", "GARCH(p,q)-t"), (57, 73, "chronos", "Public Chronos (part a)"),
         (74.5, 99, "gpt", "Our GPT from scratch (part b)")]
for x0, x1, kind, name in lanes:
    arrow(50, 77.7, (x0 + x1) / 2, 75.9)
    box(x0, x1, 75.9, 2.6, kind, name, done=False)
steps = {
    "rw": [("σ from past 252 days", "rolling std,\nreturns up to t−1"),
           ("Normal, mean 0", "quantiles =\nσ × normal quantiles")],
    "g11": [("Order (1,1), all 49", "the brief's model;\nno order search"),
            ("1e Refit every month", "on the 2,520 returns (10 y)\nbefore the month; Student-t"),
            ("Filter the month", "fixed parameters;\nσ_t uses returns up to t−1"),
            ("Student-t quantiles", "test CRPS 0.8060\nQLIKE 1.5905")],
    "garch": [("1_data BIC order, ≤ 2010", "p, q ∈ 1..7 per industry\np = 1, q = 1–7"),
              ("1f / 1g: refit every month", "1f: ≤ 2010 orders · 1g: q by BIC\non each window (q = 1 in 99%)"),
              ("Validation picks the design", "QLIKE 1.31222 (1f) vs 1.31256 (1g)\n→ garch_pq = garch_rolling"),
              ("Student-t quantiles", "test CRPS 0.8060\nQLIKE 1.5901 (level with 1,1)")],
    "chronos": [("chronos-t5 tiny / mini", "8M / 20M parameters,\npretrained by others"),
                ("Context: past 512 days", "Chronos's own\nmean scaling"),
                ("Next-token probabilities", "→ exact mean, σ, quantiles\nmini: CRPS 0.8157")],
    "gpt": [("1b Tokenizer", "÷ industry scale, + small noise,\none of 246 bins per day (V = 256)"),
            ("2 Step sizes", "5 peaks × 2 sizes, lowest validation\n→ peak learning rate for any N"),
            ("3 Scaling laws", "V = 256 won (1.560 · 1.563 · 1.568);\nfit best 12K; runs flatten at ≈ 3M"),
            ("4b Architectures", "three sizes, shape 64:\n99K · 3.36M · 10.9M"),
            ("5b Train three GPTs", "keep lowest-validation checkpoint\nval 3.6974 · 3.6847 (main) · 3.6865"),
            ("6b Forecasts", "512 days → softmax → mean, σ, quantiles\nmain 3.36M: CRPS 0.8082, QLIKE 1.5686")],
}
TOP, H, GAP, MERGE = 72.2, 5.4, 1.4, 25.4
for x0, x1, kind, _ in lanes:
    cx = (x0 + x1) / 2
    for i, (t, b) in enumerate(steps[kind]):
        top = TOP - i * (H + GAP)
        if i:
            arrow(cx, top + GAP, cx, top)
        bottom = box(x0 + 0.5, x1 - 0.5, top, H, kind, t, b, size=9.5)
    arrow(cx, bottom, cx, MERGE + 0.1, C[kind][1])
box(8, 92, MERGE, 4.2, "eval", "8_final: one forecast table per model, the same 132,349 test industry-days",
    "rw · garch11_rolling · garch_rolling · chronos tiny / mini · gpt_base 99K / 3.36M (main) / 10.9M")
for x0, x1, t, b in [(4, 33, "Scores", "CRPS · Cov90 / Cov95 · QLIKE\nhit rate · leftover clustering"),
                     (35.5, 64.5, "Diebold–Mariano tests", "vs GARCH(1,1), GARCH(p,q), RW\npooled and per industry, Newey–West"),
                     (67, 96, "Volatility plot", "predicted σ vs realised |r|\n2016 → 2020")]:
    arrow((x0 + x1) / 2, MERGE - 4.2, (x0 + x1) / 2, 19.2)
    box(x0, x1, 19.2, 5.0, "eval", t, b)
    arrow((x0 + x1) / 2, 14.2, 50, 12.4)
box(12, 88, 12.4, 6.6, "data", "Answer",
    "Volatility: GPT 3.36M beats GARCH(1,1) on QLIKE by 1.4% (DM −5.32, p < 0.001; 31 of 49 industries better, none worse)\n"
    "Distribution: tie on CRPS (3.36M +0.28%, 10.9M −0.09%, both n.s.) · Chronos loses to GARCH, beats RW\n"
    "Direction: no model predicts it (hit rates 0.50–0.53) · GARCH leaves less clustering (6% vs 12%)", gap=1.6)
ax.text(50, 4.0, "Removed on the way: GARCH fitted once on ≤ 2010 (1d) · step 7 fine-tuning (not required by the brief)",
        ha="center", fontsize=10, color="#5F5E5A", style="italic")
fig.savefig("end_to_end_flow_final.png", dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 2. project structure: notebook -> what it saves, by GPU round
fig, ax = plt.subplots(figsize=(13, 13.2))
ax.set_xlim(-7, 100); ax.set_ylim(11, 112); ax.axis("off")
box, arrow = helpers(ax)
ax.text(50, 111, "P4v4 project structure, final (three base GPTs, rolling GARCHs)", ha="center", fontsize=15,
        weight="bold", color="#2C2C2A")
ax.text(50, 109.2, "each box: notebook → what it saves in outputs/ · results of each round in from_gpu/roundN",
        ha="center", fontsize=10, color="#5F5E5A")
for y0, y1, label in [(107.5, 91.5, "Round 1"), (89.0, 70.0, "Rounds\n2–3"), (64.0, 51.5, "forecasts\n(rounds\n1–6)"),
                      (47.5, 31.0, "Round 6"), (28.5, 13.0, "local")]:
    ax.plot([-6.5, -6.5], [y1, y0], color="#B4B2A9", lw=3, solid_capstyle="round")
    ax.text(-5.6, (y0 + y1) / 2, label, ha="left", va="center", fontsize=9, color="#5F5E5A", weight="bold")
box(30, 92, 107.5, 3.6, "data", "config.yaml", "architectures.sizes: 1×64, 4×256, 6×384 · garch.rolling: window 2520, search q 1..7",
    done=False, gap=1.3)
for x0, x1, kind, t, b in [(8, 37, "data", "1_data", "returns, splits, tokenizer;\n≤ 2010 BIC orders, rw forecasts"),
                           (40, 64, "gpt", "2_step_sizes", "peak learning rates\n1e-3 (148K) · 3e-4 (3.55M)"),
                           (67, 98, "gpt", "3_scaling_laws", "V = 256 · 20-run grid · our fit\n→ choices.json, grid.csv")]:
    box(x0, x1, 101.5, 7.0, kind, t, b, gap=2.0)
arrow(37, 98, 40, 98); arrow(64, 98, 67, 98)
arrow(82.5, 94.5, 82.5, 89.0)
box(44, 98, 89.0, 5.2, "gpt", "4b_architectures", "three shapes → choices.json (99K, 3.36M, 10.9M)", gap=1.8)
for x0, x1, name, shape in [(44, 61, "99K", "1 block × width 64"), (62.5, 79.5, "3.36M (main)", "4 blocks × width 256"),
                            (81, 98, "10.9M", "6 blocks × width 384")]:
    cx = (x0 + x1) / 2
    arrow(cx, 83.8, cx, 81.6)
    box(x0, x1, 81.6, 8.6, "gpt", "5b: " + name, shape + "\nlowest-validation\ncheckpoint kept", size=10, gap=2.4)
    arrow(cx, 73.0, cx, 61.6)
    box(x0, x1, 61.6, 8.0, "gpt", "6b: gpt_base_" + name.split()[0], "forecast from next-token\nprobabilities",
        size=9, gap=2.4)
    arrow(cx, 53.6, cx, 45.6, C["gpt"][1])
arrow(12, 94.5, 12, 61.6); arrow(21.25, 94.5, 21.25, 61.6); arrow(30.4, 94.5, 30.4, 61.6)
for x0, x1, kind, t, b in [(8, 16.0, "rw", "rw", "σ of past\n252 days"),
                           (17.2, 25.3, "g11", "1e", "GARCH(1,1)\nrefit\nmonthly"),
                           (26.4, 34.5, "garch", "1f · 1g", "GARCH(p,q)\nrefit,\nval. pick"),
                           (35.6, 43.2, "chronos", "chronos", "tiny / mini\npublic, 6b")]:
    box(x0, x1, 61.6, 8.0, kind, t, b, size=9.0, gap=2.2)
    arrow((x0 + x1) / 2, 53.6, (x0 + x1) / 2, 45.6, C[kind][1])
box(8, 98, 45.6, 6.4, "eval", "8_final: one table, every model",
    "CRPS · Cov90 / Cov95 · QLIKE · hit rate · leftover clustering · Diebold–Mariano vs GARCH(1,1), GARCH(p,q), RW\n"
    "→ 8_final/: test_scores.csv, test_dm_tests.csv, test_vol_vs_absret.png", gap=1.8)
ax.text(53, 37.0, "main model (3.36M) and GARCH(p,q) design picked on validation (2011–15), never on test scores",
        ha="center", fontsize=9.5, color=C["eval"][2], style="italic")
arrow(30, 39.2, 30, 28.5); arrow(75, 39.2, 75, 28.5)
box(8, 52, 28.5, 7.0, "gpt", "demo.ipynb", "trained 3.36M on a laptop CPU vs rolling GARCH(1,1)\n(demo/gpt_base_3.36M.pt)", gap=2.0)
box(55, 98, 28.5, 7.0, "eval", "report/ · ../Submission/", "make_figures_r6.py → figures_r6/; P4v4_report.pdf;\nP4_final_report.pdf", gap=2.0)
box(8, 52, 18.5, 5.0, "gpt", "4_architecture · 5_train_base · 6_base_model", "single-size originals, unchanged",
    kept=True, done=False, size=9.5, gap=1.9)
box(55, 98, 18.5, 5.0, "data", "from_gpu/round1 … round6", "results copied back from the class GPU", size=9.5, gap=1.9)
fig.savefig("project_structure_final.png", dpi=170, bbox_inches="tight", facecolor="white")
print("wrote end_to_end_flow_final.png, project_structure_final.png")
