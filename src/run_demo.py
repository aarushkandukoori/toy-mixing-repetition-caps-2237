"""Entry point. Toy illustration on synthetic data: repetition caps in data mixing.

Inspired by Chen et al., Olmix: A Framework for Data Mixing Throughout LM
Development (arXiv:2602.12237).

Setup (all choices are this toy's own):
  * Five synthetic domains with finite unique tokens, three synthetic tasks.
  * A plan is the mix that minimizes a repetition-free predictor, the view a
    planner gets from small proxy runs that never repeat data. A plan may add
    a cap on epochs per domain.
  * Each plan is scored with the true toy loss, where repeated tokens are
    worth less than fresh ones. The gap is measured against the best mix for
    the true toy loss, as a percent of that mix's reducible loss.

All computation uses the Python standard library only. The figure is drawn
with matplotlib if it is installed, otherwise with a built-in PNG writer
(src/simple_png.py). Either way results/results.json is identical.
From the repo root:
    python3 src/run_demo.py
"""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_mix as tm  # noqa: E402
import simple_png as sp  # noqa: E402

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    HAVE_MPL = True
except Exception:  # matplotlib (or its numpy dependency) unavailable
    HAVE_MPL = False

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results")

CAPS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]
PANEL_BUDGETS = [100.0, 300.0, 1000.0]
SWEEP_BUDGETS = [10.0 ** (1.0 + 2.0 * i / 8.0) for i in range(9)]  # 10 .. 1000
WORLD_SEEDS = [1, 2, 3, 4, 5, 6]
CHECK_BUDGET = 1000.0
NOCAP_X = 64.0  # where the uncapped point is drawn on the log axis


def argmin(values):
    """Index of the first smallest value."""
    return min(range(len(values)), key=values.__getitem__)


def pct_gap(loss, ref_loss):
    """Excess true loss as a percent of the reference mix's reducible loss."""
    return 100.0 * (loss - ref_loss) / (ref_loss - tm.IRREDUCIBLE)


def cap_sweep(world, budget):
    """Score capped and uncapped plans against the best mix for the true loss."""
    w_ref = tm.optimize_mix(budget, world, aware=True)
    ref = tm.mix_loss(w_ref, budget, world, aware=True)
    gaps = []
    for cap in CAPS:
        w = tm.optimize_mix(budget, world, aware=False, cap_epochs=cap)
        gaps.append(pct_gap(tm.mix_loss(w, budget, world, aware=True), ref))
    w_plan = tm.optimize_mix(budget, world, aware=False)
    gap_nocap = pct_gap(tm.mix_loss(w_plan, budget, world, aware=True), ref)
    return {"w_ref": w_ref, "w_plan": w_plan, "gaps": gaps, "gap_nocap": gap_nocap}


def make_figure_mpl(panel, ep_plan, ep_ref, path):
    """Panel a: gap vs cap. Panel b: epochs demanded vs budget (matplotlib)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.6))
    styles = [("o", "-", "black"), ("s", "--", "dimgray"), ("^", ":", "black")]
    for b, (mk, ls, col) in zip(PANEL_BUDGETS, styles):
        res = panel[b]
        ax1.plot(CAPS, res["gaps"], marker=mk, linestyle=ls, color=col,
                 markersize=4, label=f"budget {b:g}")
        ax1.plot([NOCAP_X], [res["gap_nocap"]], marker=mk, color=col,
                 markerfacecolor="white", linestyle="none", markersize=6)
    ax1.set_xscale("log")
    ax1.set_xticks([1, 2, 4, 8, 16, 32, NOCAP_X])
    ax1.set_xticklabels(["1", "2", "4", "8", "16", "32", "none"])
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.set_xlabel("cap on epochs per domain")
    ax1.set_ylabel("excess loss, % of reducible loss")
    ax1.set_title("a) plan quality vs repetition cap", fontsize=9)
    ax1.legend(fontsize=7, frameon=False)
    ax1.grid(alpha=0.3)

    ax2.loglog(SWEEP_BUDGETS, ep_plan, "o-", color="black", markersize=4,
               label="uncapped plan (repetition-free predictor)")
    ax2.loglog(SWEEP_BUDGETS, ep_ref, "s--", color="dimgray", markersize=4,
               label="best mix for true toy loss")
    ax2.axhline(1.0, color="black", linestyle=":", linewidth=1, label="one pass")
    ax2.set_xlabel("training budget (toy tokens)")
    ax2.set_ylabel("max epochs over domains")
    ax2.set_title("b) repeats each mix asks for", fontsize=9)
    ax2.legend(fontsize=7, frameon=False)
    ax2.grid(alpha=0.3, which="both")

    fig.suptitle("Repetition caps in a toy mixing problem (synthetic data)",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _legend(canvas, x, y, entries):
    """entries: (marker, dash, color, filled, show_line, label)."""
    for i, (mk, dash, col, filled, show_line, label) in enumerate(entries):
        yy = y + 24 * i
        if show_line:
            canvas.line(x, yy, x + 40, yy, col, width=2, dash=dash)
        if mk:
            canvas.marker(x + 20, yy, mk, col, filled)
        canvas.text(x + 52, yy - 7, label)


def make_figure_png(panel, ep_plan, ep_ref, path):
    """Same two panels, drawn with the standard-library PNG writer."""
    width, height = 1100, 660
    c = sp.Canvas(width, height)
    c.text(width / 2.0, 14, "Repetition caps in a toy mixing problem (synthetic data)",
           align="center")

    # Panel a: gap vs cap.
    vals = [g for b in PANEL_BUDGETS for g in panel[b]["gaps"] + [panel[b]["gap_nocap"]]]
    lo, hi = min(vals), max(vals)
    pad = 0.06 * (hi - lo) if hi > lo else 1.0
    ylim = (lo - pad, hi + pad)
    box_a = (110, 80, 520, 430)
    ax = sp.Axes(c, box_a, (0.8, 90.0), ylim, xlog=True)
    yt, yl = sp.nice_ticks(*ylim)
    ax.frame([1, 2, 4, 8, 16, 32, NOCAP_X], ["1", "2", "4", "8", "16", "32", "none"],
             yt, yl, "cap on epochs per domain", "excess loss (% of reducible)",
             "a) plan quality vs repetition cap")
    styles = [("o", None, sp.BLACK), ("s", (8, 5), sp.GRAY), ("^", (2, 4), sp.BLACK)]
    entries = []
    for b, (mk, dash, col) in zip(PANEL_BUDGETS, styles):
        ax.plot(CAPS, panel[b]["gaps"], col, marker=mk, dash=dash)
        ax.plot([NOCAP_X], [panel[b]["gap_nocap"]], col, marker=mk, filled=False, line=False)
        entries.append((mk, dash, col, True, True, f"budget {b:g}"))
    entries.append(("o", None, sp.BLACK, False, False, "open marker = no cap"))
    _legend(c, box_a[0], box_a[3] + 66, entries)

    # Panel b: epochs asked for vs budget.
    yvals = ep_plan + ep_ref + [1.0]
    ylim_b = (min(yvals) / 1.6, max(yvals) * 1.6)
    xlim_b = (SWEEP_BUDGETS[0] / 1.3, SWEEP_BUDGETS[-1] * 1.3)
    box_b = (660, 80, 1070, 430)
    ax2 = sp.Axes(c, box_b, xlim_b, ylim_b, xlog=True, ylog=True)
    xt, xl = sp.decade_ticks(*xlim_b)
    yt, yl = sp.decade_ticks(*ylim_b)
    ax2.frame(xt, xl, yt, yl, "training budget (toy tokens)", "max epochs over domains",
              "b) repeats each mix asks for")
    ax2.plot(list(xlim_b), [1.0, 1.0], sp.BLACK, dash=(2, 4))
    ax2.plot(SWEEP_BUDGETS, ep_plan, sp.BLACK, marker="o")
    ax2.plot(SWEEP_BUDGETS, ep_ref, sp.GRAY, marker="s", dash=(8, 5))
    _legend(c, box_b[0], box_b[3] + 66, [
        ("o", None, sp.BLACK, True, True, "uncapped plan"),
        ("s", (8, 5), sp.GRAY, True, True, "best mix, true toy loss"),
        (None, (2, 4), sp.BLACK, True, True, "one pass"),
    ])

    c.text(width / 2.0, height - 30,
           "Synthetic data. Plan = minimizer of the repetition-free predictor.",
           color=sp.GRAY, align="center")
    c.save(path)


def main():
    """Run all sweeps, print a summary, write results.json and figure.png."""
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    world = tm.base_world()

    # 1. Cap sweep in the base world at three budgets.
    panel = {b: cap_sweep(world, b) for b in PANEL_BUDGETS}

    # 2. Epochs asked for by the uncapped plan and the best mix, across budgets.
    ep_plan, ep_ref = [], []
    for b in SWEEP_BUDGETS:
        w_plan = tm.optimize_mix(b, world, aware=False)
        w_ref = tm.optimize_mix(b, world, aware=True)
        ep_plan.append(tm.max_epochs(w_plan, b, world))
        ep_ref.append(tm.max_epochs(w_ref, b, world))

    # 3. Same cap sweep at the largest budget in randomly jittered worlds.
    best_caps, helps = [], 0
    for seed in WORLD_SEEDS:
        res = cap_sweep(tm.jittered_world(seed), CHECK_BUDGET)
        i = argmin(res["gaps"])
        best_caps.append(CAPS[i])
        if res["gaps"][i] < res["gap_nocap"] - 1e-6:
            helps += 1

    small, big = panel[100.0], panel[1000.0]
    i_big = argmin(big["gaps"])
    i_small = argmin(small["gaps"])
    results = {
        "max_epochs_plan_T100": round(tm.max_epochs(small["w_plan"], 100.0, world), 3),
        "max_epochs_plan_T1000": round(tm.max_epochs(big["w_plan"], 1000.0, world), 3),
        "max_epochs_ref_T1000": round(tm.max_epochs(big["w_ref"], 1000.0, world), 3),
        "gap_pct_nocap_T100": round(small["gap_nocap"], 4),
        "gap_pct_nocap_T1000": round(big["gap_nocap"], 4),
        "gap_pct_cap1_T1000": round(big["gaps"][0], 4),
        "best_cap_T100": CAPS[i_small],
        "best_cap_T1000": CAPS[i_big],
        "gap_pct_bestcap_T1000": round(big["gaps"][i_big], 4),
        "worlds_checked": len(WORLD_SEEDS),
        "worlds_cap_helps": helps,
        "worlds_median_best_cap": float(statistics.median(best_caps)),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    fig_path = os.path.join(OUT_DIR, "figure.png")
    if HAVE_MPL:
        make_figure_mpl(panel, ep_plan, ep_ref, fig_path)
        renderer = "matplotlib"
    else:
        make_figure_png(panel, ep_plan, ep_ref, fig_path)
        renderer = "built-in PNG writer (matplotlib not installed)"

    drift = max(abs(a - b) for a, b in zip(small["w_plan"], big["w_plan"]))
    print("Toy data mixing with finite domains (synthetic data)")
    print("uncapped plan weights: " + ", ".join(
        f"{d}={x:.3f}" for d, x in zip(tm.DOMAINS, big["w_plan"])))
    print(f"plan weight drift between budgets 100 and 1000: {drift:.1e}")
    for b in PANEL_BUDGETS:
        r = panel[b]
        j = argmin(r["gaps"])
        print(f"budget {b:g}: max epochs plan {tm.max_epochs(r['w_plan'], b, world):.2f}, "
              f"best mix {tm.max_epochs(r['w_ref'], b, world):.2f}, "
              f"gap uncapped {r['gap_nocap']:.3f}%, gap cap 1 {r['gaps'][0]:.3f}%, "
              f"best cap {CAPS[j]:g} with gap {r['gaps'][j]:.3f}%")
    print(f"jittered worlds at budget {CHECK_BUDGET:g}: a cap helps in "
          f"{helps}/{len(WORLD_SEEDS)}, best caps {best_caps}")
    print(f"figure drawn with {renderer}")
    print(f"wrote results/results.json and results/figure.png in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
