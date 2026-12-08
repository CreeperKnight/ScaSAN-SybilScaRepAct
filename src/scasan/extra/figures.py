"""Render the three extra manuscript figures from measured CSV tables."""

import argparse
from pathlib import Path
import matplotlib as mpl

mpl.use("pdf")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
import pandas as pd

ROOT = Path.cwd()

# Mathtext embeds the sans-serif text around xi. Register the system copies
# explicitly in case Matplotlib's font cache predates their installation.
for font in font_manager.findSystemFonts():
    if Path(font).name.lower() in {"arial.ttf", "arial_bold.ttf", "arialbd.ttf"}:
        font_manager.fontManager.addfont(font)

# Physical units from the half-column panels in the manuscript PDF.
mpl.rcParams.update(
    {
        "pdf.use14corefonts": True,
        "pdf.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.weight": "bold",
        "font.size": 6.0,
        "axes.labelsize": 6.0,
        "axes.labelweight": "bold",
        "axes.linewidth": 0.25,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "xtick.major.size": 1.25,
        "ytick.major.size": 1.25,
        "xtick.major.width": 0.25,
        "ytick.major.width": 0.25,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.pad": 1.6,
        "ytick.major.pad": 1.8,
        "axes.labelpad": 1.8,
        "lines.scale_dashes": False,
        "mathtext.fontset": "cm",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "legend.fontsize": 6.0,
        "axes.grid": False,
    }
)


def make(captions, two_line=False):
    width, height = 256, (137 if two_line else 130)
    fig = plt.figure(figsize=(width / 72, height / 72))
    axes = []
    for x, caption in zip((27, 150), captions):
        ax = fig.add_axes([x / width, 37 / height, 94 / width, 74 / height])
        axes.append(ax)
        fig.text(
            (x + 47) / width,
            6.5 / height,
            caption,
            ha="center",
            va="bottom",
            family="Times",
            fontweight="normal",
            fontsize=8,
        )
    return fig, axes


def curve(ax, x, y, label, marker):
    ax.plot(
        x,
        y,
        label=label,
        color="black",
        linewidth=0.60,
        linestyle=(0, (1.2, 1.2)),
        dash_capstyle="butt",
        marker=marker,
        markersize=4.2,
        markeredgewidth=1.12,
        markeredgecolor="black",
        markerfacecolor="white",
    )


def save(fig, ax, output, name, ncol):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.951),
        ncol=ncol,
        borderaxespad=0,
        handlelength=1.3,
        handletextpad=0.38,
        columnspacing=1.5,
        labelspacing=0.2,
        borderpad=0,
    )
    fig.savefig(output / name, metadata={"Title": name[:-4].replace("_", " ").title()})
    plt.close(fig)


def five_draws(frame, x, methods, ticks, metrics):
    # Each point is the mean of exactly the same five graph/seed draws for the methods.
    for method in methods:
        part = frame[frame.method == method]
        assert set(part[x]) == set(ticks)
        assert all(
            len(g) == 5 and set(g["repeat"]) == set(range(5))
            for _, g in part.groupby(x)
        )
    assert (frame.groupby([x, "repeat"]).graph_id.nunique() == 1).all()
    return frame.groupby(["method", x])[metrics].mean()


METHODS = (
    ("agg_sra", "SybilScaRepAct", "o"),
    ("raw_san", "SybilSocActNet", "^"),
    ("friendship", "SybilFriendship", "s"),
)


def activity_scaling(summary, output):
    scale = pd.read_csv(summary / "scale_activity.csv")
    scale = scale.loc[
        (scale.track == "T3") & (scale.criterion == "residual")
    ].set_index(["method", "mechanism", "factor"])
    assert scale.index.is_unique
    factors = (1, 2, 4, 8)
    fig, (time_ax, mem_ax) = make(
        ("(a) Propagation time.", "(b) Peak memory."), two_line=True
    )
    for method, mechanism, label, marker in [
        ("raw_san", "new_relations", "Optimized SAN\n(new relations)", "^"),
        ("agg_sra", "new_relations", "ScaRepAct\n(new relations)", "o"),
        ("agg_sra", "repeat_existing", "ScaRepAct\n(repeated relations)", "D"),
    ]:
        # No additional events or relations at 1x: both mechanisms share this one baseline.
        point = scale.loc[
            [(method, "repeat_existing" if f == 1 else mechanism, f) for f in factors]
        ]
        assert (point.propagation_seconds_count == 5).all() and (
            point.peak_rss_bytes_count == 5
        ).all()
        curve(time_ax, factors, point.propagation_seconds_median, label, marker)
        curve(mem_ax, factors, point.peak_rss_bytes_median / (2**20), label, marker)
    for ax in (time_ax, mem_ax):
        ax.set(xlim=(0.5, 8.5), xlabel="Activity scale")
        ax.set_xticks(factors, ["1×", "2×", "4×", "8×"])
    time_ax.set(yscale="log", ylim=(0.08, 3), ylabel="Propagation time (s, log scale)")
    time_ax.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    time_ax.yaxis.set_minor_locator(ticker.NullLocator())
    mem_ax.set(
        ylim=(0, 1000), yticks=[0, 250, 500, 750, 1000], ylabel="Peak memory (MiB)"
    )
    save(fig, time_ax, output, "activity_scaling.pdf", 3)


def incoming_stress(summary, output):
    stress = pd.read_csv(summary / "incoming_stress.csv")
    fig, axes = make(("(a) 3,200 added friendships.", "(b) 12,800 added friendships."))
    xis = [0.00128, 0.00256, 0.00512, 0.01024]
    for ax, scenario in zip(axes, ("D", "F")):
        names = [m for m, _, _ in METHODS]
        view = stress[
            (stress.scenario == scenario)
            & (stress.strategy == "low_activity")
            & stress.method.isin(names)
        ]
        avg = five_draws(view, "xi", names, xis, ["roc_auc"])
        for method, label, marker in METHODS:
            curve(ax, xis, avg.loc[method].loc[xis, "roc_auc"], label, marker)
        ax.set(
            xlim=(0, 0.012),
            ylim=(0.1, 0.72),
            ylabel="AUC",
            xlabel=r"Incoming attack strength, $\xi$",
        )
        ax.set_xticks([0, 0.004, 0.008, 0.012], ["0", "0.004", "0.008", "0.012"])
        ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    save(fig, axes[0], output, "incoming_stress.pdf", 3)


def review_budget(summary, output):
    reviews = pd.read_csv(summary / "review_budget_metrics.csv")
    names = [m for m, _, _ in METHODS[:2]]
    view = reviews[
        (reviews.scenario == "D")
        & (reviews.study == "core")
        & reviews.budget.str.endswith("%")
        & reviews.method.isin(names)
        & reviews.valid
    ].copy()
    view["percent"] = view.budget.str.rstrip("%").astype(float)
    budgets = [0.1, 0.5, 1, 2, 5, 10, 20]
    avg = five_draws(view, "percent", names, budgets, ["precision", "recall"])
    fig, axes = make(("(a) Precision at each budget.", "(b) Recall at each budget."))
    for ax, metric, maxval in zip(axes, ("precision", "recall"), (10, 100)):
        for method, label, marker in METHODS[:2]:
            curve(
                ax, budgets, 100 * avg.loc[method].loc[budgets, metric], label, marker
            )
        ax.set(
            xscale="log",
            xlim=(0.075, 26),
            ylim=(-0.045 * maxval, maxval),
            xlabel="Inspection budget (%)",
            ylabel=f"{metric.capitalize()} (%)",
        )
        ax.set_xticks(budgets, ["0.1", "0.5", "1", "2", "5", "10", "20"])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_yticks(np.linspace(0, maxval, 6))
    save(fig, axes[0], output, "review_budget.pdf", 2)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scasan-extra figures", description=__doc__)
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=ROOT / "extra/results",
        help="directory containing the three analysis summary CSV files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "figure/extra",
        help="directory for the three PDF figures",
    )
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    for draw in (activity_scaling, incoming_stress, review_budget):
        draw(args.summary_dir, args.output)
        print(args.output / (draw.__name__ + ".pdf"))


if __name__ == "__main__":
    main()
