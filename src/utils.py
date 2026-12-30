from pathlib import Path

import matplotlib.pyplot as plt


def style_plots():
    plt.rcParams.update({"figure.figsize": (8, 4), "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.2, "font.size": 11})


def locate_training_input():
    for root in [Path("data"), Path("/kaggle/input/jane-street-real-time-market-data-forecasting"),
                 Path("/kaggle/input/competitions/jane-street-real-time-market-data-forecasting")]:
        if (root / "train.parquet").exists() or (root / "train.csv").is_file():
            return root
    return Path("data")


def plot_date_blocks(blocks, title):
    """Compare the models on the same date ranges, with zero as the reference."""
    colors = {"Weighted Ridge": "#276865", "Weighted boosting": "#ad491f"}
    names = [name for name in colors if name in blocks]
    dates = [f"{a}–{b}" for a, b in zip(blocks["First date"], blocks["Last date"])]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    height = 0.68 / len(names)
    for k, name in enumerate(names):
        positions = [i + (k - (len(names) - 1) / 2) * height for i in range(len(blocks))]
        bars = ax.barh(positions, blocks[name], height=height * 0.9, color=colors[name], label=name)
        ax.bar_label(bars, fmt="%.6f", padding=5, fontsize=10)
    ax.set_yticks(range(len(dates)), dates)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.axvline(0, color="#374452", linewidth=1)
    ax.margins(x=0.2)
    ax.set(title=title, xlabel="Weighted zero-mean R²", ylabel="Validation dates")
    if len(names) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    return fig


def plot_partition_scores(scores, selected):
    """Show validation and test on a common scale, keeping the same model order."""
    colors = {"Ridge": "#12665e", selected: "#b74b20"}
    palette = [colors.get(label, "#8298ad") for label in scores.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    limit = scores[["Validation", "Test"]].max().max() * 1.32
    for ax, split, dates in zip(axes, ["Validation", "Test"], ["510–679", "680–849"]):
        bars = ax.barh(scores.index, scores[split], height=0.6, color=palette)
        labels = ax.bar_label(bars, fmt="%.6f", padding=5, fontsize=10, color="#273d51")
        winner = scores[split].idxmax()
        best = labels[scores.index.get_loc(winner)]
        best.set_weight("bold")
        best.set_color(colors.get(winner, "#273d51"))
        ax.set_title(f"{split}  ·  dates {dates}", loc="left", pad=12, weight="bold")
        ax.set_xlim(0, limit)
        ax.set_xlabel("Weighted zero-mean R²", labelpad=8)
        ax.grid(False, axis="y")
        ax.spines[["bottom", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=7)
    axes[0].invert_yaxis()
    for label in axes[0].get_yticklabels():
        if label.get_text() in colors:
            label.set_color(colors[label.get_text()])
            label.set_weight("bold")
    return fig


def plot_test_contributions(blocks, selected):
    """Break down the pooled R² gap by each period's share of target energy."""
    labels = [f"{start}–{end}    {share:.1%}"
              for start, end, share in zip(blocks.begin, blocks.end, blocks.energy_share)]
    values = blocks["Contribution"]
    fig, ax = plt.subplots(figsize=(10.7, 4), layout="constrained")
    colors = ["#12665e" if v < 0 else "#b74b20" for v in values]
    bars = ax.barh(labels, values, height=0.52, color=colors)
    ax.bar_label(bars, fmt="%+.7f", padding=6, color="#273d51", fontsize=10)
    ax.invert_yaxis()
    ax.axvline(0, color="#354a60", linewidth=1)
    ax.margins(x=0.22, y=0.15)
    fig.suptitle(f"Contribution to test R² difference  ·  {selected} minus Ridge", weight="bold")
    ax.set_title("Percentages show each period’s share of the weighted sum of squared targets.",
                 fontsize=11, color="#435c70", pad=10, loc="center")
    ax.set_xlabel("Negative values favor Ridge. Positive values favor " + selected + ".",
                  labelpad=12)
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.grid(False, axis="y")
    return fig
