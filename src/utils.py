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


def plot_partition_scores(scores, selected, date_ranges=("510–679", "680–849")):
    """Show validation and test on a common scale, keeping the same model order."""
    colors = {"Ridge": "#12665e", selected: "#b74b20"}
    palette = [colors.get(label, "#8298ad") for label in scores.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    values = scores[["Validation", "Test"]]
    low, high = min(0, values.min().min()), max(0, values.max().max())
    span = high - low or 1.0
    limits = (low - 0.38 * span if low < 0 else 0, high + 0.32 * span)
    for ax, split, dates in zip(axes, ["Validation", "Test"], date_ranges):
        bars = ax.barh(scores.index, scores[split], height=0.6, color=palette)
        labels = ax.bar_label(bars, fmt="%.6f", padding=5, fontsize=10, color="#273d51")
        winner = scores[split].idxmax()
        best = labels[scores.index.get_loc(winner)]
        best.set_weight("bold")
        best.set_color(colors.get(winner, "#273d51"))
        ax.set_title(f"{split}  ·  dates {dates}", loc="left", pad=12, weight="bold")
        ax.set_xlim(*limits)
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


def plot_tree_diagnostics(grid, scores):
    """Contrast checkpoint gains with the gap between training and validation."""
    fig, (curve, gap) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    ridge = scores.loc["Ridge", "Validation"]
    curve.axhline(ridge, color="#12665e", linestyle="--", label="Ridge")
    curve.plot(grid.index, grid["Raw"], "o-", color="#315a86", lw=2.4, label="Raw")
    for n in [60, 100]:
        value = grid.loc[n, "Raw"]
        curve.annotate(f"{value:.6f}", (n, value), xytext=(0, 10),
                       textcoords="offset points", ha="center", color="#234469")
    curve.set_xticks(grid.index)
    curve.set(xlabel="Trees", ylabel="Validation R²")
    curve.margins(x=0.14, y=0.19)
    curve.legend(loc="upper left", frameon=False)
    curve.set_title("Validation on the 79 original inputs", loc="left", weight="bold", pad=12)

    names = ["Ridge", "Raw/60", "Raw/100", "Count/100"]
    values = (scores.Train - scores.Validation).loc[names]
    colors = ["#12665e", "#8298ad", "#315a86", "#b74b20"]
    bars = gap.barh(names, values, color=colors, height=0.55)
    gap.bar_label(bars, fmt="%.6f", padding=5, fontsize=10)
    gap.invert_yaxis()
    gap.margins(x=0.32)
    gap.grid(False, axis="y")
    gap.set_xlabel("Training R² minus validation R²")
    gap.set_title("Gap between periods", loc="left", weight="bold", pad=12)
    return fig


def plot_feature_stability(scores, stability):
    """Compare added inputs at 100 trees, then show the four-block score ranges."""
    fig, (effect, spread) = plt.subplots(1, 2, figsize=(11.5, 4), layout="constrained")
    variants = ["Count/100", "Magnitude/100", "Both/100"]
    for split, offset, color in [("Validation", -0.16, "#8ea7bb"), ("Test", 0.16, "#264e74")]:
        delta = scores.loc[variants, split] - scores.loc["Raw/100", split]
        bars = effect.barh([i + offset for i in range(len(delta))], delta,
                           height=0.27, color=color, label=split)
        effect.bar_label(bars, fmt="%+.7f", padding=4, fontsize=9)
    effect.set_yticks(range(3), ["Count", "Magnitude", "Both"])
    effect.invert_yaxis()
    effect.axvline(0, lw=1, color="#405465")
    effect.margins(x=0.41)
    effect.set_xticks([])
    effect.set_title("R² change from Raw/100", loc="left", weight="bold", pad=12)
    effect.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False)

    names = ["Ridge", "Raw/60", "Raw/100", "Count/100"]
    colors = ["#12665e", "#8298ad", "#315a86", "#b74b20"]
    rows = stability.loc[names]
    spread.hlines(names, rows.Lowest, rows.Highest, colors=colors, linewidth=4)
    for field in ["Lowest", "Highest"]:
        spread.scatter(rows[field], names, color=colors, marker="|", s=130, linewidths=2)
    spread.scatter(rows.Pooled, names, color=colors, edgecolor="white", s=100, zorder=3)
    spread.invert_yaxis()
    spread.grid(False, axis="y")
    spread.margins(x=0.09, y=0.18)
    spread.set_xlabel("Test R²   ·   Dots show pooled scores", labelpad=9)
    spread.set_title("Lowest to highest block R²", loc="left", weight="bold", pad=12)
    for ax in (effect, spread):
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0, pad=7)
    return fig


def save_experiment_plots(report, output_dir):
    """Render the four Assignment 2 figures from one run's aggregate results."""
    import pandas as pd

    from .partition_study import CHECKPOINTS, summarize_stability

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame({
        split.title(): report[split] for split in ("train", "validation", "test")
    }).loc[list(report["test"])]
    validation = report["validation"]
    grid = pd.DataFrame({"Raw": [validation[f"Raw/{n}"] for n in CHECKPOINTS]}, index=CHECKPOINTS)
    blocks = pd.DataFrame(report["test_blocks"])
    stability = summarize_stability(blocks, scores.index)
    # The comparison remains meaningful even if Ridge or zero wins validation.
    booster = max((name for name in validation if "/" in name), key=validation.get)
    blocks["Contribution"] = blocks.energy_share * (blocks[booster] - blocks["Ridge"])
    dates = [(report[split][0]["begin"], report[split][-1]["end"])
             for split in ("validation_blocks", "test_blocks")]
    date_ranges = [f"{start}–{end}" for start, end in dates]

    def save(name, figure):
        try:
            figure.savefig(output_dir / name, dpi=100, bbox_inches="tight")
        finally:
            plt.close(figure)

    with plt.rc_context():
        style_plots()
        save("validation_test.png", plot_partition_scores(scores, booster, date_ranges))
        save("test_periods.png", plot_test_contributions(blocks, booster))
        save("tree_diagnostics.png", plot_tree_diagnostics(grid, scores))
        save("feature_stability.png", plot_feature_stability(scores, stability))
