
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. Basic settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs/figures"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PYTHON_COLOR = "#64748B"
GEOSDK_COLOR = "#159A85"

FAILURE_COLORS = {
    "Compilation failure": "#8B75B3",
    "Execution failure": "#D77A56",
    "Incorrect output": "#DDB65A",
    "Correct": "#159A85",
}

# ============================================================
# 2. Actual experiment results
#    50 tasks per model and method
# ============================================================

models = ["Qwen", "DeepSeek", "Kimi"]
n_tasks = 50

# Format: [syntax passed, graph compiled, executed, correct]
# Python has no graph-compilation stage (None).
results = {
    "Qwen": {
        "Python": {
            "syntax": 50, "compiled": None,
            "executed": 42, "correct": 31
        },
        "GeoSDK": {
            "syntax": 50, "compiled": 49,
            "executed": 49, "correct": 47
        },
    },
    "DeepSeek": {
        "Python": {
            "syntax": 50, "compiled": None,
            "executed": 47, "correct": 36
        },
        "GeoSDK": {
            "syntax": 50, "compiled": 50,
            "executed": 49, "correct": 46
        },
    },
    "Kimi": {
        "Python": {
            "syntax": 50, "compiled": None,
            "executed": 45, "correct": 35
        },
        "GeoSDK": {
            "syntax": 50, "compiled": 49,
            "executed": 48, "correct": 45
        },
    },
}


def save_figure(fig, filename):
    """Export high-resolution and vector graphics."""
    for extension in ["png", "svg", "pdf"]:
        path = OUTPUT_DIR / f"{filename}.{extension}"
        fig.savefig(
            path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.15,
            facecolor="white",
        )
    print(f"Saved: {filename} (PNG / SVG / PDF)")


def clean_axes(ax):
    """Simple academic plotting style."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


# ============================================================
# Figure 4
# End-to-end task correctness across three LLMs
# ============================================================

python_rates = np.array([
    results[m]["Python"]["correct"] / n_tasks * 100
    for m in models
])

sdk_rates = np.array([
    results[m]["GeoSDK"]["correct"] / n_tasks * 100
    for m in models
])

x = np.arange(len(models))
bar_width = 0.31

fig4, ax = plt.subplots(figsize=(7.2, 4.2))

bars_python = ax.bar(
    x - bar_width / 2,
    python_rates,
    width=bar_width,
    color=PYTHON_COLOR,
    label="Python",
)

bars_sdk = ax.bar(
    x + bar_width / 2,
    sdk_rates,
    width=bar_width,
    color=GEOSDK_COLOR,
    label="GeoSDK",
)

# Exact percentage labels
for bars in [bars_python, bars_sdk]:
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.8,
            f"{value:.0f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

# Percentage-point improvement labels
for i, (p, s) in enumerate(zip(python_rates, sdk_rates)):
    improvement = s - p
    ax.text(
        i,
        109,
        f"+{improvement:.0f} pp",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_xlabel("LLM")
ax.set_ylabel("End-to-end task correctness (%)")

# Display values up to 100%, with extra top space for labels
ax.set_ylim(0, 118)
ax.set_yticks(np.arange(0, 101, 20))

ax.grid(axis="y", linestyle="--", alpha=0.25)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.17),
    ncol=2,
    frameon=False,
)

clean_axes(ax)
fig4.tight_layout()

save_figure(fig4, "Figure_4_Performance_Comparison")


# ============================================================
# Figure 5
# Failure stages and correct completions
# ============================================================

def get_stage_counts(model, method):
    r = results[model][method]

    if method == "Python":
        compilation_failure = 0  # Not applicable
        execution_failure = r["syntax"] - r["executed"]
    else:
        compilation_failure = r["syntax"] - r["compiled"]
        execution_failure = r["compiled"] - r["executed"]

    incorrect_output = r["executed"] - r["correct"]
    correct = r["correct"]

    values = [
        compilation_failure,
        execution_failure,
        incorrect_output,
        correct,
    ]

    assert sum(values) == n_tasks
    return values


stages = [
    "Compilation failure",
    "Execution failure",
    "Incorrect output",
    "Correct",
]

# Python above GeoSDK for each model
rows = [
    (model, method)
    for model in models
    for method in ["Python", "GeoSDK"]
]

y_positions = np.array([5.4, 4.65, 3.4, 2.65, 1.4, 0.65])

fig5, ax = plt.subplots(figsize=(8.2, 4.6))

for stage_index, stage in enumerate(stages):

    values = np.array([
        get_stage_counts(model, method)[stage_index]
        for model, method in rows
    ])

    starts = np.array([
        sum(get_stage_counts(model, method)[:stage_index])
        for model, method in rows
    ])

    ax.barh(
        y_positions,
        values,
        left=starts,
        height=0.56,
        color=FAILURE_COLORS[stage],
        label=stage,
    )

    # Label segments that are large enough to display clearly.
    for y, value, left in zip(y_positions, values, starts):
        if value >= 3:
            ax.text(
                left + value / 2,
                y,
                str(value),
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#202020",
            )

# Add labels for very small nonzero failure segments
# with a compact annotation above each bar.
for row_index, (model, method) in enumerate(rows):
    values = get_stage_counts(model, method)
    starts = np.cumsum([0] + values[:-1])

    for j, value in enumerate(values[:-1]):
        if 0 < value < 3:
            ax.annotate(
                str(value),
                xy=(starts[j] + value / 2, y_positions[row_index] + 0.27),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=FAILURE_COLORS[stages[j]],
            )

labels = [
    f"{model} – {method}"
    for model, method in rows
]

ax.set_yticks(y_positions)
ax.set_yticklabels(labels)

ax.set_xlim(0, 50)
ax.set_xticks(np.arange(0, 51, 10))
ax.set_xlabel("Number of tasks (N = 50 per model and method)")

ax.grid(axis="x", linestyle="--", alpha=0.23)
ax.tick_params(axis="y", length=0)

# Separators between LLM groups
for sep in [4.025, 2.025]:
    ax.axhline(
        sep,
        color="#DDDDDD",
        linewidth=0.8,
        linestyle=":",
    )

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.22),
    ncol=2,
    frameon=False,
    columnspacing=1.6,
)

clean_axes(ax)
ax.spines["left"].set_visible(False)

fig5.tight_layout()

save_figure(fig5, "Figure_5_Failure_Analysis")

# ============================================================
# Show both figures
# ============================================================

plt.show()
