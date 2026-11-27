"""Plot pooled four-client results from the two live HTTP/SSE replays."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1] / "results/phase5"
POLICIES = ("serial", "full_prefill", "chunked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autoawq", type=Path, default=ROOT / "online-autoawq/summary.json")
    parser.add_argument("--marlin", type=Path, default=ROOT / "online-marlin/summary.json")
    parser.add_argument("--output", type=Path, default=ROOT / "serving-4clients.png")
    args = parser.parse_args()
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in (args.autoawq, args.marlin)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    metrics = [("client_ttft_p95_s", "First token, p95 (s)", "client_ttft_limit_s"),
               ("sentinel_max_itl_s", "Longest observer pause (s)", "client_max_itl_limit_s"),
               ("goodput_requests_per_s", "SLO goodput (requests/s)", None)]
    for ax, (metric, title, threshold_key) in zip(axes, metrics):
        for i, (data, name, color) in enumerate(zip(summaries, ("AutoAWQ", "Marlin"), ("#40649a", "#df803f"))):
            group = {row["policy"]: row for row in data["groups"] if row["clients"] == 4}
            bars = ax.bar([j + (i - .5) * .39 for j in range(3)], [group[p][metric] for p in POLICIES],
                          width=.37, color=color, label=name)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2,
                         bbox=dict(facecolor="white", edgecolor="none", pad=.35))
        if threshold_key:
            limit = summaries[0]["example_slo"][threshold_key]
            ax.axhline(limit, ls="--", lw=1, color="#555555")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xticks(range(3), ("Serial", "Whole\nprefill", "256-token\nchunks"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.18)
        ax.margins(y=.15)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("Qwen3-8B-AWQ  |  4 concurrent clients on one RTX 3070 Laptop", fontsize=13)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
