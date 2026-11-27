"""Plot the instrumented short request from its two Chrome and request traces."""

import json
import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TIMELINES = ROOT / "results" / "phase4" / "timelines"
STAGES = {
    "target_prefill": ("目标预填充", "#416787"),
    "draft_prefill": ("草稿预填充", "#92B7CF"),
    "draft": ("草稿生成", "#CE8544"),
    "verify": ("目标验证", "#267C70"),
    "commit": ("提交", "#765A91"),
    "rollback": ("回滚", "#443148"),
    "policy_decision": ("策略决策", "#75808A"),
    "policy_switch": ("策略切换", "#4E5E67"),
}
CPU = "cpu_stage"
CUDA = "cuda_stream_interval"
INK = "#23343B"
MUTED = "#55656B"


@dataclass
class Interval:
    lane: str
    stage: str
    round: int
    start: float
    duration: float

    @property
    def end(self):
        return self.start + self.duration


def read_capture(variant):
    base = TIMELINES / f"{variant}-slower"
    report = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    chrome = json.loads(base.with_suffix(".chrome.json").read_text(encoding="utf-8"))
    spans = [
        Interval(event["cat"], event["name"], event["args"]["round"], event["ts"] / 1000, event["dur"] / 1000)
        for event in chrome["traceEvents"]
        if event.get("ph") == "X" and event.get("cat") in (CPU, CUDA)
    ]
    if {span.lane for span in spans} != {CPU, CUDA}:
        raise ValueError(f"Expected host stages and CUDA stream intervals in {base.name}")
    return report, spans


def configure_matplotlib():
    for name in ("TEMP", "TMP", "TMPDIR"):
        os.environ[name] = str(ROOT / "tmp")
    os.environ["XDG_CACHE_HOME"] = str(ROOT / "cache")
    os.environ["MPLCONFIGDIR"] = str(ROOT / "cache" / "matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    })


def draw_capture(ax, title, report, spans, cpu_y):
    gpu_y = cpu_y - 0.63
    first = report["rounds"][0]
    wall = report["summary"]["wall_ms"]
    first_counts = f'首轮草稿前向 {first["draft_calls"]} 次，目标验证 {first["verify_calls"]} 次'
    shortcut = (not first["draft_calls"] and not first["verify_calls"] and not first["verification_input_ids"]
                and first["target_first"] != first["draft_first"])
    if shortcut:
        first_counts += "，直接提交目标 token"
    ax.text(0, cpu_y + 1.00, title, size=13, weight="bold", va="center")
    ax.annotate(first_counts, (0, cpu_y + 1.00), xytext=(58, 0), textcoords="offset points",
                va="center", color=MUTED, fontsize=9.5)
    ax.text(1, cpu_y + 1.00, f"跟踪请求 {wall:.1f} ms", transform=ax.get_yaxis_transform(),
            va="center", ha="right", color=MUTED, fontsize=10)

    for label, y in (("CPU 主机", cpu_y), ("CUDA 流", gpu_y)):
        ax.annotate(label, (0, y), xytext=(-10, 0), textcoords="offset points", ha="right", va="center")
        ax.hlines(y, 0, wall, colors="#E2E7E9", linewidth=0.85, zorder=1)

    for number in sorted({span.round for span in spans if span.lane == CPU}):
        host = [span for span in spans if span.lane == CPU and span.round == number]
        start, end = min(span.start for span in host), max(span.end for span in host)
        ruler = cpu_y + 0.34
        ax.hlines(ruler, start, end, colors="#88979C", linewidth=0.8, zorder=3)
        ax.vlines([start, end], ruler - 0.055, ruler + 0.015, color="#88979C", linewidth=0.8)
        ax.text((start + end) / 2, ruler + 0.09, "预填充" if number == 0 else f"第 {number} 轮",
                ha="center", va="bottom", fontsize=9, color=MUTED)

    # Rollback is nested within commit. Give it the center of the same lane and keep both intervals visible.
    for span in sorted(spans, key=lambda s: s.stage == "rollback"):
        y = cpu_y if span.lane == CPU else gpu_y
        height = 0.15 if span.stage == "rollback" else 0.38
        color = STAGES[span.stage][1]
        ax.broken_barh([(span.start, span.duration)], (y - height / 2, height),
                       facecolors=color, edgecolors="none", zorder=5)
        if span.stage in ("commit", "rollback", "policy_switch"):
            # A hairline locates these short intervals even when their true widths are below one pixel.
            ax.vlines((span.start + span.end) / 2, y - height / 2, y + height / 2,
                      color=color, linewidth=0.65, zorder=6)
    ax.vlines(wall, gpu_y - 0.23, cpu_y + 0.23, color="#899599", linewidth=0.8, linestyles="dashed")


def build_figure():
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    captures = [read_capture(variant) for variant in ("old", "new")]
    old, new = (report for report, _ in captures)
    if any(old["request"][key] != new["request"][key] for key in ("input_ids", "k", "max_new_tokens", "eos_ids")):
        raise ValueError("The before and after timelines must come from the same request and decoding settings")
    if any(old["summary"][key] != new["summary"][key] for key in ("output_ids", "stop_reason")):
        raise ValueError("Before and after traces produced different outputs")

    fig = plt.figure(figsize=(11.0, 5.65), facecolor="white")
    fig.text(0.05, 0.95, "同一条短问答请求的 CPU 与 CUDA 时间线", weight="bold", fontsize=19, va="top")
    request, summary = old["request"], old["summary"]
    stop = "含 EOS" if summary["stop_reason"] == "eos" else "到达输出上限"
    fig.text(0.05, 0.867, f'输入 {request["input_tokens"]} 个 token，输出 {len(summary["output_ids"])} 个 token（{stop}）'
             f'　·　固定前瞻 K = {request["k"]}　·　每种实现各跟踪一次，计入插桩开销', color=MUTED, fontsize=10.5)

    seen = {span.stage for _, spans in captures for span in spans}
    keys = [Patch(facecolor=color, label=name) for stage, (name, color) in STAGES.items() if stage in seen]
    fig.legend(handles=keys, ncol=len(keys), loc="upper left", bbox_to_anchor=(0.05, 0.845),
               borderaxespad=0, borderpad=0, frameon=False, handlelength=1.35, handleheight=0.85,
               columnspacing=1.65, handletextpad=0.50, fontsize=10)

    # A single axes object gives the two requests the same horizontal origin, scale and tick locations.
    ax = fig.add_axes((0.14, 0.225, 0.81, 0.538))
    duration = max(max(report["summary"]["wall_ms"], *(s.end for s in spans)) for report, spans in captures)
    ticks = MaxNLocator(nbins=9, steps=[1, 2, 2.5, 5, 10]).tick_values(0, duration)
    ax.set_xlim(0, ticks[-1])
    ax.set_xticks(ticks)
    ax.set_ylim(0.0, 5.4)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=3, pad=5)
    ax.set_xlabel("距本次请求起点的时间（ms）", labelpad=8)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#A8B2B6")
    for x in ticks:
        for low, high in ((0.28, 1.80), (3.04, 4.56)):
            ax.vlines(x, low, high, color="#E8EDEE", linewidth=0.7, zorder=0)
    for title, (report, spans), y in zip(("优化前", "优化后"), captures, (4.17, 1.41)):
        draw_capture(ax, title, report, spans, y)

    fig.text(0.05, 0.075, "CPU 行显示主机阶段耗时。CUDA 行显示各阶段在同一流上起止事件之间的历时，包含等待主机提交工作的空隙。",
             color=MUTED, fontsize=9)
    fig.text(0.05, 0.035, "CPU 与 CUDA 时钟通过同步锚点近似对齐。上方括线按主机阶段标记轮次。细竖线定位提交与回滚，回滚嵌在提交区间内。",
             color=MUTED, fontsize=9)
    return fig


def main():
    fig = build_figure()
    path = TIMELINES / "before-after"
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".svg"))
    print(path.with_suffix(".png"))
    print(path.with_suffix(".svg"))


if __name__ == "__main__":
    main()
