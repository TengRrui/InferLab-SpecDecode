"""Plot phase 3 summary and matched comparisons as SVG. Add --png to also render with Matplotlib."""

import argparse
import csv
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3"
TASKS = {"qa": "Q&A", "code": "Code", "structured": "Structured"}
LENGTHS = (128, 512, 1024)
KS = (1, 2, 4, 8)
TASK_MARKS = {
    "qa": ("#126B68", "circle"), "code": ("#A5511A", "square"),
    "structured": ("#69539A", "triangle"),
}
TARGET = ("#596671", "square")
BF16 = ("#1F6588", "circle")
ADAPTIVE = ("#82508D", "triangle")
INT4 = ("#AE551F", "diamond")
GRID = "#DAE1E5"
INK = "#17252E"
MUTED = "#485C68"


def number(value):
    if value is None or not str(value).strip():
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite measurement in summary.csv: {value}")
    return value


def load_rows(path):
    rows = {}
    input_ids = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for item in csv.DictReader(file):
            if item["mode"] != "fixed" or item["task"] not in TASKS:
                continue
            cell = (item["split"], item["task"], int(item["nominal"]))
            if input_ids.setdefault(cell, item["input_id"]) != item["input_id"]:
                raise ValueError(f"Expected one prompt per task and length; multiple input IDs for {cell}")
            key = (*cell, item["method"])
            if key in rows:
                raise ValueError(f"Duplicate input/method summary: {key}")
            row = {field: number(item.get(field)) for field in
                   ("tokens_per_s", "acceptance_rate", "peak_mib", "min_tps", "max_tps")}
            row.update(input_id=item["input_id"], repetitions=int(item["repetitions"]))
            rows[key] = row
    return rows


def load_matched(path):
    """Read comparisons that the report paired by (input_id, repeat) after checking output IDs."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for item in csv.DictReader(file):
            experiment, task, nominal = item["experiment"], item["task"], int(item["nominal"])
            if item["mode"] != "fixed" or task not in TASKS:
                continue
            if not ((experiment == "B" and nominal in LENGTHS) or (experiment == "C" and nominal == 0)):
                continue
            ids = frozenset((name, int(rep)) for name, rep in json.loads(item["input_repeats"]))
            inputs = {name for name, _ in ids}
            if not ids or len(ids) != int(item["matched_trials"]):
                raise ValueError(f"Inconsistent input/repeat count for {experiment}, {task}, {nominal}")
            key = (experiment, task, nominal, item["method"])
            if key in rows:
                raise ValueError(f"Duplicate matched summary: {key}")
            if experiment == "B" and len(inputs) != 1:
                raise ValueError(f"Expected one prompt for the precision pair in {task}, {nominal}")
            row = {field: number(item.get(field)) for field in
                   ("tokens_per_s", "acceptance_rate", "peak_mib", "min_tps", "max_tps")}
            row.update(trial_ids=ids, inputs=inputs, input_id=next(iter(inputs)) if len(inputs)==1 else None,
                       repetitions=len(ids), rep_rates=[float(v) for v in json.loads(item["rep_tps"]).values()])
            rows[key] = row
    return rows


def common_rows(rows, experiment, task, nominal, methods):
    group = [rows.get((experiment, task, nominal, method)) for method in methods]
    if all(r is None for r in group):
        return group
    if any(r is None for r in group) or any(r["trial_ids"] != group[0]["trial_ids"] for r in group):
        raise ValueError(f"Methods do not share the same verified input/repeat pairs for {experiment}, {task}, {nominal}")
    return group


def selected_k(policy_path, rows):
    if policy_path.is_file():
        return int(json.loads(policy_path.read_text(encoding="utf-8"))["best_fixed_k"])
    int4 = {int(m.removeprefix("int4-k")) for split, _, _, m in rows
            if split == "holdout" and m.startswith("int4-k")}
    if len(int4) == 1:
        return int4.pop()
    raise ValueError("Supply policy.json to identify the selected fixed K from the development run.")


def element(parent, tag, **attributes):
    def string(value):
        return f"{value:.3f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)

    return ET.SubElement(parent, tag, {
        k.replace("_", "-"): string(v) for k, v in attributes.items() if v is not None
    })


def label(svg, x, y, words, size=14, anchor="start", color=INK, weight=400, rotate=None):
    text = element(svg, "text", x=x, y=y, font_size=size, fill=color, font_weight=weight,
                   text_anchor=anchor, transform=f"rotate({rotate} {x} {y})" if rotate else None)
    text.text = str(words)
    return text


def line(svg, x1, y1, x2, y2, color=GRID, width=1):
    return element(svg, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)


def marker(svg, x, y, style, radius=4.8, title=None):
    color, shape = style
    attrs = dict(fill=color, stroke="#FFFFFF", stroke_width=1)
    if shape == "circle":
        node = element(svg, "circle", cx=x, cy=y, r=radius, **attrs)
    elif shape == "square":
        node = element(svg, "rect", x=x-radius, y=y-radius, width=2*radius, height=2*radius, **attrs)
    else:
        if shape == "triangle":
            points = [(x, y-radius*1.23), (x+radius*1.15, y+radius), (x-radius*1.15, y+radius)]
        else:
            points = [(x, y-radius*1.3), (x+radius*1.1, y), (x, y+radius*1.3), (x-radius*1.1, y)]
        node = element(svg, "polygon", points=" ".join(f"{a:.2f},{b:.2f}" for a, b in points), **attrs)
    if title:
        element(node, "title").text = title


def legend(svg, entries, y=88):
    for x, name, style in entries:
        marker(svg, x, y-4.5, style, radius=5)
        label(svg, x+13, y, name, size=14, color=MUTED)


def canvas(title, subtitle, height, description):
    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "width": "960",
                             "height": str(height), "viewBox": f"0 0 960 {height}", "role": "img",
                             "aria-labelledby": "chart-title chart-description",
                             "font-family": "Arial, Helvetica, sans-serif"})
    element(svg, "title", id="chart-title").text = title
    element(svg, "desc", id="chart-description").text = description
    element(svg, "rect", width=960, height=height, fill="white")
    label(svg, 34, 37, title, size=26, weight=700)
    label(svg, 35, 62, subtitle, size=14.5, color=MUTED)
    return svg


def tick_text(value):
    if abs(value-round(value)) < 1e-8:
        return f"{round(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def ticks(values, *, zero=False):
    data = [v for v in values if v is not None]
    if not data:
        return []
    lo, hi = min(data), max(data)
    padding = (hi-lo)*0.06 or max(abs(hi)*0.03, 0.1)
    lo, hi = (0 if zero else max(0, lo-padding)), hi+padding
    ideal = (hi-lo)/4
    power = 10 ** math.floor(math.log10(ideal))
    step = next(s*power for s in (1, 2, 2.5, 5, 10) if s*power >= ideal)
    first = math.floor(lo/step)
    last = math.ceil(hi/step)
    return [i*step for i in range(first, last+1)]


def project(value, scale, start, end):
    return start + (end-start)*(value-scale[0])/(scale[-1]-scale[0])


def y_axis(svg, left, right, top, bottom, scale, show_ticks):
    for value in scale:
        pos = project(value, scale, bottom, top)
        line(svg, left, pos, right, pos)
        if show_ticks:
            label(svg, left-10, pos+4, tick_text(value), size=12.5, anchor="end", color=MUTED)


def whiskers(svg, pos, low, high, color, *, vertical):
    if vertical:
        line(svg, pos, low, pos, high, color, 1.5)
        for y in (low, high):
            line(svg, pos-3.5, y, pos+3.5, y, color, 1.5)
    else:
        line(svg, low, pos, high, pos, color, 1.5)
        for x in (low, high):
            line(svg, x, pos-2.5, x, pos+2.5, color, 1.5)


def repeat_range(row):
    if row["repetitions"] > 1 and row["min_tps"] is not None and row["max_tps"] is not None:
        return row["min_tps"], row["max_tps"]
    return ()


def frame_positions(n, left, right):
    return [left+(i+0.5)*(right-left)/n for i in range(n)]


def write(svg, path):
    ET.indent(svg, space="  ")
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
    print(path)


def write_png(svg, path):
    """Draw the same SVG primitives on an Agg canvas at twice the SVG pixel dimensions."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Polygon, Rectangle

    width, height = int(svg.get("width")), int(svg.get("height"))
    css_px_to_pt = 72 / 96
    figure = Figure(figsize=(width/96, height/96), dpi=192, facecolor="white")
    canvas_agg = FigureCanvasAgg(figure)
    axes = figure.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    axes.set_axis_off()
    for order, node in enumerate(svg):
        a = node.attrib
        if node.tag in ("title", "desc"):
            continue
        if node.tag == "text":
            anchor = {"start": "left", "end": "right", "middle": "center"}[a["text-anchor"]]
            rotation = -float(a["transform"].split("(")[1].split()[0]) if "transform" in a else 0
            axes.text(float(a["x"]), float(a["y"]), node.text, ha=anchor, va="baseline",
                      fontsize=float(a["font-size"])*css_px_to_pt, color=a["fill"],
                      fontweight=int(a["font-weight"]), fontfamily="Arial",
                      rotation=rotation, rotation_mode="anchor", zorder=order)
        elif node.tag == "line":
            axes.plot([float(a["x1"]), float(a["x2"])], [float(a["y1"]), float(a["y2"])],
                      color=a["stroke"], linewidth=float(a["stroke-width"])*css_px_to_pt,
                      solid_capstyle="butt", zorder=order)
        else:
            style = dict(facecolor=a["fill"], edgecolor=a.get("stroke", "none"),
                         linewidth=float(a.get("stroke-width", 0))*css_px_to_pt, zorder=order)
            if node.tag == "rect":
                shape = Rectangle((float(a.get("x", 0)), float(a.get("y", 0))),
                                  float(a["width"]), float(a["height"]), **style)
            elif node.tag == "circle":
                shape = Circle((float(a["cx"]), float(a["cy"])), float(a["r"]), **style)
            elif node.tag == "polygon":
                vertices = [tuple(map(float, point.split(","))) for point in a["points"].split()]
                shape = Polygon(vertices, closed=True, **style)
            else:
                raise ValueError(f"Unsupported phase 3 drawing primitive: {node.tag}")
            axes.add_patch(shape)
    canvas_agg.print_png(path, metadata={"Title": svg.findtext("title")})
    print(path)


def dev_figure(rows, k):
    title = "Fixed lookahead on development prompts"
    svg = canvas(title, "Target-only throughput and four BF16 draft lengths on each development input.",
                 440, "Each panel is a nominal prompt length. Lines join BF16 lookahead settings on the same input. "
                 "Target-only throughput is a separate marker. Missing measurements are omitted.")
    legend(svg, [(40, "Q&A", TASK_MARKS["qa"]), (135, "Code", TASK_MARKS["code"]),
                 (235, "Structured", TASK_MARKS["structured"])])
    label(svg, 929, 88, f"Shading marks the development-selected K = {k}", size=13, anchor="end", color=MUTED)
    methods = ["target", *(f"bf16-k{i}" for i in KS)]
    rates = [r["tokens_per_s"] for (split, task, n, m), r in rows.items()
             if split == "dev" and task in TASKS and n in LENGTHS and m in methods and r["tokens_per_s"] is not None]
    scale = ticks(rates, zero=True)
    label(svg, 17, 234, "Output throughput (tokens/s)", size=14, anchor="middle", rotate=-90)
    for col, nominal in enumerate(LENGTHS):
        left = 67 + col*296
        right, top, bottom = left+266, 144, 328
        positions = frame_positions(len(methods), left, right)
        label(svg, (left+right)/2, 121, f"{nominal:,} input tokens", size=17, anchor="middle", weight=700)
        if k in KS:
            center = positions[1+KS.index(k)]
            element(svg, "rect", x=center-19, y=top-3, width=38, height=bottom-top+3, fill="#EEF3F4")
        y_axis(svg, left, right, top, bottom, scale, col==0)
        for x, name in zip(positions, ["Target", *KS]):
            label(svg, x, bottom+22, name, size=13.5, anchor="middle",
                  weight=700 if name == k else 400, color=MUTED)
        for offset, (task, style) in zip((-3.5, 0, 3.5), TASK_MARKS.items()):
            previous = None
            points = []
            for slot, (center, method) in enumerate(zip(positions, methods)):
                row = rows.get(("dev", task, nominal, method))
                if row is None or row["tokens_per_s"] is None:
                    previous = None
                    continue
                rate = row["tokens_per_s"]
                x = center + offset
                y = project(rate, scale, bottom, top)
                if slot > 1 and previous is not None:
                    line(svg, *previous, x, y, style[0], 1.8)
                points.append((x, y, f'{row["input_id"]}, {method}, {rate:.2f} tokens/s'))
                previous = (x, y)
            for x, y, tip in points:
                marker(svg, x, y, style, title=tip)
    label(svg, 505, 381, "Fixed lookahead K (draft tokens)", size=15, anchor="middle", weight=700)
    expected = len(TASKS)*len(LENGTHS)*len(methods)
    label(svg, 35, 416, f"{len(rates)} of {expected} settings have valid timing. Each marker is one run with 24 output tokens. Input lengths are nominal.",
          size=13, color=MUTED)
    return svg


def holdout_figure(rows, k):
    title = "Throughput and draft acceptance on matched held-out runs"
    svg = canvas(title, "Each task pools the same verified input–repeat pairs across all three methods. Each run emits 24 output tokens.",
                 447, "Left, pooled throughput for target-only, selected fixed-K BF16 and adaptive methods. "
                 "Right, accepted divided by proposed draft tokens on the identical comparison set. "
                 "Counts below each task are the number of distinct inputs and matched trials per method.")
    methods = ["target", f"bf16-k{k}", "adaptive"]
    styles = [TARGET, BF16, ADAPTIVE]
    groups = {task: common_rows(rows, "C", task, 0, methods) for task in TASKS}
    legend(svg, [(40, "Target only", TARGET), (184, f"BF16 fixed K = {k}", BF16), (382, "Adaptive K", ADAPTIVE)])
    rates = [v for group in groups.values() for row in group if row is not None
             for v in [row["tokens_per_s"], *row["rep_rates"]]]
    panels = [("tokens_per_s", "Output throughput (tokens/s)", 68, 465, ticks(rates)),
              ("acceptance_rate", "Draft acceptance (%)", 537, 934, [0, 25, 50, 75, 100])]
    top, bottom = 147, 311
    for field, heading, left, right, scale in panels:
        label(svg, (left+right)/2, 123, heading, size=17, weight=700, anchor="middle")
        y_axis(svg, left, right, top, bottom, scale, True)
        for center, (task, name) in zip(frame_positions(3, left, right), TASKS.items()):
            group = groups[task]
            count = len(group[0]["inputs"]) if group[0] else 0
            runs = group[0]["repetitions"] if group[0] else 0
            label(svg, center, 336, name, size=14.5, anchor="middle", weight=700)
            input_word = "input" if count == 1 else "inputs"
            run_word = "run" if runs == 1 else "runs"
            label(svg, center, 355, f"{count} {input_word} / {runs} {run_word}", size=12, color=MUTED, anchor="middle")
            offsets = (-10, 0, 10) if field == "tokens_per_s" else (0, -6, 6)
            for method, style, row, offset in zip(methods, styles, group, offsets):
                if row is None or row[field] is None or (field == "acceptance_rate" and method == "target"):
                    continue
                value = row[field]
                xpos = center+offset
                if field == "tokens_per_s":
                    if len(row["rep_rates"]) > 1:
                        endpoints = (min(row["rep_rates"]), max(row["rep_rates"]))
                        low, high = (project(v, scale, bottom, top) for v in endpoints)
                        whiskers(svg, xpos, low, high, style[0], vertical=True)
                    tip = f"{name}, {method}, {value:.2f} tokens/s ({runs} paired runs)"
                else:
                    if not 0 <= value <= 1:
                        raise ValueError(f"Expected a fraction for acceptance_rate in {task}, {method}")
                    tip = f"{name}, {method}, {value:.1%} accepted ({runs} paired runs)"
                    value *= 100
                marker(svg, xpos, project(value, scale, bottom, top), style, radius=5.4, title=tip)
    label(svg, 35, 389, "Rates pool emitted tokens and elapsed time. Whiskers span repeat rates on inputs present in all three repeats.",
          size=13, color=MUTED)
    label(svg, 35, 413, "Acceptance pools accepted and proposed draft tokens. The counts below each task apply to every method.",
          size=13, color=MUTED)
    label(svg, 35, 435, "A timing enters a pair only when every method reproduces the reference output for that input and repeat.",
          size=13, color=MUTED)
    return svg


def precision_figure(rows, k):
    methods = [(f"bf16-k{k}", BF16, -3), (f"int4-k{k}", INT4, 3)]
    pairs = []
    for task in TASKS:
        for nominal in LENGTHS:
            pair = common_rows(rows, "B", task, nominal, [method for method, _, _ in methods])
            pairs.append(pair)
    n_pairs = sum(all(r is not None for r in pair) for pair in pairs)
    svg = canvas("Draft precision on the same held-out inputs",
                 f"BF16 and INT4 drafts at fixed K = {k} with 24 output tokens. Both methods pass on matched repeats for {n_pairs} of 9 inputs.",
                 562, "Each segment joins measurements from the same input at the same lookahead. "
                 "The left panel shows peak allocated GPU memory. The right panel shows throughput and the range among repeats. "
                 "A missing pair has no segment.")
    legend(svg, [(40, "BF16 draft", BF16), (195, "INT4 draft", INT4)])
    row_y = [162 + 32*i + 10*(i//3) for i in range(9)]
    label(svg, 34, 127, "Task", size=14, weight=700)
    label(svg, 146, 127, "Tokens", size=14, weight=700, anchor="end")
    for i, (task, name) in enumerate(TASKS.items()):
        for j, nominal in enumerate(LENGTHS):
            y = row_y[3*i+j]
            if j == 0:
                label(svg, 34, y+5, name, size=14.5, weight=700)
            label(svg, 146, y+5, f"{nominal:,}", size=13.5, color=MUTED, anchor="end")
    for after in (2, 5):
        half = (row_y[after]+row_y[after+1])/2
        line(svg, 33, half, 930, half, "#E4E9EB")
    panels = [("peak_mib", "Peak allocated GPU memory (MiB)", 176, 511),
              ("tokens_per_s", "Output throughput (tokens/s)", 582, 923)]
    for field, heading, left, right in panels:
        label(svg, (left+right)/2, 127, heading, size=15.5, weight=700, anchor="middle")
        values = []
        for pair in pairs:
            if all(r is not None and r[field] is not None for r in pair):
                for row in pair:
                    values.append(row[field])
                    if field == "tokens_per_s":
                        values.extend(repeat_range(row))
        scale = ticks(values)
        if not scale:
            label(svg, (left+right)/2, row_y[4], "No paired measurements", size=14, color=MUTED, anchor="middle")
            continue
        bottom = row_y[-1]+16
        gaps = [y for pair, y in zip(pairs, row_y)
                if not all(r is not None and r[field] is not None for r in pair)]
        for value in scale:
            xpos = project(value, scale, left, right)
            start = row_y[0]-15
            for gap in gaps:
                line(svg, xpos, start, xpos, gap-10)
                start = gap+10
            line(svg, xpos, start, xpos, bottom)
            label(svg, xpos, bottom+22, tick_text(value), size=12.5, anchor="middle", color=MUTED)
        for pair, y in zip(pairs, row_y):
            if not all(r is not None and r[field] is not None for r in pair):
                label(svg, (left+right)/2, y+4, "No matched timing", size=12.5, anchor="middle", color=MUTED)
                continue
            xpos = [project(row[field], scale, left, right) for row in pair]
            line(svg, xpos[0], y-3, xpos[1], y+3, "#8B9BA4", 1.8)
            for row, x, (method, style, offset) in zip(pair, xpos, methods):
                interval = repeat_range(row) if field == "tokens_per_s" else ()
                if interval:
                    low, high = (project(v, scale, left, right) for v in interval)
                    whiskers(svg, y+offset, low, high, style[0], vertical=False)
                unit = "MiB" if field == "peak_mib" else "tokens/s"
                marker(svg, x, y+offset, style, radius=4.8,
                       title=f'{row["input_id"]}, {method}, {row[field]:.2f} {unit} (n={row["repetitions"]})')
    label(svg, 35, 515, "A segment joins the two precisions for the same input and verified repeats. Tokens are nominal input lengths.",
          size=13, color=MUTED)
    label(svg, 35, 540, "Memory shows the peak across repeats. Throughput pools tokens and elapsed time. Whiskers span repeat rates.", size=13, color=MUTED)
    return svg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=OUT / "summary.csv")
    parser.add_argument("--matched", type=Path, help="paired-by-experiment.csv (default next to summary.csv)")
    parser.add_argument("--policy", type=Path, default=OUT / "policy.json")
    parser.add_argument("--outdir", type=Path, default=OUT / "figures")
    parser.add_argument("--png", action="store_true", help="also render 2x PNG images with Matplotlib")
    args = parser.parse_args(argv)
    if args.png and os.name == "nt":
        temp = ROOT / "tmp"
        mpl_cache = ROOT / "cache" / "matplotlib"
        temp.mkdir(exist_ok=True)
        mpl_cache.mkdir(parents=True, exist_ok=True)
        for env in ("TEMP", "TMP", "TMPDIR"):
            os.environ[env] = str(temp)
        os.environ["MPLCONFIGDIR"] = str(mpl_cache)
        os.environ["XDG_CACHE_HOME"] = str(mpl_cache.parent)
    rows = load_rows(args.summary)
    k = selected_k(args.policy, rows)
    matched = load_matched(args.matched or args.summary.with_name("paired-by-experiment.csv"))
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, figure, source in [("A-dev-fixed-k.svg", dev_figure, rows),
                                 ("B-holdout-tasks.svg", holdout_figure, matched),
                                 ("C-holdout-draft-precision.svg", precision_figure, matched)]:
        svg = figure(source, k)
        path = args.outdir / name
        write(svg, path)
        if args.png:
            write_png(svg, path.with_suffix(".png"))


if __name__ == "__main__":
    main()
