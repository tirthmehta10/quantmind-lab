"""
Line charts as standalone SVG files, with no plotting library: the figures of the Phase 4B learning guide.

    svg = line_chart([Series("dev loss", [(0, 8.34), (250, 6.1)])], title="...", x_label="...", y_label="...")

The rules come from the lab's chart conventions (validated palette, one y axis
per chart, 2 px lines, end dots of 8 px with a 2 px ring in the surface colour,
text in ink colours and never in a series colour, a legend for two series and
a direct label at each line's end, recessive grid). Colours are CSS variables,
with dark-mode values chosen for the dark surface and switched by
prefers-color-scheme inside the file. Each sampled point carries a <title>, so
a browser that opens the SVG shows its value on hover; a page that embeds the
SVG as an image shows none, which is why every chart in the guide also has a
table of its numbers.

The palette (slot 1 blue, slot 2 orange) passes the palette validator in both
modes; light-mode orange is below 3:1 against the surface, so its line always
carries a direct label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from html import escape
from typing import Callable

LIGHT = {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
         "s1": "#257de0", "s2": "#f47230"}
DARK = {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
        "s1": "#338ced", "s2": "#e76624"}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
MAX_HOVER_POINTS = 80                # per series: enough to read the curve, few enough to keep the file small


@dataclass
class Series:
    name: str
    points: list[tuple[float, float]]
    slot: int = 1                    # 1 blue, 2 orange: fixed order, never cycled
    label: str | None = None         # the end label; default: the name


@dataclass
class Ref:
    """A horizontal reference line (a baseline to beat, a clip threshold), drawn dashed in secondary ink."""
    name: str
    y: float


@dataclass
class Frame:
    x0: float
    x1: float
    y0: float
    y1: float
    left: float = 64
    right: float = 150               # room for end labels
    top: float = 80
    bottom: float = 48
    width: float = 720
    height: float = 360
    log_y: bool = False
    _ty: Callable = field(default=None, repr=False)

    def px(self, x: float) -> float:
        return self.left + (x - self.x0) / ((self.x1 - self.x0) or 1) * (self.width - self.left - self.right)

    def py(self, y: float) -> float:
        f = (lambda v: math.log10(v)) if self.log_y else (lambda v: v)
        lo, hi = f(self.y0), f(self.y1)
        return self.height - self.bottom - (f(y) - lo) / ((hi - lo) or 1) * (self.height - self.top - self.bottom)


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """About n round numbers covering [lo, hi]: steps of 1, 2 or 5 times a power of ten."""
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(1, n)
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw)
    first = math.ceil(lo / step - 1e-9) * step
    ticks, t = [], first
    while t <= hi + 1e-9 * step:
        ticks.append(round(t, 12))
        t += step
    return ticks


def _style() -> str:
    var = lambda c: ";".join(f"--{k}:{v}" for k, v in c.items())
    return (f"<style>svg{{{var(LIGHT)}}}@media (prefers-color-scheme: dark){{svg{{{var(DARK)}}}}}"
            f"text{{font-family:{FONT};font-size:12px;fill:var(--ink2)}}.title{{font-size:15px;font-weight:600;fill:var(--ink)}}"
            ".end{fill:var(--ink);paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}"
            ".grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}"
            ".line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}"
            ".ref{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:5 4}.hit{fill:transparent}</style>")


def line_chart(series: list[Series], *, title: str, subtitle: str = "", x_label: str, y_label: str, refs: list[Ref] = (),
               x_format: Callable[[float], str] = lambda v: f"{v:,.0f}", y_format: Callable[[float], str] = lambda v: f"{v:g}",
               y_range: tuple[float, float] | None = None, log_y: bool = False, width: int = 720, height: int = 360) -> str:
    """One chart, one y axis. Returns the SVG document as text."""
    xs = [x for s in series for x, _ in s.points]
    ys = [y for s in series for _, y in s.points] + [r.y for r in refs]
    lo, hi = y_range or (min(ys), max(ys))
    if not y_range:
        pad = (hi - lo) * 0.06 or abs(hi) * 0.1 or 1
        lo, hi = (lo / 1.3, hi * 1.3) if log_y else (lo - pad, hi + pad)
    fr = Frame(min(xs), max(xs), lo, hi, width=width, height=height, log_y=log_y)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'role="img" aria-labelledby="t d">', _style(), f'<title id="t">{escape(title)}</title>',
           f'<desc id="d">{escape(subtitle or title)}</desc>',
           f'<rect width="{width}" height="{height}" fill="var(--surface)"/>',
           f'<text class="title" x="{fr.left}" y="24">{escape(title)}</text>']
    if subtitle:
        out.append(f'<text x="{fr.left}" y="42">{escape(subtitle)}</text>')
    y_ticks = ([10 ** p for p in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1) if lo <= 10 ** p <= hi]
               if log_y else nice_ticks(lo, hi))
    for t in y_ticks:
        y = fr.py(t)
        out.append(f'<line class="grid" x1="{fr.left}" x2="{width - fr.right}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text x="{fr.left - 8}" y="{y + 4:.1f}" text-anchor="end">{escape(y_format(t))}</text>')
    base = height - fr.bottom
    out.append(f'<line class="axis" x1="{fr.left}" x2="{width - fr.right}" y1="{base}" y2="{base}"/>')
    for t in nice_ticks(fr.x0, fr.x1, 6):
        out.append(f'<text x="{fr.px(t):.1f}" y="{base + 18}" text-anchor="middle">{escape(x_format(t))}</text>')
    out.append(f'<text x="{(fr.left + width - fr.right) / 2:.1f}" y="{height - 8}" text-anchor="middle">{escape(x_label)}</text>')
    out.append(f'<text transform="translate(16 {(fr.top + base) / 2:.1f}) rotate(-90)" text-anchor="middle">{escape(y_label)}</text>')
    labels = []                                                            # (y, x, text): placed together at the end
    for r in refs:
        y = fr.py(r.y)
        out.append(f'<line class="ref" x1="{fr.left}" x2="{width - fr.right}" y1="{y:.1f}" y2="{y:.1f}"/>')
        labels.append([y, width - fr.right + 8, r.name])
    if len(series) >= 2:                                                   # a legend for two or more series
        x = fr.left
        for s in series:
            out.append(f'<line class="line" stroke="var(--s{s.slot})" x1="{x}" x2="{x + 18}" y1="62" y2="62"/>')
            out.append(f'<text x="{x + 24}" y="66">{escape(s.name)}</text>')
            x += 40 + 7 * len(s.name)
    for s in series:
        path = " ".join(f"{'M' if i == 0 else 'L'}{fr.px(x):.1f},{fr.py(y):.1f}" for i, (x, y) in enumerate(s.points))
        out.append(f'<path class="line series" stroke="var(--s{s.slot})" d="{path}"/>')
        xe, ye = s.points[-1]
        out.append(f'<circle cx="{fr.px(xe):.1f}" cy="{fr.py(ye):.1f}" r="4" fill="var(--s{s.slot})" stroke="var(--surface)" '
                   f'stroke-width="2"/>')
        labels.append([fr.py(ye), fr.px(xe) + 10, s.label or s.name])
        step = max(1, math.ceil(len(s.points) / MAX_HOVER_POINTS))
        for x, y in s.points[::step] + ([s.points[-1]] if (len(s.points) - 1) % step else []):
            out.append(f'<circle class="hit" cx="{fr.px(x):.1f}" cy="{fr.py(y):.1f}" r="8"><title>{escape(s.name)}: '
                       f'{escape(y_format(y))} at {escape(x_format(x))}</title></circle>')
    for y, x, text in spread(labels):
        out.append(f'<text class="end" x="{x:.1f}" y="{y + 4:.1f}">{escape(text)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def spread(labels: list[list], gap: float = 14) -> list[list]:
    """End labels sorted by height, each moved down until it is at least `gap` px below the one above: none overlap."""
    out = sorted(([y, x, t] for y, x, t in labels), key=lambda row: row[0])
    for above, below in zip(out, out[1:]):
        below[0] = max(below[0], above[0] + gap)
    return out
