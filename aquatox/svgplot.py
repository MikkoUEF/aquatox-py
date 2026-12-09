# aquatox/svgplot.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Small SVG charts for the readiness report (packet R1.5), standard
library only: the server's Python has no matplotlib, and the port adds no
dependencies. ``line`` (series against their index or (x, y) pairs) and
``bar``; both return the SVG text."""
from __future__ import annotations

import math
from html import escape
from typing import Dict, List, Optional, Sequence, Tuple, Union

W, H = 680, 340
LEFT, RIGHT, TOP, BOTTOM = 70, 170, 34, 46
#: colour-blind-safe (Okabe-Ito)
COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442")


def _nice(lo: float, hi: float, n: int = 5) -> List[float]:
    if not math.isfinite(lo) or not math.isfinite(hi):
        return [0.0, 1.0]
    if hi == lo:
        hi, lo = hi + (abs(hi) or 1.0) * 0.5, lo - (abs(lo) or 1.0) * 0.5
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = math.floor(lo / step) * step
    ticks, t = [], start
    while t <= hi + step * 0.5:
        ticks.append(round(t, 12))
        t += step
    return ticks


def _label(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-2:
        return f"{v:.2g}"
    return f"{v:.3g}"


def _frame(title: str, xlabel: str, ylabel: str, xt, yt, sx, sy) -> List[str]:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           'font-family="sans-serif" font-size="11">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{LEFT}" y="20" font-size="13" font-weight="bold">{escape(title)}</text>']
    x0, x1, y0, y1 = LEFT, W - RIGHT, H - BOTTOM, TOP
    for v in yt:
        y = sy(v)
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e5e5"/>')
        out.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#444">{_label(v)}</text>')
    for v, text in xt:
        x = sx(v)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y0 + 4}" stroke="#888"/>')
        out.append(f'<text x="{x:.1f}" y="{y0 + 16}" text-anchor="middle" fill="#444">{escape(text)}</text>')
    out.append(f'<line x1="{x0}" x2="{x1}" y1="{y0}" y2="{y0}" stroke="#888"/>')
    out.append(f'<line x1="{x0}" x2="{x0}" y1="{y0}" y2="{y1}" stroke="#888"/>')
    out.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{H - 8}" text-anchor="middle" fill="#222">{escape(xlabel)}</text>')
    out.append(f'<text x="14" y="{(y0 + y1) / 2:.0f}" text-anchor="middle" fill="#222" '
               f'transform="rotate(-90 14 {(y0 + y1) / 2:.0f})">{escape(ylabel)}</text>')
    return out


def _legend(names: Sequence[str]) -> List[str]:
    out = []
    for i, n in enumerate(names[:12]):
        y = TOP + 6 + i * 16
        c = COLOURS[i % len(COLOURS)]
        out.append(f'<rect x="{W - RIGHT + 12}" y="{y - 8}" width="12" height="3" fill="{c}"/>')
        out.append(f'<text x="{W - RIGHT + 30}" y="{y - 3}" fill="#222">{escape(n[:24])}</text>')
    return out


Points = Union[Sequence[Optional[float]], Sequence[Tuple[float, Optional[float]]]]


def line(series: Dict[str, Points], title: str, xlabel: str = "", ylabel: str = "",
         marker: Optional[float] = None, hline: Optional[float] = None) -> str:
    """Lines: each series a list of y (x = 1, 2, ...) or of (x, y) pairs."""
    pts = {}
    for name, s in series.items():
        s = list(s)
        if s and isinstance(s[0], tuple):
            pts[name] = [(float(x), y) for x, y in s]
        else:
            pts[name] = [(float(i + 1), y) for i, y in enumerate(s)]
    xs = [x for p in pts.values() for x, y in p if y is not None]
    ys = [y for p in pts.values() for _, y in p if y is not None and math.isfinite(y)]
    if hline is not None:
        ys.append(hline)
    if not xs or not ys:
        return empty(title)
    xlo, xhi = min(xs), max(xs)
    if xlo == xhi:
        xlo, xhi = xlo - 1, xhi + 1
    yt = _nice(min(ys), max(ys))
    ylo, yhi = yt[0], yt[-1]

    def sx(v):
        return LEFT + (v - xlo) / (xhi - xlo) * (W - RIGHT - LEFT)

    def sy(v):
        return H - BOTTOM - (v - ylo) / (yhi - ylo or 1.0) * (H - BOTTOM - TOP)
    xt = [(v, _label(v)) for v in _nice(xlo, xhi) if xlo <= v <= xhi]
    out = _frame(title, xlabel, ylabel, xt, yt, sx, sy)
    if marker is not None and xlo <= marker + 1 <= xhi:
        x = sx(marker + 1)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{TOP}" y2="{H - BOTTOM}" stroke="#999" '
                   'stroke-dasharray="4 3"/>')
    if hline is not None:
        y = sy(hline)
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y:.1f}" y2="{y:.1f}" stroke="#999" '
                   'stroke-dasharray="4 3"/>')
    for i, (name, p) in enumerate(pts.items()):
        c = COLOURS[i % len(COLOURS)]
        seg, segs = [], []
        for x, y in p:
            if y is None or not math.isfinite(y):
                if seg:
                    segs.append(seg)
                seg = []
            else:
                seg.append(f"{sx(x):.1f},{sy(y):.1f}")
        if seg:
            segs.append(seg)
        for s in segs:
            if len(s) == 1:
                cx, cy = s[0].split(",")
                out.append(f'<circle cx="{cx}" cy="{cy}" r="2.5" fill="{c}"/>')
            else:
                out.append(f'<polyline points="{" ".join(s)}" fill="none" stroke="{c}" stroke-width="1.8"/>')
        if len(p) <= 12:
            for x, y in p:
                if y is not None and math.isfinite(y):
                    out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.5" fill="{c}"/>')
    out += _legend(list(pts))
    out.append("</svg>")
    return "\n".join(out)


def bar(bars: Dict[str, Optional[float]], title: str, ylabel: str = "", hline: Optional[float] = None) -> str:
    items = [(k, v) for k, v in bars.items() if v is not None and math.isfinite(v)][:40]
    if not items:
        return empty(title)
    vals = [v for _, v in items] + [0.0] + ([hline] if hline is not None else [])
    yt = _nice(min(vals), max(vals))
    ylo, yhi = yt[0], yt[-1]
    n = len(items)
    width = (W - RIGHT - LEFT) / n

    def sx(i):
        return LEFT + (i + 0.5) * width

    def sy(v):
        return H - BOTTOM - (v - ylo) / (yhi - ylo or 1.0) * (H - BOTTOM - TOP)
    out = _frame(title, "", ylabel, [], yt, sx, sy)
    for i, (k, v) in enumerate(items):
        y0, y1 = sy(0.0), sy(v)
        out.append(f'<rect x="{sx(i) - width * 0.35:.1f}" y="{min(y0, y1):.1f}" width="{width * 0.7:.1f}" '
                   f'height="{abs(y1 - y0):.1f}" fill="{COLOURS[0]}"><title>{escape(k)}: {_label(v)}</title></rect>')
        if n <= 16:
            out.append(f'<text x="{sx(i):.1f}" y="{H - BOTTOM + 14}" text-anchor="end" fill="#444" '
                       f'transform="rotate(-30 {sx(i):.1f} {H - BOTTOM + 14})">{escape(k[:22])}</text>')
    if hline is not None:
        y = sy(hline)
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y:.1f}" y2="{y:.1f}" stroke="#D55E00" '
                   'stroke-dasharray="4 3"/>')
    out.append("</svg>")
    return "\n".join(out)


def empty(title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="80" font-family="sans-serif">'
            f'<rect width="{W}" height="80" fill="#fff"/><text x="12" y="30" font-size="13" '
            f'font-weight="bold">{escape(title)}</text><text x="12" y="56" fill="#666">no data</text></svg>')
