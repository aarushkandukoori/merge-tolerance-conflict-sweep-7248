"""Toy illustration on synthetic data.

A write-time merge step that ignores where a statement came from can fold
two disagreeing sources into one memory. This script sweeps the merge
tolerance and ablates one ingredient (whether merges are keyed by source)
to show when a cross-source disagreement stays visible at read time.

Inspired by Menon et al., Compile-on-Read or Compile-on-Write? A Hybrid
Context Graph for Agentic Retrieval (arXiv:2612.27248). All data, numbers,
thresholds and merge rules here are the toy's own choices. Nothing here
reproduces or tests the system described in that paper.

Dependencies: Python 3 standard library only. If matplotlib is installed it
is used to draw the figure; otherwise a small built-in PNG writer draws a
simplified black-and-white version of the same four panels. results.json
does not depend on which figure backend is used.

Run from anywhere:  python3 src/run_demo.py
"""

import json
import math
import os
import random
import struct
import zlib

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
except Exception:  # matplotlib (or its numpy dependency) is not installed
    plt = None

SEED = 0
N_ENTITIES = 400            # toy "projects", each with a delivery estimate
P_CONFLICT = 0.5            # share of projects where two sources truly disagree
GAP_RANGE = (2.0, 6.0)      # size of a true disagreement, in weeks
NOISE_SD = 0.6              # restatement noise within one source, in weeks
EVENTS_PER_SOURCE = (4, 8)  # inclusive range of restatements per source
DELTA = 1.5                 # read-time flag: two memories differ by >= DELTA
TAUS = [round(0.25 * i, 2) for i in range(1, 25)]  # 0.25 .. 6.0 weeks
GAP_BINS = [2.0, 3.0, 4.0, 5.0, 6.0]               # bins for the heatmap

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results")


# ---------------------------------------------------------------------------
# Simulation (pure standard library, deterministic for a fixed seed)
# ---------------------------------------------------------------------------

def mean(xs):
    """Arithmetic mean of an iterable; NaN if empty."""
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def make_entities(rng):
    """Generate synthetic event streams (toy data).

    Each entity gets noisy statements from two sources, "eng" and "sales".
    In conflicting entities the sales estimate sits `gap` weeks below the
    eng estimate. Statements are interleaved in a random arrival order.
    """
    entities = []
    for _ in range(N_ENTITIES):
        base = rng.uniform(6.0, 16.0)
        conflict = rng.random() < P_CONFLICT
        gap = rng.uniform(*GAP_RANGE) if conflict else 0.0
        events = []
        for src, mu in (("eng", base), ("sales", base - gap)):
            k = rng.randint(EVENTS_PER_SOURCE[0], EVENTS_PER_SOURCE[1])
            for _ in range(k):
                events.append((src, mu + rng.gauss(0.0, NOISE_SD)))
        rng.shuffle(events)
        entities.append({"conflict": conflict, "gap": gap, "events": events})
    return entities


def compile_on_write(events, tau, keyed):
    """Toy online merge rule applied as each event arrives.

    The new value joins the nearest existing memory if it lies within tau
    of that memory's running mean. Otherwise it starts a new memory. If
    keyed is True, only memories from the same source are candidates.
    """
    mems = []
    for src, v in events:
        best, best_d = None, None
        for m in mems:
            if keyed and src not in m["src"]:
                continue
            d = abs(v - m["mean"])
            if best_d is None or d < best_d:
                best, best_d = m, d
        if best is not None and best_d <= tau:
            best["n"] += 1
            best["mean"] += (v - best["mean"]) / best["n"]
            best["src"].add(src)
        else:
            mems.append({"mean": v, "n": 1, "src": {src}})
    return mems


def has_flag(values):
    """Read-time check: flag if any two memory values differ by >= DELTA."""
    return len(values) > 1 and (max(values) - min(values)) >= DELTA


def reference_flags(entities):
    """Reference read: compare per-source means of the raw events."""
    out = []
    for e in entities:
        eng = [v for s, v in e["events"] if s == "eng"]
        sales = [v for s, v in e["events"] if s == "sales"]
        out.append(abs(mean(eng) - mean(sales)) >= DELTA)
    return out


def gap_bin(gap):
    """Index of the heatmap gap bin (equal-width bins, clipped)."""
    nb = len(GAP_BINS) - 1
    width = GAP_BINS[1] - GAP_BINS[0]
    b = int((gap - GAP_BINS[0]) // width)
    return min(max(b, 0), nb - 1)


def sweep(entities, keyed):
    """Run the merge rule at every tau and collect read-time metrics."""
    nb = len(GAP_BINS) - 1
    bins = [gap_bin(e["gap"]) if e["conflict"] else -1 for e in entities]
    res = {"recall": [], "false_alarm": [], "mems": [],
           "by_bin": [[float("nan")] * len(TAUS) for _ in range(nb)]}
    for j, tau in enumerate(TAUS):
        flags, n_mem = [], 0
        for e in entities:
            m = compile_on_write(e["events"], tau, keyed)
            flags.append(has_flag([x["mean"] for x in m]))
            n_mem += len(m)
        res["recall"].append(
            mean(f for f, e in zip(flags, entities) if e["conflict"]))
        res["false_alarm"].append(
            mean(f for f, e in zip(flags, entities) if not e["conflict"]))
        res["mems"].append(n_mem / len(entities))
        for b in range(nb):
            sel = [f for f, bb in zip(flags, bins) if bb == b]
            if sel:
                res["by_bin"][b][j] = mean(sel)
    return res


def at_tau(series, tau):
    """Look up a sweep value at a given tau."""
    j = min(range(len(TAUS)), key=lambda i: abs(TAUS[i] - tau))
    return round(float(series[j]), 3)


def half_recall_tau(recall):
    """Smallest swept tau where recall falls below 0.5, or 'none'."""
    for tau, r in zip(TAUS, recall):
        if r < 0.5:
            return float(tau)
    return "none"


# ---------------------------------------------------------------------------
# Figure, option 1: matplotlib (used when available)
# ---------------------------------------------------------------------------

def make_figure_mpl(blind, keyed, ref_recall, ref_fa, path):
    """Four panels, black and white friendly, 900x600 px at dpi 120."""
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.0), dpi=120)
    sty_b = dict(color="black", linestyle="-", marker="o", markersize=3)
    sty_k = dict(color="black", linestyle="--", marker="s", markersize=3,
                 markerfacecolor="white")
    sty_r = dict(color="gray", linestyle=":", linewidth=1.5)

    ax = axes[0, 0]
    ax.plot(TAUS, blind["recall"], label="merge ignores source", **sty_b)
    ax.plot(TAUS, keyed["recall"], label="merge keyed by source", **sty_k)
    ax.axhline(ref_recall, label="reference: per-source raw means", **sty_r)
    ax.set_xlabel("merge tolerance tau (weeks)")
    ax.set_ylabel("conflict recall")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=6, loc="lower left")

    ax = axes[0, 1]
    ax.plot(TAUS, blind["false_alarm"], **sty_b)
    ax.plot(TAUS, keyed["false_alarm"], **sty_k)
    ax.axhline(ref_fa, **sty_r)
    ax.set_xlabel("merge tolerance tau (weeks)")
    ax.set_ylabel("false alarm rate")
    ax.set_ylim(-0.05, 1.05)

    ax = axes[1, 0]
    ax.plot(TAUS, blind["mems"], **sty_b)
    ax.plot(TAUS, keyed["mems"], **sty_k)
    ax.set_xlabel("merge tolerance tau (weeks)")
    ax.set_ylabel("memories per entity")

    ax = axes[1, 1]
    half = (TAUS[1] - TAUS[0]) / 2
    im = ax.imshow(blind["by_bin"], origin="lower", aspect="auto",
                   cmap="gray", vmin=0, vmax=1,
                   extent=[TAUS[0] - half, TAUS[-1] + half,
                           GAP_BINS[0], GAP_BINS[-1]])
    ax.plot([2, 6], [2, 6], color="white", linewidth=3)
    ax.plot([2, 6], [2, 6], color="black", linestyle="--", linewidth=1,
            label="tau = gap")
    ax.set_xlabel("merge tolerance tau (weeks)")
    ax.set_ylabel("true gap (weeks)")
    ax.set_title("recall, merge ignores source", fontsize=8)
    ax.legend(fontsize=6, loc="upper left")
    fig.colorbar(im, ax=ax, fraction=0.05)

    fig.suptitle("Toy write-time merge sweep (synthetic data, seed %d)" % SEED,
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure, option 2: built-in PNG writer (standard library only)
# ---------------------------------------------------------------------------

FONT = {
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".####"),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": (".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "J": ("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "#.#.#", ".#.#."),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    "0": (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": ("#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": ("..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."),
    "-": (".....", ".....", ".....", "#####", ".....", ".....", "....."),
    ".": (".....", ".....", ".....", ".....", ".....", ".##..", ".##.."),
    ",": (".....", ".....", ".....", ".....", ".##..", "..#..", ".#..."),
    ":": (".....", ".##..", ".##..", ".....", ".##..", ".##..", "....."),
    "(": ("...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."),
    ")": (".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."),
    "=": (".....", ".....", "#####", ".....", "#####", ".....", "....."),
}


def text_width(s, scale=1):
    return max(0, len(s) * 6 * scale - scale)


class Canvas:
    """Minimal 8-bit grayscale raster with a PNG writer."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h))
        self.unclip()

    def unclip(self):
        self.clip = (0, 0, self.w - 1, self.h - 1)

    def set(self, x, y, v):
        x0, y0, x1, y1 = self.clip
        if x0 <= x <= x1 and y0 <= y <= y1:
            self.px[y * self.w + x] = v

    def fill(self, x0, y0, x1, y1, v):
        for y in range(min(y0, y1), max(y0, y1) + 1):
            for x in range(min(x0, x1), max(x0, x1) + 1):
                self.set(x, y, v)

    def rect(self, x0, y0, x1, y1, v):
        self.fill(x0, y0, x1, y0, v)
        self.fill(x0, y1, x1, y1, v)
        self.fill(x0, y0, x0, y1, v)
        self.fill(x1, y0, x1, y1, v)

    def dot(self, x, y, v, width):
        lo = -(width // 2)
        for dy in range(lo, lo + width):
            for dx in range(lo, lo + width):
                self.set(x + dx, y + dy, v)

    def disc(self, cx, cy, r, v):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r + r:
                    self.set(cx + dx, cy + dy, v)

    def polyline(self, pts, v, width=1, dash=None):
        dist = 0.0
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            seg = math.hypot(xb - xa, yb - ya)
            n = max(1, int(math.ceil(seg)))
            for i in range(n + 1):
                t = i / n
                if dash and (dist + t * seg) % (dash[0] + dash[1]) >= dash[0]:
                    continue
                x = int(round(xa + t * (xb - xa)))
                y = int(round(ya + t * (yb - ya)))
                self.dot(x, y, v, width)
            dist += seg

    def text(self, x, y, s, scale=1, v=0, vertical=False):
        """Horizontal: (x, y) is top-left. Vertical (reads bottom to top):
        (x, y) is bottom-left."""
        for i, ch in enumerate(s.upper()):
            glyph = FONT.get(ch)
            if glyph is None:
                continue
            for gy, row in enumerate(glyph):
                for gx, c in enumerate(row):
                    if c != "#":
                        continue
                    px, py = (i * 6 + gx) * scale, gy * scale
                    for sy in range(scale):
                        for sx in range(scale):
                            if vertical:
                                self.set(x + py + sy, y - px - sx, v)
                            else:
                                self.set(x + px + sx, y + py + sy, v)

    def save_png(self, path):
        rows = [b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                for y in range(self.h)]

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", crc))

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
               + chunk(b"IDAT", zlib.compress(b"".join(rows), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


STY_BLIND = {"v": 0, "width": 2, "dash": None, "marker": "o"}
STY_KEYED = {"v": 0, "width": 2, "dash": (6, 4), "marker": "s"}
STY_REF = {"v": 128, "width": 2, "dash": (2, 3), "marker": None}
STY_DIAG = {"v": 0, "width": 1, "dash": (4, 3), "marker": None}


def fmt_tick(t):
    return ("%.2f" % t).rstrip("0").rstrip(".")


def draw_marker(cv, x, y, kind):
    if kind == "o":
        cv.disc(x, y, 3, 0)
    elif kind == "s":
        cv.fill(x - 3, y - 3, x + 3, y + 3, 255)
        cv.rect(x - 3, y - 3, x + 3, y + 3, 0)


class Panel:
    """One plot area on the canvas with linear data-to-pixel mapping."""

    def __init__(self, cv, box, xlim, ylim):
        self.cv = cv
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlim, self.ylim = xlim, ylim

    def X(self, x):
        a, b = self.xlim
        return int(round(self.x0 + (x - a) / (b - a) * (self.x1 - self.x0)))

    def Y(self, y):
        a, b = self.ylim
        return int(round(self.y1 - (y - a) / (b - a) * (self.y1 - self.y0)))

    def series(self, xs, ys, sty):
        cv = self.cv
        cv.clip = (self.x0, self.y0, self.x1, self.y1)
        pts = [(self.X(x), self.Y(y)) for x, y in zip(xs, ys)]
        cv.polyline(pts, sty["v"], sty["width"], sty["dash"])
        if sty["marker"]:
            for px, py in pts:
                draw_marker(cv, px, py, sty["marker"])
        cv.unclip()

    def hline(self, y, sty):
        self.series(list(self.xlim), [y, y], sty)

    def axes(self, xticks, yticks, xlabel, ylabel, title=None):
        cv = self.cv
        cv.rect(self.x0, self.y0, self.x1, self.y1, 0)
        for t in xticks:
            px = self.X(t)
            cv.fill(px, self.y1, px, self.y1 + 4, 0)
            lab = fmt_tick(t)
            cv.text(px - text_width(lab) // 2, self.y1 + 7, lab)
        for t in yticks:
            py = self.Y(t)
            cv.fill(self.x0 - 4, py, self.x0, py, 0)
            lab = fmt_tick(t)
            cv.text(self.x0 - 7 - text_width(lab), py - 3, lab)
        xc = (self.x0 + self.x1) // 2
        cv.text(xc - text_width(xlabel) // 2, self.y1 + 20, xlabel)
        ym = (self.y0 + self.y1) // 2
        cv.text(self.x0 - 42, ym + text_width(ylabel) // 2, ylabel,
                vertical=True)
        if title:
            cv.text(xc - text_width(title) // 2, self.y0 - 12, title)


def draw_legend(cv, x, y, entries, right_aligned=False):
    w = 34 + max(text_width(lab) for lab, _ in entries) + 6
    h = 12 * len(entries) + 6
    if right_aligned:
        x -= w
    cv.fill(x, y, x + w, y + h, 255)
    cv.rect(x, y, x + w, y + h, 0)
    for i, (lab, sty) in enumerate(entries):
        cy = y + 9 + 12 * i
        cv.polyline([(x + 5, cy), (x + 29, cy)], sty["v"], sty["width"],
                    sty["dash"])
        if sty["marker"]:
            draw_marker(cv, x + 17, cy, sty["marker"])
        cv.text(x + 34, cy - 3, lab)


def make_figure_builtin(blind, keyed, ref_recall, ref_fa, path):
    """Simplified 900x600 grayscale version of the same four panels."""
    cv = Canvas(900, 600)
    title = "Toy write-time merge sweep (synthetic data, seed %d)" % SEED
    cv.text(450 - text_width(title, 2) // 2, 8, title, scale=2)

    xlab = "merge tolerance tau (weeks)"
    xlim, xt = (0.0, 6.25), [0, 1, 2, 3, 4, 5, 6]
    ylim01, yt01 = (-0.05, 1.05), [0, 0.25, 0.5, 0.75, 1]

    p = Panel(cv, (70, 50, 410, 255), xlim, ylim01)
    p.hline(ref_recall, STY_REF)
    p.series(TAUS, blind["recall"], STY_BLIND)
    p.series(TAUS, keyed["recall"], STY_KEYED)
    p.axes(xt, yt01, xlab, "conflict recall")

    p = Panel(cv, (520, 50, 860, 255), xlim, ylim01)
    p.hline(ref_fa, STY_REF)
    p.series(TAUS, blind["false_alarm"], STY_BLIND)
    p.series(TAUS, keyed["false_alarm"], STY_KEYED)
    p.axes(xt, yt01, xlab, "false alarm rate")
    draw_legend(cv, 860 - 6, 56, [
        ("merge ignores source", STY_BLIND),
        ("merge keyed by source", STY_KEYED),
        ("reference: per-source raw means", STY_REF)], right_aligned=True)

    top = max(blind["mems"] + keyed["mems"]) * 1.1
    step = 50.0
    for s in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        if top / s <= 6:
            step = s
            break
    yt = [step * k for k in range(int(top // step) + 1)]
    p = Panel(cv, (70, 345, 410, 550), xlim, (0.0, top))
    p.series(TAUS, blind["mems"], STY_BLIND)
    p.series(TAUS, keyed["mems"], STY_KEYED)
    p.axes(xt, yt, xlab, "memories per entity")

    half = (TAUS[1] - TAUS[0]) / 2
    p = Panel(cv, (520, 345, 800, 550), (TAUS[0] - half, TAUS[-1] + half),
              (GAP_BINS[0], GAP_BINS[-1]))
    for b, row in enumerate(blind["by_bin"]):
        for j, r in enumerate(row):
            if r != r:  # NaN: empty bin, leave blank
                continue
            cv.fill(p.X(TAUS[j] - half), p.Y(GAP_BINS[b + 1]),
                    p.X(TAUS[j] + half), p.Y(GAP_BINS[b]),
                    int(round(255 * r)))
    p.series([2, 6], [2, 6], {"v": 255, "width": 4, "dash": None,
                              "marker": None})
    p.series([2, 6], [2, 6], STY_DIAG)
    p.axes([1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6], xlab, "true gap (weeks)",
           title="recall, merge ignores source")
    draw_legend(cv, 526, 351, [("tau = gap", STY_DIAG)])
    cx0, cx1 = 820, 835
    for py in range(p.y0, p.y1 + 1):
        g = int(round(255 * (p.y1 - py) / (p.y1 - p.y0)))
        cv.fill(cx0, py, cx1, py, g)
    cv.rect(cx0, p.y0, cx1, p.y1, 0)
    for t in (0, 0.5, 1):
        py = int(round(p.y1 - t * (p.y1 - p.y0)))
        cv.fill(cx1, py, cx1 + 3, py, 0)
        cv.text(cx1 + 6, py - 3, fmt_tick(t))

    cv.save_png(path)


def make_figure(blind, keyed, ref_recall, ref_fa, path):
    """Draw with matplotlib if possible, else with the built-in writer."""
    if plt is not None:
        try:
            make_figure_mpl(blind, keyed, ref_recall, ref_fa, path)
            return "matplotlib"
        except Exception as exc:  # fall back rather than fail the demo
            print("matplotlib figure failed (%s); using built-in writer" % exc)
    make_figure_builtin(blind, keyed, ref_recall, ref_fa, path)
    return "built-in PNG writer"


# ---------------------------------------------------------------------------

def main():
    rng = random.Random(SEED)
    entities = make_entities(rng)
    n_conf = sum(1 for e in entities if e["conflict"])

    blind = sweep(entities, keyed=False)
    keyed = sweep(entities, keyed=True)
    ref = reference_flags(entities)
    ref_recall = mean(f for f, e in zip(ref, entities) if e["conflict"])
    ref_fa = mean(f for f, e in zip(ref, entities) if not e["conflict"])

    results = {
        "n_entities": N_ENTITIES,
        "flag_delta": DELTA,
        "recall_blind_tau2": at_tau(blind["recall"], 2.0),
        "recall_blind_tau4": at_tau(blind["recall"], 4.0),
        "recall_keyed_tau4": at_tau(keyed["recall"], 4.0),
        "fa_blind_tau0.5": at_tau(blind["false_alarm"], 0.5),
        "fa_keyed_tau0.5": at_tau(keyed["false_alarm"], 0.5),
        "mems_blind_tau2": at_tau(blind["mems"], 2.0),
        "mems_keyed_tau2": at_tau(keyed["mems"], 2.0),
        "tau_half_recall_blind": half_recall_tau(blind["recall"]),
        "ref_recall": round(ref_recall, 3),
        "ref_false_alarm": round(ref_fa, 3),
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    backend = make_figure(blind, keyed, ref_recall, ref_fa,
                          os.path.join(OUT_DIR, "figure.png"))

    print("Toy illustration on synthetic data (seed %d)" % SEED)
    print("%d entities, %d with a true cross-source gap" % (N_ENTITIES, n_conf))
    print("tau   recall(blind) recall(keyed) fa(blind) fa(keyed) mems(blind)")
    for j, tau in enumerate(TAUS):
        if j % 4 == 3 or j == 0:
            print("%4.2f  %13.3f %13.3f %9.3f %9.3f %11.2f" % (
                tau, blind["recall"][j], keyed["recall"][j],
                blind["false_alarm"][j], keyed["false_alarm"][j],
                blind["mems"][j]))
    print("reference per-source raw means: recall %.3f, false alarm %.3f"
          % (ref_recall, ref_fa))
    print("blind recall first drops below 0.5 at tau =",
          results["tau_half_recall_blind"])
    print("figure drawn with:", backend)
    print("wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
