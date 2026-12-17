"""Shared typography and export settings for scientific figures."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = ROOT / "paper_reproduction"
CONFIG = json.loads((HERE / "figure_config.json").read_text(encoding="utf-8"))
FAMILY = "DejaVu Sans"

INK = "#172538"
MUTED = "#526276"
REAL = "#8D9BAB"
BLUE = "#15756F"
PURPLE = "#675398"
FAIL = "#AD482D"
PALE = "#E7EDF2"
CLASS_NAMES = "Plane Car Bird Cat Deer Dog Frog Horse Ship Truck".split()

plt.rcParams.update({"font.family": FAMILY, "font.size": 10, "axes.titlesize": 11,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.edgecolor": REAL, "axes.spines.top": False,
    "axes.spines.right": False, "axes.unicode_minus": False, "xtick.color": MUTED,
    "ytick.color": MUTED, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42})

MANIFEST = []


def export(fig, out, name, title, vector=False, preview=True):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    settings = dict(facecolor="white", bbox_inches="tight", pad_inches=.09)
    fig.savefig(path, dpi=CONFIG["figure_dpi"], **settings)
    if vector:
        fig.savefig(out / f"{name}.svg", **settings)
    plt.close(fig)
    if preview:
        MANIFEST.append(dict(png=path, title=title))


def canvas(width=10, height=5.6):
    return plt.figure(figsize=(width, height))


def panel(ax, letter):
    ax.text(-.11, 1.035, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=11, fontweight="bold")


def image_grid(fig, rows, columns, bounds=(.16, .07, .97, .91), below=None):
    left, bottom, right, top = bounds
    gs = fig.add_gridspec(len(rows), len(columns), left=left, bottom=bottom, right=right,
                          top=top, wspace=.07, hspace=.09)
    for row, (name, images) in enumerate(rows):
        for col, pixels in enumerate(images):
            ax = fig.add_subplot(gs[row, col])
            image = np.asarray(pixels)
            if image.ndim == 1:
                image = image.reshape(28, 28)
            if image.ndim == 3 and image.shape[0] == 3:
                image = image.transpose(1, 2, 0)
            ax.imshow(np.clip(image, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_axis_off()
            if row == 0:
                ax.set_title(columns[col], fontsize=10, pad=5)
            if col == 0 and name:
                ax.text(-.15, .5, name, transform=ax.transAxes, ha="right", va="center",
                        color=INK, fontsize=10)
            if below is not None and row == len(rows) - 1:
                ax.text(.5, -.105, below[col], transform=ax.transAxes, ha="center", va="top",
                        color=MUTED, fontsize=9)


def atlas(out, name, arrays):
    """One full image atlas. Order is explicit, no screening or rescaling."""
    out.mkdir(parents=True, exist_ok=True)
    canvas_rows = []
    for name_row, pixels in arrays:
        grid = np.asarray(pixels)
        channels = 1 if grid.ndim == 3 else 3
        if channels == 1:
            grid = grid.reshape(*grid.shape[:2], 28, 28, 1)
        else:
            grid = grid.transpose(0, 1, 3, 4, 2)
        n, k, h, w, c = grid.shape
        rgb = np.repeat(grid, 3, axis=-1) if c == 1 else grid
        rgb = (255 * np.clip(rgb, 0, 1)).round().astype(np.uint8)
        strip = Image.new("RGB", (84 + k * (w + 3), 20 + n * (h + 3)), "white")
        draw = ImageDraw.Draw(strip)
        draw.text((2, 2), name_row, fill=INK)
        for i in range(n):
            draw.text((6, 20 + i * (h + 3) + 7), str(i), fill=INK)
            for j in range(k):
                strip.paste(Image.fromarray(rgb[i, j]), (80 + j * (w + 3), 20 + i * (h + 3)))
        canvas_rows.append(strip)
    combined = Image.new("RGB", (max(i.width for i in canvas_rows), sum(i.height for i in canvas_rows)), "white")
    y = 0
    for strip in canvas_rows:
        combined.paste(strip, (0, y))
        y += strip.height
    combined.save(out / f"{name}.png")


def draw_points(ax, x, color, **kwargs):
    if len(x):
        ax.scatter(x[:, 0], x[:, 1], c=color, **kwargs)


def mark(x, color, marker):
    return Line2D([], [], linestyle="none", marker=marker, markerfacecolor=color, markeredgecolor=color,
                  color=color, label=x, markersize=8)


def arrow(ax, path, color, index=0, compact=False):
    ax.plot(*path.T, c=color, lw=1.2 if compact else 1.8, alpha=.75)
    ax.scatter(*path[0], facecolor="white", edgecolor=color, s=31, zorder=5)
    ax.scatter(*path[-1], color=color, marker="X", s=57, zorder=6, linewidth=.5)
    if np.linalg.norm(path[index+1] - path[index]) > .02:
        ax.annotate("", xy=path[index+1], xytext=(path[index+1]+path[index]) / 2,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1))


def preview(out):
    cols, width, height = 3, 680, 390
    rows = (len(MANIFEST) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width + 36, rows * height + 68), "white")
    draw = ImageDraw.Draw(sheet)
    font = font_manager.findfont(FAMILY)
    regular = ImageFont.truetype(font, 19)
    title = ImageFont.truetype(font, 32)
    draw.text((24, 14), "TagReverse figures", font=title, fill=INK)
    for i, item in enumerate(MANIFEST):
        x, y = 24 + (i % cols) * width, 65 + (i // cols) * height
        with Image.open(item["png"]) as full:
            thumb = full.convert("RGB")
            thumb.thumbnail((width - 32, height - 55), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x + (width - 32 - thumb.width) // 2, y + 34))
        draw.line((x, y + 28, x + width - 32, y + 28), fill=PALE, width=2)
        draw.text((x, y), f"{i + 1:02d}  {item['title']}", font=regular, fill=INK)
    sheet.save(out / "PREVIEW.png")
    (out / "render_manifest.json").write_text(json.dumps(
        [{"png": i["png"].relative_to(out).as_posix(), "title": i["title"]} for i in MANIFEST],
        ensure_ascii=False, indent=2), encoding="utf-8")
