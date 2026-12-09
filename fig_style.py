"""Shared manuscript figure style: one font, one set of sizes, print-size canvases.

Every main-figure builder draws on a canvas no larger than MAX_W x MAX_H inches
(6.5 x 8 in, 16.5 x 20 cm), so the point sizes below are the printed sizes.

    import fig_style as fs
    with fs.style():                      # rcParams for the whole figure
        fig = plt.figure(figsize=(fs.MAX_W, 7))
        ...draw panels...
        fs.normalize_fonts(fig)           # force every text to its role's size
        fs.panel_letters(fig, axes)       # bold letters at each panel's top-left
        fs.save(fig, out_dir, name)       # pdf (TrueType text) + 600 dpi png

normalize_fonts() is what keeps the figures in sync: panel functions carry many
hard-coded fontsize= values written for other canvas sizes, and rather than
editing each one, every text is reset by role after drawing.
"""
import contextlib
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from matplotlib.text import Text

MAX_W, MAX_H = 6.5, 8.0          # inches

FONT = "Arial"
LETTER = 10                      # panel letters, bold
HEADER = 8                       # block headers (e.g. "WT", "G527R"), bold
LABEL = 7                        # axis labels and panel titles
TICK = 6                         # tick labels
LEGEND = 6                       # legend entries and legend titles
ANNOT = 6                        # in-panel annotations (n=, p=, stats boxes)
MIN_SIZE = 5                     # floor for dense in-panel labels (element names)

# ---------------------------------------------------------------------------
# Colours.  Red and blue mean direction ONLY (activated / repressed); every
# other grouping (genotype, response class, element type, motif presence) uses
# hues away from red and blue so it can never be read as a direction.
# ---------------------------------------------------------------------------
ACT = "#D6302A"            # activated / up
REP = "#2166AC"            # repressed / down
ACT_LIGHT = "#F2A29E"      # activated, second shade (e.g. G527R next to WT)
REP_LIGHT = "#9DC3E6"      # repressed, second shade
NS = "#A6A6A6"             # not significant / background points
G527R_ALPHA = 0.40         # WT and G527R in the SAME panel: same colour, G527R more
                           # transparent (panels showing G527R alone stay full colour)

WT = "#3F3F3F"             # genotype: wild type (charcoal)
G527R = "#B8860B"          # genotype: G527R (dark goldenrod)
WT_LIGHT = "#BDBDBD"       # light fills of the same genotypes
G527R_LIGHT = "#E8CF8E"

RIS = "#1B9E77"             # response class: responsive immediate (teal-green)
RLS = "#7570B3"             # response class: responsive late (slate purple)
SHUF = "#8C8C8C"           # shuffled controls

TYPE = {                   # element type: the original rfp_bin_step_analysis.py colours
    "Unperturbed": "#E8703A",  # (Partially Perturbed, absent there, from the step script)
    "Partially Perturbed": "#C9A227",
    "Fully Perturbed": "#7B4FA3",
    "MYT1L-bound, no motif": "#159B9B",
    "Open Chromatin Control": "#5FA8DC",
    "Shuffled Control": SHUF,
}

MOTIF = "#C51B7D"          # canonical MYT1L motif present (magenta) ...
NO_MOTIF = "#4D9221"       # ... and absent (green): a pair used for nothing else

COND_A = "#D9D9D9"         # condition pair in box plots: no MYT1L (light) ...
COND_B = "#5A5A5A"         # ... vs MYT1L bin 1 (dark)
DARK = "#3F3F3F"           # neutral data colour (motif present, data points)
LIGHT = "#A8A8A8"          # neutral contrast (motif absent)

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": [FONT, "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
    "mathtext.default": "regular",
    "font.size": LABEL,
    "axes.labelsize": LABEL, "axes.titlesize": LABEL,
    "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "legend.fontsize": LEGEND, "legend.title_fontsize": LEGEND,
    "figure.titlesize": HEADER,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "patch.linewidth": 0.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5,
    "axes.titlepad": 3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.facecolor": "white", "axes.edgecolor": "black",
    "xtick.color": "black", "ytick.color": "black", "axes.labelcolor": "black",
    "xtick.bottom": True, "ytick.left": True,
    "grid.linewidth": 0.4, "grid.alpha": 0.3,
    "legend.frameon": False,
    "lines.markersize": 3,
    "legend.borderpad": 0.3, "legend.labelspacing": 0.3, "legend.handlelength": 1.4,
    "legend.handletextpad": 0.4, "legend.borderaxespad": 0.3, "legend.columnspacing": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # editable TrueType text
    "svg.fonttype": "none",
    "savefig.dpi": 600,
}


def apply():
    """Set the style globally (for scripts that draw several figures)."""
    mpl.rcParams.update(RC)


@contextlib.contextmanager
def style(extra=None):
    """rc_context with the shared style (plus optional overrides)."""
    rc = dict(RC)
    rc.update(extra or {})
    with mpl.rc_context(rc):
        yield


# Unicode glyphs Arial lacks -> mathtext equivalents
_GLYPHS = {"₂": "$_2$", "₁₀": "$_{10}$", "₀": "$_0$", "₅₀": "$_{50}$"}


def _set(t, size, bold=None):
    s = t.get_text()
    if any(g in s for g in _GLYPHS):
        for g in sorted(_GLYPHS, key=len, reverse=True):
            s = s.replace(g, _GLYPHS[g])
        t.set_text(s)
    t.set_fontsize(size)
    t.set_fontfamily("sans-serif")
    if bold is not None:
        t.set_fontweight("bold" if bold else "normal")


def normalize_fonts(fig, keep=(), annot=ANNOT, min_size=MIN_SIZE):
    """Reset every text in `fig` to its role's size.

    axis labels, titles -> LABEL; tick labels -> TICK; legend text -> LEGEND;
    other in-axes text -> `annot`, except text already drawn smaller (dense
    element labels), which is kept but floored at `min_size`.
    Figure-level text is left alone (letters / headers are placed by their own
    helpers).  Texts in `keep` are not touched.
    """
    keep = set(map(id, keep))
    for ax in fig.get_axes():
        for t in (ax.xaxis.label, ax.yaxis.label):
            if id(t) not in keep:
                _set(t, LABEL)
        for t in (ax.title, ax._left_title, ax._right_title):
            if id(t) not in keep:
                _set(t, LABEL, bold=False)
        for t in ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both"):
            if id(t) not in keep:
                _set(t, TICK)
        # offset text ("1e-3") and scientific multipliers
        for t in (ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()):
            _set(t, TICK)
        legs = [c for c in ax.get_children() if isinstance(c, Legend)]
        leg_texts = set()
        for leg in legs:
            for t in leg.get_texts() + [leg.get_title()]:
                leg_texts.add(id(t))
                if id(t) not in keep:
                    _set(t, LEGEND)
        for t in ax.findobj(Text, include_self=False):
            i = id(t)
            if i in keep or i in leg_texts or not t.get_text().strip():
                continue
            if t in (ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title,
                     ax._right_title):
                continue
            if t in ax.get_xticklabels(which="both") or t in ax.get_yticklabels(which="both"):
                continue
            if t.get_fontsize() < annot:
                _set(t, max(min_size, t.get_fontsize()))
            else:
                _set(t, annot)
    for leg in fig.legends:
        for t in leg.get_texts() + [leg.get_title()]:
            _set(t, LEGEND)


def _is_direction(c, tol=0.03):
    """True if colour c has the activated or repressed hue (any alpha; also
    after seaborn's desaturation of box / violin faces)."""
    import colorsys
    import matplotlib.colors as mcolors
    try:
        rgb = mcolors.to_rgb(c)
    except (ValueError, TypeError):
        return False
    h, l, s = colorsys.rgb_to_hls(*rgb)
    if s < 0.35:
        return False
    for ref in (ACT, REP):
        hr, lr, _ = colorsys.rgb_to_hls(*mcolors.to_rgb(ref))
        # lightness check keeps the light-blue Open Chromatin type colour out
        if min(abs(h - hr), 1 - abs(h - hr)) < tol and abs(l - lr) < 0.12:
            return True
    return False


def shade_direction(ax, alpha=None):
    """G527R panels: make every activated / repressed (red / blue) mark in `ax`,
    including its legend, `alpha`-transparent (default G527R_ALPHA).  Outlines
    and other colours are left as they are."""
    import matplotlib.colors as mcolors
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.collections import Collection
    alpha = G527R_ALPHA if alpha is None else alpha

    def fade(c):
        r, g, b, a = mcolors.to_rgba(c)
        return (r, g, b, alpha * a)

    def take_alpha(artist, colour):
        """Fold an artist-level alpha (which would override the colour's own
        alpha) into the colour, so only the face is faded, not the outline."""
        a = artist.get_alpha()
        if a is None:
            return colour
        artist.set_alpha(None)
        r, g, b, ca = mcolors.to_rgba(colour)
        return (r, g, b, ca * a)

    objs = [ax] + [c for c in ax.get_children() if isinstance(c, Legend)]
    for o in objs:
        for p in o.findobj(Patch, include_self=False):
            if p is ax.patch:
                continue
            if _is_direction(p.get_facecolor()):
                p.set_facecolor(fade(take_alpha(p, p.get_facecolor())))
        for ln in o.findobj(Line2D, include_self=False):
            if _is_direction(ln.get_color()):
                ln.set_color(fade(ln.get_color()))
            if _is_direction(ln.get_markerfacecolor()):
                ln.set_markerfacecolor(fade(ln.get_markerfacecolor()))
            if _is_direction(ln.get_markeredgecolor()):
                ln.set_markeredgecolor(fade(ln.get_markeredgecolor()))
        for c in o.findobj(Collection, include_self=False):
            fc = c.get_facecolor()
            if len(fc) and any(_is_direction(x) for x in fc):
                a = c.get_alpha()
                if a is not None:                  # fold artist alpha into colours
                    c.set_alpha(None)
                    fc = [(r, g, b, ca * a) for r, g, b, ca in fc]
                c.set_facecolor([fade(x) if _is_direction(x) else x for x in fc])
            ec = c.get_edgecolor()
            if len(ec) and any(_is_direction(x) for x in ec):
                c.set_edgecolor([fade(x) if _is_direction(x) else x for x in ec])
        # text stays opaque so coloured labels (n=, counts) remain legible


def thin_marks(fig, lw_scale=0.45, lw_min=0.5, ms_scale=0.45, ms_min=1.5):
    """Scale lines, patch outlines and line markers drawn for a large canvas
    down to print size (lines never thinner than lw_min)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.collections import LineCollection, PolyCollection, PathCollection
    for ax in fig.get_axes():
        for ln in ax.findobj(Line2D, include_self=False):
            if ln.get_linewidth() > lw_min:
                ln.set_linewidth(max(lw_min, ln.get_linewidth() * lw_scale))
            if ln.get_marker() not in (None, "None", "", " "):
                ln.set_markersize(max(ms_min, ln.get_markersize() * ms_scale))
                ln.set_markeredgewidth(min(ln.get_markeredgewidth(), 0.6))
        for p in ax.findobj(Patch, include_self=False):
            if p is ax.patch:
                continue
            if p.get_linewidth() > lw_min:
                p.set_linewidth(max(lw_min, p.get_linewidth() * lw_scale))
        for c in ax.collections:
            if isinstance(c, (LineCollection, PolyCollection)) and not isinstance(c, PathCollection):
                lws = c.get_linewidths()
                if len(lws):
                    c.set_linewidths([max(lw_min, w * lw_scale) if w > lw_min else w
                                      for w in lws])


def panel_letters(fig, axes, letters=None, dx=0.0, dy=0.0):
    """Bold letters at the top-left corner of each panel's full extent (axes plus
    tick labels, axis labels and title): the letter's left edge is level with the
    leftmost label and its top with the title (or the axes top if untitled).
    dx / dy: extra offset in inches (left / up)."""
    letters = letters or "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    out = []
    for letter, ax in zip(letters, axes):
        bb = ax.get_tightbbox(r)
        top = ax.get_window_extent(r).y1
        titled = [t for t in (ax.title, ax._left_title, ax._right_title)
                  if t.get_text().strip()]
        top += 0.03 * fig.dpi                       # just above the axes ...
        ylab = ax.yaxis.label
        if ylab.get_text().strip():                 # ... and above a long y label
            top = max(top, ylab.get_window_extent(r).y1 + 0.02 * fig.dpi)
        if titled:                                  # ... or on the title's baseline
            top = max(top, min(t.get_window_extent(r).y0 for t in titled))
        va = "bottom"
        x, y = inv.transform((bb.x0 - dx * fig.dpi, top + dy * fig.dpi))
        out.append(fig.text(x, y, letter, fontsize=LETTER, fontweight="bold",
                            ha="left", va=va))
    return out


def header(fig, x, y, text):
    """Bold block header in figure coordinates."""
    return fig.text(x, y, text, fontsize=HEADER, fontweight="bold", ha="left", va="bottom")


def save(fig, out, name, exts=("pdf", "png"), pad=0.03):
    """Save tight-cropped; warn if the cropped figure exceeds MAX_W x MAX_H."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = bb.width + 2 * pad, bb.height + 2 * pad
    os.makedirs(out, exist_ok=True)
    for ext in exts:
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=pad)
    flag = "" if (w <= MAX_W + 1e-3 and h <= MAX_H + 1e-3) else "   ** EXCEEDS 6.5 x 8 in **"
    print(f"wrote {name}  ({w:.2f} x {h:.2f} in){flag}")
    return w, h


def font_report(fig):
    """{size: count} over visible texts (for audits)."""
    import collections
    c = collections.Counter()
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            c[round(t.get_fontsize(), 1)] += 1
    return dict(sorted(c.items()))
