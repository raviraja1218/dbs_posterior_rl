"""One style for every paper figure (PLOS Computational Biology): Arial (Liberation Sans fallback), 7-9 pt,
Okabe-Ito colour-blind-safe palette with one fixed colour per controller, widths 5.2 or 7.5 in, height <= 8.75 in."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

W1, W2, HMAX = 5.2, 7.5, 8.75
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
CONTROLLERS = ["none", "continuous", "single", "dual", "pi", "nominal", "prior_rand", "post_rand", "post_cond"]
CCOL = {"none": "#BBBBBB", "continuous": OI["black"], "single": OI["orange"], "dual": OI["sky"], "pi": OI["yellow"],
        "nominal": OI["green"], "prior_rand": OI["purple"], "post_rand": OI["blue"], "post_cond": OI["vermillion"]}
CLABEL = {"none": "No DBS", "continuous": "Continuous DBS", "single": "Single-threshold aDBS",
          "dual": "Dual-threshold aDBS", "pi": "PI aDBS", "nominal": "Nominal RL", "prior_rand": "Prior-randomised RL",
          "post_rand": "Posterior-randomised RL", "post_cond": "Posterior-conditioned RL"}
CSHORT = {"none": "No\nDBS", "continuous": "Continuous\nDBS", "single": "Single-thr.\naDBS", "dual": "Dual-thr.\naDBS",
          "pi": "PI\naDBS", "nominal": "Nominal\nRL", "prior_rand": "Prior-rand.\nRL", "post_rand": "Post.-rand.\nRL",
          "post_cond": "Post.-cond.\nRL"}
CONE = {"none": "No DBS", "continuous": "Continuous", "single": "Single-thr. aDBS", "dual": "Dual-thr. aDBS",
        "pi": "PI aDBS", "nominal": "Nominal RL", "prior_rand": "Prior-rand. RL", "post_rand": "Post.-rand. RL",
        "post_cond": "Post.-cond. RL"}
PLABEL = {"pd": "pd", "g_stn_gpe": r"$g_{\mathrm{STN\to GPe}}$", "g_gpe_stn": r"$g_{\mathrm{GPe\to STN}}$",
          "g_gpe_gpe": r"$g_{\mathrm{GPe\to GPe}}$", "g_str_gpe": r"$g_{\mathrm{Str\to GPe}}$",
          "g_ctx_stn": r"$g_{\mathrm{Ctx\to STN}}$", "g_gpi_th": r"$g_{\mathrm{GPi\to Th}}$",
          "I_stn_bias": r"$I_{\mathrm{STN}}$", "I_gpe_app": r"$I_{\mathrm{GPe}}$", "noise_sd": r"$\sigma_{\mathrm{noise}}$"}


def font_name():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for f in ("Arial", "Liberation Sans", "DejaVu Sans"):
        if f in have:
            return f
    return "sans-serif"


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font_name(), "DejaVu Sans"], "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "normal", "lines.linewidth": 1.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": font_name(),
        "mathtext.it": font_name() + ":italic", "mathtext.default": "regular", "mathtext.cal": font_name(), "figure.dpi": 100})


def letter(ax, s, dx=-0.02, dy=1.0):
    """Bold panel letter at the top-left of an axes or subfigure (PLOS: upper-case A, B, ...)."""
    tgt = ax.transAxes if hasattr(ax, "transAxes") else ax.transSubfigure
    ax.text(dx, dy, s, transform=tgt, fontsize=9, fontweight="bold", va="bottom", ha="right" if dx < 0 else "left")
