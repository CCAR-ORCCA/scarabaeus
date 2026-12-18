# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
"""
    Script to display the plot themes' colors, light and dark side by side: the named colors of
    the themes, the named colors of the other plots (``C``), and the palettes of
    ``scb.Plotting.color_palettes``.
"""
import sys
sys.path.append("./src/")
import scarabaeus as scb

Plotting = scb.Plotting

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle

THEMES = ("light", "dark")


def plot_theme_table(title, rows):
    """One row per color: its name, then a swatch and its hex value on each theme's background.

    ``rows`` is a list of ``(name, {theme name: color})``.
    """
    row_height, name_width, column_width, swatch_width = 0.3, 2.6, 2.2, 0.55
    width = name_width + column_width * len(THEMES)
    height = row_height * (len(rows) + 2.6)
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_axis_off()
    ax.text(0.1, row_height * 0.6, title, fontsize=11, fontweight="bold", va="center")
    for j, name in enumerate(THEMES):
        theme = Plotting.theme(name)
        x0 = name_width + j * column_width
        ax.add_patch(Rectangle((x0, row_height * 1.1), column_width, height, color=theme.background, lw=0))
        ax.text(x0 + 0.1, row_height * 1.6, name, fontsize=10, va="center", color=theme.text)
    for i, (label, colors) in enumerate(rows):
        y = row_height * (i + 2.6)
        ax.text(0.1, y, label, fontsize=9, va="center", family="monospace")
        for j, name in enumerate(THEMES):
            theme = Plotting.theme(name)
            color = colors[name]
            x0 = name_width + j * column_width + 0.1
            ax.add_patch(Rectangle((x0, y - row_height * 0.32), swatch_width, row_height * 0.64,
                                   facecolor=color, edgecolor=theme.rule, lw=0.6))
            ax.text(x0 + swatch_width + 0.1, y, mcolors.to_hex(color), fontsize=8.5, va="center",
                    family="monospace", color=theme.text)
    return fig


light, dark = Plotting.theme("light"), Plotting.theme("dark")

# The themes' named colors, used by the navigation plots (Plotting.theme())
named = [name for name in light.colors() if not name.startswith(("classic ", "cycle"))]
named += ["accent", "warn", "ok", "tracking", "flag"]
plot_theme_table("Theme colors (navigation plots)",
                 [(name, {t: getattr(Plotting.theme(t), name) for t in THEMES}) for name in named])
plot_theme_table("Theme color cycle",
                 [(f"cycle[{i}]", {t: Plotting.theme(t).cycle[i] for t in THEMES})
                  for i in range(len(light.cycle))])

# The other plots' colors by use (Plotting.C): their look as always in light, a counterpart in dark
plot_theme_table("Other plots' colors (Plotting.C)",
                 [(name, {t: Plotting.counterpart(hex_light, t) for t in THEMES})
                  for name, hex_light in Plotting.CLASSIC_NAMES.items()])

# The palettes of Plotting.color_palettes, as the plots read them in each theme
for palette, colors in scb.Plotting.color_palettes.items():
    plot_theme_table(palette, [(f"{palette.removesuffix('_palette')}[{i}]",
                                {t: Plotting.counterpart(c, t) for t in THEMES})
                               for i, c in enumerate(colors)])

plt.show()
