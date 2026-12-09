"""Shared Plotly theme for the presentation notebooks.

``register()`` installs a ``creditscore`` template as the default and sets the renderer; ``show()`` displays a
figure with the shared modebar config. Colours follow a validated categorical order (dataviz reference palette,
light mode): a slot always means the same entity across figures, and text never wears a series colour.
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
COLORWAY = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, Helvetica, Arial, sans-serif"

CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
    "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "creditscore_figure"},
}


def _template() -> go.layout.Template:
    axis = dict(
        showline=True, linecolor=GRID, linewidth=1, ticks="outside", tickcolor=GRID, ticklen=4,
        tickfont=dict(size=11, color=INK2), title=dict(font=dict(size=12, color=INK2), standoff=10),
        zeroline=False, automargin=True,
    )
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=FONT, size=12, color=INK2),
        title=dict(font=dict(size=16, color=INK, weight=600), x=0, xref="paper", xanchor="left",
                   y=0.98, yref="container", yanchor="top", pad=dict(b=6)),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=COLORWAY,
        margin=dict(l=64, r=28, t=96, b=56),
        xaxis=dict(axis, showgrid=False),
        yaxis=dict(axis, showgrid=True, gridcolor=GRID, gridwidth=1, showline=False, ticks=""),
        legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", yref="paper",
                    bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=INK2), itemclick="toggle",
                    itemdoubleclick="toggleothers"),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=GRID, font=dict(family=FONT, size=12, color=INK),
                        align="left"),
        hovermode="closest", bargap=0.28, bargroupgap=0.08,
    )
    t.data.bar = [go.Bar(marker=dict(cornerradius=4, line=dict(width=0)))]
    t.data.scatter = [go.Scatter(line=dict(width=2), marker=dict(size=8, line=dict(width=2, color=SURFACE)))]
    return t


def register(renderer: str = "plotly_mimetype+notebook_connected") -> None:
    """Default renderer: the Plotly mimetype (VS Code, JupyterLab) plus a small CDN-loading HTML fallback."""
    pio.templates["creditscore"] = _template()
    pio.templates.default = "creditscore"
    pio.renderers.default = renderer


def subplots(rows: int = 1, cols: int = 2, titles: tuple[str, ...] = (), **kw) -> go.Figure:
    """make_subplots with left-aligned panel titles in the text ink."""
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, **kw)
    for ann, (r, c) in zip(fig.layout.annotations, [(r, c) for r in range(1, rows + 1) for c in range(1, cols + 1)]):
        xa = fig.get_subplot(r, c).xaxis
        ann.update(x=xa.domain[0], xanchor="left", font=dict(size=13, color=INK, weight=600))
    return fig


def reference_line(fig: go.Figure, x, value: float, name: str, row: int | None = None, col: int | None = None,
                   showlegend: bool = True) -> None:
    """A dashed reference level drawn as a trace, so it is named in the legend instead of overlapping marks."""
    fig.add_trace(go.Scatter(x=list(x), y=[value] * len(x), mode="lines", name=name, showlegend=showlegend,
                             line=dict(color=INK2, width=1.2, dash="dash"), hoverinfo="skip", legendgroup=name),
                  row=row, col=col)


def show(fig: go.Figure, height: int = 420, title: str | None = None, name: str | None = None) -> None:
    """Title on the first row of the top margin, legend on the second, panel titles just above the plot area.

    ``name`` is stored in ``layout.meta``; scripts/build_notebooks.py exports each named figure to
    docs/figures/<name>.png so it can be viewed where Plotly does not render (e.g. GitHub).
    """
    if title:
        fig.update_layout(title_text=title)
    if name:
        fig.update_layout(meta={"figure_name": name})
    shown = [t for t in fig.data if t.showlegend is not False]
    has_legend = fig.layout.showlegend if fig.layout.showlegend is not None else len(shown) >= 2 or any(
        t.showlegend for t in fig.data)
    fig.update_layout(height=height, title_y=1 - 12 / height, margin_t=96 if has_legend else 66,
                      legend=dict(yref="container", y=1 - 44 / height, yanchor="top", x=0, xanchor="left",
                                  traceorder="normal"))
    fig.show(config=CONFIG)
