"""
StackedSpectralPanel -- Abstract composer for vertically stacked spectral panels.

Manages a collection of :class:`SpectralPanel` instances laid out in a vertical stack using matplotlib's :class:`~matplotlib.gridspec.GridSpec`.
Each row (cell) may contain an **arbitrary number** of sub-panels arranged vertically with configurable height ratios. 

For example, a single spectrum axes (as in :class:`FullSpectrumPlot`) or a spectrum + residual pair (as in :class:`ResidualSpectrumPlot`).

Concrete subclasses must implement :meth:`_create_cell` to produce the panels and axes for each wavelength row, and may override the hooks :meth:`_prepare_render` (shared caches and y-limits computed once per render), :meth:`_post_render_cell` (per-row decoration) and :meth:`_legend_entries` (the molecule color legend).

Usage sketch::

    class MyStackedPlot(StackedSpectralPanel):
        def _create_cell(self, idx, xmin, xmax, gs_slot, **kw):
            ax = self.fig.add_subplot(gs_slot)
            panel = MyPanel(wave, flux, xmin, xmax, ax=ax)
            return [panel]

    plot = MyStackedPlot(wave, flux, n_panels=6)
    plot.generate_plot()
    plot.show()
"""
from __future__ import annotations

from abc import abstractmethod
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure as MplFigure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import MaxNLocator

from .ArtistTags import tag_artist
from .BasePlot import BasePlot
from .CompositePlot import CompositePlot
from .LegendStrategy import LegendStrategy, MoleculeColorLegend
from .ModelOverlays import summed_model_flux
from .SpectralPanel import GapMode, SpectralPanel, XScaling, peak_ylim
from .SpectrumPanel import SpectrumPanel

if TYPE_CHECKING:
    from matplotlib.gridspec import SubplotSpec
    from matplotlib.text import Text

    from iSLAT.Modules.DataTypes.MoleculeDict import MoleculeDict

    from .CompositeStackedPanel import CompositeStackedPanel


#: X-axis label of the bottom row of a stacked figure.
WAVELENGTH_LABEL = "Wavelength (μm)"


def draw_boxed_label(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    *,
    color: Any,
    box_color: Any,
    transform: Any = None,
    fontsize: float = 7,
    fontweight: str = "bold",
    ha: str = "left",
    va: str = "top",
    pad: float = 0.2,
    box_alpha: float = 0.6,
    zorder: float = 100,
    tag: Optional[str] = None,
    **text_kw: Any,
) -> "Text":
    """Draw *text* on a rounded, borderless box, e.g. a panel or spectrum name.

    *x*, *y* are in axes coordinates unless a *transform* is given.  The
    text is stamped with *tag* when one is given; other keywords go to
    ``ax.text``.
    """
    txt = ax.text(
        x, y, text,
        transform=ax.transAxes if transform is None else transform,
        fontsize=fontsize,
        fontweight=fontweight,
        color=color,
        ha=ha,
        va=va,
        bbox=dict(
            boxstyle=f"round,pad={pad}",
            facecolor=box_color,
            edgecolor="none",
            alpha=box_alpha,
        ),
        zorder=zorder,
        **text_kw,
    )
    if tag is not None:
        tag_artist(txt, tag)
    return txt


class StackedSpectralPanel(CompositePlot):
    """
    Abstract base for vertically stacked :class:`SpectralPanel` figures.

    Each row in the outer GridSpec is called a **cell**.  A cell may
    contain one or more sub-panels (axes) -- the concrete subclass
    decides via :meth:`_create_cell` and :meth:`_cell_height_ratios`.

    Parameters
    ----------
    wave_data : np.ndarray
        Full observed wavelength array.
    flux_data : np.ndarray
        Full observed flux array.
    error_data : np.ndarray, optional
        Flux uncertainties.
    molecules : MoleculeDict, optional
        Molecule collection forwarded to each child panel.
    n_panels : int
        Target number of wavelength rows.  Default 5.
    step : float, optional
        Fixed wavelength width per row.  Overrides *n_panels*.
    xlim_range : tuple[float, float], optional
        ``(start, end)`` wavelength sub-range to display.  Defaults to
        the full extent of *wave_data*.
    ymax_factor : float
        Fractional headroom above the peak flux per panel (0.2 = 20 %).
    uniform_ylim : bool
        When *True* all panels share the same vertical scale.
        Default *False*.
    hspace : float
        Smallest vertical gap between cells, as a fraction of the cell
        height; the layout widens it to fit the tick labels.  Default 0.15.
    row_height : float
        Base height (inches) per cell used for auto-figsize.
        Default 2.0.
    figsize : tuple, optional
        Explicit figure size.  When *None* it is computed from
        ``(default_fig_width, row_height * n_cells)``.
    wave_data_obs : np.ndarray, optional
        Observer-frame wavelengths, used by MoleculeDict methods that apply
        the stellar RV correction internally (summed model, matched
        sampling).  Defaults to *wave_data*.
    **kwargs
        Forwarded to :class:`BasePlot`.
    """
    #: Per-cell Y limits (set when rendering).
    _panel_ylims: Optional[List[Tuple[float, float]]] = None

    #: Shared y-axis label drawn down the left side of the figure.
    y_axis_label: str = "Flux Density (Jy)"
    #: Figure width (inches) when no *figsize* is given.
    default_fig_width: float = 14.0
    #: Font size of the molecule color legend (``None``: the strategy's default).
    legend_fontsize: Optional[float] = None

    def __init__(
        self,
        wave_data: np.ndarray,
        flux_data: np.ndarray,
        error_data: Optional[np.ndarray] = None,
        molecules: Optional["MoleculeDict"] = None,
        n_panels: int = 5,
        step: Optional[float] = None,
        xlim_range: Optional[Tuple[float, float]] = None,
        ymax_factor: float = 0.2,
        uniform_ylim: bool = False,
        hspace: float = 0.15,
        row_height: float = 2.0,
        figsize: Optional[Tuple[float, float]] = None,
        gap_mode: GapMode | str = GapMode.CONNECT,
        gap_threshold: Optional[float] = None,
        x_scaling: XScaling | str = XScaling.WAVELENGTH,
        panel_ranges: Optional[Sequence[Tuple[float, float]]] = None,
        wave_data_obs: Optional[np.ndarray] = None,
        **kwargs,
    ):
        super().__init__(figsize=figsize, **kwargs)

        # Stacked-panel plots default to the molecule color legend.
        if not isinstance(self.legend_strategy, MoleculeColorLegend):
            # Only override if caller didn't explicitly pass a strategy.
            if 'legend_strategy' not in kwargs:
                self.legend_strategy = MoleculeColorLegend()

        self.wave_data = np.asarray(wave_data)
        self.flux_data = np.asarray(flux_data)
        self.error_data = (
            np.asarray(error_data) if error_data is not None else None
        )
        self.wave_data_obs: np.ndarray = (
            np.asarray(wave_data_obs) if wave_data_obs is not None
            else self.wave_data
        )
        self.molecules = molecules
        self.n_panels = n_panels
        self.ymax_factor = ymax_factor
        self.uniform_ylim = uniform_ylim
        self.hspace = hspace
        self.row_height = row_height

        # Gap handling
        if isinstance(gap_mode, str):
            gap_mode = GapMode(gap_mode)
        self.gap_mode: GapMode = gap_mode
        self.gap_threshold: Optional[float] = gap_threshold

        # Horizontal-axis scaling strategy
        if isinstance(x_scaling, str):
            x_scaling = XScaling(x_scaling)
        self.x_scaling: XScaling = x_scaling

        # Wavelength range
        if xlim_range is not None:
            self._xlim_start, self._xlim_end = xlim_range
        else:
            self._xlim_start = float(np.nanmin(self.wave_data))
            self._xlim_end = float(np.nanmax(self.wave_data))

        #: Saved-line labels on/off; ``None`` follows the "Full Spectrum" view toggle.
        self.show_saved_line_labels: Optional[bool] = None

        # Explicit per-panel ranges override the automatic split (see set_panel_ranges).
        self.panel_ranges: Optional[List[Tuple[float, float]]] = (
            self._validate_panel_ranges(panel_ranges) if panel_ranges else None
        )

        # Compute panel edges and ends
        self._compute_panel_layout(step=step)

        # Auto figsize
        if self._figsize is None:
            self._figsize = (self.default_fig_width, self.row_height * len(self._panel_edges))

        # Storage: {row_index: list[SpectralPanel]}
        self.panels: Dict[int, List[SpectralPanel]] = {}

        # Backward-compatible per-row axes, filled by _create_cell: one Axes
        # per row, or a tuple of the row's axes for multi-axes cells.
        self.subplots: Dict[int, Any] = {}

    # ------------------------------------------------------------------
    # Public data mutator (for interactive reuse)
    # ------------------------------------------------------------------
    def update_data(
        self,
        wave_data: np.ndarray,
        flux_data: np.ndarray,
        molecules: Optional["MoleculeDict"] = None,
        error_data: Optional[np.ndarray] = None,
        wave_data_obs: Optional[np.ndarray] = None,
    ) -> bool:
        """Replace the data arrays and recompute the panel layout.

        *molecules* is kept when ``None``; *error_data* and *wave_data_obs*
        are always replaced (``wave_data_obs`` defaults to *wave_data*).
        Call :meth:`generate_plot` afterwards to re-render.

        Returns *True* if the panel edges changed (caller should rebuild
        subplots); *False* if only the data values changed.
        """
        self.wave_data = np.asarray(wave_data)
        self.flux_data = np.asarray(flux_data)
        self.wave_data_obs = (
            np.asarray(wave_data_obs) if wave_data_obs is not None
            else self.wave_data
        )
        if molecules is not None:
            self.molecules = molecules
        self.error_data = np.asarray(error_data) if error_data is not None else None

        old_edges = self._panel_edges.copy()

        # _xlim_start/_xlim_end define the *plot display range* and are owned by the view
        # (set via _set_display_range / plot-start / plot-range fields in the GUI).
        # update_data must not touch them.
        # On the very first render (no layout yet) initialise from the data bounds as a safe fallback; the view will override them once active.
        if len(self._panel_edges) == 0:
            self._xlim_start = float(np.nanmin(self.wave_data))
            self._xlim_end = float(np.nanmax(self.wave_data))
        self._compute_panel_layout()

        return (
            len(old_edges) != len(self._panel_edges)
            or not np.allclose(old_edges, self._panel_edges, atol=1e-6)
        )

    # ------------------------------------------------------------------
    # Panel-layout computation
    # ------------------------------------------------------------------
    def _compute_panel_layout(
        self,
        step: Optional[float] = None,
    ) -> None:
        """Compute :attr:`_panel_edges` and :attr:`_panel_ends`.

        When :attr:`x_scaling` is ``WAVELENGTH`` (default) each panel
        covers an equal wavelength width - the classic behaviour.

        When :attr:`x_scaling` is ``DATA_DENSITY`` the panel boundaries
        are chosen so that each panel contains approximately the same
        number of finite observed data-points.  The resulting panels
        have **variable** wavelength widths but uniform horizontal
        data-point density.

        After this method runs:

        * ``_panel_edges[i]`` - left boundary of panel *i*
        * ``_panel_ends[i]``  - right boundary of panel *i*
        * ``_step``           - uniform step width (``WAVELENGTH`` mode)
          **or** ``None`` (``DATA_DENSITY`` mode or explicit ranges).

        When :attr:`panel_ranges` is set, each panel shows exactly its
        ``(start, end)`` pair, in the given order; the ranges may overlap
        or leave gaps, and ``n_panels`` / the x-range / ``x_scaling`` are
        derived from them instead.
        """
        if getattr(self, "panel_ranges", None):
            ranges = np.asarray(self.panel_ranges, dtype=float)
            self._panel_edges = ranges[:, 0].copy()
            self._panel_ends = ranges[:, 1].copy()
            self.n_panels = len(ranges)
            self._step = None
            self._xlim_start = float(ranges[:, 0].min())
            self._xlim_end = float(ranges[:, 1].max())
            return

        start = self._xlim_start
        end = self._xlim_end

        if self.x_scaling is XScaling.DATA_DENSITY:
            self._step = None  # not meaningful for variable-width panels
            self._panel_edges, self._panel_ends = (
                self._density_edges(start, end, self.n_panels)
            )
        else:
            # Equal-wavelength-width mode (original behaviour).
            if step is not None:
                self._step = step
                edges = np.arange(start, end, self._step)
                self._panel_edges = edges
                self._panel_ends = np.append(edges[1:], end)
            else:
                # Use linspace to guarantee exactly n_panels panels
                # (np.arange may produce off-by-one due to float rounding).
                n = max(self.n_panels, 1)
                boundaries = np.linspace(start, end, n + 1)
                self._step = float(boundaries[1] - boundaries[0])
                self._panel_edges = boundaries[:-1]
                self._panel_ends = boundaries[1:]

    def _density_edges(
        self,
        start: float,
        end: float,
        n_panels: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(edges, ends)`` placing boundaries at data-quantiles.

        Only *finite* flux values inside ``[start, end]`` are counted.
        If there are fewer data points than panels the function falls
        back to equal-wavelength spacing.
        """
        mask = (
            (self.wave_data >= start)
            & (self.wave_data <= end)
            & np.isfinite(self.flux_data)
        )
        wave_in_range = np.sort(self.wave_data[mask])

        if len(wave_in_range) < n_panels or n_panels <= 1:
            # Not enough data - fall back to equal-wavelength.
            step = (end - start) / max(n_panels, 1)
            edges = np.arange(start, end, step)
            return edges, np.append(edges[1:], end)

        # Quantile-based boundaries so each panel has ~equal point count.
        quantiles = np.linspace(0, 1, n_panels + 1)
        boundaries = np.quantile(wave_in_range, quantiles)

        # Snap the outermost boundaries to the exact data range.
        boundaries[0] = start
        boundaries[-1] = end

        edges = boundaries[:-1]
        ends = boundaries[1:]
        return edges, ends

    @staticmethod
    def _validate_panel_ranges(
        ranges: Sequence[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """Return *ranges* as a list of float pairs, raising ``ValueError`` if any is invalid."""
        result: List[Tuple[float, float]] = []
        for i, pair in enumerate(ranges, start=1):
            try:
                lo, hi = (float(v) for v in pair)
            except (TypeError, ValueError):
                raise ValueError(f"Range {i} must be a (start, end) pair of numbers.") from None
            if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
                raise ValueError(f"Range {i}: start must be less than end.")
            result.append((lo, hi))
        if not result:
            raise ValueError("Give at least one panel range.")
        return result

    def set_panel_ranges(
        self,
        ranges: Optional[Sequence[Tuple[float, float]]],
    ) -> None:
        """Show one panel per ``(start, end)`` in *ranges*, or ``None`` to restore the automatic split.

        Ranges need not be contiguous or sorted.  Clearing them restores the
        automatic split over their overall span.  Call :meth:`generate_plot`
        afterwards to re-render.

        Raises
        ------
        ValueError
            If a range is not a finite pair with start < end, or *ranges* is empty.
        """
        self.panel_ranges = self._validate_panel_ranges(ranges) if ranges is not None else None
        self._compute_panel_layout()

    def get_panel_end(self, idx: int) -> float:
        """Return the right wavelength boundary for panel *idx*.

        Works for both equal-width and data-density modes.
        """
        return float(self._panel_ends[idx])

    def set_figure_size(
        self,
        width: Optional[float] = None,
        row_height: Optional[float] = None,
        height: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Override the figure width and/or height.

        Any argument may be omitted to keep its current value.  Setting
        *row_height* makes the figure ``row_height * n_rows`` tall, so every
        row keeps the requested height whatever the panel count; it takes
        precedence over a total *height*.  Applies to an existing figure
        immediately, otherwise to the next :meth:`generate_plot`.

        Returns the resulting ``(width, height)`` in inches.

        Raises
        ------
        ValueError
            If a given value is not a finite, positive number.
        """
        def _positive(name: str, value: float) -> float:
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive number, got {value!r}")
            return value

        cur_w, cur_h = (
            self._figsize if self._figsize is not None
            else (self.default_fig_width, self.row_height * max(len(self._panel_edges), 1))
        )
        if width is not None:
            cur_w = _positive("width", width)
        if row_height is not None:
            self.row_height = _positive("row_height", row_height)
            cur_h = self.row_height * max(len(self._panel_edges), 1)
        elif height is not None:
            cur_h = _positive("height", height)
        self._figsize = (float(cur_w), float(cur_h))
        if self.fig is not None:
            self.fig.set_size_inches(*self._figsize, forward=False)
        return self._figsize

    # ------------------------------------------------------------------
    # CompositePlot abstract-method implementations
    # ------------------------------------------------------------------
    def _build_layout(self) -> "GridSpec":
        """Create the outer ``GridSpec`` for the stacked rows.

        .. note::
           :meth:`StackedSpectralPanel.generate_plot` overrides the
           default :class:`CompositePlot` orchestration and calls the
           equivalent logic internally.
        """
        active_indices, _ = self._active_panel_edges()
        n_active = len(active_indices)
        self._use_stacked_layout_engine()
        return self._stacked_grid(max(n_active, 1))

    def _use_stacked_layout_engine(self) -> None:
        """Lay the figure out with a :class:`StackedPanelLayoutEngine` (its gaps at least :attr:`hspace`)."""
        from .StackedLayout import StackedPanelLayoutEngine
        engine = self.fig.get_layout_engine()
        if isinstance(engine, StackedPanelLayoutEngine):
            engine.set(min_hspace=self.hspace)
        else:
            self.fig.set_layout_engine(StackedPanelLayoutEngine(min_hspace=self.hspace))

    def _stacked_grid(self, nrows: int) -> GridSpec:
        """The outer one-column grid of the cells.

        Its margins and spacing are a starting point (the legend measures
        the panel width before the first layout); the layout engine sets
        the final ones.
        """
        return GridSpec(
            nrows=nrows, ncols=1, figure=self.fig, hspace=self.hspace,
            left=0.04, right=0.995, top=0.96, bottom=0.05,
        )

    def _create_panels(self, layout: "GridSpec") -> None:
        """Cell creation is handled by :meth:`_create_cell` inside
        :meth:`generate_plot`, which overrides the default
        :class:`CompositePlot` orchestration."""

    # ------------------------------------------------------------------
    # Abstract factory -- subclasses produce the concrete cell contents
    # ------------------------------------------------------------------
    @abstractmethod
    def _create_cell(
        self,
        idx: int,
        xmin: float,
        xmax: float,
        gs_slot: "SubplotSpec",
        **kwargs,
    ) -> List[SpectralPanel]:
        """Create and return one or more :class:`SpectralPanel` instances
        for a single cell (row) in the stacked figure.

        The subclass is responsible for creating the axes (via
        ``self.fig.add_subplot`` or a nested ``GridSpecFromSubplotSpec``)
        and attaching them to the panels.

        Parameters
        ----------
        idx : int
            Row index (0-based).
        xmin, xmax : float
            Wavelength bounds for this row.
        gs_slot : SubplotSpec
            The outer-GridSpec slot allocated to this row.  Use it
            directly with ``fig.add_subplot(gs_slot)`` for a single-axes
            cell, or split it further with ``GridSpecFromSubplotSpec``
            for multi-axes cells.
        **kwargs
            Extra keyword arguments forwarded from :meth:`generate_plot`.

        Returns
        -------
        list[SpectralPanel]
            One or more panels that will be rendered in this row.
        """
        ...

    # ------------------------------------------------------------------
    # Shared building blocks for _create_cell
    # ------------------------------------------------------------------
    def _panel_kwargs(self) -> Dict[str, Any]:
        """Keyword arguments every child panel shares with this plot (gap handling, x scaling, theme)."""
        return dict(
            gap_mode=self.gap_mode,
            gap_threshold=self.gap_threshold,
            x_scaling=self.x_scaling,
            theme=self.theme,
        )

    def _make_spectrum_panel(
        self,
        xmin: float,
        xmax: float,
        ax: Axes,
        **panel_kw: Any,
    ) -> SpectrumPanel:
        """A :class:`SpectrumPanel` of this plot's observed data over ``[xmin, xmax]`` on *ax*.

        *panel_kw* (``mol_cache``, ``summed_wave``, ``summed_flux``,
        ``line_list``, ...) are added to, or override, the shared data and
        :meth:`_panel_kwargs`.
        """
        kw: Dict[str, Any] = dict(
            wave_data=self.wave_data,
            flux_data=self.flux_data,
            error_data=self.error_data,
            molecules=self.molecules,
            wave_data_obs=self.wave_data_obs,
            **self._panel_kwargs(),
        )
        kw.update(panel_kw)
        return SpectrumPanel(xmin=xmin, xmax=xmax, ax=ax, **kw)

    def _model_style_kwargs(self) -> Dict[str, Any]:
        """The Full Spectrum model-line styling (``model_linewidth``, ``model_alpha``) from the theme."""
        return dict(
            model_linewidth=self._get_theme_value("full_spectrum_model_linewidth", 1.0),
            model_alpha=self._get_theme_value("full_spectrum_model_alpha", 0.8),
        )

    def _summed_model_flux(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """The visible molecules' summed model ``(wave, flux)``, or ``(None, None)``."""
        return summed_model_flux(self.molecules, self.wave_data_obs)

    # ------------------------------------------------------------------
    # Render hooks
    # ------------------------------------------------------------------
    def _prepare_render(self) -> Dict[str, Any]:
        """Compute what every cell of a render shares, before the cells are created.

        Called once per :meth:`generate_plot`.  Subclasses build their
        model caches and per-panel y-limits here.  The returned keyword
        arguments go to every :meth:`_create_cell` and child-panel
        ``generate_plot`` call; keyword arguments given to
        :meth:`generate_plot` override them.  The default returns ``{}``.
        """
        return {}

    def _legend_entries(self) -> Optional[Tuple[List[str], List[str]]]:
        """``(labels, colors)`` of the molecule color legend, or ``None`` for no legend.

        Called after the cells are rendered.  Empty lists remove an existing
        legend.  The default draws none.
        """
        return None

    @property
    def _legend_axes(self) -> Optional[Axes]:
        """The axes that receive the molecule color legend: the first axes of the first rendered row."""
        if not self.panels:
            return None
        cell_panels = self.panels[min(self.panels)]
        return getattr(cell_panels[0], "ax", None) if cell_panels else None

    def _build_legend(self, labels: List[str], colors: List[str]) -> None:
        """Draw (or, with no *labels*, remove) the molecule color legend on :attr:`_legend_axes`."""
        legend_ax = self._legend_axes
        if legend_ax is None:
            return
        kw: Dict[str, Any] = {}
        if self.legend_fontsize is not None:
            kw["fontsize"] = self.legend_fontsize
        self.legend_strategy.build_legend(legend_ax, self.fig, labels, colors, **kw)

    def _style_cell_axes(
        self,
        ax: Axes,
        *,
        is_bottom: bool = True,
        is_last: bool = False,
        x_nbins: int = 8,
        y_nbins: Optional[int] = 6,
        y_labelsize: float = 7,
        xlabel_fontsize: Optional[float] = None,
    ) -> None:
        """Apply the stacked-figure tick styling to *ax*, one axes of a cell.

        Small tick labels and pruned ``MaxNLocator`` ticks (no y locator when
        *y_nbins* is ``None``).  Only the bottom axes of a cell (*is_bottom*)
        keeps its wavelength tick labels, and the bottom axes of the last row
        (*is_last*) gets the wavelength axis label.
        """
        ax.tick_params(axis="x", labelsize=7, labelbottom=is_bottom)
        ax.tick_params(axis="y", labelsize=y_labelsize)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=x_nbins, prune="both"))
        if y_nbins is not None:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=y_nbins, prune="both"))
        if is_bottom and is_last:
            label_kw: Dict[str, Any] = {"color": self._get_theme_value("foreground", "black")}
            if xlabel_fontsize is not None:
                label_kw["fontsize"] = xlabel_fontsize
            ax.set_xlabel(WAVELENGTH_LABEL, **label_kw)

    # ------------------------------------------------------------------
    # Optional per-row hook
    # ------------------------------------------------------------------
    def _post_render_cell(
        self,
        idx: int,
        cell_panels: List[SpectralPanel],
        is_last: bool,
    ) -> None:
        """Finish a rendered cell: Y limits, axis styling, gap indicators, then annotations.

        The order matters: gap indicators are drawn once the Y limits are
        final and may tighten the X limits, which the annotations then clip
        to.  Subclasses override the steps, not this method.
        """
        self._apply_cell_ylims(idx, cell_panels)
        self._style_cell(cell_panels, is_last)
        if self.gap_mode is GapMode.SKIP:
            self._draw_cell_gaps(cell_panels)
        self._annotate_cell(idx, cell_panels)

    def _apply_cell_ylims(self, idx: int, cell_panels: List[SpectralPanel]) -> None:
        """Set the cell's Y limits.  Default: leave the panels' own."""

    def _style_cell(self, cell_panels: List[SpectralPanel], is_last: bool) -> None:
        """Tick locators and labels; the X label goes under the cell's bottom panel of the last row."""
        for p_idx, panel in enumerate(cell_panels):
            if panel.ax is not None:
                self._style_cell_axes(panel.ax, is_bottom=(p_idx == len(cell_panels) - 1),
                                      is_last=is_last, xlabel_fontsize=8)

    def _draw_cell_gaps(self, cell_panels: List[SpectralPanel]) -> None:
        for panel in cell_panels:
            panel.draw_gap_indicators()

    def _annotate_cell(self, idx: int, cell_panels: List[SpectralPanel]) -> None:
        """Draw line annotations on the cell.  Default: none."""

    # ------------------------------------------------------------------
    # y-limit computation
    # ------------------------------------------------------------------
    def _spectrum_ylim_fn(self, mask: np.ndarray) -> Tuple[float, float]:
        """One panel's limits from the observed flux under *mask* (see :func:`peak_ylim`)."""
        return peak_ylim(self.flux_data[mask], self.ymax_factor)

    def _compute_panel_ylims(
        self,
        uniform: Optional[bool] = None,
        ylim_fn: Optional[
            Callable[[np.ndarray], Tuple[float, float]]
        ] = None,
    ) -> List[Tuple[float, float]]:
        """Compute per-cell y-limits.

        Parameters
        ----------
        uniform : bool, optional
            When *True* all entries share a global min/max.  Defaults to
            :attr:`uniform_ylim`.
        ylim_fn : callable, optional
            ``fn(mask) -> (ymin, ymax)``.  Defaults to :meth:`_spectrum_ylim_fn`.
        """
        if uniform is None:
            uniform = self.uniform_ylim

        if ylim_fn is None:
            ylim_fn = self._spectrum_ylim_fn

        ylims: List[Tuple[float, float]] = []
        for idx, xlim_start in enumerate(self._panel_edges):
            panel_end = self._panel_ends[idx]
            mask = (self.wave_data >= xlim_start) & (
                self.wave_data <= panel_end
            )
            ylims.append(ylim_fn(mask))

        if uniform and ylims:
            g_ymin = min(yl[0] for yl in ylims)
            g_ymax = max(yl[1] for yl in ylims)
            ylims = [(g_ymin, g_ymax)] * len(ylims)

        return ylims

    # ------------------------------------------------------------------
    # Post-render annotation helpers (delegate to each panel)
    # ------------------------------------------------------------------
    def plot_atomic_lines(
        self,
        atomic_df: Any,
        tag: str = "_islat_atomic_line",
    ) -> None:
        """Draw atomic-line markers on every panel that supports it."""
        if atomic_df is None or (hasattr(atomic_df, "__len__") and len(atomic_df) == 0):
            return
        for cell_panels in self.panels.values():
            for panel in cell_panels:
                if hasattr(panel, "plot_atomic_lines"):
                    panel.plot_atomic_lines(atomic_df, tag=tag)

    def remove_atomic_lines(
        self,
        tag: str = "_islat_atomic_line",
    ) -> None:
        """Remove atomic-line artists from every panel."""
        for cell_panels in self.panels.values():
            for panel in cell_panels:
                if hasattr(panel, "remove_atomic_lines"):
                    panel.remove_atomic_lines(tag=tag)

    def _saved_line_labels_shown(self) -> bool:
        """:attr:`show_saved_line_labels` when set, else the "Full Spectrum" view's label toggle."""
        if self.show_saved_line_labels is not None:
            return bool(self.show_saved_line_labels)
        from .SavedLineLabels import labels_visible
        return labels_visible("Full Spectrum")

    def plot_saved_lines(
        self,
        line_data: Any,
        tag: str = "_islat_saved_line",
        show_labels: Optional[bool] = None,
    ) -> None:
        """Draw saved-line annotations on every panel that supports it.

        *show_labels* ``None`` uses :meth:`_saved_line_labels_shown`.
        """
        if line_data is None or (hasattr(line_data, "__len__") and len(line_data) == 0):
            return
        if show_labels is None:
            show_labels = self._saved_line_labels_shown()
        for cell_panels in self.panels.values():
            for panel in cell_panels:
                if hasattr(panel, "plot_saved_lines"):
                    panel.plot_saved_lines(line_data, tag=tag, show_labels=show_labels)

    def remove_saved_lines(
        self,
        tag: str = "_islat_saved_line",
    ) -> None:
        """Remove saved-line artists from every panel."""
        for cell_panels in self.panels.values():
            for panel in cell_panels:
                if hasattr(panel, "remove_saved_lines"):
                    panel.remove_saved_lines(tag=tag)

    # ------------------------------------------------------------------
    # Cell / panel label helpers
    # ------------------------------------------------------------------
    _LABEL_TAG = "_islat_cell_label"

    def set_cell_labels(
        self,
        labels: Dict[int, str],
    ) -> None:
        """Assign text labels to specific cells (rows).

        The label is drawn in the **top-left corner** of the first
        panel in the cell.  Previously drawn cell labels are removed
        before new ones are placed.

        Parameters
        ----------
        labels : dict[int, str]
            Mapping of ``{cell_index: label_text}``.  Cells not present
            in the dict are left unlabelled.
        """
        self._cell_labels = dict(labels)
        # If the figure already exists, apply immediately.
        if self.panels:
            self._apply_cell_labels(self._cell_labels)

    def set_panel_labels(
        self,
        labels: Dict[Tuple[int, int], str],
    ) -> None:
        """Assign text labels to specific sub-panels within cells.

        Parameters
        ----------
        labels : dict[tuple[int, int], str]
            Mapping of ``{(cell_index, panel_index): label_text}``.
        """
        self._panel_labels = dict(labels)
        if self.panels:
            self._apply_panel_labels(self._panel_labels)

    def _apply_cell_labels(
        self,
        labels: Dict[int, str],
    ) -> None:
        """Render cell labels on the first panel of each labelled cell."""
        for cell_idx, lbl in labels.items():
            cell_panels = self.panels.get(cell_idx)
            if not cell_panels or not lbl:
                continue
            self._draw_corner_label(cell_panels[0].ax, lbl, f"{self._LABEL_TAG}_{cell_idx}")

    def _apply_panel_labels(
        self,
        labels: Dict[Tuple[int, int], str],
    ) -> None:
        """Render labels on individual sub-panels."""
        for (cell_idx, panel_idx), lbl in labels.items():
            cell_panels = self.panels.get(cell_idx)
            if not cell_panels or panel_idx >= len(cell_panels) or not lbl:
                continue
            self._draw_corner_label(
                cell_panels[panel_idx].ax, lbl, f"{self._LABEL_TAG}_{cell_idx}_{panel_idx}",
            )

    def _draw_corner_label(self, ax: Optional[Axes], lbl: str, tag: str) -> None:
        """Replace the label tagged *tag* on *ax* with *lbl*, in the top-left corner."""
        if ax is None:
            return
        self._clear_tagged_artists(ax, tag, lines=False, collections=False, texts=True)
        draw_boxed_label(
            ax, 0.01, 0.97, lbl,
            color=self._get_theme_value("foreground", "black"),
            box_color=self._get_theme_value("background", "white"),
            alpha=0.75,
            tag=tag,
        )

    def clear_cell_labels(self) -> None:
        """Remove all cell / panel labels from every panel."""
        for cell_idx, cell_panels in self.panels.items():
            for p_idx, panel in enumerate(cell_panels):
                ax = panel.ax
                if ax is None:
                    continue
                self._clear_tagged_artists(
                    ax, f"{self._LABEL_TAG}_{cell_idx}",
                    lines=False, collections=False, texts=True,
                )
                self._clear_tagged_artists(
                    ax, f"{self._LABEL_TAG}_{cell_idx}_{p_idx}",
                    lines=False, collections=False, texts=True,
                )
        self._cell_labels = {}
        self._panel_labels = {}

    # ------------------------------------------------------------------
    # Gap-skip helpers
    # ------------------------------------------------------------------
    _GAP_SKIP_TAG = "_islat_gap_skip"

    def _cell_has_data(self, xmin: float, xmax: float) -> bool:
        """Return *True* if the wavelength window ``[xmin, xmax]``
        contains at least one finite observed-flux data point."""
        mask = (self.wave_data >= xmin) & (self.wave_data <= xmax)
        if not np.any(mask):
            return False
        return bool(np.any(np.isfinite(self.flux_data[mask])))

    def _active_panel_edges(
        self,
    ) -> Tuple[List[int], np.ndarray]:
        """Return the indices and edges of cells that have data.

        When :attr:`gap_mode` is not ``SKIP`` this returns all cells.

        Returns
        -------
        active_indices : list[int]
            Indices into :attr:`_panel_edges` that contain data.
        active_edges : np.ndarray
            Corresponding edge values.
        """
        if self.gap_mode is not GapMode.SKIP:
            return list(range(len(self._panel_edges))), self._panel_edges

        active_idx: List[int] = []
        for i, edge in enumerate(self._panel_edges):
            xmin = edge
            xmax = self._panel_ends[i]
            if self._cell_has_data(xmin, xmax):
                active_idx.append(i)
        return active_idx, self._panel_edges[active_idx] if active_idx else np.array([])

    def _draw_gap_skip_annotation(
        self,
        ax_above: Axes,
        ax_below: Axes,
        skipped_start: float,
        skipped_end: float,
    ) -> None:
        """Draw a small annotation between two axes indicating that a
        wavelength region was skipped.

        The annotation is placed at the bottom of *ax_above* in axes
        coordinates.
        """
        fg = self._get_theme_value("foreground", "black")
        lbl = f"\u2702 {skipped_start:.3f}\u2013{skipped_end:.3f} \u03bcm skipped"
        txt = ax_above.text(
            0.5, -0.01, lbl,
            transform=ax_above.transAxes,
            fontsize=6,
            color=fg,
            alpha=0.55,
            ha="center",
            va="top",
            fontstyle="italic",
        )
        setattr(txt, self._GAP_SKIP_TAG, True)

    # ------------------------------------------------------------------
    # Top-level plot generation
    # ------------------------------------------------------------------
    def generate_plot(self, **kwargs) -> None:
        """Build the stacked multi-panel figure.

        :meth:`_prepare_render` runs once first.  Then for each panel edge
        a cell is created (via :meth:`_create_cell`), each child panel's
        :meth:`~SpectralPanel.generate_plot` is invoked, and
        :meth:`_post_render_cell` is called for per-row decoration.
        Last, the molecule color legend is drawn from
        :meth:`_legend_entries`.

        *kwargs* go to every :meth:`_create_cell` and child-panel
        ``generate_plot`` call, overriding the keys :meth:`_prepare_render`
        returns.

        When :attr:`gap_mode` is :attr:`GapMode.SKIP`, cells whose
        wavelength range contains no finite observed data are omitted
        entirely.  A small "skipped" annotation is placed between
        adjacent rows that span a gap.
        """
        self.subplots.clear()
        cell_kwargs = self._prepare_render()
        cell_kwargs.update(kwargs)
        self._render_cells(**cell_kwargs)
        entries = self._legend_entries()
        if entries is not None:
            self._build_legend(*entries)

    def _render_cells(self, **kwargs) -> None:
        """Create, render and decorate every row, then add the figure labels and theme."""
        # Determine which cells to render.
        active_indices, active_edges = self._active_panel_edges()
        n_active = len(active_indices)
        if n_active == 0:
            # Nothing to draw -- create an empty figure.
            self._ensure_figure()
            self.fig.clf()
            self.panels.clear()
            return

        # Skipped rows take no space: a new figure is made shorter in
        # proportion so the remaining rows keep their height.  The requested
        # size is left untouched (re-rendering never compounds the change),
        # and an existing figure - e.g. one embedded in a GUI canvas - keeps
        # its size.
        fig_w, fig_h = self._figsize or (12, 8.0)
        n_total = len(self._panel_edges)
        if self.gap_mode is GapMode.SKIP and 0 < n_active < n_total:
            fig_h = fig_h * n_active / n_total
        requested_figsize = self._figsize
        if requested_figsize is not None:
            self._figsize = (fig_w, fig_h)
        try:
            self._ensure_figure()
        finally:
            self._figsize = requested_figsize
        self.fig.clf()
        self.panels.clear()
        self.child_panels.clear()

        # StackedPanelLayoutEngine sizes the margins and the gaps between
        # rows to the tick labels, axis labels and legend (fixed fractions
        # of the figure left wide empty margins on large canvases), keeping
        # every row the same height.  It measures again only when something
        # that sizes the layout changes.
        self._use_stacked_layout_engine()

        gs = self._stacked_grid(n_active)

        fg = self._get_theme_value("foreground", "black")

        # Map from active row position -> original cell index.
        prev_bottom_ax: Optional[Axes] = None
        prev_original_idx: Optional[int] = None

        for row_pos, orig_idx in enumerate(active_indices):
            is_last = row_pos == n_active - 1
            xlim_start = self._panel_edges[orig_idx]
            panel_end = self._panel_ends[orig_idx]
            xmin, xmax = xlim_start, panel_end

            # Delegate cell creation to the concrete subclass.
            cell_panels = self._create_cell(
                orig_idx, xmin, xmax, gs[row_pos, 0], **kwargs,
            )
            self.panels[orig_idx] = cell_panels
            # Register in the CompositePlot child-panel registry.
            for p_idx, panel in enumerate(cell_panels):
                self._register_panel(f"cell_{orig_idx}_{p_idx}", panel)

            # Render each sub-panel in the cell.
            for panel in cell_panels:
                panel.generate_plot(**kwargs)

            # Per-row decoration hook.
            self._post_render_cell(orig_idx, cell_panels, is_last)

            # --- Gap-skip annotation between non-adjacent rows ---------
            if (
                self.gap_mode is GapMode.SKIP
                and prev_original_idx is not None
                and orig_idx != prev_original_idx + 1
                and prev_bottom_ax is not None
            ):
                # There were skipped cells between prev and current row.
                skipped_start = self._panel_ends[prev_original_idx]
                skipped_end = xlim_start
                self._draw_gap_skip_annotation(
                    prev_bottom_ax,
                    cell_panels[0].ax,
                    skipped_start,
                    skipped_end,
                )

            # Track the bottom axes of this cell for annotation.
            prev_bottom_ax = cell_panels[-1].ax
            prev_original_idx = orig_idx

        # --- Global figure labels --------------------------------------
        # No explicit x: the layout engine places it at the left edge and makes room for it.
        self.fig.supylabel(self.y_axis_label, fontsize=10, color=fg)

        # Apply theme
        self.apply_theme_to_figure()

    # ------------------------------------------------------------------
    # Composition – stack two plots together
    # ------------------------------------------------------------------
    def stack_with(
        self,
        other: StackedSpectralPanel,
        *,
        hspace: float = 0.25,
        row_height: Optional[float] = None,
        figsize: Optional[Tuple[float, float]] = None,
        labels: Optional[Tuple[str, str]] = None,
    ) -> "CompositeStackedPanel":
        """Combine two stacked-spectral plots into a single new panel.

        Cells from *other* are paired with cells from *self* by
        **closest matching wavelength range** (midpoint proximity).
        Each matched pair occupies two consecutive rows - *self*'s cell
        on top, *other*'s cell directly beneath.

        Unmatched cells (those with no close counterpart in the partner
        plot) are appended at the end of the figure.

        Both plots are **re-rendered** into a shared figure so that the
        axes, annotations, and theme all come out correctly.

        Parameters
        ----------
        other : StackedSpectralPanel
            The second plot whose cells will be interleaved beneath the
            matching cells of *self*.
        hspace : float
            Vertical spacing between rows in the composite GridSpec.
            Default 0.25.
        row_height : float, optional
            Base row height (inches) for each cell in the composite.
            Defaults to ``max(self.row_height, other.row_height)``.
        figsize : tuple, optional
            Explicit figure size.  When *None* it is computed from the
            total number of rows and ``row_height``.
        labels : tuple[str, str], optional
            Descriptive labels for *self* and *other* placed as text
            annotations in the top-left corner of each panel row.  For
            example ``("Observation A", "Observation B")``.

        Returns
        -------
        CompositeStackedPanel
            A new :class:`StackedSpectralPanel` subclass instance that
            holds the combined figure.  It supports the full
            ``show`` / ``save`` / ``close`` / annotation API inherited
            from :class:`BasePlot`.

        Examples
        --------
        >>> composite = plot_a.stack_with(plot_b)
        >>> composite.show()

        Using the ``+`` operator:

        >>> composite = plot_a + plot_b
        >>> composite.save("combined.png")
        """
        from .CompositeStackedPanel import CompositeStackedPanel

        return CompositeStackedPanel.from_pair(
            self,
            other,
            hspace=hspace,
            row_height=row_height,
            figsize=figsize,
            labels=labels,
        )

    def __add__(self, other: StackedSpectralPanel) -> "CompositeStackedPanel":
        """Syntactic sugar: ``plot_a + plot_b`` = ``plot_a.stack_with(plot_b)``."""
        if not isinstance(other, StackedSpectralPanel):
            return NotImplemented
        return self.stack_with(other)

# ======================================================================
# Helper – extract the kwargs that _create_cell expects
# ======================================================================
def _extract_cell_kwargs(ssp: StackedSpectralPanel) -> Dict[str, Any]:
    """Collect the keyword arguments a concrete subclass passes to
    ``_create_cell`` during its ``generate_plot`` override.

    For :class:`FullSpectrumPlot` (and its subclass
    :class:`ResidualSpectrumPlot`) this includes the molecule cache and
    summed spectrum arrays.  For unknown subclasses we return an empty
    dict - callers can always extend this function.
    """
    kw: Dict[str, Any] = {}

    # FullSpectrumPlot forwards mol_cache, summed_wave, summed_flux.
    if hasattr(ssp, "_build_mol_cache"):
        mol_cache, _labels, _colors = ssp._build_mol_cache()
        kw["mol_cache"] = mol_cache

    if getattr(ssp, "molecules", None) is not None:
        kw["summed_wave"], kw["summed_flux"] = ssp._summed_model_flux()

    return kw