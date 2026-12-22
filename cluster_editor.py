"""Reassign points to different clusters by hand, on a matplotlib figure.

Quick start
-----------
    from cluster_editor import ClusterEditor
    import matplotlib.pyplot as plt

    labels = hdbscan.HDBSCAN().fit_predict(X)     # -1 means noise
    editor = ClusterEditor(X, labels)             # X: DataFrame or (n, d) array
    plt.show()                                    # edit, then close the window
    new_labels = editor.labels                    # `labels` itself is unchanged

Data with more columns: list the column pairs to show, one 2D panel for each.
Points selected in one panel are selected in all of them.

    ClusterEditor(X, labels, [[0, 1], [0, 2], [2, 3]])
    ClusterEditor(df, labels, [["speed", "force"], ["speed", "angle"]])

Colour the points by the value of a column instead of by cluster. Press c on the
figure to switch between the two:

    ClusterEditor(df, labels, [["speed", "force"]], color_by="angle")

Attach to a scatter plot you have already drawn (points in the same order as
`labels`):

    sc = ax.scatter(x, y, c=labels, cmap="tab10")
    editor = ClusterEditor.from_scatter(sc, labels)

With many clusters, type a number to search the legend. Press ? on the figure
to print all the controls.

The figure must be interactive. In Jupyter run `%matplotlib widget` (needs
`pip install ipympl`) before plotting; in Spyder run `%matplotlib qt`.
Scripts work as they are.

Needs matplotlib 3.7 or newer and numpy. pandas is optional.
"""

import warnings

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.backend_bases import key_press_handler
from matplotlib.collections import PathCollection
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from matplotlib.widgets import LassoSelector

__all__ = ["ClusterEditor", "NOISE"]

NOISE = -1

HELP = """\
Hover over a point to see its cluster, and its value when coloured by value.

Select
  drag                 lasso points (replaces the selection)
  click                select the nearest point; click empty space to clear
  Shift + drag/click   add to the selection
  Ctrl + drag/click    remove from the selection
  click a legend row   with nothing selected: select that whole cluster
  number, then Enter   with nothing selected: select that whole cluster
  Esc                  clear the selection

Find a cluster in the legend
  type a number        list only the clusters whose number contains it
  Backspace, Esc       correct or cancel the search
  mouse wheel          scroll the list (or click its "more" rows)

Move the selected points
  click a legend row   move them to that cluster, to noise, or to a new cluster
  number, then Enter   move them to that cluster number
  n                    move them to a new cluster
  x                    mark them as noise (-1)

History
  u or Ctrl+Z          undo
  U or Ctrl+Y          redo

Colour
  c                    colour by the next column's value, then by cluster again
  C                    the same, backwards
While points are coloured by value, hover over a point to see its cluster. The
marker shapes also differ, but repeat when there are many clusters.

Zoom one panel, leaving the others as they are
  mouse wheel          zoom in or out around the pointer
  click "home"         above a zoomed panel: show all of that panel again
  h                    the same, for the panel under the pointer
The toolbar's zoom and pan buttons also work on one panel at a time; while one
is on, dragging zooms or pans instead of selecting. The toolbar's home button
resets every panel.
"""

HINT = ("Drag or click to select, then click a legend row or type a cluster number + Enter.  "
        "n: new   x: noise   u: undo   c: colour   ?: help")

# Clusters 0-7 take these colours in order. Clusters 8-15 reuse them with the
# next marker shape, and so on, so a cluster never changes its look mid-edit.
# Noise is always an "x".
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "*"]
NOISE_MARKER = "x"
NOISE_COLOR = "#8c8c8c"

# While colour shows a value, only the shape is left to tell clusters apart.
VALUE_MARKERS = ["o", "s", "^", "D", "v", "P"]
VALUE_LEGEND_COLOR = "#777777"

CLICK_RADIUS = 10    # pixels: how close a click or the pointer must be to a point
LASSO_MIN_SIZE = 4   # pixels: a smaller drag counts as a click
PAGE = 18            # most clusters to list in the legend at a time
ZOOM_STEP = 0.8      # how much one step of the mouse wheel narrows the view
NEW, UP, DOWN = "new", "up", "down"   # legend rows that are not clusters


class ClusterEditor:
    """Edit cluster labels by selecting points on one or more scatter plots.

    Parameters
    ----------
    X : DataFrame or array, shape (n, d)
        The points that were clustered, one row per label.
    labels : sequence of int, length n
        Cluster labels, with -1 for noise. Copied, never modified.
    views : list of [x, y] pairs, optional
        One 2D panel per pair. Each entry is a column number or a DataFrame
        column name. The default is a single panel with the first two columns.
    ax : Axes or list of Axes, optional
        Draw into these axes (one per view) instead of a new figure.
    s : float, optional
        Marker area, as in `Axes.scatter`. Smaller by default with several views.
    color_by : column, or list of columns, optional
        Start with the points coloured by the value in this column. The c key
        steps through the listed columns and the cluster colours; by default it
        steps through every numeric column of X. An array with one value per row
        also works.
    cmap : str or Colormap
        The colour scale for values.

    Attributes
    ----------
    labels : int array
        A copy of the labels with your edits.
    original_labels : int array
        A copy of the labels as passed in.
    changed : int array
        Row numbers whose label differs from the original.
    selected : int array
        Row numbers selected at the moment.
    """

    def __init__(self, X, labels, views=None, ax=None, s=None,
                 color_by=None, cmap="viridis"):
        labels = _as_labels(labels)
        table = _Table(X)
        if len(table) != len(labels):
            raise ValueError(f"X has {len(table)} rows but there are {len(labels)} labels.")
        views = _as_views([[0, 1]] if views is None else views)
        columns = [(table.column(x), table.column(y)) for x, y in views]
        choices = _color_choices(color_by, table, len(labels))

        grid = None
        if ax is None:
            grid, axes = _panel_grid(len(views))
        else:
            axes = list(np.ravel(ax))
        if len(axes) != len(views):
            raise ValueError(f"{len(views)} view(s) need as many axes, got {len(axes)}.")
        if s is None:
            s = 24 if len(views) == 1 else 14

        scatters = []
        for a, ((x_values, x_name), (y_values, y_name)) in zip(axes, columns):
            scatters.append(a.scatter(x_values, y_values, s=s, linewidths=0))
            a.set_xlabel(x_name)
            a.set_ylabel(y_name)
        self._setup(scatters, labels, keep_look=False, grid=grid, choices=choices,
                    start_by_value=color_by is not None, cmap=cmap, table=table)

    @classmethod
    def from_scatter(cls, scatter, labels, color_by=None, cmap="viridis"):
        """Edit the points of an existing `ax.scatter(...)` result.

        `scatter` may also be a list of scatters that show the same rows, which
        are then linked. Each needs all n points, in the order of `labels`. The
        plot keeps its cluster colours. A colorbar made from it is removed,
        because it would no longer match after an edit. `color_by` is an array
        with one value per point, or a list of such arrays.
        """
        scatters = list(scatter) if isinstance(scatter, (list, tuple)) else [scatter]
        labels = _as_labels(labels)
        for sc in scatters:
            if hasattr(sc, "_offsets3d"):
                raise NotImplementedError(
                    "3D scatter plots are not supported. Use linked 2D views instead: "
                    "ClusterEditor(X, labels, [[0, 1], [0, 2], [1, 2]])")
            if not isinstance(sc, PathCollection):
                raise TypeError("Expected the object returned by ax.scatter(...), "
                                f"got {type(sc).__name__}.")
            if len(sc.get_offsets()) != len(labels):
                raise ValueError(
                    f"The scatter has {len(sc.get_offsets())} points but there are "
                    f"{len(labels)} labels. If you drew one scatter per cluster, use "
                    "ClusterEditor(X, labels, ax=ax) instead.")
        choices = _color_choices(color_by, None, len(labels))
        self = cls.__new__(cls)
        self._setup(scatters, labels, keep_look=True, choices=choices,
                    start_by_value=color_by is not None, cmap=cmap)
        return self

    # ------------------------------------------------------------- results

    @property
    def labels(self):
        return self._labels.copy()

    @property
    def original_labels(self):
        return self._original.copy()

    @property
    def changed(self):
        return np.flatnonzero(self._labels != self._original)

    @property
    def selected(self):
        return np.flatnonzero(self._selected)

    def save(self, path):
        """Write a CSV with columns row, original_label, edited_label."""
        rows = np.column_stack([np.arange(len(self._labels)), self._original, self._labels])
        np.savetxt(path, rows, fmt="%d", delimiter=",", comments="",
                   header="row,original_label,edited_label")

    # ------------------------------------------------- editing (also from code)

    def select(self, rows):
        """Select these row numbers (or a boolean mask), replacing the selection."""
        mask = np.zeros(len(self._labels), dtype=bool)
        rows = np.asarray(rows)
        mask[rows if rows.size else []] = True
        self._set_selection(mask)

    def assign(self, label):
        """Move the selected points to cluster `label` (-1 for noise)."""
        label = int(label)
        if label < NOISE:
            raise ValueError("Cluster labels must be -1 (noise) or larger.")
        self._search("")
        rows = self.selected
        if not len(rows):
            self._say("Select some points first.")
            return
        moving = rows[self._labels[rows] != label]
        name = _name(label)
        if not len(moving):
            self._say(f"The selected points are already in {name}.")
            return
        self._undo.append((moving, self._labels[moving].copy(), label))
        self._redo.clear()
        self._labels[moving] = label
        self._selected[:] = False
        self._say(f"Moved {_points(len(moving))} to {name}.")
        self._refresh()

    def assign_new(self):
        """Move the selected points to a new cluster."""
        self.assign(max(self._labels.max(), self._original.max(), NOISE) + 1)

    def undo(self):
        """Take back the last move and select its points again."""
        self._search("")
        if not self._undo:
            self._say("Nothing to undo.")
            return
        rows, before, label = self._undo.pop()
        self._redo.append((rows, before, label))
        self._labels[rows] = before
        self._selected[:] = False
        self._selected[rows] = True
        self._say(f"Undid the move of {_points(len(rows))} to {_name(label)}.")
        self._refresh()

    def redo(self):
        """Repeat the last move that was undone."""
        self._search("")
        if not self._redo:
            self._say("Nothing to redo.")
            return
        rows, before, label = self._redo.pop()
        self._undo.append((rows, before, label))
        self._labels[rows] = label
        self._selected[:] = False
        self._say(f"Moved {_points(len(rows))} to {_name(label)} again.")
        self._refresh()

    def color_by(self, column=None):
        """Colour the points by a column's value, or by cluster if None."""
        if column is None:
            self._color_with(None)
        else:
            self._color_with(_color_choice(column, self._table, len(self._labels)))

    def disconnect(self):
        """Stop editing and leave a clean figure, for example before savefig.

        The legend stays only if every cluster fits in it.
        """
        if not self._connected:
            return
        self._search("")
        self._connected = False
        self._selected[:] = False
        for lasso in self._lassos:
            lasso.set_active(False)
            lasso.disconnect_events()
        for canvas, cid in self._cids:
            canvas.mpl_disconnect(cid)
        for manager, cid in self._managers:
            if manager.key_press_handler_id == cid:
                manager.key_press_handler_id = manager.canvas.mpl_connect(
                    "key_press_event", key_press_handler)
        for ax, cid in self._view_cids:
            ax.callbacks.disconnect(cid)
        for artist in self._rings + self._status + list(self._home_buttons.values()):
            artist.remove()
        self._refresh()

    # --------------------------------------------------------------- set-up

    def _setup(self, scatters, labels, keep_look, grid=None, choices=(),
               start_by_value=False, cmap="viridis", table=None):
        self._labels = labels
        self._original = labels.copy()
        self._selected = np.zeros(len(labels), dtype=bool)
        self._undo, self._redo = [], []
        self._typed = ""       # the search: digits typed so far
        self._top = 0          # first cluster listed in the legend
        self._search_top = 0   # the same, while searching
        self._page = PAGE      # clusters that fit, fewer in a small window
        self._modifiers = set()
        self._backgrounds = {}   # canvas: its picture without a hover label
        self._hovered = None     # (canvas, row) of the hover label on show
        self._legend_clicked = False
        self._legend = None
        self._legend_rows = []
        self._connected = True

        self._table = table
        self._choices = list(choices)   # (name, values) pairs that c steps through
        self._value = self._choices[0] if start_by_value else None   # None: by cluster
        self._cmap = plt.get_cmap(cmap).with_extremes(bad=NOISE_COLOR)
        self._colorbar_ax = None

        self._scatters = scatters
        self._axes = [sc.axes for sc in scatters]
        self._figures = list(dict.fromkeys(ax.figure.canvas.figure for ax in self._axes))
        self._grid = grid   # (rows, columns) if the figure is ours to lay out
        self._legend_ax = max(self._axes, key=lambda ax: ax.get_position().x1)

        # Markers such as "x" have no face, so their colour lives in the edge.
        self._unfilled = []
        self._colors = {}
        for sc in scatters:
            sc.update_scalarmappable()
            faces, edges = sc.get_facecolor(), sc.get_edgecolor()
            unfilled = len(faces) == 0 or not np.any(faces[:, 3])
            self._unfilled.append(unfilled)
            if keep_look and not self._colors:
                self._colors = _colors_by_label(edges if unfilled else faces, labels)
            if sc.colorbar is not None:
                sc.colorbar.remove()
            sc.set_array(None)
        self._shapes = not keep_look
        self._shapes_drawn = False

        if grid is not None:
            self._lay_out(right=0.98)
        for fig in self._figures:
            if grid is None and fig.get_layout_engine() is None:
                room = 0.8 / fig.get_size_inches()[1]   # for the axis and status text
                fig.subplots_adjust(bottom=max(fig.subplotpars.bottom, min(room, 0.4)))
        self._status = [fig.text(0.01, 0.012, HINT, fontsize=8, va="bottom")
                        for fig in self._figures]

        self._rings = []
        self._ring_sizes = []
        self._lassos = []
        for sc, ax in zip(scatters, self._axes):
            sizes = (np.sqrt(sc.get_sizes()) + 4) ** 2
            self._ring_sizes.append(sizes)
            ink = matplotlib.rcParams["text.color"]
            ring = ax.scatter([], [], s=sizes[:1], facecolors="none", edgecolors=ink,
                              linewidths=1.2, zorder=sc.get_zorder() + 1)
            ring.set_offset_transform(sc.get_offset_transform())
            self._rings.append(ring)
            self._lassos.append(LassoSelector(
                ax, lambda verts, sc=sc: self._on_lasso(sc, verts), button=1,
                props={"color": ink, "linewidth": 1, "linestyle": "--"}))

        self._homes = None   # each panel's limits before any zooming
        self._home_buttons = {}
        self._view_cids = []
        for ax in dict.fromkeys(self._axes):
            self._home_buttons[ax] = ax.text(
                1, 1.02, "home", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, visible=False, zorder=10,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "none",
                      "edgecolor": matplotlib.rcParams["text.color"], "linewidth": 0.6})
            self._view_cids += [(ax, ax.callbacks.connect(name, self._on_view_change))
                                for name in ("xlim_changed", "ylim_changed")]

        self._cids = []
        self._managers = []
        for fig in self._figures:
            canvas = fig.canvas
            # matplotlib uses Backspace and c for "previous view" and h for "reset
            # all panels". Route its shortcuts through a filter so that they can
            # edit the search, change the colours and reset a single panel.
            manager = canvas.manager
            if manager is not None and manager.key_press_handler_id is not None:
                canvas.mpl_disconnect(manager.key_press_handler_id)
                cid = canvas.mpl_connect("key_press_event", self._on_shortcut)
                manager.key_press_handler_id = cid
                self._managers.append((manager, cid))
            self._cids += [
                (canvas, canvas.mpl_connect("button_press_event", self._on_press)),
                (canvas, canvas.mpl_connect("key_press_event", self._on_key)),
                (canvas, canvas.mpl_connect("scroll_event", self._on_scroll)),
                (canvas, canvas.mpl_connect("motion_notify_event", self._on_motion)),
                (canvas, canvas.mpl_connect("resize_event", self._on_resize)),
                (canvas, canvas.mpl_connect("draw_event", self._on_draw)),
                (canvas, canvas.mpl_connect("figure_leave_event", self._on_leave)),
            ]
            if hasattr(canvas, "capture_scroll"):   # Jupyter: do not also scroll the page
                canvas.capture_scroll = True
            # matplotlib holds callbacks weakly: keep the editor alive with its
            # figure even if the caller does not store it.
            fig._cluster_editors = getattr(fig, "_cluster_editors", []) + [self]

        backend = matplotlib.get_backend().lower()
        if "inline" in backend or backend in {"agg", "cairo", "pdf", "pgf", "ps", "svg"}:
            warnings.warn(
                f"The matplotlib backend '{backend}' is not interactive, so points cannot "
                "be selected with the mouse. In Jupyter run `%matplotlib widget` (needs "
                "ipympl), in Spyder `%matplotlib qt`, then create the plot again.",
                stacklevel=3)
        self._refresh()

    # --------------------------------------------------------------- events

    def _on_press(self, event):
        self._legend_clicked = False
        self._show_hover(event.canvas, None)
        if event.button != 1:
            return
        for ax, button in self._home_buttons.items():
            if (button.get_visible() and ax.figure.canvas is event.canvas
                    and button.get_window_extent().padded(5).contains(event.x, event.y)):
                self._go_home(ax)
                return
        if event.canvas.widgetlock.locked():
            return
        self._modifiers = _modifiers(event)
        if event.canvas is not self._legend_ax.figure.canvas:
            return
        for target, handle, text in self._legend_rows:
            box = Bbox.union([handle.get_window_extent(), text.get_window_extent()])
            if box.padded(3).contains(event.x, event.y):
                self._legend_clicked = True
                self._on_legend(target)
                return

    def _on_scroll(self, event):
        self._on_motion(event)
        ax = self._panel_at(event)
        if ax is not None:
            # matplotlib 3.11 and newer zoom by themselves while one of these is held
            built_in = getattr(event.canvas.manager, "scroll_handler_id", None) is not None
            if not (built_in and event.key in ("control", "x", "y")):
                self._zoom(ax, event)
        elif event.canvas is self._legend_ax.figure.canvas:
            if self._legend.get_window_extent().padded(5).contains(event.x, event.y):
                self._scroll(-3 if event.step > 0 else 3)

    def _on_motion(self, event):
        # The first mouse movement comes before any zooming, and after the
        # caller has finished setting up the plot.
        if self._homes is None:
            self._homes = {ax: (ax.get_xlim(), ax.get_ylim()) for ax in self._home_buttons}

        ax = self._panel_at(event)
        busy = (event.canvas.widgetlock.locked()
                or any(lasso.verts is not None for lasso in self._lassos))
        row = None
        if ax is not None and not busy:
            for sc in self._scatters:
                if sc.axes is ax and row is None:
                    row = self._nearest(sc, event.x, event.y)
        self._show_hover(event.canvas, row, event.x, event.y)

    def _on_leave(self, event):
        self._show_hover(event.canvas, None)

    def _on_draw(self, event):
        canvas = event.canvas
        self._hovered = None
        if hasattr(canvas, "copy_from_bbox"):
            self._backgrounds[canvas] = canvas.copy_from_bbox(canvas.figure.bbox)

    def _on_resize(self, event):
        if event.canvas is self._legend_ax.figure.canvas:
            self._page = PAGE
            if self._grid is not None:
                self._lay_out(right=0.98)
            self._draw_legend()

    def _on_legend(self, target):
        if target in (UP, DOWN):
            self._scroll(-self._page if target == UP else self._page)
        elif self._selected.any():
            self.assign_new() if target == NEW else self.assign(target)
        elif target == NEW:
            self._say("Select some points first.")
        else:
            self._set_selection(self._labels == target)

    def _on_lasso(self, scatter, verts):
        if self._legend_clicked:   # the legend can overlap the axes
            return
        points = self._pixels(scatter)
        verts = [v for v in verts if v[0] is not None and v[1] is not None]
        if not verts:
            return
        path = scatter.axes.transData.transform(np.asarray(verts, dtype=float))
        is_click = np.ptp(path, axis=0).max() < LASSO_MIN_SIZE
        if is_click:
            hit = np.zeros(len(points), dtype=bool)
            row = self._nearest(scatter, *path[0])
            if row is not None:
                hit[row] = True
        else:
            hit = Path(path).contains_points(points) & np.isfinite(points).all(axis=1)

        if "shift" in self._modifiers:
            hit = self._selected | hit
        elif "ctrl" in self._modifiers:
            hit = self._selected & ~hit
        self._set_selection(hit)

    def _on_shortcut(self, event):
        if event.key == "backspace" and self._typed or event.key == "c" and self._choices:
            return
        ax = self._panel_at(event)
        if ax is not None and event.key in matplotlib.rcParams["keymap.home"]:
            self._go_home(ax)
        else:
            key_press_handler(event)

    def _on_key(self, event):
        key = event.key or ""
        if key in ("enter", "return"):
            if self._typed:
                self._on_number(int(self._typed))
        elif len(key) == 1 and key in "0123456789":
            self._search((self._typed + key)[:9])
            self._say_search()
        elif key == "backspace":
            if self._typed:
                self._search(self._typed[:-1])
                self._say_search()
        elif key == "escape":
            if self._typed:
                self._search("")
                self._say_selection()
            else:
                self._set_selection(np.zeros_like(self._selected))
        elif key == "n":
            self.assign_new()
        elif key == "x":
            self.assign(NOISE)
        elif key in ("c", "C"):
            self._next_color(1 if key == "c" else -1)
        elif key in ("u", "ctrl+z", "cmd+z"):
            self.undo()
        elif key in ("U", "ctrl+y", "cmd+y"):
            self.redo()
        elif key == "?":
            print(HELP)
            self._say("The list of controls was printed to the console.")

    def _on_number(self, label):
        if self._selected.any():
            self.assign(label)
        elif np.any(self._labels == label):
            self._set_selection(self._labels == label)
        else:
            self._say(f"There is no cluster {label}.")

    # --------------------------------------------------------------- colour

    def _next_color(self, step):
        if not self._choices:
            self._say("There are no columns to colour by.")
            return
        options = [None] + self._choices
        now = next((i for i, option in enumerate(options) if option is self._value), 0)
        self._color_with(options[(now + step) % len(options)])

    def _color_with(self, choice):
        self._value = choice
        self._page = PAGE
        self._say("Coloured by cluster." if choice is None else f"Coloured by {choice[0]}.")
        self._refresh()

    def _value_scale(self):
        """The colour scale's limits, and which ends of the data lie outside it."""
        values = self._value[1][np.isfinite(self._value[1])]
        if not len(values):
            return matplotlib.colors.Normalize(0, 1), "neither"
        # One extreme outlier would otherwise give all other points one colour.
        low, high = np.percentile(values, [1, 99])
        if not low < high:
            low, high = values.min(), values.max()
        extend = {(False, False): "neither", (True, False): "min",
                  (False, True): "max", (True, True): "both"}
        return (matplotlib.colors.Normalize(low, high),
                extend[bool(values.min() < low), bool(values.max() > high)])

    def _draw_colorbar(self):
        """Put the colour scale under the legend."""
        fig = self._legend_ax.figure.canvas.figure
        if self._colorbar_ax is not None:
            self._colorbar_ax.remove()
            self._colorbar_ax = None
        if self._value is None:
            return
        if fig.get_layout_engine() is not None:
            fig.draw_without_rendering()   # settles where the legend is
        width, height = fig.get_size_inches()
        if self._legend is not None:
            left = self._legend.get_window_extent().x0 / fig.bbox.width
        else:
            left = self._legend_ax.get_position().x1 + 0.1 / width
        current = fig.gca()
        self._colorbar_ax = fig.add_axes(
            [left + 0.05 / width, 0.3 / height, 0.15 / width, self._colorbar_height() / height],
            in_layout=False)
        fig.sca(current)
        self._colorbar_ax.set_navigate(False)
        norm, extend = self._value_scale()
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm, self._cmap),
                           cax=self._colorbar_ax, extend=extend,
                           ticks=matplotlib.ticker.MaxNLocator(4),
                           format=lambda value, _: f"{value:.4g}")
        bar.ax.tick_params(labelsize=8)
        bar.ax.set_title(_shorten(self._value[0]), fontsize=9, loc="left", pad=7)

    def _colorbar_height(self):
        """Its height in inches."""
        return min(1.4, 0.22 * self._legend_ax.figure.canvas.figure.get_size_inches()[1])

    # ----------------------------------------------------------------- zoom

    def _panel_at(self, event):
        """The panel under the pointer, or None."""
        if event.x is None or event.y is None:
            return None
        for ax in self._home_buttons:
            if ax.figure.canvas is event.canvas and ax.bbox.contains(event.x, event.y):
                return ax
        return None

    def _zoom(self, ax, event):
        if not self._home_buttons[ax].get_visible() and event.canvas.toolbar is not None:
            event.canvas.toolbar.push_current()   # so that its home and back work too
        # Working in pixels makes this right for log and inverted axes as well.
        factor = ZOOM_STEP ** float(np.clip(event.step, -3, 3))
        pointer = np.array([event.x, event.y])
        corners = pointer + (ax.bbox.get_points() - pointer) * factor
        (x0, y0), (x1, y1) = ax.transData.inverted().transform(corners)
        for low, high in ((x0, x1), (y0, y1)):
            if not np.isfinite([low, high]).all() \
                    or abs(high - low) <= 1e-9 * max(abs(low), abs(high)):
                return   # as far as the numbers allow
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        self._draw()

    def _go_home(self, ax):
        if self._homes is not None:
            x, y = self._homes[ax]
            ax.set_xlim(x)
            ax.set_ylim(y)
            self._draw()

    def _on_view_change(self, ax):
        if self._homes is not None:
            now = (ax.get_xlim(), ax.get_ylim())
            self._home_buttons[ax].set_visible(not np.allclose(
                ax.transData.transform(np.transpose(now)),
                ax.transData.transform(np.transpose(self._homes[ax])), atol=0.5, rtol=0))

    # --------------------------------------------------------- legend search

    def _search(self, typed):
        """List only the clusters whose number contains `typed` ("" for all)."""
        if typed != self._typed:
            self._typed = typed
            self._search_top = 0
            self._draw_legend()

    def _scroll(self, rows):
        if self._typed:
            self._search_top += rows
        else:
            self._top += rows
        self._draw_legend()

    def _matches(self):
        """Clusters to list, best match first. Noise has its own legend row."""
        clusters = [int(label) for label in np.unique(self._labels) if label != NOISE]
        found = [label for label in clusters if self._typed in str(label)]
        return sorted(found, key=lambda label: not str(label).startswith(self._typed))

    def _nearest(self, scatter, x, y):
        """The row of the point closest to a pixel position, or None if none is near."""
        distance = np.hypot(*(self._pixels(scatter) - [x, y]).T)
        if not np.isfinite(distance).any():
            return None
        row = int(np.nanargmin(distance))
        return row if distance[row] <= CLICK_RADIUS else None

    # -------------------------------------------------------------- drawing

    def _show_hover(self, canvas, row, x=0, y=0):
        """Show a point's cluster beside the pointer, or remove the label if None.

        The label is painted over a stored picture of the figure, because
        redrawing all points on every mouse movement would be slow.
        """
        wanted = None if row is None else (canvas, row)
        if wanted == self._hovered or canvas not in self._backgrounds:
            return
        canvas.restore_region(self._backgrounds[canvas])
        if row is not None:
            message = _name(self._labels[row])
            if self._value is not None:
                message += f"\n{self._value[0]} = {self._value[1][row]:.4g}"
            params = matplotlib.rcParams
            label = Text(x + 12, y + 12, message, fontsize=9, bbox={
                "boxstyle": "round,pad=0.35", "facecolor": params["axes.facecolor"],
                "edgecolor": params["text.color"], "linewidth": 0.8})
            label.set_figure(canvas.figure)
            renderer = canvas.get_renderer()
            box = label.get_window_extent(renderer).padded(6)
            if box.x1 > canvas.figure.bbox.x1:
                label.set(x=x - 12, ha="right")
            if box.y1 > canvas.figure.bbox.y1:
                label.set(y=y - 12, va="top")
            label.draw(renderer)
        canvas.blit(canvas.figure.bbox)
        self._hovered = wanted

    def _set_selection(self, mask):
        self._selected = mask
        self._search("")
        self._say_selection()
        self._draw_rings()

    def _say_selection(self):
        rows = self.selected
        if not len(rows):
            self._say(HINT)
        elif len(rows) == 1:
            value = ""
            if self._value is not None:
                value = f", {self._value[0]} = {self._value[1][rows[0]]:.4g}"
            self._say(f"Selected row {rows[0]}, in {_name(self._labels[rows[0]])}{value}.")
        else:
            values, counts = np.unique(self._labels[rows], return_counts=True)
            order = np.argsort(-counts)
            parts = [f"{counts[i]} in {_name(values[i])}" for i in order[:4]]
            if len(order) > 4:
                parts.append(f"{counts[order[4:]].sum()} in other clusters")
            self._say(f"Selected {len(rows)} points: {', '.join(parts)}.")

    def _say_search(self):
        if not self._typed:
            self._say_selection()
            return
        label = int(self._typed)
        exists = np.any(self._labels == label)
        count = self._selected.sum()
        if count:
            action = f"move {_points(count)} to {'' if exists else 'new '}cluster {label}"
        elif exists:
            action = f"select cluster {label}"
        else:
            self._say(f"There is no cluster {label}.   Esc: cancel")
            return
        self._say(f"Enter: {action}   Esc: cancel")

    def _say(self, message):
        if not self._connected:
            return
        for text in self._status:
            text.set_text(message)
        self._draw()

    def _draw(self):
        self._backgrounds.clear()   # out of date until the figure has been drawn
        for fig in self._figures:
            fig.canvas.draw_idle()

    def _refresh(self):
        """Redraw everything that depends on the labels or the colours."""
        present, position = np.unique(self._labels, return_inverse=True)
        styles = [self._style(label) for label in present]
        if self._value is None:
            colors = np.array([color for color, _ in styles]).reshape(-1, 4)[position]
        else:
            norm, _ = self._value_scale()
            colors = self._cmap(norm(np.ma.masked_invalid(self._value[1])))
        shapes = self._shapes and any(marker != "o" for _, marker in styles)
        for sc, unfilled in zip(self._scatters, self._unfilled):
            if unfilled:
                sc.set_edgecolor(colors)
            else:
                sc.set_facecolor(colors)
            if shapes or self._shapes_drawn:
                paths = [_marker_path(marker) for _, marker in styles]
                sc.set_paths([paths[i] for i in position])
                # "x" is drawn by its outline, the other markers by their fill
                sc.set_linewidth(np.where(self._labels == NOISE, 1.2, 0))
        self._shapes_drawn = shapes
        self._draw_legend()
        if self._connected:
            self._draw_rings()
        self._draw()

    def _draw_rings(self):
        for sc, ring, sizes in zip(self._scatters, self._rings, self._ring_sizes):
            ring.set_offsets(sc.get_offsets()[self._selected])
            ring.set_sizes(sizes if len(sizes) == 1 else np.resize(sizes, len(self._labels))
                           [self._selected])
        self._draw()

    def _draw_legend(self):
        if self._legend is not None:
            self._legend.remove()
            self._legend = None
        clusters = self._matches()
        last_top = max(0, len(clusters) - self._page)
        top = min(max(self._search_top if self._typed else self._top, 0), last_top)
        if self._typed:
            self._search_top = top
        else:
            self._top = top
        if last_top and not self._connected:
            self._draw_colorbar()
            return   # too many clusters for a legend without scrolling
        listed = clusters[top:top + self._page]
        below = len(clusters) - top - len(listed)

        ink = matplotlib.rcParams["text.color"]
        rows = []   # (target, text, colour, marker)
        if NOISE in self._labels:
            rows.append((NOISE, f"noise  ({np.sum(self._labels == NOISE)})", *self._style(NOISE)))
        if last_top:
            rows.append((UP, f"{top} more" if top else "", ink if top else "none", "^"))
        for label in listed:
            rows.append((label, f"{label}  ({np.sum(self._labels == label)})",
                         *self._style(label)))
        if last_top:
            rows.append((DOWN, f"{below} more" if below else "", ink if below else "none", "v"))
        if self._connected:
            rows.append((NEW, "new cluster", ink, "+"))

        title = "Cluster (points)"
        if self._typed:
            title = f"Search: {self._typed}" + ("" if clusters else "  (none)")
        elif last_top:
            title += "\nType a number to search"
        handles = [Line2D([], [], linestyle="none", marker=marker, color=color, markersize=7)
                   for _, _, color, marker in rows]
        self._legend = Legend(
            self._legend_ax, handles, [text for _, text, _, _ in rows], title=title,
            fontsize=9, title_fontsize=9, alignment="left", loc="upper left",
            bbox_to_anchor=(1.01, 1), borderaxespad=0, frameon=False)
        self._legend_ax.add_artist(self._legend)
        self._legend.set_clip_on(False)
        self._legend_rows = [
            (row[0], handle, text) for row, handle, text
            in zip(rows, self._legend.legend_handles, self._legend.get_texts())]

        fig = self._legend_ax.figure.canvas.figure
        box = self._legend.get_window_extent()
        floor = 0.05 * fig.bbox.height
        if self._value is not None:   # leave room for the colour scale and its title
            floor = (self._colorbar_height() + 0.75) * fig.dpi
        overflow = floor - box.y0
        if overflow > 0 and self._page > 3:
            row_height = box.height / (len(rows) + 2)
            self._page = max(3, min(self._page, len(listed)) - int(np.ceil(overflow / row_height)))
            self._draw_legend()
            return
        if fig.get_layout_engine() is None:
            width = box.width / fig.bbox.width
            right = max(0.98 - width, fig.subplotpars.left + 0.2)
            if fig.subplotpars.right > right:
                if self._grid is not None:
                    self._lay_out(right)
                else:
                    fig.subplots_adjust(right=right)
        self._draw_colorbar()
        self._draw()

    def _lay_out(self, right):
        """Place our own panels, with margins and gaps of a fixed size in inches."""
        fig = self._legend_ax.figure
        n_rows, n_columns = self._grid
        width, height = fig.get_size_inches()
        left, bottom, top, gap = 0.8 / width, 0.8 / height, 1 - 0.3 / height, 0.8
        panel_width = ((right - left) * width - (n_columns - 1) * gap) / n_columns
        panel_height = ((top - bottom) * height - (n_rows - 1) * gap) / n_rows
        if min(panel_width, panel_height) > 0.3:   # else keep the last layout: tiny window
            fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top,
                                wspace=gap / panel_width, hspace=gap / panel_height)

    def _style(self, label):
        """The (colour, marker) of a cluster. Fixed once a cluster has one."""
        label = int(label)
        if self._value is not None:
            marker = "o"
            if self._shapes:
                marker = (NOISE_MARKER if label == NOISE
                          else VALUE_MARKERS[label % len(VALUE_MARKERS)])
            return matplotlib.colors.to_rgba(VALUE_LEGEND_COLOR), marker
        marker = "o"
        if self._shapes:
            marker = (NOISE_MARKER if label == NOISE
                      else MARKERS[label // len(PALETTE) % len(MARKERS)])
        if label not in self._colors:
            if label == NOISE:
                color = NOISE_COLOR
            elif self._shapes:
                color = PALETTE[label % len(PALETTE)]
            else:   # next to the plot's own colours: the palette colour least like them
                used = np.array([c[:3] for c in self._colors.values()]).reshape(-1, 3)
                options = np.array([matplotlib.colors.to_rgb(c) for c in PALETTE])
                gaps = np.linalg.norm(options[:, None] - used[None], axis=2)
                color = PALETTE[int(np.argmax(gaps.min(axis=1)))] if len(used) else PALETTE[0]
            self._colors[label] = matplotlib.colors.to_rgba(color)
        return self._colors[label], marker

    @staticmethod
    def _pixels(scatter):
        offsets = np.ma.filled(np.ma.asarray(scatter.get_offsets(), dtype=float), np.nan)
        return np.ma.filled(scatter.get_offset_transform().transform(offsets), np.nan)


# ------------------------------------------------------------------- helpers


class _Table:
    """Column access that is the same for DataFrames and arrays."""

    def __init__(self, X):
        self._is_frame = hasattr(X, "iloc") and hasattr(X, "columns")
        self._data = X if self._is_frame else np.asarray(X)
        if self._data.ndim != 2 or self._data.shape[1] < 2:
            raise ValueError("X must be a table with at least two columns, "
                             f"got shape {self._data.shape}.")

    def __len__(self):
        return len(self._data)

    def column(self, key, by_position=False):
        """Return (values, axis label) for a column name or number."""
        names = list(self._data.columns) if self._is_frame else []
        names_to_try = [] if by_position else names
        if names_to_try.count(key) > 1:
            raise ValueError(f"X has more than one column named {key!r}.")
        if key in names_to_try:
            return self._data[key].to_numpy(), str(key)
        count = self._data.shape[1]
        if not isinstance(key, (int, np.integer)) or not -count <= key < count:
            known = f"Its columns are {names}." if names else f"It has {count} columns."
            raise ValueError(f"X has no column {key!r}. {known}")
        if self._is_frame:
            return self._data.iloc[:, key].to_numpy(), str(names[key])
        return self._data[:, key], f"column {key % count}"


def _as_views(views):
    views = list(views)
    if not views or any(isinstance(v, str) or not hasattr(v, "__len__") or len(v) != 2
                        for v in views):
        raise ValueError("views must be a list of column pairs, such as [[0, 1], [0, 2]].")
    return views


def _panel_grid(count):
    """A new figure with `count` panels, sized to fit a laptop screen."""
    n_columns = int(np.ceil(np.sqrt(count)))
    n_rows = int(np.ceil(count / n_columns))
    if count == 1:
        size = (7.5, 5.5)
    else:
        size = (min(2 + 4.2 * n_columns, 14), min(1 + 3.4 * n_rows, 8))
    _, axes = plt.subplots(n_rows, n_columns, figsize=size, squeeze=False)
    for unused in axes.flat[count:]:
        unused.remove()
    return (n_rows, n_columns), list(axes.flat[:count])


def _color_choices(color_by, table, count):
    """The (name, values) pairs to step through. By default every numeric column."""
    if color_by is None:
        choices = []
        for key in range(table._data.shape[1]) if table is not None else ():
            try:
                choices.append(_color_choice(key, table, count, by_position=True))
            except ValueError:   # text, dates and so on
                pass
        return choices
    if not isinstance(color_by, (list, tuple)):
        color_by = [color_by]
    if not len(color_by):
        raise ValueError("color_by is an empty list.")
    return [_color_choice(key, table, count) for key in color_by]


def _color_choice(key, table, count, by_position=False):
    """Turn a column, or an array with one value per row, into (name, values)."""
    if np.ndim(key) == 1 and not isinstance(key, str):
        name, values = str(getattr(key, "name", None) or "value"), np.asarray(key)
        if len(values) != count:
            raise ValueError(f"color_by has {len(values)} values but there are {count} labels.")
    elif table is None:
        raise ValueError("color_by must be an array with one value per point here.")
    else:
        values, name = table.column(key, by_position)
    if np.asarray(values).dtype.kind not in "biuf":
        raise ValueError(f"Cannot colour by {name!r}: its values are not numbers.")
    return name, np.asarray(values, dtype=float)


def _shorten(name):
    return name if len(name) <= 16 else name[:15] + "\u2026"


def _as_labels(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("labels must be a one-dimensional, non-empty sequence.")
    try:
        whole = labels.astype(np.int64)
        valid = np.array_equal(whole, labels)
    except (TypeError, ValueError):
        valid = False
    if not valid or whole.min() < NOISE:
        raise ValueError("labels must be whole numbers, with -1 for noise.")
    return whole


def _colors_by_label(colors, labels):
    """Read each cluster's colour off a scatter, if it is coloured by cluster."""
    if len(colors) != len(labels):
        return {}
    present, first, position = np.unique(labels, return_index=True, return_inverse=True)
    if not np.allclose(colors, colors[first][position]):
        return {}   # coloured by something else
    return {int(label): tuple(colors[i]) for label, i in zip(present, first)}


def _marker_path(marker):
    style = MarkerStyle(marker)
    return style.get_path().transformed(style.get_transform())


def _modifiers(event):
    held = set(getattr(event, "modifiers", None) or ())
    held.update((event.key or "").replace("control", "ctrl").split("+"))
    if "cmd" in held or "super" in held:
        held.add("ctrl")
    return held


def _name(label):
    return "noise" if label == NOISE else f"cluster {label}"


def _points(count):
    return f"{count} point" if count == 1 else f"{count} points"


def _demo():
    """Four clusters in four dimensions, with some points mislabelled as noise."""
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 4, 800)
    centres = np.array([[0, 0, 0, 0], [3, 0.5, 0, 2], [1.5, 2.8, 0, 2], [1.5, 2.8, 3, 0]])
    X = centres[truth] + rng.normal(scale=0.45, size=(800, 4))
    labels = truth.copy()
    labels[rng.choice(800, 30, replace=False)] = NOISE
    editor = ClusterEditor(X, labels, [[0, 1], [0, 2], [2, 3]])
    print(HELP)
    plt.show()
    print(f"You changed {_points(len(editor.changed))}.")


if __name__ == "__main__":
    _demo()
