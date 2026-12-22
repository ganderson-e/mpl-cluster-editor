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
import numpy as np
from matplotlib.backend_bases import key_press_handler
from matplotlib.collections import PathCollection
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.transforms import Bbox
from matplotlib.widgets import LassoSelector

__all__ = ["ClusterEditor", "NOISE"]

NOISE = -1

HELP = """\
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

While the toolbar's pan or zoom button is on, dragging pans or zooms instead.
"""

HINT = ("Drag or click to select, then click a legend row or type a cluster number + Enter.  "
        "n: new   x: noise   u: undo   ?: help")

# Clusters 0-7 take these colours in order. Clusters 8-15 reuse them with the
# next marker shape, and so on, so a cluster never changes its look mid-edit.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
NOISE_COLOR = "#b0b0b0"

CLICK_RADIUS = 10    # pixels: how close a click must be to a point
LASSO_MIN_SIZE = 4   # pixels: a smaller drag counts as a click
PAGE = 18            # most clusters to list in the legend at a time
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

    def __init__(self, X, labels, views=None, ax=None, s=None):
        labels = _as_labels(labels)
        table = _Table(X)
        if len(table) != len(labels):
            raise ValueError(f"X has {len(table)} rows but there are {len(labels)} labels.")
        views = _as_views([[0, 1]] if views is None else views)
        columns = [(table.column(x), table.column(y)) for x, y in views]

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
        self._setup(scatters, labels, keep_look=False, grid=grid)

    @classmethod
    def from_scatter(cls, scatter, labels):
        """Edit the points of an existing `ax.scatter(...)` result.

        `scatter` may also be a list of scatters that show the same rows, which
        are then linked. Each needs all n points, in the order of `labels`. The
        plot keeps its cluster colours. A colorbar made from it is removed,
        because it would no longer match after an edit.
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
        self = cls.__new__(cls)
        self._setup(scatters, labels, keep_look=True)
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
        for artist in self._rings + self._status:
            artist.remove()
        self._refresh()

    # --------------------------------------------------------------- set-up

    def _setup(self, scatters, labels, keep_look, grid=None):
        self._labels = labels
        self._original = labels.copy()
        self._selected = np.zeros(len(labels), dtype=bool)
        self._undo, self._redo = [], []
        self._typed = ""       # the search: digits typed so far
        self._top = 0          # first cluster listed in the legend
        self._search_top = 0   # the same, while searching
        self._page = PAGE      # clusters that fit, fewer in a small window
        self._modifiers = set()
        self._legend_clicked = False
        self._legend = None
        self._legend_rows = []
        self._connected = True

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

        self._cids = []
        self._managers = []
        for fig in self._figures:
            canvas = fig.canvas
            # Backspace is matplotlib's "previous view" shortcut. Route its
            # shortcuts through a filter so that it can also edit the search.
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
                (canvas, canvas.mpl_connect("resize_event", self._on_resize)),
            ]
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
        if event.button != 1 or event.canvas.widgetlock.locked():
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
        if event.canvas is self._legend_ax.figure.canvas:
            if self._legend.get_window_extent().padded(5).contains(event.x, event.y):
                self._scroll(-3 if event.step > 0 else 3)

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
            distance = np.hypot(*(points - path[0]).T)
            if np.isfinite(distance).any():
                nearest = np.nanargmin(distance)
                hit[nearest] = distance[nearest] <= CLICK_RADIUS
        else:
            hit = Path(path).contains_points(points) & np.isfinite(points).all(axis=1)

        if "shift" in self._modifiers:
            hit = self._selected | hit
        elif "ctrl" in self._modifiers:
            hit = self._selected & ~hit
        self._set_selection(hit)

    def _on_shortcut(self, event):
        if not (event.key == "backspace" and self._typed):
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

    # -------------------------------------------------------------- drawing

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
            self._say(f"Selected row {rows[0]}, in {_name(self._labels[rows[0]])}.")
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
        for fig in self._figures:
            fig.canvas.draw_idle()

    def _refresh(self):
        """Redraw everything that depends on the labels."""
        present, position = np.unique(self._labels, return_inverse=True)
        styles = [self._style(label) for label in present]
        colors = np.array([color for color, _ in styles]).reshape(-1, 4)[position]
        shapes = self._shapes and any(marker != "o" for _, marker in styles)
        for sc, unfilled in zip(self._scatters, self._unfilled):
            if unfilled:
                sc.set_edgecolor(colors)
            else:
                sc.set_facecolor(colors)
            if shapes or self._shapes_drawn:
                paths = [_marker_path(marker) for _, marker in styles]
                sc.set_paths([paths[i] for i in position])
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
        overflow = 0.05 * fig.bbox.height - box.y0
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
        marker = "o"
        if self._shapes and label != NOISE:
            marker = MARKERS[label // len(PALETTE) % len(MARKERS)]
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

    def column(self, key):
        """Return (values, axis label) for a column name or number."""
        names = list(self._data.columns) if self._is_frame else []
        if names.count(key) > 1:
            raise ValueError(f"X has more than one column named {key!r}.")
        if key in names:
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
    present, first = np.unique(labels, return_index=True)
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
