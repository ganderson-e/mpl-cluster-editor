"""Reassign points to different clusters by hand, on a matplotlib figure.

Quick start
-----------
    from cluster_editor import ClusterEditor
    import matplotlib.pyplot as plt

    labels = hdbscan.HDBSCAN().fit_predict(X)     # -1 means noise
    editor = ClusterEditor(X, labels)             # X: DataFrame or (n, d) array
    plt.show()                                    # look, edit, then close the window
    new_labels = editor.labels                    # `labels` itself is unchanged

The window opens in viewer mode, where nothing can change a label. Click "Edit" at the
top left to change labels, and "View" to lock them again. Everything has a button, and
most things also have a key: click "Help" in the window for the list.

Data with more columns: list the column pairs to show, one 2D panel for each.
Points selected in one panel are selected in all of them.

    ClusterEditor(X, labels, [[0, 1], [0, 2], [2, 3]])
    ClusterEditor(df, labels, [["speed", "force"], ["speed", "angle"]])
    ClusterEditor(X, labels, columns=["speed", "force", "angle"])

Each panel's columns can also be changed in the window: click an axis name.
"Add graph" and "Remove" change the number of panels.

Colour the points by the value of a column instead of by cluster. Press c on the
figure to switch between the two:

    ClusterEditor(df, labels, [["speed", "force"]], color_by="angle")

Click "Scale" to pick the colours, such as rainbow, or reverse them. Your own go in as a
name, a list of colours from low to high, or a dict of those to choose from:

    ClusterEditor(df, labels, color_by="angle", cmap="rainbow_r")
    ClusterEditor(df, labels, color_by="angle",
                  cmap={"heat": ["navy", "white", "darkred"], "soft": "Pastel1"})

Join the points of each cluster with a line, in order of their x value, to see which
points belong together while colour shows something else. Click "Lines" or press l, or:

    ClusterEditor(df, labels, [["speed", "force"]], color_by="angle", lines=True)

Zoom every panel to one cluster: type its number and press Enter, or from code:

    editor.zoom_to(12)     # editor.zoom_to() shows everything again

Score the clusters again after every change with any functions that take
(X, labels) and return a number. They run in the background.

    ClusterEditor(df, labels, metrics={"DBCV": dbcv.dbcv, "Silhouette": my_function},
                  metric_columns=["speed", "force"])

With many metrics, click "Metrics" to choose which ones to show. The others are not
calculated. The first three are shown at the start, unless you say which:

    ClusterEditor(df, labels, metrics=many, shown_metrics=["DBCV", "Silhouette"])

Compare several clusterings, or several datasets, in one window. Switch by clicking
the name at the top left or pressing d. Each clustering has its own edits. They are
called {data name}-{algorithm}[parameters], where clustering_name writes the last part.

    from cluster_editor import clustering_name
    a_name = clustering_name("hdbscan", min_cluster_size=15, min_samples=5)
    b_name = clustering_name("optics", xi=0.05)

    ClusterEditor(X, {a_name: a, b_name: b}, name="spikes")
    editor = ClusterEditor.from_datasets({
        "spikes": (X, {a_name: a, b_name: b}),
        "waves": (df, labels),
    })
    editor.all_labels["spikes-optics[xi=0.05]"]

Save the edited labels: press s and type a name for your version, or from code:

    editor.save("merged")   # spikes-optics[xi=0.05]-edited-merged.csv
    editor.saved            # the same labels as arrays, by name

To keep datasets, clusterings and edits in a folder between sessions, use the
Workspace class in cluster_workspace.py.

Attach to a scatter plot you have already drawn (points in the same order as
`labels`):

    sc = ax.scatter(x, y, c=labels, cmap="tab10")
    editor = ClusterEditor.from_scatter(sc, labels)

To find a cluster, type its number: the search box is above the legend. Press ? on the figure
to print all the controls.

Some metrics, dbcv among them, start extra Python processes. On Windows, keep the
code of a script that uses one under `if __name__ == "__main__":`, or every such
process runs the whole script again. Notebooks do not need this.

The figure must be interactive. In Jupyter run `%matplotlib widget` (needs
`pip install ipympl`) before plotting; in Spyder run `%matplotlib qt`.
Scripts work as they are.

Needs matplotlib 3.7 or newer and numpy. pandas is optional.
"""

import os
import pathlib
import re
import threading
import time
import warnings
from collections.abc import Mapping

import matplotlib
import matplotlib.font_manager
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.backend_bases import FigureCanvasBase, key_press_handler
from matplotlib.backend_tools import Cursors
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.layout_engine import ConstrainedLayoutEngine, TightLayoutEngine
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Rectangle
from matplotlib.path import Path
from matplotlib.text import Text
from matplotlib.transforms import Bbox, ScaledTranslation
from matplotlib.widgets import LassoSelector

__all__ = ["ClusterEditor", "clustering_name", "NOISE"]

NOISE = -1

HELP = """\
Everything can be done with the buttons at the top. The keys are optional.

  View / Edit   e       viewer mode, where labels cannot change, or editor mode

Find a cluster
  click a legend row    highlight that cluster
  type a number         list only the clusters whose number contains it
  Enter                 viewer mode: highlight that cluster and zoom to it
                        editor mode: select it, or move the selected points to it
  Backspace, Esc        correct or cancel the search
  mouse wheel           scroll the legend (or click its "more" rows)

Select points. Highlighting a cluster also selects its points.
  drag                  lasso points (replaces the selection)
  click                 select the nearest point; click empty space to clear
  Shift + drag/click    add to the selection
  Ctrl + drag/click     remove from the selection
  Select                makes dragging add or remove without holding a key
  Clear         Esc     clear the selection

Move the selected points (editor mode)
  click a legend row    move them to that cluster, to noise, or to a new cluster
  number, then Enter    move them to that cluster number
  New cluster   n       move them to a new cluster
  Noise         x       mark them as noise (-1)
  Undo          u       or Ctrl+Z
  Redo          U       or Ctrl+Y

Zoom
  Zoom to selected  z   zoom to the selected points or highlighted cluster. The key also
                        works after typing a number, or while pointing at a point
  Zooms                 whether that moves all graphs or only one
  Zoom out      Z       show everything again in every graph
  Undo zoom     b       above a graph: take back its last zoom or pan, one at a time. The key
                        does this for the graph under the pointer
  Reset zoom    h       above a zoomed graph: only that graph
  mouse wheel           zoom one graph in or out around the pointer
  Pan           p       drag a graph to move it. Drag with the right button to stretch it
  Box zoom      o       drag a box on any graph to zoom in there, or with the right button to
                        zoom out
Pan and Box zoom stay on, and no points are selected, until you click the button or press
the key again, or press Esc. They are the same tools as in the toolbar of matplotlib.

Look
  Colour        c, C    colour by the value of a column, or by cluster
  Scale                 the colours for the values, and "Reverse" to swap their ends. Type to
                        find any other matplotlib colormap by name
  Lines         l       join each cluster's points with a line, in order of their x
                        value. Lines have the cluster's own colour, also while points are
                        coloured by value. Noise is not joined. The lines of clusters
                        with selected points stand out.
  Metrics               choose which scores to show. The others are not calculated.
Hover over a point to see its cluster, and its value when coloured by value.

Graphs (when the editor made the figure)
  click an axis name    pick another column for that axis; type to filter the list, use
                        the mouse wheel to scroll it
  Add graph             add a graph
  Remove                above a graph: remove it

Datasets and clusterings, if there are several
  click the name  d, D  pick another one, or go to the next or previous one
Clusterings of the same data keep the zoom, views, colours and selection, so that you
can compare them. Each has its own labels, undo history and scores.

Save            s
  The labels are saved under the clustering's name with "-edited" and the name you type
  after it. They go into the workspace, or without one into a CSV file in the current
  folder. Earlier saves are not overwritten.
"""

HELP_CARD = [
    ("Click a cluster in the legend", "highlight it; when editing, move the selection to it"),
    ("Type a cluster number, Enter", "the same, and zoom to it when viewing"),
    ("Drag or click", "select points"),
    ("Shift or Ctrl while dragging", "add to or remove from the selection"),
    ("p   o", "pan or box zoom by dragging; again to stop"),
    ("Mouse wheel", "zoom a graph, or scroll the legend"),
    ("Click an axis name", "show another column"),
    ("e", "view or edit"),
    ("z   Z", "zoom to selected, zoom out"),
    ("b   h", "undo the last zoom of the graph under the pointer, or reset it"),
    ("c   l", "colour by the next column, lines"),
    ("d   D", "next or previous dataset"),
    ("n   x", "move the selection to a new cluster or to noise"),
    ("u   U", "undo, redo"),
    ("s", "save"),
    ("Esc", "cancel, stop a tool, or clear the selection"),
]

VIEW_HINT = ("Click a cluster in the legend or type its number to highlight it. "
             "Drag around points to select them.")
EDIT_HINT = ("Drag around points to select them, then click the cluster to move them to "
             "in the legend.")

# How the window looks. The dark version is for figures with a dark background.
LIGHT = {"page": "#f4f5f7", "card": "#ffffff", "ink": "#1f2733", "muted": "#667080",
         "line": "#cdd3dc", "grid": "#e9ecf1", "on": "#2f6fde", "on ink": "#ffffff",
         "edit": "#f2a600", "edit ink": "#1f2733", "faint": "#a9b1bd"}
DARK = {"page": "#171a1f", "card": "#21262d", "ink": "#e6e9ee", "muted": "#9aa4b2",
        "line": "#424a56", "grid": "#2d333c", "on": "#4c8bf5", "on ink": "#ffffff",
        "edit": "#f2a600", "edit ink": "#1f2733", "faint": "#5b6472"}
FONTS = ["Segoe UI", "Helvetica Neue", "Arial"]   # the first one installed is used
MARGIN = 0.14        # inches between the window's edge and the buttons
ROW = 0.33           # inches from one row of buttons to the next
SCORE_ROW = 0.2      # inches from one score to the next
SCALES = ["viridis", "plasma", "cividis", "rainbow", "rainbow_r", "turbo", "coolwarm",
          "Spectral", "gray"]   # colour scales at the top of the menu
TOOLS = {   # button: matplotlib's name for the tool, and what to say when it is on
    "pan": ("pan/zoom", "Pan is on: drag a graph to move it.   p or Esc: stop"),
    "box": ("zoom rect", "Box zoom is on: drag a box on a graph to zoom in there.   "
                         "o or Esc: stop")}
SCROLL_PAUSE = 1.0   # seconds: turning the wheel again within this is the same zoom action
FIRST_METRICS = 3    # how many metrics to show at the start

# Clusters take these colours in order, and start again after the last one. All are drawn
# as dots, and noise as an "x". The later colours are those furthest from the earlier ones,
# also for colour-blind readers.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
           "#6a4ce2", "#ec4647", "#9c0c6c", "#9cc0fc", "#6c5424", "#c048b4",
           "#54e484", "#c084fc", "#485490", "#a8546c", "#e4b4c0", "#8400b4",
           "#007890", "#c09c6c", "#d83cfc", "#60a8cc", "#3000fc", "#30d8d8"]
NOISE_MARKER = "x"
NOISE_COLOR = "#8c8c8c"
VALUE_LEGEND_COLOR = "#777777"   # of the legend's dots while colour shows a value

LINE_CHUNK = 5000   # points per piece of a line: matplotlib cannot draw very long ones

CLICK_RADIUS = 10    # pixels: how close a click or the pointer must be to a point
LASSO_MIN_SIZE = 4   # pixels: a smaller drag counts as a click
MENU_ROWS = 12       # most columns to list at a time when choosing an axis
MAX_PANELS = 12
PAGE = 18            # most clusters to list in the legend at a time
MAX_NAME = 150       # characters in the name of a clustering, which is also a file name
ZOOM_STEP = 0.8      # how much one step of the mouse wheel narrows the view
NEW, UP, DOWN = "new", "up", "down"   # legend rows that are not clusters


class ClusterEditor:
    """Edit cluster labels by selecting points on one or more scatter plots.

    Parameters
    ----------
    X : DataFrame or array, shape (n, d)
        The points that were clustered, one row per label.
    labels : sequence of int, length n, or dict of such sequences
        Cluster labels, with -1 for noise. Copied, never modified. Give a dict of
        name: labels to switch between several clusterings of X.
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
    cmap : str, Colormap, list of colours, or dict of name: any of these
        The colour scale for `color_by`. A list runs from low to high values. A dict adds
        its scales to the menu in the window and starts with the first one.
    columns : list of str, optional
        Names for all columns of X when it is an array. Without them, columns
        are known by number. A DataFrame has its own names.
    metrics : dict of name: function, or a function, or a list of functions, optional
        Each is called as metric(X, labels) and must return one number. X is a
        float array of shape (n, columns) and labels an int array of length n,
        with -1 for noise. They run at the start and after every change of the
        labels, undo and redo included, and the scores are shown at the top left.
        They run in the background; if the labels change meanwhile, they run
        again for the newest ones.
    metric_columns : list of columns, optional
        The columns to pass to the metrics. Give the ones you clustered on. The
        default is every numeric column of X.
    name : str
        What to call the data, in the window and in the names of saved files.
    metric : function, optional
        The same as `metrics`.
    shown_metrics : list of str, optional
        The names of the metrics to show at the start. By default the first three.
    lines : bool
        Start with each cluster's points joined by a line, in order of their x value.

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
    score : float or None
        The metric for the current labels. Reading it waits for the calculation
        and raises the metric's error if it failed. With several metrics, the
        first one on show.
    scores : dict
        The score by name for the metrics on show, or None for one that failed.
    shown_metrics : list of str
        The metrics on show. Set it to choose others. The rest are not calculated.
    views : list of [x, y] pairs
        The columns that the panels show now.
    mode : "view" or "edit"
        What the window allows. It starts in "view", where nothing can change a
        label. Set it to switch. Calls from code, such as `assign`, always work.
    cmap : Colormap
        The colour scale for values. Set it to anything that the `cmap` option takes.
    lines : bool
        Whether the lines are shown. Set it to show or hide them.
    dataset : str
        The name of the dataset on show. The attributes above are about this one.
        A named clustering of some data is called "data-clustering".
    datasets : list of str
        The names of all datasets.
    all_labels : dict
        A copy of the labels with your edits, for every dataset by name.
    saved : dict
        A copy of the labels as they were at each `save`, by the name of the file.
    """

    def __init__(self, X, labels, views=None, ax=None, s=None,
                 color_by=None, cmap="viridis", columns=None,
                 metrics=None, metric_columns=None, name="data", metric=None,
                 lines=False, shown_metrics=None):
        self._options = {"views": views, "color_by": color_by, "columns": columns,
                         "metrics": metric if metrics is None else metrics,
                         "metric_columns": metric_columns}
        (key, labels), *others = _clusterings(name, labels)
        data = _make_dataset(key, name, X, labels, **self._options)
        axes = None if ax is None else list(np.ravel(ax))
        if axes is not None and len(axes) != len(data.views):
            raise ValueError(f"{len(data.views)} view(s) need as many axes, got {len(axes)}.")

        self._data = data   # the dataset on show
        self._marker_area = s
        fig = None
        if axes is None:
            fig = plt.figure(figsize=_grid_for(len(data.views))[1])
            axes = self._make_axes(fig)
        self._setup(self._plot(axes), keep_look=False, own_figure=fig is not None, cmap=cmap)
        self.lines = lines
        if shown_metrics is not None:
            self.shown_metrics = shown_metrics
        for key, labels in others:
            self._add_dataset(key, name, X, labels, {})

    @classmethod
    def from_datasets(cls, datasets, **options):
        """Load several datasets and switch between them in the window.

        `datasets` is a dict of name: (X, labels). X is a DataFrame or an array, and
        labels can be a dict of name: labels for several clusterings of that X. The
        options are those of ClusterEditor and apply to all datasets. For
        different options, such as other views, use `add_dataset`.
        """
        datasets = dict(datasets)
        if not datasets:
            raise ValueError("datasets is empty.")
        for name, pair in datasets.items():
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Dataset {name!r} must be a pair (X, labels).")
        (name, (X, labels)), *others = datasets.items()
        self = cls(X, labels, name=name, **options)
        try:
            for name, (X, labels) in others:
                self.add_dataset(name, X, labels)
        except Exception:
            plt.close(self._figures[0])
            raise
        return self

    @classmethod
    def from_scatter(cls, scatter, labels, color_by=None, cmap="viridis", name="data"):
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
        self._data = _Dataset(name, name, labels, choices=choices,
                              start_by_value=color_by is not None)
        self._setup(scatters, keep_look=True, cmap=cmap)
        return self

    # ------------------------------------------------------------- results

    @property
    def labels(self):
        return self._data.labels.copy()

    @property
    def original_labels(self):
        return self._data.original.copy()

    @property
    def changed(self):
        return np.flatnonzero(self._data.labels != self._data.original)

    @property
    def selected(self):
        return np.flatnonzero(self._data.selected)

    @property
    def score(self):
        shown = self._shown_scorers()
        if not shown:
            return None
        score = shown[0].wait()
        self._show_scores()
        if isinstance(score, Exception):
            raise score
        return score

    @property
    def scores(self):
        scores = {scorer.name: scorer.wait() for scorer in self._shown_scorers()}
        self._show_scores()
        return {name: None if isinstance(score, Exception) else score
                for name, score in scores.items()}

    @property
    def shown_metrics(self):
        return [scorer.name for scorer in self._shown_scorers()]

    @shown_metrics.setter
    def shown_metrics(self, names):
        names = [names] if isinstance(names, str) else list(names)
        unknown = [name for name in names if name not in self._metrics_on]
        if unknown:
            raise ValueError(f"There is no metric called {unknown[0]!r}. "
                             f"There are {list(self._metrics_on)}.")
        self._metrics_on = {name: name in names for name in self._metrics_on}
        self._score()
        self._arrange()

    @property
    def views(self):
        if self._data.views is None:
            raise AttributeError("An editor made with from_scatter has no views.")
        return [[self._data.table.key(x), self._data.table.key(y)] for x, y in self._data.views]

    @property
    def mode(self):
        return "edit" if self._editing else "view"

    @mode.setter
    def mode(self, mode):
        if mode not in ("view", "edit"):
            raise ValueError('mode must be "view" or "edit".')
        self._editing = mode == "edit"
        if self._connected:
            self._close_menu()
            self._select_how = None
            self._draw_legend()
            if self._typed:
                self._say_search()
            else:
                self._say_selection()

    @property
    def lines(self):
        return self._lines_on

    @lines.setter
    def lines(self, on):
        if bool(on) != self._lines_on:
            self._lines_on = bool(on)
            self._refresh()

    @property
    def cmap(self):
        return self._find_scale(self._scale).with_extremes(bad=NOISE_COLOR)

    @cmap.setter
    def cmap(self, cmap):
        scales = _color_scales(cmap)
        self._own_scales = {**scales, **{name: scale for name, scale in self._own_scales.items()
                                         if name not in scales}}
        self._scale = next(iter(scales))
        self._refresh()

    @property
    def dataset(self):
        return self._data.name

    @property
    def datasets(self):
        return list(self._datasets)

    @property
    def all_labels(self):
        return {name: data.labels.copy() for name, data in self._datasets.items()}

    @property
    def saved(self):
        return {name: labels.copy() for name, labels in self._saved.items()}

    def save(self, name="", folder=None):
        """Save the edited labels of the dataset on show, and return the file's path.

        `name` is what to call your version. It follows the name of the clustering
        that you edited: saving "spikes-hdbscan[min_samples=5]" as "merged" makes
        "spikes-hdbscan[min_samples=5]-edited-merged", and without a name
        "spikes-hdbscan[min_samples=5]-edited". If the clustering has no name, that is
        "spikes-merged". If the result exists, a number is added, so an earlier save is
        never overwritten.

        In an editor opened by a Workspace, this adds a clustering to the workspace and
        shows it. The one you started from goes back to how it was. Any other editor
        writes a CSV file to `folder`, by default the current one. In a workspace editor,
        give a folder to get a CSV file as well. To choose the whole file name, give a
        path that ends in .csv; this does overwrite.

        The columns are row, original_label and edited_label. To load the labels:
        np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)[:, 2]
        """
        data = self._data
        exact = isinstance(name, os.PathLike) or str(name).lower().endswith(".csv")
        to_store = self._store is not None and folder is None
        folder = "." if folder is None else folder
        if exact:
            path = pathlib.Path(folder, name)
        else:
            clustering = _edited_name(data, _file_name(name))
            if to_store:
                return self._save_to_store(clustering)
            stem = _file_name(f"{data.data_name}-{clustering}")
            path = pathlib.Path(folder, f"{stem}.csv")
            number = 1
            while path.exists():
                number += 1
                path = pathlib.Path(folder, f"{stem}-{number}.csv")
        rows = np.column_stack([np.arange(len(data.labels)), data.original, data.labels])
        with open(path, "w" if exact else "x", encoding="utf-8") as file:
            np.savetxt(file, rows, fmt="%d", delimiter=",", comments="",
                       header="row,original_label,edited_label")
        self._saved[path.stem] = data.labels.copy()
        return path

    def _save_to_store(self, clustering):
        old = self._data
        clustering, path = self._store.save_labels(old.data_name, clustering, old.labels)
        new = _Dataset(f"{old.data_name}-{clustering}", old.data_name, old.labels, old.table,
                       choices=old.choices, scorers=old.scorers)
        new.look_like(old)
        new.undo, new.redo, new.top = old.undo, old.redo, old.top
        old.labels = old.original.copy()
        old.undo, old.redo = [], []
        old.scorers = [scorer.fresh() for scorer in old.scorers]
        self._datasets[new.name] = new
        self._saved[new.name] = new.labels.copy()
        self._data = new
        self._refresh()
        self._score()
        return path

    def _keep_unsaved(self):
        """Put edits that were not saved in the workspace, so that they are not lost."""
        if self._store is None:
            return
        for data in self._datasets.values():
            if np.array_equal(data.labels, data.original):
                continue
            try:
                name, _ = self._store.save_labels(
                    data.data_name, _edited_name(data, "unsaved"), data.labels)
            except (OSError, ValueError) as error:
                print(f"Could not keep the unsaved edits to {data.name}: {error}")
            else:
                print(f"Kept the unsaved edits to {data.name} as {data.data_name}-{name}.")
                data.original = data.labels.copy()

    # ------------------------------------------------- editing (also from code)

    def select(self, rows):
        """Select these row numbers (or a boolean mask), replacing the selection."""
        mask = np.zeros(len(self._data.labels), dtype=bool)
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
        moving = rows[self._data.labels[rows] != label]
        name = _name(label)
        if not len(moving):
            self._say(f"The selected points are already in {name}.")
            return
        self._data.undo.append((moving, self._data.labels[moving].copy(), label))
        self._data.redo.clear()
        self._data.labels[moving] = label
        self._data.selected[:] = False
        self._say(f"Moved {_points(len(moving))} to {name}.")
        self._refresh()
        self._rescore()

    def assign_new(self):
        """Move the selected points to a new cluster."""
        self.assign(max(self._data.labels.max(), self._data.original.max(), NOISE) + 1)

    def undo(self):
        """Take back the last move and select its points again."""
        self._search("")
        if not self._data.undo:
            self._say("Nothing to undo.")
            return
        rows, before, label = self._data.undo.pop()
        self._data.redo.append((rows, before, label))
        self._data.labels[rows] = before
        self._data.selected[:] = False
        self._data.selected[rows] = True
        self._say(f"Undid the move of {_points(len(rows))} to {_name(label)}.")
        self._refresh()
        self._rescore()

    def redo(self):
        """Repeat the last move that was undone."""
        self._search("")
        if not self._data.redo:
            self._say("Nothing to redo.")
            return
        rows, before, label = self._data.redo.pop()
        self._data.undo.append((rows, before, label))
        self._data.labels[rows] = label
        self._data.selected[:] = False
        self._say(f"Moved {_points(len(rows))} to {_name(label)} again.")
        self._refresh()
        self._rescore()

    def zoom_to(self, label=None):
        """Zoom every panel to cluster `label` (-1 for noise), or reset them if None."""
        if label is None:
            for ax in self._home_buttons:
                self._go_home(ax)
            return
        rows = self._data.labels == label
        if not rows.any():
            raise ValueError(f"There is no cluster {label}." if label != NOISE
                             else "There is no noise.")
        self._zoom_to_rows(rows)

    def color_by(self, column=None):
        """Colour the points by a column's value, or by cluster if None."""
        if column is None:
            self._color_with(None)
        else:
            self._color_with(_color_choice(column, self._data.table, len(self._data.labels)))

    def add_dataset(self, name, X, labels, **options):
        """Add a dataset to switch to. Call `show_dataset` to show it.

        `labels` can be a dict of name: labels for several clusterings of X.

        The options are views, color_by, columns, metrics and metric_columns, as
        in ClusterEditor. By default they are the same as for the first dataset.
        Datasets with the same data share their views and colours.
        """
        if "metric" in options:
            options["metrics"] = options.pop("metric")
        for key, values in _clusterings(name, labels):
            self._add_dataset(key, name, X, values, options)
            # The next clusterings share these with the first
            options = {**options, "views": None, "color_by": None}

    def _add_dataset(self, name, data_name, X, labels, options):
        self._check_connected()
        if self._data.table is None:
            raise ValueError("An editor made with from_scatter can only have one dataset.")
        if name in self._datasets:
            raise ValueError(f"There already is a dataset called {name!r}.")
        unknown = set(options) - set(self._options)
        if unknown:
            raise TypeError(f"Unknown option(s): {', '.join(sorted(unknown))}.")
        chosen = {**self._options, **options}
        if hasattr(X, "columns") and "columns" not in options:
            chosen["columns"] = None   # a DataFrame has its own names
        if chosen["metrics"] is None and "metric_columns" not in options:
            chosen["metric_columns"] = None
        try:
            data = _make_dataset(name, data_name, X, labels, **chosen)
        except ValueError as error:
            raise ValueError(f"Dataset {name!r}: {error}") from error

        twin = next((d for d in self._datasets.values() if d.table.equals(data.table)), None)
        if twin is not None:
            same = {"views": data.views == twin.views,
                    "color_by": dict(data.choices).keys() == dict(twin.choices).keys()}
            for option, is_same in same.items():
                if options.get(option) is not None and not is_same:
                    raise ValueError(f"Dataset {name!r} has the same data as {twin.name!r} and "
                                     f"shares its {option}, so leave out {option}.")
            data.table = twin.table   # tells show_dataset that the data is the same
            data.choices = twin.choices
            data.look_like(twin)
        elif not self._own_figure:
            raise ValueError("Datasets with other data need a figure that the editor made: "
                             "leave out ax.")
        self._datasets[name] = data
        self._note_metrics(data)
        self._draw()

    def show_dataset(self, name):
        """Switch to another dataset."""
        self._check_connected()
        if name not in self._datasets:
            raise ValueError(f"There is no dataset called {name!r}. "
                             f"There are {self.datasets}.")
        old, new = self._data, self._datasets[name]
        if new is old:
            return
        self._close_menu()
        self._close_save_box()
        self._search("")
        self._show_hover(self._figures[0].canvas, None)
        self._hovered = None
        if new.table is old.table:
            new.look_like(old)
            self._data = new
        else:
            old.zooms = self._zooms()
            for data in self._datasets.values():
                if data.table is old.table:
                    data.look_like(old)
            self._data = new
            self._rebuild(len(old.views), new.views, new.zooms or [None] * len(new.views))
        self._page = PAGE
        if new.selected.any():
            self._say_selection()
        else:
            clusters = len(np.unique(new.labels[new.labels != NOISE]))
            noise = np.sum(new.labels == NOISE)
            self._say(f"{name}: {_points(len(new.labels))}, {clusters} clusters, {noise} noise.")
        self._refresh()
        self._score()

    def _check_connected(self):
        if not self._connected:
            raise ValueError("This editor was disconnected.")

    def set_views(self, views):
        """Show these column pairs instead, one panel for each."""
        if not self._own_figure:
            raise ValueError("Views can only be changed in a figure that the editor made.")
        self._close_menu()
        self._show_views(_as_views(views, self._data.table))

    def disconnect(self):
        """Stop editing and leave a clean figure, for example before savefig.

        The legend stays only if every cluster fits in it.
        """
        if not self._connected:
            return
        self._keep_unsaved()
        self._search("")
        self._close_save_box()
        self._close_help()
        self._close_menu()
        self._connected = False
        self._data.selected[:] = False
        for canvas, cid in self._cids:
            canvas.mpl_disconnect(cid)
        for manager, cid in self._managers:
            if manager.key_press_handler_id == cid:
                manager.key_press_handler_id = manager.canvas.mpl_connect(
                    "key_press_event", key_press_handler)
        self._detach_panels()
        self._score_timer.stop()
        for artist in self._status + self._score_texts + [*self._buttons.values(), self._strip]:
            artist.remove()
        self._buttons = {}
        self._score_texts = []
        self._refresh()

    # --------------------------------------------------------------- set-up

    def _setup(self, scatters, keep_look, own_figure=False, cmap="viridis"):
        self._datasets = {self._data.name: self._data}
        self._saved = {}       # file name: labels
        self._editing = False  # the window starts in viewer mode
        self._lines_on = False
        self._store = None     # the Workspace that opened this editor, if any
        self._save_as = None   # the name typed so far, while asking for one
        self._save_box = None  # the axes that show it
        self._help = None      # the axes with the list of controls
        self._metrics_on = {}  # metric name: whether it is shown
        self._note_metrics(self._data)
        self._zoom_only = None     # the one graph that zooming to a cluster moves, or all
        self._tool = None          # "pan" or "box" while that tool of the toolbar is on
        self._select_how = None    # "shift" or "ctrl": what dragging does without a key
        self._typed = ""       # the search: digits typed so far
        self._search_top = 0   # first cluster listed in the legend while searching
        self._page = PAGE      # clusters that fit, fewer in a small window
        self._modifiers = set()
        self._backgrounds = {}   # canvas: its picture without a hover label
        self._hovered = None     # (canvas, row) of the hover label on show
        self._cursor = Cursors.POINTER
        self._legend_clicked = False
        self._legend = None
        self._legend_rows = []
        self._search_box = None
        self._connected = True

        self._own_scales = _color_scales(cmap)   # name: Colormap
        self._scale = next(iter(self._own_scales))
        self._colorbar_ax = None

        self._own_figure = own_figure   # then the panels are ours to rearrange
        self._figures = list(dict.fromkeys(sc.axes.figure.canvas.figure for sc in scatters))
        self._menu = None
        self._colors = {}
        self._own_look = not keep_look   # else the points keep the look the caller gave them
        self._homes = None   # each panel's limits before any zooming
        self._seen = {}      # each panel's limits after the last zoom that we noted
        self._steps = {}     # each panel's earlier limits, for "Undo zoom"
        self._scrolled = (None, 0)   # the panel zoomed last with the wheel, and when
        self._is_dragging = False
        fig = self._figures[0]
        red, green, blue, _ = matplotlib.colors.to_rgba(fig.get_facecolor())
        self._theme = LIGHT if 0.3 * red + 0.6 * green + 0.1 * blue > 0.5 else DARK
        if own_figure:
            fig.set_facecolor(self._theme["page"])
        self._font = [name for name in FONTS if name in _installed_fonts()][:1] + ["DejaVu Sans"]
        self._user_top = fig.subplotpars.top
        for figure in self._figures:
            if not own_figure and figure.get_layout_engine() is None:
                room = 0.8 / figure.get_size_inches()[1]   # for the axis and status text
                figure.subplots_adjust(bottom=max(figure.subplotpars.bottom, min(room, 0.4)))
        self._status = [self._text(figure, 0.01, 0.012, VIEW_HINT, fontsize=8.5, va="bottom",
                                   color=self._theme["muted"]) for figure in self._figures]
        self._strip = fig.add_artist(Rectangle(   # behind the buttons
            (0, 1), 1, 0, transform=fig.transFigure, facecolor=self._theme["card"],
            edgecolor=self._theme["line"], linewidth=0.8, zorder=-1))
        self._buttons = {}       # name: text
        self._drawn_rows = None  # what the buttons say now
        self._score_texts = []
        self._drawn_scores = []
        self._top = 1.2          # inches taken by the buttons and scores
        self._score_timer = fig.canvas.new_timer(interval=100)
        self._score_timer.add_callback(self._check_score)
        self._attach_panels(scatters, keep_look)
        self._arrange()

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
                (canvas, canvas.mpl_connect("button_release_event", self._on_release)),
                (canvas, canvas.mpl_connect("key_press_event", self._on_key)),
                (canvas, canvas.mpl_connect("scroll_event", self._on_scroll)),
                (canvas, canvas.mpl_connect("motion_notify_event", self._on_motion)),
                (canvas, canvas.mpl_connect("resize_event", self._on_resize)),
                (canvas, canvas.mpl_connect("draw_event", self._on_draw)),
                (canvas, canvas.mpl_connect("figure_leave_event", self._on_leave)),
                (canvas, canvas.mpl_connect("close_event", self._on_close)),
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
        self._rescore()

    def _text(self, parent, x, y, text, **style):
        """A text of ours, on a figure or in axes."""
        style = {"fontsize": 9, "color": self._theme["ink"], "family": self._font, **style}
        return parent.text(x, y, text, parse_math=False, **style)

    def _box(self, **style):
        return {"boxstyle": "round,pad=0.4,rounding_size=0.35", "facecolor": self._theme["card"],
                "edgecolor": self._theme["line"], "linewidth": 0.8, **style}

    # --------------------------------------------------------------- panels

    def _make_axes(self, fig):
        """Empty axes for the current views, in our own figure."""
        (n_rows, n_columns), _ = _grid_for(len(self._data.views))
        cells = fig.add_gridspec(n_rows, n_columns)
        axes = [fig.add_subplot(cells[divmod(i, n_columns)]) for i in range(len(self._data.views))]
        is_dark = sum(matplotlib.colors.to_rgb(matplotlib.rcParams["figure.facecolor"])) < 1.5
        theme = DARK if is_dark else LIGHT
        for ax in axes:
            ax.set_facecolor(theme["card"])
            ax.set_axisbelow(True)
            ax.grid(True, color=theme["grid"], linewidth=0.8, linestyle="-")
            ax.tick_params(colors=theme["muted"], labelsize=9, length=3)
            ax.spines[:].set_color(theme["line"])
            ax.spines[["top", "right"]].set_visible(False)
        return axes

    def _plot(self, axes):
        """Draw each view in its axes. Returns the scatters."""
        area = self._marker_area
        if area is None:
            area = 24 if len(axes) == 1 else 14
        scatters = []
        for ax, (x, y) in zip(axes, self._data.views):
            scatters.append(ax.scatter(self._data.table.values(x), self._data.table.values(y),
                                       s=area, linewidths=0))
            ax.set_xlabel(self._data.table.name(x), fontsize=9.5, labelpad=7)
            ax.set_ylabel(self._data.table.name(y), fontsize=9.5, labelpad=7)
        return scatters

    def _attach_panels(self, scatters, keep_look):
        """Make these scatters editable."""
        self._scatters = scatters
        self._axes = [sc.axes for sc in scatters]
        self._legend_ax = max(self._axes, key=lambda ax: ax.get_position().x1)
        self._has_x = False   # whether noise is drawn as "x" now
        self._lines = []   # one LineCollection per scatter while lines are shown

        # Markers such as "x" have no face, so their colour lives in the edge.
        self._unfilled = []
        for sc in scatters:
            sc.update_scalarmappable()
            faces, edges = sc.get_facecolor(), sc.get_edgecolor()
            unfilled = len(faces) == 0 or not np.any(faces[:, 3])
            self._unfilled.append(unfilled)
            if keep_look and not self._colors:
                self._colors = _colors_by_label(edges if unfilled else faces, self._data.labels)
            if sc.colorbar is not None:
                sc.colorbar.remove()
            sc.set_array(None)

        if self._own_figure:
            self._lay_out(right=0.98)

        self._rings = []
        self._ring_sizes = []
        self._lassos = []
        ink = self._theme["ink"]
        for sc, ax in zip(scatters, self._axes):
            sizes = (np.sqrt(sc.get_sizes()) + 4) ** 2
            self._ring_sizes.append(sizes)
            ring = ax.scatter([], [], s=sizes[:1], facecolors="none", edgecolors=ink,
                              linewidths=1.2, zorder=sc.get_zorder() + 1)
            ring.set_offset_transform(sc.get_offset_transform())
            self._rings.append(ring)
            self._lassos.append(LassoSelector(
                ax, lambda verts, sc=sc: self._on_lasso(sc, verts), button=1,
                props={"color": ink, "linewidth": 1, "linestyle": "--"}))

        self._undo_buttons = {}
        self._home_buttons = {}
        self._remove_buttons = []
        self._view_cids = []
        for ax in dict.fromkeys(self._axes):
            above = ax.transAxes + ScaledTranslation(0, 0.08, ax.figure.dpi_scale_trans)
            # Four graphs side by side leave no room for the long names
            is_narrow = self._own_figure and _grid_for(len(self._axes))[0][1] > 3
            self._undo_buttons[ax] = self._text(
                ax, 1, 1, "Undo" if is_narrow else "Undo zoom", transform=above, ha="right",
                va="bottom", fontsize=8, zorder=10, bbox=self._box())
            beside = -_extent(self._undo_buttons[ax]).width / ax.figure.dpi - 0.18
            self._undo_buttons[ax].set_visible(False)   # only now: hidden text has no width
            self._home_buttons[ax] = self._text(
                ax, 1, 1, "Reset" if is_narrow else "Reset zoom", transform=above
                + ScaledTranslation(beside, 0, ax.figure.dpi_scale_trans),
                ha="right", va="bottom", fontsize=8, visible=False, zorder=10, bbox=self._box())
            self._view_cids += [(ax, ax.callbacks.connect(name, self._on_view_change))
                                for name in ("xlim_changed", "ylim_changed")]
            if self._own_figure:
                for label in (ax.xaxis.label, ax.yaxis.label):
                    label.set(color=self._theme["ink"], family=self._font)
                    label.set_bbox(self._box())
                if len(self._axes) > 1:
                    self._remove_buttons.append(self._text(
                        ax, 0, 1, "Remove", transform=above, ha="left", va="bottom",
                        fontsize=8, zorder=10, color=self._theme["muted"], bbox=self._box()))

    def _detach_panels(self):
        """Undo `_attach_panels`, leaving the axes and scatters."""
        for lasso in self._lassos:
            lasso.set_active(False)
            lasso.disconnect_events()
        for ax, cid in self._view_cids:
            ax.callbacks.disconnect(cid)
        for artist in (self._rings + self._remove_buttons + list(self._home_buttons.values())
                       + list(self._undo_buttons.values())):
            artist.remove()
        if self._own_figure:
            for ax in self._axes:
                ax.xaxis.label.set_bbox(None)
                ax.yaxis.label.set_bbox(None)

    def _show_views(self, views, same=None):
        """Rebuild our figure's panels for other views.

        `same` gives, for each new panel, the old panel it continues or None.
        Those keep their zoom.
        """
        now = self._data.views
        if same is None:
            same = [now.index(view) if view in now else None for view in views]
        self._zoom_only = same.index(self._zoom_only) if self._zoom_only in same else None
        zooms = self._zooms()
        self._rebuild(len(now), views, [None if old is None else zooms[old] for old in same])
        self._say_selection()
        self._refresh()

    def _zooms(self):
        """For each panel: its limits, those before any zooming, and the steps in between."""
        self._note_views()
        return [(_limits(ax), self._homes[ax], self._steps[ax]) for ax in self._axes]

    def _rebuild(self, old_count, views, zooms):
        """Replace all panels. `zooms` is as from `_zooms`, or None for a new panel."""
        fig = self._figures[0]
        self._detach_panels()
        self._remove_legend()
        for ax in self._axes:
            ax.remove()

        self._data.views = views
        self._page = PAGE
        self._homes = None
        self._attach_panels(self._plot(self._make_axes(fig)), keep_look=False)
        self._note_homes()
        for ax, zoom in zip(self._axes, zooms):
            if zoom is not None:
                (x, y), self._homes[ax], self._steps[ax] = zoom
                ax.set_xlim(x)
                ax.set_ylim(y)
                self._seen[ax] = _limits(ax)
                self._undo_buttons[ax].set_visible(bool(self._steps[ax]))
        # Resize the window with the number of panels, unless it was resized by hand.
        # This can call _on_resize at once, so the new panels must be in place.
        old_size, new_size = _grid_for(old_count)[1], _grid_for(len(views))[1]
        if old_size != new_size and np.allclose(fig.get_size_inches(), old_size, atol=0.1):
            fig.set_size_inches(new_size)
            self._lay_out(right=0.98)
        if fig.canvas.toolbar is not None:
            fig.canvas.toolbar.update()   # its history is about the old panels
        fig.sca(self._axes[0])

    # -------------------------------------------------------------- buttons

    def _button_rows(self):
        """The buttons to show: rows of (name, text, state).

        The state is "" or "off" if there is nothing to do now, "on" or "edit" if it is
        switched on, or "note" for a text that is not a button.
        """
        data = self._data
        rows = []
        if len(self._datasets) > 1:
            rows.append([("dataset", f"{data.name}  \u25be", "")])
        some = data.selected.any()
        editing = [("view", "View", "" if self._editing else "on"),
                   ("edit", "Edit", "edit" if self._editing else "")]
        if self._editing:
            how = {None: "replace", "shift": "add", "ctrl": "remove"}[self._select_how]
            editing += [("new", "New cluster", "" if some else "off"),
                        ("noise", "Noise", "" if some else "off"),
                        ("undo", "Undo", "" if data.undo else "off"),
                        ("redo", "Redo", "" if data.redo else "off"),
                        ("how", f"Select: {how}  \u25be", "on" if self._select_how else "")]
        else:
            editing.append(("note", "Labels are locked", "note"))
        rows.append(editing)
        look = []
        if data.choices:
            shown = "cluster" if data.value is None else _shorten(data.value[0], 14)
            look.append(("colour", f"Colour: {shown}  \u25be", ""))
        if data.value is not None:
            look.append(("scale", f"Scale: {_shorten(_scale_name(self._scale), 18)}  \u25be", ""))
        look.append(("lines", "Lines", "on" if self._lines_on else ""))
        look.append(("zoom", "Zoom to selected", "" if some or self._typed else "off"))
        if len(self._home_buttons) > 1:
            which = "all graphs" if self._zoom_only is None else f"graph {self._zoom_only + 1}"
            look.append(("zooms", f"Zooms: {which}  \u25be", ""))
        zoomed = any(button.get_visible() for button in self._home_buttons.values())
        look.append(("out", "Zoom out", "" if zoomed else "off"))
        if self._figures[0].canvas.toolbar is not None:
            look += [("pan", "Pan", "on" if self._tool == "pan" else ""),
                     ("box", "Box zoom", "on" if self._tool == "box" else "")]
        look.append(("clear", "Clear", "" if some or self._typed else "off"))
        if data.scorers:
            count = f"{len(self._shown_scorers())}/{len(data.scorers)}"
            look.append(("metrics", f"Metrics {count}  \u25be", ""))
        if self._own_figure:
            look.append(("add", "Add graph", ""))
        return rows + [look]

    def _press_button(self, name):
        """Do what a button says."""
        data = self._data
        if name == "dataset":
            names = self.datasets
            self._open_menu(self._buttons[name], "below", [str(key) for key in names],
                            names.index(data.name),
                            lambda index: self.show_dataset(names[index]))
        elif name in ("view", "edit"):
            self.mode = name
        elif name == "new":
            self.assign_new()
        elif name == "noise":
            self.assign(NOISE)
        elif name == "undo":
            self.undo()
        elif name == "redo":
            self.redo()
        elif name == "how":
            options = [None, "shift", "ctrl"]
            self._open_menu(self._buttons[name], "below",
                            ["Replace the selection", "Add to the selection",
                             "Remove from the selection"],
                            options.index(self._select_how), self._set_select_how)
        elif name == "colour":
            now = next((i for i, choice in enumerate(data.choices) if choice is data.value), -1)
            self._open_menu(self._buttons[name], "below",
                            ["Cluster"] + [choice[0] for choice in data.choices], now + 1,
                            lambda index: self._color_with(
                                data.choices[index - 1] if index else None))
        elif name == "scale":
            self._open_scale_menu()
        elif name == "lines":
            self._toggle_lines()
        elif name == "zoom":
            self._hovered = None
            self._zoom_to_cluster()
        elif name == "zooms":
            labels = [f"Graph {i + 1}:  {ax.get_xlabel()}, {ax.get_ylabel()}"
                      for i, ax in enumerate(self._home_buttons)]
            self._open_menu(self._buttons[name], "below", ["All graphs"] + labels,
                            0 if self._zoom_only is None else self._zoom_only + 1,
                            self._set_zoom_only)
        elif name == "out":
            self.zoom_to()
        elif name in TOOLS:
            self._set_tool(None if name == self._tool else name)
        elif name == "clear":
            self._set_selection(np.zeros_like(data.selected))
        elif name == "metrics":
            self._open_metrics_menu()
        elif name == "add":
            self._add_panel()
        elif name == "save":
            self._ask_save_name()
        elif name == "help":
            self._show_help()

    def _set_select_how(self, index):
        self._select_how = [None, "shift", "ctrl"][index]
        self._say(["Dragging now replaces the selection.", "Dragging now adds to the selection.",
                   "Dragging now removes from the selection."][index])

    def _set_zoom_only(self, index):
        self._zoom_only = index - 1 if index else None
        self._say("Zooming to a cluster now moves " +
                  (f"only graph {index}." if index else "all graphs."))

    def _find_scale(self, name):
        """The colormap with this name, where "_r" at the end means reversed."""
        if name in self._own_scales:
            return self._own_scales[name]
        if name.endswith("_r") and name[:-2] in self._own_scales:
            return self._own_scales[name[:-2]].reversed()
        return plt.get_cmap(name)

    def _open_scale_menu(self):
        """List the caller's colour scales, some common ones, and all of matplotlib's."""
        others = sorted((name for name in matplotlib.colormaps if not name.endswith("_r")),
                        key=str.lower)
        names = list(dict.fromkeys([*self._own_scales, *SCALES, *others]))

        def pick(index):
            if index:
                self._scale = names[index - 1]
            else:
                self._scale = (self._scale[:-2] if self._scale.endswith("_r")
                               else self._scale + "_r")
            self._say(f"Colour scale: {_scale_name(self._scale)}.")
            self._refresh()

        self._open_menu(self._buttons["scale"], "below",
                        ["Reverse"] + [_scale_name(name) for name in names],
                        names.index(self._scale) + 1 if self._scale in names else None, pick,
                        scales=[self._find_scale(name) for name in [
                            self._scale[:-2] if self._scale.endswith("_r") else self._scale + "_r",
                            *names]])

    def _open_metrics_menu(self):
        names = [scorer.name for scorer in self._data.scorers]

        def pick(index):
            if index < 2:
                self.shown_metrics = names if index == 0 else []
            else:
                shown = set(self.shown_metrics) ^ {names[index - 2]}
                self.shown_metrics = [name for name in names if name in shown]
            self._menu["checked"] = checked()
            self._draw_menu()

        def checked():
            return {i + 2 for i, name in enumerate(names) if name in self.shown_metrics}

        self._open_menu(self._buttons["metrics"], "below", ["Show all", "Hide all"] + names,
                        None, pick, checked=checked())
        self._say("Click metrics to show or hide them. Hidden ones are not calculated.   "
                  "Esc: close")

    def _arrange(self):
        """Place the buttons and scores, and make room for them above the panels."""
        if not self._connected:
            return
        fig = self._figures[0]
        width, height = fig.get_size_inches()
        rows = self._button_rows()
        self._drawn_rows = (rows, width, height)
        wanted = {name for row in rows for name, *_ in row} | {"save", "help"}
        for name in set(self._buttons) - wanted:
            self._buttons.pop(name).remove()

        padding, gap = 0.05, 0.08   # inches, inside and between the buttons
        left = self._left_margin()
        y = 0.12
        right_edge = width - MARGIN
        fixed = right_edge
        for name, text in (("help", "Help"), ("save", "Save")):
            size = self._put_button(name, text, "") + 2 * padding
            fixed -= size
            self._move_button(name, fixed + padding, y)
            fixed -= gap
        for i, row in enumerate(rows):
            x, limit = left, right_edge if i else fixed
            for name, text, state in row:
                size = self._put_button(name, text, state) + 2 * padding
                if x + size > limit and x > left:
                    x, y, limit = left, y + ROW, right_edge
                if x + size > limit:   # a long name: keep its start and end
                    for length in range(len(text), 9, -1):
                        size = self._put_button(name, _shorten_middle(text, length),
                                                state) + 2 * padding
                        if x + size <= limit:
                            break
                self._move_button(name, x + padding, y)
                x += size + (0.02 if name == "view" else gap)
            y += ROW
        self._strip.set_bounds(0, 1 - y / height, 1, y / height)
        before, self._top = self._top, y + self._place_scores(y)

        if self._own_figure:
            self._lay_out(fig.subplotpars.right)
        else:
            room = min((self._top + 0.45) / height, 0.6)   # with the caller's titles
            engine = fig.get_layout_engine()
            if engine is None:
                fig.subplots_adjust(top=min(self._user_top, 1 - room))
            elif isinstance(engine, ConstrainedLayoutEngine):
                low = 0.3 / height
                engine.set(rect=(0, low, 1, 1 - self._top / height - low))
            elif isinstance(engine, TightLayoutEngine):
                engine.set(rect=(0, 0.3 / height, 1, 1 - self._top / height))
        if self._top != before and self._legend is not None:
            self._page = PAGE
            self._draw_legend()

    def _left_margin(self):
        """Inches to leave free at the left. Jupyter's toolbar floats over that edge."""
        canvas = self._figures[0].canvas
        has_floating_bar = getattr(canvas, "toolbar_position", None) == "left"
        return MARGIN + (40 / self._figures[0].dpi if has_floating_bar else 0)

    def _put_button(self, name, text, state):
        """Create or change a button. Returns the width of its text in inches."""
        fig, theme = self._figures[0], self._theme
        if name not in self._buttons:
            self._buttons[name] = self._text(fig, 0, 0, text, va="baseline", bbox=self._box())
        button = self._buttons[name]
        face, edge, ink = {
            "": (theme["card"], theme["line"], theme["ink"]),
            "off": (theme["card"], theme["grid"], theme["faint"]),
            "on": (theme["on"], theme["on"], theme["on ink"]),
            "edit": (theme["edit"], theme["edit"], theme["edit ink"]),
            "note": ("none", "none", theme["muted"])}[state]
        button.set(text=text, color=ink)
        button.get_bbox_patch().set(facecolor=face, edgecolor=edge)
        return _extent(button).width / fig.dpi

    def _move_button(self, name, x, y):
        """Put a button's text at a position in inches from the top left."""
        width, height = self._figures[0].get_size_inches()
        self._buttons[name].set_position((x / width, 1 - (y + 0.17) / height))

    def _add_panel(self):
        if len(self._data.views) >= MAX_PANELS:
            self._say(f"{MAX_PANELS} panels is the most that fit.")
            return
        shown = {frozenset(view) for view in self._data.views}
        count = self._data.table.n_columns
        new = next(((x, y) for x in range(count) for y in range(x + 1, count)
                    if frozenset((x, y)) not in shown), (0, 1))
        self._show_views(self._data.views + [new], [*range(len(self._data.views)), None])

    def _remove_panel(self, index):
        keep = [i for i in range(len(self._data.views)) if i != index]
        self._show_views([self._data.views[i] for i in keep], keep)

    def _click_panel_button(self, event):
        """Act on a click on one of our buttons. Returns whether there was one."""
        def hit(artist):
            return (artist.get_visible() and artist.figure.canvas is event.canvas
                    and _extent(artist).padded(5).contains(event.x, event.y))

        for ax, button in self._home_buttons.items():
            if hit(button):
                self._go_home(ax)
                return True
        for ax, button in self._undo_buttons.items():
            if hit(button):
                self._undo_zoom(ax)
                return True
        for name, button in self._buttons.items():
            if name != "note" and hit(button):
                self._press_button(name)
                return True
        if self._search_box is not None and hit(self._search_box):
            if not self._typed:
                self._say("Type the number of the cluster to find, then press Enter.")
            return True
        if not self._own_figure:
            return False
        for index, button in enumerate(self._remove_buttons):
            if hit(button):
                self._remove_panel(index)
                return True
        for index, ax in enumerate(self._axes):
            for side, label in enumerate((ax.xaxis.label, ax.yaxis.label)):
                if hit(label):
                    self._open_column_menu(index, side)
                    return True
        return False

    def _open_column_menu(self, panel, side):
        """Let the user pick the column for one axis: side 0 is x, 1 is y."""
        table = self._data.table
        columns = table.plottable
        current = self._data.views[panel][side]

        def pick(index):
            if columns[index] != current:
                view = list(self._data.views[panel])
                view[side] = columns[index]
                views = list(self._data.views)
                views[panel] = tuple(view)
                self._show_views(views, [None if i == panel else i for i in range(len(views))])

        ax = self._axes[panel]
        self._open_menu((ax.xaxis.label, ax.yaxis.label)[side], ("above", "right")[side],
                        [table.name(i) for i in columns],
                        columns.index(current) if current in columns else None, pick)

    # ------------------------------------------------------------------ menu

    def _open_menu(self, anchor, place, names, current, pick, checked=None, scales=None):
        """List names beside an artist, and call pick(index) for the chosen one.

        With `checked`, a set of indexes, the names have check marks and the menu stays
        open so that several can be picked. With `scales`, a colormap for each name, it
        shows their colours.
        """
        self._stop_lassos()
        self._menu = {"anchor": anchor, "place": place, "names": names, "current": current,
                      "pick": pick, "checked": checked, "scales": scales, "typed": "", "top": 0,
                      "ax": None, "rows": []}
        self._say("Click a name, or type to filter the list.   Esc: cancel")
        self._draw_menu()

    def _add_card(self, corner, size):
        """Empty axes on top of everything. All in inches; y runs down from the top."""
        fig = self._figures[0]
        page = fig.get_size_inches()
        ax = fig.add_axes([*(corner / page), *(size / page)], zorder=100, in_layout=False,
                          xticks=[], yticks=[], xlim=(0, size[0]), ylim=(size[1], 0),
                          facecolor=self._theme["card"])
        ax.spines[:].set_color(self._theme["faint"])
        ax.spines[:].set_linewidth(1)
        ax.set_navigate(False)
        fig.sca(self._axes[0])
        return ax

    def _stop_lassos(self):
        """Until the mouse button is released with nothing open on top of the panels.

        This also keeps the toolbar's tools from acting on a panel under a menu.
        """
        for lasso in self._lassos:
            lasso.set_active(False)
            lasso.ax.set_navigate(False)

    def _show_help(self):
        self._close_menu()
        self._close_save_box()
        self._stop_lassos()
        fig = self._figures[0]
        page = fig.get_size_inches()
        row = min(0.27, (page[1] - 0.3) / (len(HELP_CARD) + 2.2))
        size = np.minimum([6.6, row * (len(HELP_CARD) + 2.2)], page - 0.2)
        ax = self._help = self._add_card((page - size) / 2, size)
        self._text(ax, 0.2, row * 0.9, "Mouse and keys", fontsize=11, fontweight="bold",
                   va="center")
        self._text(ax, size[0] - 0.2, row * 0.9, "Click anywhere to close", fontsize=8,
                   va="center", ha="right", color=self._theme["muted"])
        for i, (what, does) in enumerate(HELP_CARD):
            y = row * (i + 2.1)
            self._text(ax, 0.2, y, what, fontsize=8.5, va="center", fontweight="bold")
            self._text(ax, 2.6, y, does, fontsize=8.5, va="center")
        print(HELP)
        self._say("The full list of controls was printed to the console.")

    def _close_help(self):
        if self._help is not None:
            self._help.remove()
            self._help = None
            self._say_selection()

    def _close_menu(self, let_go=True):
        """Remove the menu. With let_go=False, selecting resumes on mouse release."""
        if self._menu is None:
            return
        self._menu["ax"].remove()
        self._menu = None
        if let_go:
            self._on_release()
        self._say_selection()

    def _menu_matches(self):
        typed = self._menu["typed"].lower()
        names = [name.lower() for name in self._menu["names"]]
        found = [i for i, name in enumerate(names) if typed in name]
        return sorted(found, key=lambda i: not names[i].startswith(typed))

    def _draw_menu(self):
        menu, fig = self._menu, self._figures[0]
        if menu["ax"] is not None:
            menu["ax"].remove()
        found = self._menu_matches()
        width, height = fig.get_size_inches()
        row = 0.23   # inches
        n_rows = min(len(menu["names"]), MENU_ROWS, max(1, int(height / row) - 4))
        menu["top"] = top = min(max(menu["top"], 0), max(0, len(found) - n_rows))
        listed = found[top:top + n_rows]
        title = f"Filter: {menu['typed']}" if menu["typed"] else "Type to filter"
        if len(found) > n_rows:
            title += f"  ({top + 1}-{top + len(listed)} of {len(found)}, scroll)"
        elif not found:
            title += "  (none)"

        if menu["place"] == "below":   # dataset names: as long as the window allows
            fits = max(10, int((width - 0.6) / 0.078))
            names = [_shorten_middle(name, fits) for name in menu["names"]]
        else:
            names = [_shorten(name, 40) for name in menu["names"]]
        characters = max(len(title), 34 if len(names) > n_rows else 0, *map(len, names))
        swatch = 1.1 if menu["scales"] else 0   # inches
        size = np.array([min(0.45 + 0.078 * characters + swatch, width), row * (n_rows + 1) + 0.1])
        box = _extent(menu["anchor"])
        if menu["place"] == "right":
            corner = np.array([box.x1 + 6, (box.y0 + box.y1) / 2]) / fig.dpi - [0, size[1] / 2]
        elif menu["place"] == "above":
            corner = np.array([box.x0, box.y1 + 6]) / fig.dpi
        else:
            corner = np.array([box.x0, box.y0 - 6]) / fig.dpi - [0, size[1]]
        corner = np.clip(corner, 0.05, np.maximum(0.05, [width, height] - size - 0.05))
        ax = self._add_card(corner, size)
        self._text(ax, 0.1, 0.05 + row / 2, title, fontsize=8, va="center",
                   color=self._theme["muted"])
        for i, index in enumerate(listed):
            y = 0.05 + row * (i + 1.5)
            is_on = index == menu["current"] or index in (menu["checked"] or ())
            if is_on:
                self._text(ax, 0.1, y, "\u2713", va="center", color=self._theme["on"])
            self._text(ax, 0.3, y, names[index], va="center",
                       fontweight="bold" if index == menu["current"] else "normal")
            if menu["scales"]:
                ax.imshow(np.linspace(0, 1, 128)[None], cmap=menu["scales"][index], vmin=0, vmax=1,
                          aspect="auto", extent=(size[0] - 0.1 - swatch, size[0] - 0.1,
                                                 y + 0.07, y - 0.07))
        ax.set(xlim=(0, size[0]), ylim=(size[1], 0))   # imshow changes them
        menu.update(ax=ax, rows=listed, first=0.05 + row, row=row)
        self._draw()

    def _pick(self, index):
        pick = self._menu["pick"]
        if self._menu["checked"] is None:
            self._close_menu(let_go=False)
        pick(index)

    def _press_menu(self, event):
        ax = self._menu["ax"]
        if not ax.bbox.contains(event.x, event.y):
            self._close_menu(let_go=False)
            return
        y = ax.transData.inverted().transform((event.x, event.y))[1]
        index = int(np.floor((y - self._menu["first"]) / self._menu["row"]))
        if 0 <= index < len(self._menu["rows"]):
            self._pick(self._menu["rows"][index])

    def _type_in_menu(self, key):
        menu = self._menu
        if key == "escape":
            self._close_menu()
        elif key in ("enter", "return"):
            if menu["rows"]:
                self._pick(menu["rows"][0])
                self._on_release()
        elif key in ("up", "down"):
            menu["top"] += 1 if key == "down" else -1
            self._draw_menu()
        elif key == "backspace" or len(key) == 1 or key == "space":
            typed = menu["typed"]
            menu["typed"] = (typed[:-1] if key == "backspace"
                             else typed + (" " if key == "space" else key))
            menu["top"] = 0
            self._draw_menu()

    # --------------------------------------------------------------- events

    def _on_press(self, event):
        self._legend_clicked = False
        self._show_hover(event.canvas, None)
        self._is_dragging = True
        self._note_views()
        if event.button != 1:
            return
        if self._help is not None:
            self._close_help()
            return
        if self._save_as is not None:
            self._press_save_box(event)
            return
        if self._menu is not None:
            self._press_menu(event)
            return
        if self._click_panel_button(event):
            return
        if event.canvas.widgetlock.locked() and self._panel_at(event) is not None:
            return   # the toolbar's pan or zoom is on
        self._modifiers = _modifiers(event)
        if not self._modifiers & {"shift", "ctrl"} and self._select_how:
            self._modifiers.add(self._select_how)
        if event.canvas is not self._legend_ax.figure.canvas:
            return
        for target, handle, text in self._legend_rows:
            box = Bbox.union([_extent(handle), _extent(text)])
            if box.padded(3).contains(event.x, event.y):
                self._legend_clicked = True
                self._on_legend(target)
                return

    def _on_release(self, event=None):
        if event is not None:
            self._is_dragging = False
            if self._note_views():
                self._draw()
        if self._menu is None and self._save_as is None and self._help is None:
            for lasso in self._lassos:
                lasso.set_active(True)
                lasso.ax.set_navigate(True)

    def _on_scroll(self, event):
        if self._help is not None or self._save_as is not None:
            return
        if self._menu is not None:
            if self._menu["ax"].bbox.contains(event.x, event.y):
                self._menu["top"] += -2 if event.step > 0 else 2
                self._draw_menu()
            return
        ax = self._panel_at(event)
        # matplotlib 3.11 and newer zoom by themselves while one of these keys is held
        built_in = getattr(event.canvas.manager, "scroll_handler_id", None) is not None
        if ax is not None and built_in and event.key in ("control", "x", "y"):
            self._note_views(scrolled=ax)
            return
        self._on_motion(event)
        if ax is not None:
            self._zoom(ax, event)
        elif event.canvas is self._legend_ax.figure.canvas:
            if _extent(self._legend).padded(5).contains(event.x, event.y):
                self._scroll(-3 if event.step > 0 else 3)

    def _on_motion(self, event):
        # The first mouse movement comes before any zooming, and after the
        # caller has finished setting up the plot.
        self._note_homes()
        self._note_tool()
        if not self._is_dragging and self._note_views():   # by the toolbar's own buttons
            self._draw()
        ax = self._panel_at(event)
        self._point_hand(event)
        busy = (self._menu is not None or self._help is not None or self._save_as is not None
                or event.canvas.widgetlock.locked()
                or any(lasso.verts is not None for lasso in self._lassos))
        row = None
        if ax is not None and not busy:
            for sc in self._scatters:
                if sc.axes is ax and row is None:
                    row = self._nearest(sc, event.x, event.y)
        self._show_hover(event.canvas, row, event.x, event.y)

    def _point_hand(self, event):
        """Show a hand over the buttons and the legend."""
        artists = [button for name, button in self._buttons.items() if name != "note"]
        artists += [text for _, _, text in self._legend_rows] + self._remove_buttons
        artists += [button for button in (*self._home_buttons.values(),
                                          *self._undo_buttons.values()) if button.get_visible()]
        cursor = Cursors.POINTER
        if any(artist.figure.canvas is event.canvas
               and _extent(artist).padded(5).contains(event.x, event.y)
               for artist in artists):
            cursor = Cursors.HAND
        if cursor != self._cursor:
            self._cursor = cursor
            if self._tool is None or self._panel_at(event) is None:   # else the tool sets it
                event.canvas.set_cursor(cursor)

    def _on_leave(self, event):
        self._show_hover(event.canvas, None)

    def _on_draw(self, event):
        canvas = event.canvas
        if canvas.is_saving():
            # The figure was drawn for a picture file, maybe at another size. Draw it for the
            # window again, or what we stored and measured would not fit the window.
            for canvas in {canvas for canvas, _ in self._cids}:
                if canvas.figure is event.canvas.figure:
                    self._backgrounds.pop(canvas, None)
                    self._hovered = None
                    if type(canvas).draw_idle is not FigureCanvasBase.draw_idle:
                        canvas.draw_idle()
            return
        self._hovered = None
        if hasattr(canvas, "copy_from_bbox"):
            self._backgrounds[canvas] = canvas.copy_from_bbox(canvas.figure.bbox)

    def _on_resize(self, event):
        if event.canvas is self._legend_ax.figure.canvas:
            self._close_menu()
            self._close_help()
            self._page = PAGE
            if self._own_figure:
                self._lay_out(right=0.98)
            self._arrange()
            self._draw_legend()

    def _on_legend(self, target):
        if target in (UP, DOWN):
            self._scroll(-self._page if target == UP else self._page)
        elif self._editing and self._data.selected.any():
            self.assign_new() if target == NEW else self.assign(target)
        elif target == NEW:
            self._say("Select some points first.")
        else:
            self._set_selection(self._data.labels == target)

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
            hit = self._data.selected | hit
        elif "ctrl" in self._modifiers:
            hit = self._data.selected & ~hit
        self._set_selection(hit)

    def _on_shortcut(self, event):
        if self._menu is not None or self._save_as is not None or self._help is not None \
                or event.key == "s":
            return
        if event.key in ("l", "L"):   # matplotlib's log scales; k still does the x axis
            return
        if event.key == "backspace" and self._typed or event.key == "c" and self._data.choices:
            return
        ax = self._panel_at(event)
        if ax is not None and event.key in matplotlib.rcParams["keymap.home"]:
            self._go_home(ax)
        else:
            key_press_handler(event)
            self._note_tool()

    def _on_key(self, event):
        key = event.key or ""
        if self._help is not None:
            self._close_help()
            self._on_release()
        elif self._menu is not None:
            self._type_in_menu(key)
        elif self._save_as is not None:
            self._type_save_name(key)
        elif key == "s":
            self._ask_save_name()
        elif key in ("enter", "return"):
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
            if self._tool is not None:
                self._set_tool(None)
            elif self._typed:
                self._search("")
                self._say_selection()
            else:
                self._set_selection(np.zeros_like(self._data.selected))
        elif key == "e":
            self.mode = "view" if self._editing else "edit"
        elif key in ("n", "x", "u", "U", "ctrl+z", "cmd+z", "ctrl+y", "cmd+y") \
                and not self._editing:
            self._say("Labels cannot change in viewer mode. Click Edit or press e first.")
        elif key == "n":
            self.assign_new()
        elif key == "x":
            self.assign(NOISE)
        elif key == "l":
            self._toggle_lines()
        elif key == "b":
            panels = list(self._undo_buttons)
            ax = panels[0] if len(panels) == 1 else self._panel_at(event)
            if ax is None:
                self._say("Point at a graph, then press b to undo its last zoom.")
            else:
                self._undo_zoom(ax)
        elif key in ("d", "D"):
            self._next_dataset(1 if key == "d" else -1)
        elif key == "Z":
            self.zoom_to()
        elif key == "z":
            self._zoom_to_cluster()
        elif key in ("c", "C"):
            self._next_color(1 if key == "c" else -1)
        elif key in ("u", "ctrl+z", "cmd+z"):
            self.undo()
        elif key in ("U", "ctrl+y", "cmd+y"):
            self.redo()
        elif key == "?":
            self._show_help()

    def _ask_save_name(self):
        """Open a box to type the name of the edited version."""
        self._close_menu()
        self._stop_lassos()
        self._save_as = ""
        self._draw_save_box()
        self._say("Type a name for your version, or leave it out.")

    def _draw_save_box(self):
        if self._save_box is not None:
            self._save_box.remove()
        name = f"{self._data.data_name}-{_edited_name(self._data, self._save_as)}"
        page = self._figures[0].get_size_inches()
        anchor = _extent(self._buttons["save"])
        size = np.array([min(max(4, 0.6 + 0.085 * (len(name) + 1)), page[0] - 0.2), 1.35])
        corner = np.array([page[0] - 0.1 - size[0],
                           (anchor.y0 - 8) / self._figures[0].dpi - size[1]])
        ax = self._save_box = self._add_card(np.maximum(corner, 0.05), size)
        self._text(ax, 0.2, 0.22, "Save the labels as", fontweight="bold", va="center")
        self._text(ax, size[0] - 0.2, 0.22, "type to add a name", fontsize=8, va="center",
                   ha="right", color=self._theme["muted"])
        ax.add_patch(Rectangle((0.15, 0.4), size[0] - 0.3, 0.34, facecolor=self._theme["page"],
                               edgecolor=self._theme["line"], linewidth=0.8))
        fits = max(10, int((size[0] - 0.5) / 0.08))
        self._save_name = self._text(ax, 0.25, 0.57, _shorten_middle(name + "_", fits),
                                     va="center")
        on = self._theme["on"]
        self._save_buttons = [
            self._text(ax, 0.25, 1.05, "Save", va="center", color=self._theme["on ink"],
                       bbox=self._box(facecolor=on, edgecolor=on)),
            self._text(ax, 0.85, 1.05, "Cancel", va="center", bbox=self._box())]
        self._draw()

    def _close_save_box(self):
        self._save_as = None
        if self._save_box is not None:
            self._save_box.remove()
            self._save_box = None

    def _press_save_box(self, event):
        save, cancel = [_extent(button).padded(5).contains(event.x, event.y)
                        for button in self._save_buttons]
        if save:
            self._save_typed_name()
        elif cancel or not self._save_box.bbox.contains(event.x, event.y):
            self._close_save_box()
            self._say_selection()

    def _type_save_name(self, key):
        if key == "escape":
            self._close_save_box()
            self._on_release()
            self._say_selection()
        elif key in ("enter", "return"):
            self._save_typed_name()
            self._on_release()
        else:
            if key == "backspace":
                self._save_as = self._save_as[:-1]
            elif len(key) == 1 or key == "space":
                self._save_as += " " if key == "space" else key
            self._draw_save_box()

    def _save_typed_name(self):
        name = self._save_as.strip()
        self._close_save_box()
        try:
            path = self.save(name.removesuffix(".csv"))
        except (OSError, ValueError) as error:
            self._say(f"Could not save: {_shorten(str(error), 100)}")
            return
        if self._store is not None:
            self._say(f"Saved as {_shorten_middle(self._data.name, 80)} in the workspace.")
            return
        print(f"Saved {path.resolve()}")
        folder = path.resolve().parent
        self._say(f"Saved as {_shorten_middle(path.name, 80)} in the folder "
                  f"{_shorten(folder.name or str(folder), 30)}.")

    def _on_number(self, label):
        if self._editing and self._data.selected.any():
            self.assign(label)
        elif np.any(self._data.labels == label):
            rows = self._data.labels == label
            self._set_selection(rows)
            if not self._editing:
                self._zoom_to_rows(rows)
                self._say(f"Zoomed to {_points(rows.sum())} in cluster {label}.   "
                          "Z: zoom out   Esc: remove the highlight")
        else:
            self._say(f"There is no cluster {label}.")

    def _toggle_lines(self):
        self.lines = not self._lines_on
        self._say("Lines join each cluster's points in order of x. Highlight a cluster to make "
                  "its line stand out.   l: hide" if self._lines_on else "Lines hidden.")

    def _next_dataset(self, step):
        names = self.datasets
        if len(names) == 1:
            self._say("There is only one dataset.")
        else:
            self.show_dataset(names[(names.index(self._data.name) + step) % len(names)])

    # --------------------------------------------------------------- metric

    def _note_metrics(self, data):
        """Show a dataset's metrics if there are few, or else only the first ones."""
        shown = 0
        for scorer in data.scorers:
            shown += self._metrics_on.setdefault(scorer.name, shown < FIRST_METRICS)

    def _shown_scorers(self):
        return [scorer for scorer in self._data.scorers if self._metrics_on[scorer.name]]

    def _rescore(self):
        """The labels changed: all scores are out of date."""
        for scorer in self._data.scorers:
            scorer.forget() if not self._metrics_on[scorer.name] else scorer.submit(
                self._data.labels.copy(), self._data.original.copy())
        self._watch_scores()

    def _score(self):
        """Calculate the scores on show that are missing."""
        for scorer in self._shown_scorers():
            if scorer.is_missing:
                scorer.submit(self._data.labels.copy(), self._data.original.copy())
        self._watch_scores()

    def _watch_scores(self):
        self._show_scores()
        if self._connected and any(scorer.busy for scorer in self._data.scorers):
            self._score_timer.start()

    def _check_score(self):
        """Called by a timer while the metrics run in their threads."""
        scorers = self._data.scorers
        if any([scorer.collect() for scorer in scorers]):
            self._show_scores()
        if not any(scorer.busy for scorer in scorers):
            self._score_timer.stop()
        return True   # keep this callback on the timer

    def _on_close(self, event):
        self._score_timer.stop()
        self._keep_unsaved()

    def _show_scores(self):
        if self._connected and self._score_table() != self._drawn_scores:
            self._arrange()
            self._draw()

    def _score_table(self):
        return [(_shorten(scorer.name, 30), *scorer.message())
                for scorer in self._shown_scorers()]

    def _place_scores(self, y):
        """Write the scores in rows from y down, in inches. Returns their height."""
        for text in self._score_texts:
            text.remove()
        self._score_texts = []
        self._drawn_scores = table = self._score_table()
        if not table:
            return 0
        fig = self._figures[0]
        width, height = fig.get_size_inches()
        muted = self._theme["muted"]
        cells = [(self._text(fig, 0, 0, name, color=muted),
                  self._text(fig, 0, 0, value, fontweight="bold"),
                  self._text(fig, 0, 0, note, fontsize=8, color=muted))
                 for name, value, note in table]
        sizes = np.array([[_extent(text).width / fig.dpi if text.get_text() else 0
                           for text in row] for row in cells])
        left = self._left_margin()
        starts = left + np.concatenate([[0], np.cumsum(sizes.max(axis=0) + 0.18)])
        step = starts[-1] - left + 0.2
        n_columns = max(1, int((width - left) / step))
        n_rows = int(np.ceil(len(cells) / n_columns))
        most = max(2, int(0.3 * height / SCORE_ROW))   # leave most of the window to the panels
        for i, row in enumerate(cells):
            column, line = divmod(i, min(n_rows, most))
            for text, start in zip(row, starts):
                text.set_position(((start + column * step) / width,
                                   1 - (y + 0.24 + line * SCORE_ROW) / height))
                text.set_visible(column < n_columns)
            self._score_texts += row
        return min(n_rows, most) * SCORE_ROW + 0.12

    # --------------------------------------------------------------- colour

    def _next_color(self, step):
        if not self._data.choices:
            self._say("There are no columns to colour by.")
            return
        options = [None] + self._data.choices
        now = next((i for i, option in enumerate(options) if option is self._data.value), 0)
        self._color_with(options[(now + step) % len(options)])

    def _color_with(self, choice):
        self._data.value = choice
        self._page = PAGE
        self._say("Coloured by cluster." if choice is None else f"Coloured by {choice[0]}.")
        self._refresh()

    def _value_scale(self):
        """The colour scale's limits, and which ends of the data lie outside it."""
        values = self._data.value[1][np.isfinite(self._data.value[1])]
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
        if self._data.value is None:
            return
        if fig.get_layout_engine() is not None:
            fig.draw_without_rendering()   # settles where the legend is
        width, height = fig.get_size_inches()
        tall = self._colorbar_height()
        if self._legend is not None:
            legend = _extent(self._legend)
            left = legend.x0 / fig.bbox.width
            tall = max(0.3, min(tall, legend.y0 / fig.dpi - 0.75))   # in a small window
        else:
            left = self._legend_ax.get_position().x1 + 0.1 / width
        current = fig.gca()
        self._colorbar_ax = fig.add_axes(
            [left + 0.05 / width, 0.3 / height, 0.15 / width, tall / height],
            in_layout=False)
        fig.sca(current)
        self._colorbar_ax.set_navigate(False)
        norm, extend = self._value_scale()
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm, self.cmap),
                           cax=self._colorbar_ax, extend=extend,
                           ticks=matplotlib.ticker.MaxNLocator(4),
                           format=lambda value, _: f"{value:.4g}")
        bar.ax.tick_params(labelsize=8, colors=self._theme["muted"])
        bar.outline.set_visible(False)
        bar.ax.set_title(_shorten(self._data.value[0]), fontsize=9, loc="left", pad=7,
                         color=self._theme["ink"], family=self._font)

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

    def _note_homes(self):
        """Remember each panel's limits before the first zoom, for its home button."""
        if self._homes is None:
            self._homes = {ax: _limits(ax) for ax in self._home_buttons}
            self._seen = dict(self._homes)
            self._steps = {ax: [] for ax in self._homes}

    def _note_views(self, scrolled=None):
        """Remember how each panel looked before the action that just ended.

        This compares the limits, so it does not matter what changed them: our buttons, the
        toolbar or other code. `scrolled` is the panel that the mouse wheel just zoomed.
        Returns whether any panel had changed.
        """
        self._note_homes()
        now = time.monotonic()
        goes_on = self._scrolled[0] is scrolled and now - self._scrolled[1] < SCROLL_PAUSE
        has_changed = False
        for ax, before in self._seen.items():
            if _limits(ax) == before:
                continue
            has_changed = True
            if scrolled is None or not goes_on:
                self._steps[ax].append(before)
            self._seen[ax] = _limits(ax)
            self._undo_buttons[ax].set_visible(True)
        if has_changed:
            self._scrolled = (scrolled, now)
        return has_changed

    def _undo_zoom(self, ax):
        """Take back the last zoom or pan of one panel."""
        self._note_views()
        if not self._steps[ax]:
            self._say("There is no zoom to undo on this graph.")
            return
        x, y = self._steps[ax].pop()
        ax.set_xlim(x)
        ax.set_ylim(y)
        self._seen[ax] = _limits(ax)
        self._scrolled = (None, 0)
        self._undo_buttons[ax].set_visible(bool(self._steps[ax]))
        self._draw()

    def _zoom(self, ax, event):
        self._note_views()
        factor = ZOOM_STEP ** float(np.clip(event.step, -3, 3))
        pointer = np.array([event.x, event.y])
        self._show_area(ax, pointer + (ax.bbox.get_points() - pointer) * factor)
        self._note_views(scrolled=ax)
        self._draw()

    def _set_tool(self, name):
        """Switch the toolbar's pan or box zoom on, or both off if None."""
        for fig in self._figures:
            toolbar = fig.canvas.toolbar
            if toolbar is None:
                continue
            wanted = TOOLS[name][0] if name else ""
            if toolbar.mode != wanted:   # calling these again switches the tool off
                {"pan/zoom": toolbar.pan, "zoom rect": toolbar.zoom}[wanted or toolbar.mode]()
        self._note_tool()

    def _note_tool(self):
        """Show which tool is on. It can also change through the toolbar or its keys."""
        modes = {fig.canvas.toolbar.mode for fig in self._figures
                 if fig.canvas.toolbar is not None}
        tool = next((name for name, (mode, _) in TOOLS.items() if mode in modes), None)
        if tool == self._tool:
            return
        self._tool = tool
        self._say(TOOLS[tool][1]) if tool else self._say_selection()

    def _show_area(self, ax, corners):
        """Zoom a panel to the area between two corners, given in pixels.

        Working in pixels makes this right for log and inverted axes as well.
        """
        self._note_homes()
        toolbar = ax.figure.canvas.toolbar
        if toolbar is not None and not self._home_buttons[ax].get_visible():
            toolbar.push_current()   # so that its home and back work too
        (x0, y0), (x1, y1) = ax.transData.inverted().transform(corners)
        for low, high in ((x0, x1), (y0, y1)):
            if not np.isfinite([low, high]).all() \
                    or abs(high - low) <= 1e-9 * max(abs(low), abs(high)):
                return   # as far as the numbers allow
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)

    def _zoom_to_cluster(self):
        """What the z key does."""
        if self._typed:
            label = int(self._typed)
        elif self._hovered is not None:
            label = int(self._data.labels[self._hovered[1]])
        elif self._data.selected.any():
            self._zoom_to_rows(self._data.selected)
            self._say(f"Zoomed to the {_points(self._data.selected.sum())} selected.")
            return
        else:
            self._say("Click a cluster in the legend or select points first, then zoom.")
            return
        rows = self._data.labels == label
        if not rows.any():
            self._say(f"There is no cluster {label}.")
            return
        self._zoom_to_rows(rows)
        if self._typed:
            self._say_search(f"Zoomed to cluster {label}.   ")
        else:
            self._say(f"Zoomed to {_name(label)}.")

    def _zoom_to_rows(self, rows):
        """Zoom every panel to these points, with a margin."""
        self._note_views()
        for i, (ax, home) in enumerate(self._homes.items()):
            if self._zoom_only not in (None, i):
                continue
            points = np.concatenate([self._pixels(sc)[rows] for sc in self._scatters
                                     if sc.axes is ax])
            points = points[np.isfinite(points).all(axis=1)]
            if not len(points):
                continue
            low, high = points.min(axis=0), points.max(axis=0)
            # A single point has no size: show at least 5% of the full view.
            full = np.abs(np.diff(ax.transData.transform(np.transpose(home)), axis=0)[0])
            half = np.maximum((high - low) * 1.2, full * 0.05) / 2
            middle = (low + high) / 2
            self._show_area(ax, np.array([middle - half, middle + half]))
        self._note_views()
        self._draw()

    def _go_home(self, ax):
        self._note_views()
        x, y = self._homes[ax]
        ax.set_xlim(x)
        ax.set_ylim(y)
        self._note_views()
        self._draw()

    def _on_view_change(self, ax):
        if self._homes is not None:
            self._home_buttons[ax].set_visible(not np.allclose(
                ax.transData.transform(np.transpose(_limits(ax))),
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
            self._data.top += rows
        self._draw_legend()

    def _matches(self):
        """Clusters to list, best match first. Noise has its own legend row."""
        clusters = [int(label) for label in np.unique(self._data.labels) if label != NOISE]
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
            message = _name(self._data.labels[row])
            if self._data.value is not None:
                message += f"\n{self._data.value[0]} = {self._data.value[1][row]:.4g}"
            label = Text(x + 12, y + 12, message, fontsize=9, color=self._theme["ink"],
                         family=self._font, bbox=self._box(edgecolor=self._theme["faint"]))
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
        self._data.selected = mask
        self._search("")
        self._say_selection()
        self._draw_rings()

    def _say_selection(self):
        rows = self.selected
        if not len(rows):
            self._say(EDIT_HINT if self._editing else VIEW_HINT)
        elif len(rows) == 1:
            value = ""
            if self._data.value is not None:
                value = f", {self._data.value[0]} = {self._data.value[1][rows[0]]:.4g}"
            self._say(f"Selected row {rows[0]}, in {_name(self._data.labels[rows[0]])}{value}.")
        else:
            values, counts = np.unique(self._data.labels[rows], return_counts=True)
            order = np.argsort(-counts)
            parts = [f"{counts[i]} in {_name(values[i])}" for i in order[:4]]
            if len(order) > 4:
                parts.append(f"{counts[order[4:]].sum()} in other clusters")
            self._say(f"Selected {len(rows)} points: {', '.join(parts)}.")

    def _say_search(self, first=""):
        if not self._typed:
            self._say_selection()
            return
        label = int(self._typed)
        exists = np.any(self._data.labels == label)
        count = self._data.selected.sum() if self._editing else 0
        if count:
            action = f"move {_points(count)} to {'' if exists else 'new '}cluster {label}"
        elif exists:
            action = f"{'select' if self._editing else 'zoom to'} cluster {label}"
        else:
            self._say(f"There is no cluster {label}.   Esc: cancel")
            return
        if exists and self._editing and not first:
            action += "   z: zoom to it"
        self._say(f"{first}Enter: {action}   Esc: cancel")

    def _say(self, message):
        if not self._connected:
            return
        for text in self._status:
            text.set_text(message)
        self._draw()

    def _draw(self):
        if self._connected and self._drawn_rows is not None:
            if self._drawn_rows != (self._button_rows(), *self._figures[0].get_size_inches()):
                self._arrange()
        self._backgrounds.clear()   # out of date until the figure has been drawn
        for fig in self._figures:
            fig.canvas.draw_idle()

    def _refresh(self):
        """Redraw everything that depends on the labels or the colours."""
        present, position = np.unique(self._data.labels, return_inverse=True)
        styles = [self._style(label) for label in present]
        if self._data.value is None:
            colors = np.array([color for color, _ in styles]).reshape(-1, 4)[position]
        else:
            norm, _ = self._value_scale()
            colors = self.cmap(norm(np.ma.masked_invalid(self._data.value[1])))
        has_x = self._own_look and NOISE in present
        for sc, unfilled in zip(self._scatters, self._unfilled):
            if unfilled:
                sc.set_edgecolor(colors)
            else:
                sc.set_facecolor(colors)
            if has_x or self._has_x:
                paths = [_marker_path(marker) for _, marker in styles]
                sc.set_paths([paths[i] for i in position])
                # "x" is drawn by its outline, the dots by their fill
                sc.set_linewidth(np.where(self._data.labels == NOISE, 1.2, 0))
        self._has_x = has_x
        self._draw_lines(present, position)
        self._draw_legend()
        if self._connected:
            self._draw_rings()
        self._draw()

    def _draw_lines(self, present, position):
        """Join each cluster's points in order of x, one line per cluster and panel."""
        for lines in self._lines:
            lines.remove()
        self._lines = []
        self._line_labels = []   # for each line collection, the cluster of each piece
        if not self._lines_on:
            return
        for sc in self._scatters:
            points = np.ma.filled(np.ma.asarray(sc.get_offsets(), dtype=float), np.nan)
            usable = np.isfinite(points).all(axis=1) & (self._data.labels != NOISE)
            rows = np.flatnonzero(usable)
            order = rows[np.lexsort((points[rows, 1], points[rows, 0], position[rows]))]
            starts = np.flatnonzero(np.diff(position[order])) + 1
            pieces, labels = [], []
            for cluster in np.split(order, starts):
                for i in range(0, len(cluster) - 1, LINE_CHUNK):
                    pieces.append(points[cluster[i:i + LINE_CHUNK + 1]])
                    labels.append(int(present[position[cluster[0]]]))
            lines = LineCollection(
                pieces, colors=[self._color(label) for label in labels] or "none",
                transform=sc.get_offset_transform(), zorder=sc.get_zorder() - 0.1)
            sc.axes.add_collection(lines, autolim=False)
            self._lines.append(lines)
            self._line_labels.append(np.array(labels, dtype=int))
        self._weigh_lines()

    def _weigh_lines(self):
        """Make the lines of clusters with selected points stand out."""
        chosen = np.unique(self._data.labels[self._data.selected])
        chosen = chosen[chosen != NOISE]
        for lines, labels in zip(self._lines, self._line_labels):
            if not len(labels):
                continue
            stands_out = np.isin(labels, chosen)
            lines.set_linewidth(np.where(stands_out, 2.2, 1.0))
            lines.set_alpha(np.where(stands_out, 1.0, 0.2 if len(chosen) else 0.7))

    def _draw_rings(self):
        self._weigh_lines()
        for sc, ring, sizes in zip(self._scatters, self._rings, self._ring_sizes):
            ring.set_offsets(sc.get_offsets()[self._data.selected])
            ring.set_sizes(sizes if len(sizes) == 1 else np.resize(sizes, len(self._data.labels))
                           [self._data.selected])
        self._draw()

    def _remove_legend(self):
        for artist in (self._legend, self._search_box):
            if artist is not None:
                artist.remove()
        self._legend = self._search_box = None

    def _draw_legend(self):
        self._remove_legend()
        clusters = self._matches()
        last_top = max(0, len(clusters) - self._page)
        top = min(max(self._search_top if self._typed else self._data.top, 0), last_top)
        if self._typed:
            self._search_top = top
        else:
            self._data.top = top
        if last_top and not self._connected:
            self._draw_colorbar()
            return   # too many clusters for a legend without scrolling
        listed = clusters[top:top + self._page]
        below = len(clusters) - top - len(listed)

        ink = self._theme["ink"]
        rows = []   # (target, text, colour, marker)
        if NOISE in self._data.labels:
            count = np.sum(self._data.labels == NOISE)
            rows.append((NOISE, f"noise  ({count})", *self._style(NOISE)))
        if last_top:
            rows.append((UP, f"{top} more" if top else "", ink if top else "none", "^"))
        for label in listed:
            rows.append((label, f"{label}  ({np.sum(self._data.labels == label)})",
                         *self._style(label)))
        if last_top:
            rows.append((DOWN, f"{below} more" if below else "", ink if below else "none", "v"))
        if self._connected and self._editing:
            rows.append((NEW, "new cluster", ink, "+"))

        corner, inches = self._legend_ax.transAxes, self._legend_ax.figure.dpi_scale_trans
        if self._connected:
            wanted = "type a number"
            if self._typed:
                wanted = f"{self._typed}_" + ("" if clusters else "  (none)")
            self._search_box = self._text(
                self._legend_ax, 1.01, 1, f"Search: {wanted}", fontsize=8, va="top",
                color=ink if self._typed else self._theme["muted"], bbox=self._box(),
                fontweight="bold" if self._typed else "normal",
                transform=corner + ScaledTranslation(0.07, -0.05, inches))
            corner = corner + ScaledTranslation(0, -0.34, inches)
        handles = [Line2D([], [], linestyle="none", marker=marker, color=color, markersize=7)
                   for _, _, color, marker in rows]
        if self._lines_on:
            for (label, *_, color, _), handle in zip(rows, handles):
                if label in listed:
                    handle.set(color=self._color(label), linestyle="-",
                               linewidth=1.5, markerfacecolor=color, markeredgecolor=color)
        self._legend = Legend(
            self._legend_ax, handles, [text for _, text, _, _ in rows], title="Cluster (points)",
            prop={"family": self._font, "size": 9}, labelcolor=ink, alignment="left",
            title_fontproperties={"family": self._font, "size": 9, "weight": "bold"},
            loc="upper left",
            handlelength=4 if self._lines_on else 2,
            bbox_to_anchor=(1.01, 1), bbox_transform=corner, borderaxespad=0, frameon=False)
        self._legend_ax.add_artist(self._legend)
        self._legend.get_title().set_color(ink)
        self._legend.set_clip_on(False)
        self._legend_rows = [
            (row[0], handle, text) for row, handle, text
            in zip(rows, self._legend.legend_handles, self._legend.get_texts())]

        fig = self._legend_ax.figure.canvas.figure
        box = _extent(self._legend)
        floor = 0.05 * fig.bbox.height
        if self._data.value is not None:   # leave room for the colour scale and its title
            floor = (self._colorbar_height() + 0.75) * fig.dpi
        overflow = floor - box.y0
        if overflow > 0 and self._page > 2:
            row_height = box.height / (len(rows) + 2)
            self._page = max(2, min(self._page, len(listed)) - int(np.ceil(overflow / row_height)))
            self._draw_legend()
            return
        if fig.get_layout_engine() is None:
            if self._search_box is not None:
                box = Bbox.union([box, _extent(self._search_box).padded(4)])
            width = box.width / fig.bbox.width
            right = max(0.98 - width, fig.subplotpars.left + 0.2)
            if fig.subplotpars.right > right:
                if self._own_figure:
                    self._lay_out(right)
                else:
                    fig.subplots_adjust(right=right)
        self._draw_colorbar()
        self._draw()

    def _lay_out(self, right):
        """Place our own panels, with margins and gaps of a fixed size in inches."""
        fig = self._legend_ax.figure
        n_rows, n_columns = _grid_for(len(self._axes))[0]
        width, height = fig.get_size_inches()
        left, bottom, gap = 0.8 / width, 0.8 / height, 0.8
        top = 1 - (self._top + 0.42) / height
        panel_width = ((right - left) * width - (n_columns - 1) * gap) / n_columns
        panel_height = ((top - bottom) * height - (n_rows - 1) * gap) / n_rows
        if min(panel_width, panel_height) > 0.3:   # else keep the last layout: tiny window
            fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top,
                                wspace=gap / panel_width, hspace=gap / panel_height)

    def _style(self, label):
        """The (colour, marker) of a cluster. Fixed once a cluster has one."""
        label = int(label)
        marker = NOISE_MARKER if self._own_look and label == NOISE else "o"
        if self._data.value is not None:
            return matplotlib.colors.to_rgba(VALUE_LEGEND_COLOR), marker
        return self._color(label), marker

    def _color(self, label):
        """A cluster's own colour, whatever the points are coloured by."""
        if label not in self._colors:
            if label == NOISE:
                color = NOISE_COLOR
            elif self._own_look:
                color = PALETTE[label % len(PALETTE)]
            else:   # next to the plot's own colours: the palette colour least like them
                used = np.array([c[:3] for c in self._colors.values()]).reshape(-1, 3)
                options = np.array([matplotlib.colors.to_rgb(c) for c in PALETTE])
                gaps = np.linalg.norm(options[:, None] - used[None], axis=2)
                color = PALETTE[int(np.argmax(gaps.min(axis=1)))] if len(used) else PALETTE[0]
            self._colors[label] = matplotlib.colors.to_rgba(color)
        return self._colors[label]

    @staticmethod
    def _pixels(scatter):
        offsets = np.ma.filled(np.ma.asarray(scatter.get_offsets(), dtype=float), np.nan)
        return np.ma.filled(scatter.get_offset_transform().transform(offsets), np.nan)


# ------------------------------------------------------------------- helpers


class _Dataset:
    """One set of points with its labels, and everything the user does to it."""

    def __init__(self, name, data_name, labels, table=None, views=None, choices=(),
                 start_by_value=False, scorers=()):
        self.name = name
        self.data_name = data_name   # shorter than `name` if the clustering has a name too
        self.labels = labels
        self.original = labels.copy()
        self.selected = np.zeros(len(labels), dtype=bool)
        self.undo, self.redo = [], []   # (rows, their labels before, the new label)
        self.scorers = list(scorers)
        self.table = table       # shared by datasets with the same data
        self.views = views       # pairs of column positions
        self.choices = list(choices)   # (name, values) pairs that c steps through
        self.value = self.choices[0] if start_by_value else None   # None: colour by cluster
        self.top = 0             # first cluster listed in the legend
        self.zooms = None        # of each panel, kept while not on show

    def look_like(self, other):
        """Copy the views, zoom, colouring and selection of a dataset with the same data."""
        self.views, self.value = other.views, other.value
        self.zooms = other.zooms
        self.selected = other.selected.copy()


def _clusterings(name, labels):
    """The (dataset name, labels) pairs for data with one or several clusterings."""
    if not isinstance(labels, Mapping):
        return [(name, labels)]
    if not labels:
        raise ValueError("labels is an empty dict.")
    return [(f"{name}-{clustering}", values) for clustering, values in labels.items()]


def _named_metrics(given):
    """The metrics as a dict of name: function."""
    if given is None:
        return {}
    if isinstance(given, Mapping):
        metrics = {str(name): function for name, function in given.items()}
    else:
        functions = given if isinstance(given, (list, tuple)) else [given]
        metrics = {}
        for function in functions:
            inner = getattr(function, "func", function)   # look inside functools.partial
            name = getattr(inner, "__name__", type(inner).__name__)
            name = "score" if name == "<lambda>" else name
            if name in metrics:
                raise ValueError(f"Two metrics are called {name!r}. "
                                 "Give a dict of name: function instead.")
            metrics[name] = function
    for name, function in metrics.items():
        if not callable(function):
            raise TypeError(f"The metric {name!r} must be a function of (X, labels), "
                            f"got {type(function).__name__}.")
    return metrics


def clustering_name(algorithm, /, **params):
    """Name a clustering after its algorithm and parameters.

    clustering_name("hdbscan", min_samples=5, min_cluster_size=15) gives
    "hdbscan[min_cluster_size=15,min_samples=5]". The parameters are sorted, so their
    order does not matter. Characters that file names cannot have become "_".
    """
    def text(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.10g}"   # 0.15 rather than 0.15000000000000002
        return str(getattr(value, "__name__", value))   # functions by their name

    inside = ",".join(f"{key}={text(value)}" for key, value in sorted(params.items()))
    name = _file_name(f"{algorithm}[{inside}]" if params else algorithm)
    if len(name) > MAX_NAME:
        raise ValueError(f"The name of this clustering is too long for a file ({len(name)} "
                         f"characters, at most {MAX_NAME}). Give only the parameters that you "
                         f"changed: {_shorten(name, 80)}")
    return name


def _edited_name(data, label=""):
    """What to call an edited version, such as "hdbscan[min_samples=5]-edited-merged"."""
    label = "" if label.strip() == "edited" else label
    if data.name == data.data_name:
        return label or "edited"
    source = str(data.name)[len(f"{data.data_name}-"):]
    source = re.sub(r"-edited(-.*)?$", "", source)   # an edit of an edit: the same source
    return f"{source}-edited" + (f"-{label}" if label else "")


def _file_name(name):
    """Replace what cannot be in a file name on Windows, macOS or Linux."""
    name = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in str(name))
    name = name.strip(" .")
    if re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name, re.IGNORECASE):
        name = f"_{name}"   # reserved by Windows
    return name


def _make_dataset(name, data_name, X, labels, views, color_by, columns, metrics, metric_columns):
    """Check what the caller passed in and build a _Dataset."""
    labels = _as_labels(labels)
    table = X if isinstance(X, _Table) else _Table(X, columns)
    if len(table) != len(labels):
        raise ValueError(f"X has {len(table)} rows but there are {len(labels)} labels.")
    views = _as_views([[0, 1]] if views is None else views, table)
    choices = _color_choices(color_by, table, len(labels))
    metrics = _named_metrics(metrics)
    if metrics:
        positions = table.number_positions(metric_columns)
    elif metric_columns is not None:
        raise ValueError("metric_columns needs metrics.")
    scorers = [_Scorer(key, function, lambda: table.numbers(positions))
               for key, function in metrics.items()]
    return _Dataset(name, data_name, labels, table, views, choices, color_by is not None, scorers)


class _Table:
    """Column access that is the same for DataFrames and arrays."""

    def __init__(self, X, names=None):
        is_frame = hasattr(X, "iloc") and hasattr(X, "columns")
        data = X if is_frame else np.asarray(X)
        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError("X must be a table with at least two columns, "
                             f"got shape {data.shape}.")
        self._length, self.n_columns = data.shape
        if is_frame:
            if names is not None:
                raise ValueError("columns is only for arrays: a DataFrame has its own names.")
            names = list(data.columns)
            self._columns = [data.iloc[:, i].to_numpy() for i in range(self.n_columns)]
        else:
            self._columns = list(data.T)
        self._names = None if names is None else list(names)
        if self._names is not None and len(self._names) != self.n_columns:
            raise ValueError(f"columns has {len(self._names)} names but X has "
                             f"{self.n_columns} columns.")
        self._find_plottable()

    @classmethod
    def from_columns(cls, columns, names):
        """Build it from one array per column, and their names or None."""
        self = cls.__new__(cls)
        self._columns, self._names = list(columns), names
        self._length, self.n_columns = len(self._columns[0]), len(self._columns)
        self._find_plottable()
        return self

    def _find_plottable(self):
        """The columns to offer in the window: numbers and dates."""
        self.plottable = [i for i, values in enumerate(self._columns)
                          if values.dtype.kind in "biufM"]

    def __len__(self):
        return self._length

    def equals(self, other):
        """Whether both hold the same values under the same names."""
        return (self._length == other._length and self._names == other._names
                and len(self._columns) == len(other._columns)
                and all(a is b or a.dtype == b.dtype and _same_values(a, b)
                        for a, b in zip(self._columns, other._columns)))

    def position(self, key):
        """Find a column by its name, or else by its number."""
        names = self._names or []
        if names.count(key) > 1:
            raise ValueError(f"X has more than one column named {key!r}.")
        if key in names:
            return names.index(key)
        count = self.n_columns
        if not isinstance(key, (int, np.integer)) or not -count <= key < count:
            known = f"Its columns are {names}." if names else f"It has {count} columns."
            raise ValueError(f"X has no column {key!r}. {known}")
        return int(key) % count

    def number_positions(self, keys=None):
        """Check the columns to score. By default all numeric ones."""
        if keys is None:
            positions = [i for i in self.plottable if self._columns[i].dtype.kind != "M"]
        else:
            positions = [self.position(key) for key in keys]
        for i in positions:
            if self._columns[i].dtype.kind not in "biuf":
                raise ValueError(f"The metric needs numbers, but {self.name(i)!r} has none.")
        if not positions:
            raise ValueError("There are no numeric columns to score.")
        return positions

    def numbers(self, positions):
        """These columns as one new float array."""
        return np.column_stack([self._columns[i] for i in positions]).astype(float)

    def values(self, position):
        return self._columns[position]

    def key(self, position):
        """What the caller calls this column."""
        return position if self._names is None else self._names[position]

    def name(self, position):
        """Its name on the figure."""
        return f"column {position}" if self._names is None else str(self._names[position])


class _Scorer:
    """Runs a metric in a background thread, always for the newest labels."""

    def __init__(self, name, metric, get_data):
        self.name = name
        self._metric = metric
        self._get_data = get_data   # returns a new array for the metric
        self._thread = None
        self._waiting = None    # labels to score once the thread is free
        self._first = None      # the original labels, if they must be scored before that
        self._is_outdated = False   # whether the running calculation is for older labels
        self._result = None
        # Each a float, the exception that the metric raised, or None if not known yet
        self.start = self.previous = self.current = None

    def fresh(self):
        """The same metric without any results."""
        return _Scorer(self.name, self._metric, self._get_data)

    @property
    def busy(self):
        return self._thread is not None

    def wait(self):
        """The score of the newest labels, or the exception that the metric raised."""
        while self.busy:
            self.collect(wait=True)
        return self.current

    @property
    def is_missing(self):
        """Whether the score is unknown and nothing will bring it."""
        return (self.current is None and self._waiting is None
                and (self._thread is None or self._is_outdated))

    def message(self):
        """What the window says about this metric: its score, and a note on earlier ones."""
        if self.busy:
            value = "calculating\u2026"
        elif self.current is None:
            value = ""
        elif isinstance(self.current, Exception):
            reason = " ".join(f"{type(self.current).__name__}: {self.current}".split())
            value = f"failed: {_shorten(reason, 80)}"
        else:
            value = f"{self.current:.4f}"
        notes = [f"{when}: {score:.4f}"
                 for when, score in (("before", self.previous), ("at the start", self.start))
                 if isinstance(score, float) and score != self.current]
        return value, "     ".join(notes)

    def submit(self, labels, original):
        """Score these labels, and first the original ones if that never happened."""
        if self.start is None and self._thread is None and not np.array_equal(labels, original):
            self._first = original
        self._waiting = labels
        self._begin()

    def forget(self):
        """The labels changed, but nobody is looking at the score."""
        self.previous = self.current = self._waiting = None
        self._is_outdated = True

    def _begin(self):
        if self._thread is not None:
            return
        if self._first is not None:
            labels, self._first, self._is_outdated = self._first, None, True
        elif self._waiting is not None:
            labels, self._waiting, self._is_outdated = self._waiting, None, False
        else:
            return
        self._thread = threading.Thread(target=self._run, args=(labels,), daemon=True)
        self._thread.start()

    def _run(self, labels):
        try:
            self._result = float(self._metric(self._get_data(), labels))
        except Exception as error:   # show it in the window and keep editing
            self._result = error

    def collect(self, wait=False):
        """Take over a finished result. Returns whether there was one."""
        if self._thread is None:
            return False
        if wait:
            self._thread.join()
        if self._thread.is_alive():
            return False
        self._thread = None
        if self.start is None:
            self.start = self._result
        if self._waiting is None and not self._is_outdated:
            self.previous, self.current = self.current, self._result
        self._begin()
        return True


def _as_views(views, table):
    """Check the column pairs and turn them into pairs of column positions."""
    views = list(views)
    if not views or any(isinstance(v, str) or not hasattr(v, "__len__") or len(v) != 2
                        for v in views):
        raise ValueError("views must be a list of column pairs, such as [[0, 1], [0, 2]].")
    return [(table.position(x), table.position(y)) for x, y in views]


def _grid_for(count):
    """The (rows, columns) for `count` panels, and a figure size that fits a laptop."""
    n_columns = int(np.ceil(np.sqrt(count)))
    n_rows = int(np.ceil(count / n_columns))
    size = (min(2 + 4.2 * n_columns, 14), min(2.8 + 3.4 * n_rows, 9)) if count > 1 else (8.5, 6.8)
    return (n_rows, n_columns), size


def _limits(ax):
    return ax.get_xlim(), ax.get_ylim()


def _extent(artist):
    """Where an artist is in the window, in pixels.

    Without a renderer, matplotlib would use the one of the last drawing, which may have
    been a picture file with another resolution.
    """
    canvas = artist.figure.canvas
    return artist.get_window_extent(
        canvas.get_renderer() if hasattr(canvas, "get_renderer") else None)


def _installed_fonts():
    return {font.name for font in matplotlib.font_manager.fontManager.ttflist}


def _color_scales(given):
    """The caller's colour scales as a dict of name: Colormap."""
    if isinstance(given, Mapping):
        if not given:
            raise ValueError("cmap is an empty dict.")
        return {str(name): _color_scale(scale, str(name)) for name, scale in given.items()}
    if isinstance(given, str):
        return {given: plt.get_cmap(given)}
    scale = _color_scale(given, "my colours")
    return {scale.name: scale}


def _color_scale(given, name):
    if isinstance(given, (list, tuple, np.ndarray)):
        if len(given) < 2:
            raise ValueError("A colour scale needs at least two colours.")
        return matplotlib.colors.LinearSegmentedColormap.from_list(name, list(given))
    return plt.get_cmap(given)


def _scale_name(name):
    return f"{name[:-2]} reversed" if name.endswith("_r") else name


def _color_choices(color_by, table, count):
    """The (name, values) pairs to step through. By default every numeric column."""
    if color_by is None:
        if table is None:
            return []
        return [(table.name(i), table.values(i).astype(float)) for i in table.plottable
                if table.values(i).dtype.kind != "M"]
    if not isinstance(color_by, (list, tuple)):
        color_by = [color_by]
    if not len(color_by):
        raise ValueError("color_by is an empty list.")
    return [_color_choice(key, table, count) for key in color_by]


def _color_choice(key, table, count):
    """Turn a column, or an array with one value per row, into (name, values)."""
    if np.ndim(key) == 1 and not isinstance(key, str):
        name, values = str(getattr(key, "name", None) or "value"), np.asarray(key)
        if len(values) != count:
            raise ValueError(f"color_by has {len(values)} values but there are {count} labels.")
    elif table is None:
        raise ValueError("color_by must be an array with one value per point here.")
    else:
        position = table.position(key)
        name, values = table.name(position), table.values(position)
    if np.asarray(values).dtype.kind not in "biuf":
        raise ValueError(f"Cannot colour by {name!r}: its values are not numbers.")
    return name, np.asarray(values, dtype=float)


def _same_values(a, b):
    """Whether two columns are equal, where NaN counts as equal to NaN."""
    if a.dtype.kind != "O":
        return bool(np.all((a == b) | ((a != a) & (b != b))))
    try:
        return all(x is y or x == y or (x != x and y != y) for x, y in zip(a, b))
    except (TypeError, ValueError):   # values that cannot be compared, such as pandas.NA
        return False


def _shorten(name, length=16):
    return name if len(name) <= length else name[:length - 1] + "\u2026"


def _shorten_middle(name, length):
    """Shorten a name but keep both ends, because the end says if it was edited."""
    if len(name) <= length:
        return name
    end = (length - 1) // 2
    return name[:length - 1 - end] + "\u2026" + name[len(name) - end:]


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
    editor = ClusterEditor(X, labels, [["a", "b"], ["a", "c"], ["c", "d"]],
                           columns=["a", "b", "c", "d"])
    print(HELP)
    plt.show()
    print(f"You changed {_points(len(editor.changed))}.")


if __name__ == "__main__":
    _demo()
