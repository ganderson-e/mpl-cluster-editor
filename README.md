# mpl-cluster-editor

View, compare and edit cluster labels by hand on matplotlib figures.

- Data with any number of columns, shown as linked 2D graphs
- Several datasets and clusterings in one window, kept in a folder between sessions
- Viewer mode for looking around, and editor mode for moving points to another cluster, a new cluster or noise, with undo
- Your own metrics, scored again after every change. Choose in the window which ones to show; the others are not calculated
- Search, zoom to a cluster in one graph or all of them, and colouring by another column
- Everything has a button, and the common actions also have a key

## Install

```
pip install "git+https://github.com/ganderson-e/mpl-cluster-editor"
```

This needs git. It is tested on Python 3.11 to 3.15. In Jupyter you also need `ipympl`, and DataFrames need `pandas`.

## Use

```python
import matplotlib.pyplot as plt
from cluster_workspace import Workspace


def noise_share(X, labels):   # a metric takes (X, labels) and returns one number
    return (labels == -1).mean()


if __name__ == "__main__":
    ws = Workspace("clusterings")   # a folder, created if missing
    ws.add("spikes", X, labels, "hdbscan", {"min_cluster_size": 15})

    editor = ws.edit(metrics={"Noise share": noise_share})
    plt.show()
```

`X` is an array or DataFrame with one row per point. `labels` holds one whole number per row, with -1 for noise, and is never changed.

To edit labels without a workspace folder:

```python
from cluster_editor import ClusterEditor

editor = ClusterEditor(X, labels, name="spikes")
plt.show()
new_labels = editor.labels
```

To colour points by a column, pass `color_by="angle"` or use the **Colour** button. **Scale** picks the colours, and `cmap` does the same from code. It takes a name such as `"rainbow"` or `"rainbow_r"` (reversed), or your own colours from low to high, such as `["navy", "white", "darkred"]`.

**Pan** and **Box zoom** work by dragging on any graph. **Undo zoom** above a graph takes back its last zoom or pan, one at a time.

In Jupyter, run `%matplotlib widget` first.

With many metrics, the first three are shown at the start. To start with others, add `shown_metrics=["DBCV", "Silhouette"]`, or click **Metrics** in the window.

To edit in the window, click **Edit**, drag around points, then click a cluster in the legend to move them there. **New cluster** and **Noise** do the same for those two. **Save** stores a new version and leaves the original as it was.

## Optional keys

| Key | What it does |
| --- | --- |
| number, then Enter | find a cluster and zoom to it (viewer mode) |
| `z`, `Z` | zoom to the selected points, zoom back out |
| `d` | next dataset or clustering |
| `p`, `o` | pan, box zoom |
| `b` | undo the last zoom or pan of the graph under the pointer |
| `c` | colour by another column |
| `l` | join each cluster's points with a line, in order of their x value |
| `e` | switch between viewer and editor mode |
| `s` | save the labels as a new version |
| `n`, `x`, `u` | editor mode: move the selected points to a new cluster or to noise, undo |
| `?` | show the controls (also the **Help** button) |

## Documentation

The `docs` folder covers every button and key, setting up a workspace, and all options. To build it and then open `docs/_build/index.html`:

```
pip install -r docs/requirements.txt
python -m sphinx docs docs/_build
```
