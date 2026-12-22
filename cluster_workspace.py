"""Keep datasets, their clusterings and your edits together in one folder.

    from cluster_workspace import Workspace
    import matplotlib.pyplot as plt

    ws = Workspace("clusterings")                          # created if missing
    ws.add("spikes", X, a, "hdbscan", {"min_cluster_size": 15, "min_samples": 5})
    ws.add("spikes", X, b, "optics", {"xi": 0.05})
    ws.add("waves", df, c, "hdbscan", {"min_cluster_size": 30})

    editor = ws.edit(metrics={"DBCV": dbcv.dbcv, "Silhouette": silhouette})
    plt.show()

Clusterings are called {dataset}-{algorithm}[parameters], for example
spikes-hdbscan[min_cluster_size=15,min_samples=5].

In the window, click the name at the top left to switch. Click Edit to change labels and
Save to keep them. Your version becomes a new clustering in the folder, and the one you started
from stays as it was. The new name says that it was edited, and from what:
spikes-optics[xi=0.05]-edited, or spikes-optics[xi=0.05]-edited-merged if you type
"merged". If you close the window with unsaved edits, they are kept as "...-edited-unsaved".

Everything is still there next time, so the `add` lines are needed only once. Leaving
them in is fine: adding the same thing again does nothing.

    ws = Workspace("clusterings")
    print(ws)                                 # lists what is in it
    ws.data("spikes")                         # the array or DataFrame
    ws.labels("spikes", "optics[xi=0.05]-edited-merged")   # an int array, -1 for noise

Metrics are optional. Each is a function metric(X, labels) that returns one number.
X is a float array of shape (n, columns), and labels is an int array of length n with -1
for noise. For example, to leave noise out of the silhouette score:

    def silhouette(X, labels):
        keep = labels != -1
        return silhouette_score(X[keep], labels[keep])

Metrics are not stored: pass them to `edit` each time.

The folder holds one subfolder per dataset, with data.npz and labels/<clustering>.npy.
numpy can read them all, and loading them never runs code from the files. A new
workspace gets a .gitignore, so that git does not pick up your data. Delete that file
if you want the workspace in your repository.
"""

import json
import os
import pathlib
import tempfile
from collections.abc import Mapping

import numpy as np

from cluster_editor import (MAX_NAME, ClusterEditor, _as_labels, _file_name, _same_values,
                            _Table, clustering_name)

__all__ = ["Workspace", "clustering_name"]


class Workspace:
    """A folder of datasets, each with one or more clusterings.

    Parameters
    ----------
    folder : str or Path
        Created if it does not exist. A relative path starts from the folder that
        Python runs in.
    """

    def __init__(self, folder="clusterings"):
        self.folder = pathlib.Path(folder).expanduser().resolve()
        is_new = not self.folder.exists()
        self.folder.mkdir(parents=True, exist_ok=True)
        if is_new:
            (self.folder / ".gitignore").write_text("*\n", encoding="utf-8")

    def __repr__(self):
        lines = [f"Workspace {self.folder}"]
        for name, clusterings in self.datasets.items():
            lines.append(f"  {name}: {', '.join(clusterings) or 'no clusterings'}")
        return "\n".join(lines if len(lines) > 1 else lines + ["  empty"])

    @property
    def datasets(self):
        """A dict with every dataset name and the list of its clusterings."""
        return {path.parent.name: sorted(file.stem for file in path.parent.glob("labels/*.npy"))
                for path in sorted(self.folder.glob("*/data.npz"))}

    # ------------------------------------------------------------- content

    def add(self, name, X, labels, algorithm=None, params=None, columns=None,
            replace=False):
        """Store a dataset with one or more clusterings.

        `X` is a DataFrame or an array with one row per point, and `columns` gives an
        array's column names.

        `labels` is one sequence of labels, with the name of the `algorithm` and a dict
        of the `params` it ran with. They become the clustering's name, such as
        "hdbscan[min_cluster_size=15,min_samples=5]"; without an algorithm it is called
        "original". To add several at once, give a dict of name: labels instead, where
        `clustering_name` writes such names.

        To add clusterings to a dataset, call this again with the same X. What is
        already stored is skipped. A different X or different labels under a name that
        is taken raise an error; with replace=True such labels are replaced.
        """
        name = _check_name(name)
        if params and algorithm is None:
            raise ValueError("params needs the name of the algorithm.")
        if not isinstance(labels, Mapping):
            key = "original" if algorithm is None else clustering_name(algorithm, **(params or {}))
            labels = {key: labels}
        elif algorithm is not None:
            raise ValueError("With a dict of labels, put the algorithm and its parameters in the "
                             "names: {clustering_name(algorithm, ...): labels}.")
        if not labels:
            raise ValueError("labels is an empty dict.")
        table = _Table(X, columns)   # checks the shape and the names
        clusterings = {}
        for key, values in labels.items():
            key = _check_name(key)
            clusterings[key] = _as_labels(values)
            if len(clusterings[key]) != len(table):
                raise ValueError(f"{name!r} has {len(table)} rows but {key!r} has "
                                 f"{len(clusterings[key])} labels.")
        arrays = _pack(X, columns)

        # Check everything before writing anything
        stored = self.datasets
        is_new = name not in stored
        self._check_free(name, stored)
        if not is_new and not _same_arrays(arrays, self._read(name)):
            raise ValueError(f"The workspace already has other data called {name!r}. Choose "
                             f"another name, or call remove({name!r}) first, which also "
                             "deletes its clusterings.")
        to_write = {}
        for key, values in clusterings.items():
            if key in stored.get(name, ()):
                if np.array_equal(self.labels(name, key), values):
                    continue
                if not replace:
                    raise ValueError(f"{name!r} already has other labels called {key!r}. Choose "
                                     "another name, or pass replace=True to replace them.")
            else:
                self._check_free(key, stored.get(name, ()))
                self._check_unambiguous(name, key, stored)
            to_write[key] = values

        folder = self.folder / name
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        if is_new:
            _write(folder / "data.npz", lambda file: np.savez(file, **arrays))
        for key, values in to_write.items():
            self._write_labels(name, key, values)

    def data(self, name):
        """A dataset as it was added: an array, or a DataFrame (needs pandas)."""
        return _unpack(self._read(name))

    def labels(self, name, clustering):
        """One clustering of a dataset, as an int array."""
        stored = self.datasets
        self._check_known(name, stored)
        if clustering not in stored[name]:
            raise ValueError(f"{name!r} has no clustering {clustering!r}. "
                             f"It has {stored[name]}.")
        return np.load(self._labels_path(name, clustering), allow_pickle=False)

    def save_labels(self, name, clustering, labels):
        """Store labels under a new name, and return that name and the file's path.

        If the name is taken, a number is added, as in "merged-2".
        """
        stored = self.datasets
        self._check_known(name, stored)
        labels = _as_labels(labels)
        count = len(self._table(name))
        if len(labels) != count:
            raise ValueError(f"{name!r} has {count} rows but there are {len(labels)} labels.")
        wanted = free = _check_name(clustering)
        number = 1
        while True:
            try:
                self._check_free(free, stored[name], allow_same=False)
                self._check_unambiguous(name, free, stored)
                break
            except ValueError:
                number += 1
                free = f"{wanted}-{number}"
        self._write_labels(name, free, labels)
        return free, self._labels_path(name, free)

    def remove(self, name, clustering=None):
        """Delete one clustering, or a dataset with all its clusterings."""
        stored = self.datasets
        self._check_known(name, stored)
        if clustering is not None:
            self.labels(name, clustering)   # raises if there is none
            self._labels_path(name, clustering).unlink()
            return
        for key in stored[name]:
            self._labels_path(name, key).unlink()
        folder = self.folder / name
        (folder / "data.npz").unlink()
        for path in (folder / "labels", folder):
            if not any(path.iterdir()):   # leave files that are not ours
                path.rmdir()

    # -------------------------------------------------------------- editor

    def edit(self, datasets=None, metrics=None, views=None, color_by=None,
             metric_columns=None, **options):
        """Open the editor on the workspace and return it. Then call plt.show().

        Parameters
        ----------
        datasets : str or list of str, optional
            The datasets to load. All of them by default.
        metrics : dict of name: function, or a function, or a list of functions, optional
            Each is called as metric(X, labels) and returns one number.
        views, color_by, metric_columns : optional
            As in ClusterEditor. If your datasets have different columns, give a
            dict of dataset name: value. Datasets that are not in it use the default.
        options
            Anything else that ClusterEditor takes, such as `cmap` or `s`.
        """
        stored = self.datasets
        if isinstance(datasets, str):
            datasets = [datasets]
        for name in datasets or ():
            self._check_known(name, stored)
        names = [name for name in (stored if datasets is None else datasets) if stored[name]]
        if not names:
            raise ValueError("There is nothing to edit yet. Add a dataset with its labels first: "
                             "ws.add(name, X, labels).")
        choices = {"views": views, "color_by": color_by, "metric_columns": metric_columns}
        for option, value in choices.items():
            if isinstance(value, Mapping):
                for name in value:
                    self._check_known(name, stored)

        editor = None
        for name in names:
            own = {option: value.get(name) if isinstance(value, Mapping) else value
                   for option, value in choices.items()}
            clusterings = {key: self.labels(name, key) for key in stored[name]}
            if editor is None:
                editor = ClusterEditor(self._table(name), clusterings, name=name,
                                       metrics=metrics, **own, **options)
            else:
                editor.add_dataset(name, self._table(name), clusterings, **own)
        editor._store = self
        return editor

    # ------------------------------------------------------------- helpers

    def _labels_path(self, name, clustering):
        return self.folder / name / "labels" / f"{clustering}.npy"

    def _write_labels(self, name, clustering, labels):
        _write(self._labels_path(name, clustering), lambda file: np.save(file, labels))

    def _read(self, name):
        self._check_known(name, self.datasets)
        with np.load(self.folder / name / "data.npz", allow_pickle=False) as file:
            return dict(file)

    def _table(self, name):
        return _unpack_table(self._read(name))

    @staticmethod
    def _check_known(name, stored):
        if name not in stored:
            raise ValueError(f"The workspace has no dataset {name!r}. It has {list(stored)}.")

    @staticmethod
    def _check_free(name, taken, allow_same=True):
        """Names that differ only in case would be the same file on Windows."""
        for other in taken:
            if other.casefold() == name.casefold() and not (allow_same and other == name):
                raise ValueError(f"There already is {other!r}.")

    @staticmethod
    def _check_unambiguous(name, clustering, stored):
        """The window calls a clustering "dataset-clustering", so that must be unique."""
        for other, clusterings in stored.items():
            for key in clusterings:
                if other != name and f"{other}-{key}" == f"{name}-{clustering}":
                    raise ValueError(f"{name}-{clustering} would also be the name of the "
                                     f"clustering {key!r} of {other!r}. Choose another name.")


def _check_name(name):
    name = str(name)
    if not name or name != _file_name(name):
        raise ValueError(f"{name!r} cannot be used as a file name on every computer. "
                         f"Try {_file_name(name) or 'another name'!r}.")
    if len(name) > MAX_NAME:
        raise ValueError(f"This name is too long for a file ({len(name)} characters, at most "
                         f"{MAX_NAME}): {name[:60]}...")
    return name


def _write(path, save):
    """Write a file in one step, so that a crash never leaves half of one."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            save(file)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


# ----------------------------------------------------------------- file format
#
# data.npz has an array "info" with JSON text. For an array, "X" is the array and info
# holds its column names. For a DataFrame, info lists the columns, and the arrays "0",
# "1", ... hold their values. Values that numpy cannot store without pickle, such as
# text, are kept as JSON.


def _pack(X, columns=None):
    """Turn an array or DataFrame into a dict of plain arrays."""
    if not (hasattr(X, "iloc") and hasattr(X, "columns")):
        X = np.asarray(X)
        if X.dtype.kind not in "biufmMU":
            raise ValueError(f"An array of type {X.dtype} cannot be stored. For columns of "
                             "different types, use a DataFrame.")
        names = None if columns is None else [_plain_name(name) for name in columns]
        return {"info": _to_json({"type": "array", "names": names}), "X": X}

    import pandas as pd
    arrays = {}
    info = {"type": "DataFrame", "names": [_plain_name(name) for name in X.columns],
            "columns": [_pack_column(X.iloc[:, i], str(i), arrays) for i in range(X.shape[1])]}
    if not (isinstance(X.index, pd.RangeIndex) and X.index.equals(pd.RangeIndex(len(X)))):
        index = X.index.to_frame(index=False)
        info["index"] = [_pack_column(index.iloc[:, i], f"index{i}", arrays)
                         for i in range(index.shape[1])]
        info["index_names"] = [_plain_name(name) for name in X.index.names]
    return {"info": _to_json(info), **arrays}


def _pack_column(column, key, arrays):
    """Add a column's values to `arrays` and return how to read them back."""
    import pandas as pd
    dtype = column.dtype
    spec = {"key": key, "dtype": str(dtype)}
    if isinstance(dtype, pd.CategoricalDtype):
        spec["kind"] = "category"
        spec["ordered"] = bool(dtype.ordered)
        spec["categories"] = _pack_column(pd.Series(dtype.categories), f"{key}categories", arrays)
        arrays[key] = column.cat.codes.to_numpy()
    elif isinstance(dtype, pd.DatetimeTZDtype):
        spec["kind"] = "time zone"
        spec["zone"] = str(dtype.tz)
        arrays[key] = column.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    elif isinstance(dtype, np.dtype) and dtype.kind in "biufmM":
        spec["kind"] = "plain"
        arrays[key] = column.to_numpy()
    elif getattr(dtype, "numpy_dtype", np.dtype(object)).kind in "biuf":   # may have gaps
        spec["kind"] = "nullable"
        arrays[key] = column.to_numpy(dtype=dtype.numpy_dtype, na_value=0)
        arrays[f"{key}missing"] = column.isna().to_numpy()
    else:
        spec["kind"] = "json"
        values = column.tolist()
        if dtype != object:   # a text type: its missing value is restored by the type
            values = [None if gap else value for gap, value in zip(column.isna(), values)]
        if not all(value is None or type(value) in (str, int, float, bool) for value in values):
            raise ValueError(f"Column {column.name!r} holds values that cannot be stored. "
                             "Convert it to numbers, text or dates, or leave it out.")
        arrays[key] = _to_json(values)
    return spec


def _unpack(arrays):
    """The array or DataFrame that `_pack` was given."""
    info = _from_json(arrays["info"])
    if info["type"] == "array":
        return arrays["X"]
    try:
        import pandas as pd
    except ImportError as error:
        raise ImportError("This dataset was added as a DataFrame, so loading it needs "
                          "pandas: pip install pandas") from error

    frame = pd.concat([_unpack_column(spec, arrays) for spec in info["columns"]], axis=1)
    frame.columns = pd.Index([_tuples(name) for name in info["names"]])
    if "index" in info:
        levels = [_unpack_column(spec, arrays) for spec in info["index"]]
        names = [_tuples(name) for name in info["index_names"]]
        frame.index = (pd.Index(levels[0], name=names[0]) if len(levels) == 1
                       else pd.MultiIndex.from_arrays(levels, names=names))
    return frame


def _unpack_column(spec, arrays):
    import pandas as pd
    values = arrays[spec["key"]]
    if spec["kind"] == "category":
        categories = pd.Index(_unpack_column(spec["categories"], arrays))
        return pd.Series(pd.Categorical.from_codes(values, categories, ordered=spec["ordered"]))
    if spec["kind"] == "time zone":
        return pd.Series(values).dt.tz_localize("UTC").dt.tz_convert(spec["zone"])
    if spec["kind"] == "nullable":
        column = pd.Series(values).astype(spec["dtype"])
        column[arrays[f"{spec['key']}missing"]] = pd.NA
        return column
    if spec["kind"] == "json":
        return pd.Series(_from_json(values), dtype=object).astype(spec["dtype"])
    return pd.Series(values)


def _unpack_table(arrays):
    """The dataset for the editor. This does not need pandas."""
    info = _from_json(arrays["info"])
    if info["type"] == "array":
        columns = list(arrays["X"].T)
    else:
        columns = [_simple_column(spec, arrays) for spec in info["columns"]]
    names = info["names"]
    return _Table.from_columns(columns, names and [_tuples(name) for name in names])


def _simple_column(spec, arrays):
    """A column as an array that can be plotted if it holds numbers or dates."""
    values = arrays[spec["key"]]
    if spec["kind"] == "nullable":
        missing = arrays[f"{spec['key']}missing"]
        return np.where(missing, np.nan, values) if missing.any() else values
    if spec["kind"] == "category":
        categories = _simple_column(spec["categories"], arrays)
        found = categories[values] if len(categories) else np.full(len(values), None)
        if (values < 0).any():
            gap = np.nan if categories.dtype.kind in "biuf" else None
            found = np.where(values < 0, gap, found)
        return found
    if spec["kind"] == "json":
        column = np.empty(len(_from_json(values)), dtype=object)
        column[:] = _from_json(values)
        return column
    return values


def _same_arrays(a, b):
    return a.keys() == b.keys() and all(
        a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
        and _same_values(a[key], b[key]) for key in a)


def _plain_name(name):
    """A column name that JSON can hold."""
    if isinstance(name, np.generic):
        name = name.item()
    if isinstance(name, tuple):
        return [_plain_name(part) for part in name]
    if name is not None and not isinstance(name, (str, int, float)):
        raise ValueError(f"The column name {name!r} cannot be stored. Use text or a number.")
    return name


def _tuples(name):
    return tuple(_tuples(part) for part in name) if isinstance(name, list) else name


def _to_json(value):
    return np.frombuffer(json.dumps(value).encode(), dtype=np.uint8)


def _from_json(array):
    return json.loads(array.tobytes().decode())
