Configuring the editor
======================

Pass these options to ``ws.edit(...)`` or to ``ClusterEditor(...)``. All of them are optional.

.. list-table::
   :header-rows: 1
   :widths: 24 50 26

   * - Option
     - What it sets
     - By default
   * - ``views``
     - The graphs: a list of ``[x, y]`` pairs of columns
     - One graph of the first two columns
   * - ``color_by``
     - The column that colours the points at the start
     - Coloured by cluster
   * - ``cmap``
     - The colour scale for the values of a column
     - ``"viridis"``
   * - ``lines``
     - Whether each cluster's points are joined by a line at the start
     - ``False``
   * - ``metrics``
     - Functions that score the clusters, by name
     - None
   * - ``metric_columns``
     - The columns that the metrics get
     - Every column with numbers
   * - ``shown_metrics``
     - The names of the metrics to show at the start
     - The first three
   * - ``s``
     - The size of the dots, as in matplotlib's ``scatter``
     - Smaller with several graphs

For example:

.. code-block:: python

   editor = ws.edit(
       views=[["speed", "force"], ["speed", "angle"]],
       color_by="angle",
       cmap="rainbow_r",
       lines=True,
       metrics={"Noise share": noise_share, "Clusters": cluster_count},
       metric_columns=["speed", "force"],
       shown_metrics=["Clusters"],
       s=12,
   )

Name a column as in your DataFrame or in ``columns``. If an array has no names, use the number of the
column, counted from 0.

Graphs
------

.. code-block:: python

   ws.edit(views=[["speed", "force"], ["speed", "angle"], ["force", "angle"]])

Colour by a column
------------------

.. code-block:: python

   ws.edit(color_by="angle")               # the Colour button lists every column
   ws.edit(color_by=["angle", "force"])    # it lists only these two

The first one is on at the start. ``ClusterEditor`` also takes an array with one value per point, for
values that are not in your data.

Colour scales
-------------

``cmap`` takes any of these:

.. code-block:: python

   ws.edit(color_by="angle", cmap="rainbow")      # a matplotlib name
   ws.edit(color_by="angle", cmap="rainbow_r")    # "_r" reverses it
   ws.edit(color_by="angle", cmap=["navy", "white", "darkred"])    # from low to high values
   ws.edit(color_by="angle", cmap={               # several to choose from
       "heat": ["navy", "white", "darkred"],
       "soft": "Pastel1",
   })

Your own scales are at the top of the list that the **Scale** button opens. The editor starts with the
first one.

Different options for each dataset
----------------------------------

If your datasets have different columns, give ``views``, ``color_by`` or ``metric_columns`` as a dict of
dataset name to value. Datasets that are not in it use the default.

.. code-block:: python

   ws.edit(views={"runs": [["speed", "force"]], "waves": [[0, 1], [1, 2]]},
           color_by={"runs": "angle"})

The other options are the same for all datasets.

Change things from code
-----------------------

In Jupyter, or from a function of your own, you can change the window while it is open:

.. code-block:: python

   editor.mode = "edit"                    # or "view"
   editor.show_dataset("runs-original")
   editor.set_views([["speed", "angle"]])
   editor.color_by("force")                # editor.color_by() colours by cluster
   editor.cmap = "plasma"
   editor.lines = False
   editor.shown_metrics = ["Noise share"]
   editor.zoom_to(1)                       # editor.zoom_to() shows everything

You can also edit from code. This works in both modes, and undo works on it too:

.. code-block:: python

   editor.select([0, 1, 2])                # row numbers, or a mask of True and False
   editor.assign(1)                        # or editor.assign_new(), or editor.assign(-1)
   editor.undo()
   editor.redo()
   editor.save("merged")

And read the result, also after the window is closed:

.. code-block:: python

   editor.labels             # with your edits
   editor.original_labels    # as you passed them in
   editor.changed            # the rows that differ
   editor.selected           # the rows selected now
   editor.scores             # the scores on show
   editor.all_labels         # the labels of every clustering, by name
   editor.saved              # the labels at each save, by name

Without a workspace
-------------------

``ClusterEditor`` opens the same window without a folder. **Save** then writes a CSV file, and
``editor.labels`` holds the result.

.. code-block:: python

   from cluster_editor import ClusterEditor

   editor = ClusterEditor(X, labels, name="spikes")
   plt.show()
   new_labels = editor.labels

It takes all options above, and ``columns=[...]`` to name the columns of an array. For several
clusterings of the same data, pass a dict:

.. code-block:: python

   editor = ClusterEditor(X, {"hdbscan": labels, "optics": other_labels}, name="spikes")

For several datasets:

.. code-block:: python

   editor = ClusterEditor.from_datasets({
       "spikes": (X, {"hdbscan": labels, "optics": other_labels}),
       "runs": (df, labels),
   })
   editor.add_dataset("faster runs", df * 2, labels, views=[["speed", "angle"]])

To read a saved CSV file:

.. code-block:: python

   path = editor.save("merged")
   new_labels = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)[:, 2]

In your own figure
------------------

Pass your own axes, one for each view, or a scatter plot that you already have. The graphs then stay
as you arranged them, so adding and removing graphs and changing axes are not available.

.. code-block:: python

   figure, axes = plt.subplots(1, 2, figsize=(11, 6))
   editor = ClusterEditor(X, labels, [[0, 1], [0, 2]], ax=axes)

.. code-block:: python

   figure, ax = plt.subplots()
   scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10")
   editor = ClusterEditor.from_scatter(scatter, labels)

``from_scatter`` keeps the colours and markers of your plot. Its points must be in the same order as
the labels.

To save a clean picture without the buttons:

.. code-block:: python

   editor.disconnect()       # ends the editing
   figure.savefig("clusters.png")
