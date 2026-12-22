Quick start
===========

This makes some data and opens it in the window. Replace ``X`` and ``labels`` with your own.

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   from cluster_workspace import Workspace

   rng = np.random.default_rng(0)
   X = np.vstack([rng.normal(centre, 1, size=(100, 3)) for centre in (0, 5, 10)])
   labels = np.repeat([0, 1, 2], 100)

   ws = Workspace("clusterings")      # a folder, created if it is missing
   ws.add("spikes", X, labels, "hdbscan", {"min_cluster_size": 15})

   editor = ws.edit()
   plt.show()

``X``
   An array or DataFrame with one row per point.

``labels``
   One whole number per row, in the same order, with ``-1`` for noise. It is copied and never
   changed.

In the window:

1. Click a cluster in the legend to highlight it.
2. Click **Edit**, then drag around some points to select them.
3. Click another cluster in the legend to move them there.
4. Click **Save**, type a name if you like, and click **Save** again.

Your version is now in the workspace beside the original. After you close the window, or in
another script, load it with its name:

.. code-block:: python

   ws = Workspace("clusterings")
   print(ws)      # lists everything in it

.. code-block:: python
   :class: needs-save

   new_labels = ws.labels("spikes", "hdbscan[min_cluster_size=15]-edited")

``workspace_demo.py`` in the repository is a longer example, with two datasets, two clustering
algorithms and five metrics. It needs scikit-learn.
