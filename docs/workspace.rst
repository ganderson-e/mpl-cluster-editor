Working with a workspace
========================

A workspace is a folder that keeps your datasets, their clusterings and your edits together. You put
data in from code, edit in the window, and everything is still there next time.

A complete script
-----------------

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn.cluster import HDBSCAN, OPTICS
   from cluster_workspace import Workspace


   def noise_share(X, labels):      # a metric takes (X, labels) and returns one number
       return (labels == -1).mean()


   if __name__ == "__main__":
       rng = np.random.default_rng(0)
       spikes = np.vstack([rng.normal(centre, 1, size=(100, 3)) for centre in (0, 6, 12)])

       ws = Workspace("clusterings")
       for algorithm, method, params in [
               ("hdbscan", HDBSCAN, {"min_cluster_size": 15, "min_samples": 5}),
               ("optics", OPTICS, {"min_samples": 10, "xi": 0.05})]:
           labels = method(**params).fit_predict(spikes)
           ws.add("spikes", spikes, labels, algorithm, params,
                  columns=["width", "height", "depth"])

       editor = ws.edit(metrics={"Noise share": noise_share},
                        views=[["width", "height"], ["width", "depth"]])
       plt.show()                   # waits until you close the window
       print(ws)                    # what is in the workspace now

The line ``if __name__ == "__main__":`` matters on Windows if a metric starts extra Python processes,
as ``dbcv`` does. Without it, each of them would run your whole script again.

Open a workspace
----------------

.. code-block:: python

   ws = Workspace("clusterings")

The folder is created if it does not exist. A relative path starts from the folder that Python runs
in, so use a full path if you run scripts from different places.

Add data and labels
-------------------

.. code-block:: python

   ws.add("waves", X, labels, "hdbscan", {"min_cluster_size": 30})

``name``
   What to call the dataset, here ``"waves"``.

``X``
   An array or DataFrame with one row per point. For an array, ``columns=["a", "b", ...]`` names
   the columns. A DataFrame has its own names, and may have columns of text or dates.

``labels``
   One whole number per row, with ``-1`` for noise.

``algorithm`` and ``params``
   What made the labels. They become the name of the clustering, see below. If you leave them out,
   the clustering is called ``original``.

To add another clustering of the same data, call ``add`` again with the same ``X``. To add several at
once, pass a dict, and write the names with ``clustering_name``:

.. code-block:: python

   from cluster_workspace import clustering_name

   ws.add("waves", X, {
       clustering_name("optics", xi=0.05): other_labels,
       clustering_name("dbscan", eps=0.3): more_labels,
   })

You can leave the ``add`` lines in your script. Adding the same thing again does nothing. Adding
something different under a name that is taken raises an error, so nothing is lost by accident. To
replace the labels of a clustering, for example after you changed the code that makes them:

.. code-block:: python

   ws.add("waves", X, new_labels, "hdbscan", {"min_cluster_size": 30}, replace=True)

To replace the data itself, remove the dataset first.

Names
-----

A clustering is called ``{dataset}-{algorithm}[parameters]``, with the parameters in alphabetical
order. Your edited versions add ``-edited`` and the name you type:

.. code-block:: text

   spikes-hdbscan[min_cluster_size=15,min_samples=5]
   spikes-hdbscan[min_cluster_size=15,min_samples=5]-edited
   spikes-hdbscan[min_cluster_size=15,min_samples=5]-edited-merged

Characters that file names cannot have become ``_`` in parameters and in the names you type. In the
name of a dataset they raise an error.

Open the window
---------------

.. code-block:: python

   editor = ws.edit()                       # everything in the workspace
   editor = ws.edit("waves")                # one dataset, with all its clusterings
   editor = ws.edit(["spikes", "waves"])    # these, in this order
   plt.show()

Pass options here to choose the graphs, colours and metrics: see :doc:`configure`. They are not stored
in the workspace, so pass them each time.

Saving from the window adds your version to the workspace. If you close the window with unsaved edits,
they are kept under a name that ends in ``-edited-unsaved``.

Read it back
------------

.. code-block:: python

   print(ws)                     # lists everything
   ws.datasets                   # the same as a dict of dataset: list of clusterings
   ws.data("waves")              # the array or DataFrame, as you added it
   ws.labels("waves", "optics[xi=0.05]")    # an array of whole numbers

The name for ``labels`` is the one in ``ws.datasets``, so without the dataset and its dash.

Save or remove from code
------------------------

.. code-block:: python

   name, path = ws.save_labels("waves", "by hand", labels)   # adds a number if taken
   ws.remove("waves", name)                                  # one clustering
   ws.remove("waves")                                        # a dataset and all its clusterings

``remove`` deletes the files and cannot be undone.

What is in the folder
---------------------

.. code-block:: text

   clusterings/
     .gitignore
     waves/
       data.npz
       labels/
         hdbscan[min_cluster_size=30].npy
         hdbscan[min_cluster_size=30]-edited-merged.npy

numpy can read these files, and loading them never runs code from them. A new workspace has a
``.gitignore`` that keeps your data out of git. Delete that file if you want it in your repository.
