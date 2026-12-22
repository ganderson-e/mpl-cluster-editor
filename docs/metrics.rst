Metrics
=======

A metric is a function that takes ``(X, labels)`` and returns one number. Pass your metrics as a dict of
name to function:

.. code-block:: python

   from sklearn.metrics import silhouette_score


   def silhouette(X, labels):
       keep = labels != -1                  # leave out noise
       return silhouette_score(X[keep], labels[keep])


   def noise_share(X, labels):
       return (labels == -1).mean()


   editor = ws.edit(metrics={"Silhouette": silhouette, "Noise share": noise_share})

``X``
   An array of decimal numbers with one row per point. It has every column that holds numbers, or only
   those in ``metric_columns``. Give the columns that you clustered on.

``labels``
   An array of whole numbers, with ``-1`` for noise. Noise is included, so leave it out yourself if the
   metric should ignore it.

A function that already has this form can go in as it is, such as ``{"DBCV": dbcv.dbcv}``.

When they run
-------------

The metrics on show run when the window opens and after every change of the labels, including undo and
redo. They run in the background. If the labels change again meanwhile, they run once more for the newest
labels.

If a metric raises an error, the window shows the message in place of the score, and the other metrics
go on. This often happens when only one cluster is left.

Many metrics
------------

Only the metrics on show are calculated. At the start these are the first three, or the ones you name:

.. code-block:: python

   editor = ws.edit(metrics={"Silhouette": silhouette, "Noise share": noise_share},
                    shown_metrics=["Noise share"])

Show or hide others with the **Metrics** button, or from code:

.. code-block:: python

   editor.shown_metrics = ["Silhouette", "Noise share"]
   editor.scores       # waits for them, and returns a dict of name to score

Windows and extra processes
---------------------------

Some metrics start extra Python processes, ``dbcv`` among them. On Windows, put the code of your script
under this line, or each of those processes runs the whole script again:

.. code-block:: python

   if __name__ == "__main__":
       editor = ws.edit(metrics={"Silhouette": silhouette})
       plt.show()

Notebooks do not need it.
