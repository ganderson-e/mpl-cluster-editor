Using the window
================

Everything has a button. Many things also have a key, which you never have to use.
The **Help** button, or the ``?`` key, shows a short list of the controls in the window.

.. image:: images/editor.png
   :alt: The window in editor mode, with part of a cluster selected

From top to bottom, the window has:

- the buttons
- the scores of your metrics, if you gave any
- the graphs, with the search box and the legend at their right
- a line of text that says what just happened or what you can do next

A greyed-out button has nothing to do at the moment. **Zoom to selected**, for example, needs a
selection.

Viewer and editor mode
----------------------

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Button
     - Key
     - What it does
   * - **View**
     - ``e``
     - Viewer mode. Nothing can change a label. The window opens in this mode.
   * - **Edit**
     - ``e``
     - Editor mode. The buttons that change labels appear.

The key switches between the two.

Find a cluster
--------------

The legend lists the clusters with their number of points.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Action
     - What it does
   * - Click a cluster in the legend
     - Highlights it, which also selects its points. In editor mode with points selected, it
       :ref:`moves them <move-points>` instead.
   * - Type a number
     - Searches: the legend lists only the clusters whose number contains it. The search box above
       the legend shows what you typed.
   * - ``Enter`` after a number
     - In viewer mode, highlights that cluster and zooms to it. In editor mode, selects it, or
       moves the selected points to it.
   * - ``Backspace``, ``Esc``
     - Corrects or cancels the search.
   * - Mouse wheel over the legend
     - Scrolls a long legend. Clicking its "more" rows does the same.
   * - Point at a dot
     - Shows its cluster, and its value when the points are coloured by a column.

Select points
-------------

Points you select in one graph are selected in all of them. Selecting works in both modes.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Action
     - What it does
   * - Drag around points
     - Selects the points inside the loop, instead of the ones selected before.
   * - Click a point
     - Selects only the point nearest to the pointer.
   * - Click an empty place in a graph
     - Clears the selection.
   * - ``Shift`` + drag or click
     - Adds to the selection.
   * - ``Ctrl`` + drag or click
     - Removes from the selection.
   * - **Select** (editor mode)
     - Chooses whether dragging and clicking replace, add to or remove from the selection, so that
       you do not have to hold a key.
   * - **Clear**, or ``Esc``
     - Clears the selection. ``Esc`` first stops **Pan** or **Box zoom** and then cancels a search,
       if one of them is on.

.. _move-points:

Move points to another cluster
------------------------------

Click **Edit** first and select some points. Then:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Action
     - What it does
   * - Click a cluster in the legend
     - Moves the points there. This includes the rows for noise and for a new cluster.
   * - Type a number, then ``Enter``
     - Moves the points to the cluster with that number, which may be a new one.
   * - **New cluster**, or ``n``
     - Moves the points to a new cluster. It gets the next free number after the highest one.
   * - **Noise**, or ``x``
     - Marks the points as noise (``-1``).
   * - **Undo**, or ``u`` or ``Ctrl+Z``
     - Takes back the last move and selects its points again. You can go back to the start.
   * - **Redo**, or ``U`` or ``Ctrl+Y``
     - Repeats a move that you took back.

To rename or merge a whole cluster, click it in the legend and then click the cluster to move it to.
The labels you passed in never change. Undo, redo and the scores are separate for each clustering.

Zoom
----

.. image:: images/zoom.png
   :alt: Two graphs, one zoomed in with buttons to undo or reset its zoom

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Action
     - What it does
   * - **Box zoom**, or ``o``, then drag a box on any graph
     - Zooms that graph to the box. With the right mouse button, zooms out. This tool stays on.
   * - **Pan**, or ``p``, then drag a graph
     - Moves what the graph shows. Dragging with the right mouse button stretches or shrinks the
       axes. This tool stays on.
   * - Mouse wheel over a graph
     - Zooms that graph in or out around the pointer.
   * - **Undo zoom** above a graph, or ``b`` while pointing at it
     - Takes back the last zoom or pan of that graph, one action at a time. See below.
   * - **Reset zoom** above a graph, or ``h`` while pointing at it
     - Shows all of that graph again. The button appears once the graph is zoomed.
   * - **Zoom to selected**, or ``z``
     - Zooms to the selected points or the highlighted cluster. The key also works after you type a
       cluster number, or while you point at a dot, for the cluster of that dot.
   * - **Zooms**
     - Chooses whether zooming to points or a cluster moves all graphs or only one.
   * - **Zoom out**, or ``Z``
     - Shows everything again in every graph.

While **Pan** or **Box zoom** is on, its button is blue and dragging does not select points. To stop,
click the button again, or press its key again or ``Esc``.

These two are the tools of matplotlib's own toolbar, so you can switch them on and off there too. The
toolbar's home button resets every graph. If your matplotlib settings hide the toolbar, use the
mouse wheel instead.

Each graph remembers its own zooming. **Undo zoom** takes back a box zoom, a pan, a zoom to points or
a cluster, a zoom out and a reset, whether you used a button, a key or the toolbar. Turning the mouse
wheel counts as one action until you pause for a second. Undoing a zoom never changes a label, and
**Undo** never changes the zoom.

Colours, scales and lines
-------------------------

Every clustered point is a dot and noise is an "x". Each cluster keeps its colour while you edit.
There are 24 colours, so cluster 24 has the colour of cluster 0.

.. image:: images/scale.png
   :alt: The list of colour scales with a preview of each

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Button
     - Key
     - What it does
   * - **Colour**
     - ``c``, ``C``
     - Colours the points by the value of a column, or by cluster. The keys go to the next or
       previous column. A colour bar shows the values. Its ends are the 1st and 99th percentile, so
       that one extreme value does not give all others the same colour.
   * - **Scale**
     -
     - Appears while points are coloured by a column. Picks the colours for the values, such as
       rainbow or rainbow reversed. **Reverse** swaps the ends of the current scale. The list
       has every matplotlib colour scale: scroll, or type part of a name.
   * - **Lines**
     - ``l``
     - Joins the points of each cluster with a line, in order of their x value. The lines have the
       cluster's colour, also while the points are coloured by a column. Noise is not joined.
       Clusters with selected points stand out.

.. image:: images/lines.png
   :alt: Points coloured by a column, with a line for each cluster

Graphs
------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Action
     - What it does
   * - Click the name of an axis
     - Opens a list of columns to show on that axis instead.
   * - **Add graph**
     - Adds a graph, up to 12.
   * - **Remove** above a graph
     - Removes it. The last graph cannot be removed.

These are not available if you gave the editor your own axes.

Metrics
-------

.. image:: images/metrics.png
   :alt: The list of metrics, with check marks for the ones on show

**Metrics** opens a list where you click the metrics to show or hide. **Show all** and **Hide all**
are at the top. Hidden metrics are not calculated. The list stays open until you click outside it or
press ``Esc``.

The score is shown in bold. After it come the score before the last change and the one at the start,
if they differ. The scores are calculated in the background, so you can go on working.
See :doc:`metrics` for how to pass your own.

Datasets and clusterings
------------------------

If there are several, the name of the one on show is the first button.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Action
     - What it does
   * - Click the name
     - Opens a list of all datasets and clusterings.
   * - ``d``, ``D``
     - Goes to the next or previous one.

Clusterings of the same data share the zoom, graphs, colours and selection, so you can compare
them by switching back and forth.

Save
----

.. image:: images/save.png
   :alt: The box that asks for a name

Click **Save**, or press ``s``. Type a name for your version or leave it out, then click **Save** in
the box or press ``Enter``. **Cancel**, ``Esc`` or a click outside the box closes it.

- In a window opened by a :doc:`workspace <workspace>`, your version becomes a new clustering there.
  The one you started from goes back to how it was.
- Otherwise it becomes a CSV file in the folder that Python runs in, with the columns ``row``,
  ``original_label`` and ``edited_label``.

An earlier save is never overwritten: if the name is taken, a number is added.

If you close a workspace window without saving, your edits are kept as a clustering whose name ends
in ``-edited-unsaved``. Without a workspace, read ``editor.labels`` after you close the window, or
your edits are lost.

Lists
-----

All lists in the window work the same way: click a name to pick it, type to filter, press ``Enter``
to pick the first one, scroll with the mouse wheel or the arrow keys, and press ``Esc`` or click
elsewhere to close.

All keys
--------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - What it does
   * - ``0`` to ``9``
     - Search for a cluster number
   * - ``Enter``
     - Go to that cluster, or move the selected points to it
   * - ``Backspace``
     - Remove the last digit of the search
   * - ``Esc``
     - Cancel what is open, stop a tool, or clear the selection
   * - ``e``
     - Viewer or editor mode
   * - ``n``, ``x``
     - Move the selected points to a new cluster, or to noise
   * - ``u``, ``Ctrl+Z``
     - Undo
   * - ``U``, ``Ctrl+Y``
     - Redo
   * - ``z``, ``Z``
     - Zoom to the selected points, zoom out
   * - ``b``
     - Undo the last zoom of the graph under the pointer
   * - ``h``
     - Reset the zoom of the graph under the pointer
   * - ``p``, ``o``
     - Pan or box zoom, on or off
   * - ``c``, ``C``
     - Colour by the next or previous column
   * - ``l``
     - Lines
   * - ``d``, ``D``
     - Next or previous dataset or clustering
   * - ``s``
     - Save
   * - ``?``
     - Help

Matplotlib's other keys keep working. For example, ``q`` closes the window and ``Ctrl+S`` saves a
picture of it.
