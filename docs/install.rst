Install
=======

.. code-block:: shell

   pip install "git+https://github.com/ganderson-e/mpl-cluster-editor"

This needs git and matplotlib 3.7 or newer. It is tested on Python 3.11 to 3.15. These are optional:

- ``pandas``, to use DataFrames
- ``ipympl``, to use the window in Jupyter
- ``scikit-learn``, to run ``workspace_demo.py``

pip only installs a newer copy if the version number has gone up. To update anyway:

.. code-block:: shell

   pip install --force-reinstall --no-deps "git+https://github.com/ganderson-e/mpl-cluster-editor"

Where the window opens
----------------------

The editor needs an interactive matplotlib figure.

Scripts
   Work as they are. Call ``plt.show()`` after you make the editor. The script waits
   there until you close the window.

Jupyter
   Run ``%matplotlib widget`` in a cell before you make the editor. This needs ``ipympl``.

Spyder
   Run ``%matplotlib qt`` first.

Build these pages
-----------------

In the folder of the repository, with the Python environment that you use for the editor:

.. code-block:: shell

   pip install -r docs/requirements.txt
   python -m sphinx docs docs/_build

Then open ``docs/_build/index.html``. The build takes the screenshots again, so they always
show the current window. Neither the pages nor the screenshots go into git.
