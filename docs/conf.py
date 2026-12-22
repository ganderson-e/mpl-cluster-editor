"""Sphinx settings. Build the pages with: python -m sphinx docs docs/_build"""

import pathlib
import sys

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import make_images  # noqa: E402

project = "mpl-cluster-editor"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
exclude_patterns = ["_build"]
html_theme = "furo"
html_title = "mpl-cluster-editor"
html_show_copyright = False
autodoc_member_order = "bysource"
autodoc_typehints = "none"
napoleon_use_ivar = True


def setup(app):
    """Take the screenshots again at every build, so that they show the current window."""
    app.connect("builder-inited", lambda app: make_images.main(HERE / "images"))
