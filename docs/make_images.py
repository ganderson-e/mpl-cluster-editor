"""Take the screenshots for the documentation, without opening a window."""

import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import NavigationToolbar2

from cluster_editor import ClusterEditor, clustering_name


def make_data():
    """Four waves over time with scattered noise, and two clusterings of them."""
    rng = np.random.default_rng(1)
    wave = np.repeat([0, 1, 2, 3, -1], [110, 110, 110, 110, 40])
    time = rng.uniform(0, 10, len(wave))
    signal = np.sin(time + wave) + 2 * wave + rng.normal(scale=0.12, size=len(wave))
    signal[wave == -1] = rng.uniform(-2, 8, 40)
    angle = np.cos(0.7 * time) + 0.3 * wave
    fine = wave
    coarse = np.where(wave > 1, wave - 1, wave)
    return np.column_stack([time, signal, angle]), fine, coarse


def noise_share(X, labels):
    return (labels == -1).mean()


def cluster_count(X, labels):
    return len(set(labels) - {-1})


def largest_cluster(X, labels):
    return np.bincount(labels[labels >= 0]).max()


def spread(X, labels):
    return np.mean([X[labels == label].std() for label in set(labels) - {-1}])


def main(folder):
    folder = pathlib.Path(folder)
    folder.mkdir(exist_ok=True)
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    warnings.filterwarnings("ignore", message="The matplotlib backend")

    X, fine, coarse = make_data()
    clusterings = {clustering_name("hdbscan", min_cluster_size=15): fine,
                   clustering_name("optics", xi=0.05): coarse}
    metrics = {"Noise share": noise_share, "Clusters": cluster_count,
               "Largest cluster": largest_cluster, "Spread": spread}
    editor = ClusterEditor(X, clusterings, [["time", "signal"], ["time", "angle"]],
                           columns=["time", "signal", "angle"], name="waves",
                           metrics=metrics)
    figure = plt.gcf()
    NavigationToolbar2(figure.canvas)   # for the Pan and Box zoom buttons
    editor.mode = "view"

    def save(name):
        editor.scores   # wait for them
        figure.savefig(folder / f"{name}.png", dpi=110)

    save("viewer")

    editor.mode = "edit"
    half_wave = np.flatnonzero((X[:, 0] > 5) & (fine == 2))
    editor.select(half_wave)
    save("editor")
    editor.mode = "view"
    editor.select([])

    editor._press_button("metrics")
    save("metrics")
    editor._close_menu()

    editor.color_by("angle")
    editor.lines = True
    save("lines")
    editor.lines = False
    editor._press_button("scale")
    save("scale")
    editor._close_menu()
    editor.color_by()

    second = editor._axes[1]
    editor._note_views()   # the view to go back to
    second.set_xlim(2, 7)
    second.set_ylim(-1.2, 1)
    editor._note_views()
    editor._set_tool("box")
    save("zoom")
    editor._set_tool(None)
    editor.zoom_to()

    editor.mode = "edit"
    editor.select(half_wave)
    editor.assign_new()
    editor._press_button("save")
    editor._save_as = "split"
    editor._draw_save_box()
    save("save")

    plt.close(figure)
    plt.switch_backend(backend)


if __name__ == "__main__":
    main(pathlib.Path(__file__).parent / "images")
