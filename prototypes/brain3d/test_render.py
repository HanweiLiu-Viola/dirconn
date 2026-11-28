# ruff: noqa: D102, D103, D105, D205, D401, B905
# (a prototype outside the package; the docstring rules apply once it moves to src/)
"""Rendering integration tests: the scene is drawn off screen and every view must be a real,
non-empty image. Run on Linux CI with Xvfb, EGL or OSMesa; the PNGs go to $RENDER_OUT.
"""

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.image
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

import brain3d as b  # noqa: E402
import scene  # noqa: E402

VIEWS = ["left", "superior", "anterior"]
RED_HALF = mpl.colors.ListedColormap(mpl.colormaps["RdBu_r"](np.linspace(0.5, 1.0, 256)))
OUT = Path(os.environ.get("RENDER_OUT", "render-out"))
# a small network: 0 <-> 1 reciprocal, 0 -> 3 and 1 -> 3 one way
EDGES = [(0, 1, 0.66), (1, 0, 0.02), (0, 3, 0.40), (1, 3, 0.12)]
COLOURS = ["#cd3e4e", "#4682b4", "#cd3e4e", "#9a9a9a"]


def check_and_save(images, window_class, name):
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"render window class: {window_class}")
    stats = {view: summary(image) for view, image in images.items()}
    for view, image in images.items():  # save every view before any assertion
        print(f"{name} {view}: {image.shape}, drawn {stats[view][0]:.3f}, "
              f"red {stats[view][1]:.4f}")
        matplotlib.image.imsave(OUT / f"{name}_{view}.png", image[..., :3].astype(np.uint8))
    for view, image in images.items():
        assert image.ndim == 3 and image.shape[0] > 100 and image.shape[1] > 100
        assert stats[view][0] > 0.10, f"{view}: the brain surface is missing"
        assert stats[view][1] > 0.0005, f"{view}: no edge colour found"


def summary(image):
    """Share of pixels drawn (not white) and of red pixels (edges)."""
    rgb = image[..., :3].astype(int)
    return (rgb < 245).any(axis=2).mean(), ((rgb[..., 0] - rgb[..., 2]) > 60).mean()


@pytest.mark.parametrize("peeling", [True, False], ids=["peeling", "no-peeling"])
@pytest.mark.parametrize("opacity", [0.13, 1.0], ids=["translucent", "opaque"])
@pytest.mark.parametrize("silhouettes", [True, False], ids=["outlines", "no-outlines"])
def test_diagnose_settings(peeling, opacity, silhouettes):
    """Not a check: records which settings draw the surface on this backend."""
    brain = pv.ParametricEllipsoid(68, 85, 60).translate((0, -18, 15))
    xyz = np.array([[-8.0, -55, 40], [-40, -25, 50], [-15, 30, 50], [-12, -14, -7]])
    images, window_class = scene.render_scene(
        [brain], xyz, COLOURS, EDGES, directed=True, cmap=RED_HALF,
        norm=mpl.colors.Normalize(0, 1), view_names=["left"], depth_peeling=peeling,
        brain_opacity=opacity, silhouettes=silhouettes)
    drawn, red = summary(images["left"])
    tag = f"{'peel' if peeling else 'nopeel'}_{opacity}_{'sil' if silhouettes else 'nosil'}"
    print(f"DIAG {window_class} {tag}: drawn {drawn:.3f}, red {red:.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    matplotlib.image.imsave(OUT / f"diag_{tag}.png", images["left"][..., :3].astype(np.uint8))


def test_synthetic_scene_renders():
    brain = pv.ParametricEllipsoid(68, 85, 60).translate((0, -18, 15))
    xyz = np.array([[-8.0, -55, 40], [-40, -25, 50], [-15, 30, 50], [-12, -14, -7]])
    images, window_class = scene.render_scene(
        [brain], xyz, COLOURS, EDGES, directed=True, cmap=RED_HALF,
        norm=mpl.colors.Normalize(0, 1), view_names=VIEWS)
    check_and_save(images, window_class, "synthetic")


@pytest.mark.skipif("FSAVERAGE_SUBJECTS_DIR" not in os.environ,
                    reason="needs the fsaverage subject (mne.datasets.fetch_fsaverage)")
def test_fsaverage_scene_renders():
    subjects_dir = os.environ["FSAVERAGE_SUBJECTS_DIR"]
    names = ["precuneus-lh", "postcentral-lh", "superiorfrontal-lh", "STN-L"]
    pos = b.merge(
        b.dk_template_positions(names[:3], subjects_dir),
        b.to_space(b.positions({"STN-L": (-12.0, -13.0, -6.0)}, coordinate_space="mni152",
                               position_source="illustrative"), "mni305"),
    )
    images, window_class = scene.render_scene(
        scene.fsaverage_meshes(subjects_dir), pos.array(names), COLOURS, EDGES, directed=True,
        cmap=RED_HALF, norm=mpl.colors.Normalize(0, 1), view_names=VIEWS)
    check_and_save(images, window_class, "fsaverage")
