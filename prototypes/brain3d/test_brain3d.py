# ruff: noqa: D102, D103, D105, D205, D401, B905
# (a prototype outside the package; the docstring rules apply once it moves to src/)
"""Computational tests: coordinates, transforms, edge geometry, cameras. No rendering."""

import brain3d as b
import numpy as np
import pytest


def test_missing_nodes_are_listed():
    pos = b.positions({"A": (0, 0, 0)}, coordinate_space="mni305", position_source="atlas")
    with pytest.raises(ValueError, match=r"\['B', 'C'\]"):
        pos.array(["A", "B", "C"])


def test_unsupported_space_and_source_raise():
    with pytest.raises(ValueError, match="Unsupported coordinate space"):
        b.positions({"A": (0, 0, 0)}, coordinate_space="talairach", position_source="atlas")
    with pytest.raises(ValueError, match="Unknown position_source"):
        b.positions({"A": (0, 0, 0)}, coordinate_space="mni305", position_source="guess")


def test_mni152_to_mni305_matches_the_freesurfer_example():
    # FreeSurfer wiki CoordinateSystems 8b: (10, -20, 35) -> (9.3131, -21.5849, 33.8345)
    pos = b.positions({"X": (10, -20, 35)}, coordinate_space="mni152",
                      position_source="illustrative")
    moved = b.to_space(pos, "mni305")
    assert np.allclose(moved.xyz["X"], (9.3131, -21.5849, 33.8345), atol=1e-3)
    assert moved.position_source["X"] == "illustrative"
    assert "approximate" in moved.provenance["X"]


def test_no_reverse_transform_and_no_mixing():
    pos = b.positions({"X": (0, 0, 0)}, coordinate_space="mni305", position_source="atlas")
    with pytest.raises(ValueError, match="No transform"):
        b.to_space(pos, "mni152")
    other = b.positions({"Y": (0, 0, 0)}, coordinate_space="mni152", position_source="subject")
    with pytest.raises(ValueError, match="different spaces"):
        b.merge(pos, other)


@pytest.mark.parametrize("d", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 2, -0.5), (-3, 0.2, 0.1)])
def test_bend_is_perpendicular_and_visible_in_all_views(d):
    directions = [c[0] for c in b.CAMERAS.values()]
    o = b.bend_direction(d, directions)
    assert abs(np.dot(o, d) / np.linalg.norm(d)) < 1e-9
    assert np.isclose(np.linalg.norm(o), 1.0)
    # never parallel to a viewing axis
    assert min(np.sqrt(1 - np.dot(o, a) ** 2) for a in directions) > 0.5


def test_reciprocal_edges_bend_to_opposite_sides_and_keep_their_ends():
    p, q = np.array([0.0, 0.0, 0.0]), np.array([40.0, 10.0, 5.0])
    directions = [c[0] for c in b.CAMERAS.values()]
    ab = b.edge_path(p, q, i=0, j=1, directed=True, view_directions=directions)
    ba = b.edge_path(q, p, i=1, j=0, directed=True, view_directions=directions)
    assert np.allclose(ab[0], p) and np.allclose(ab[-1], q)
    assert np.allclose(ba[0], q) and np.allclose(ba[-1], p)
    mid_ab, mid_ba = ab[len(ab) // 2], ba[len(ba) // 2]
    centre = (p + q) / 2
    assert np.dot(mid_ab - centre, mid_ba - centre) < 0  # opposite sides
    straight = b.edge_path(p, q, i=0, j=1, directed=False, view_directions=directions)
    assert np.allclose(straight[len(straight) // 2], centre)


def test_cameras_are_orthogonal_views_with_perpendicular_up():
    directions = np.array([c[0] for c in b.CAMERAS.values()])
    assert np.allclose(np.abs(directions @ directions.T), np.eye(3))
    for direction, up in b.CAMERAS.values():
        assert np.dot(direction, up) == 0


def test_left_view_puts_anterior_on_the_left():
    direction, up = b.CAMERAS["left"]
    screen = b.project(np.array([[0, 50.0, 0], [0, -50.0, 0]]), direction, up)
    assert screen[0, 0] < screen[1, 0]  # anterior point is further left
