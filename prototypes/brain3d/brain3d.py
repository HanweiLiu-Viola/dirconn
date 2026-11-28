# ruff: noqa: D102, D103, D105, D205, D401, B905
# (a prototype outside the package; the docstring rules apply once it moves to src/)
"""Computational part of the 3D brain plot: positions with their provenance, coordinate spaces,
edge geometry and cameras. No rendering here, so it is tested without a display.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# coordinate spaces, all in millimetres
SPACES = {
    "mni305": "MNI305 = fsaverage surface RAS (mm)",
    "mni152": "MNI152 (mm)",
}
POSITION_SOURCES = ("subject", "atlas", "illustrative")
# FreeSurfer wiki "CoordinateSystems", item 8: MNI305 -> MNI152, an affine registration between
# the two templates (so any result is approximate). MNI152 -> MNI305 is its exact inverse: the
# matrix printed under item 8b is the inverse rounded to 4 decimals, and only the exact inverse
# reproduces the wiki's 8b example to 1e-4 mm (checked).
MNI305_TO_152 = np.array([[0.9975, -0.0073, 0.0176, -0.0429],
                          [0.0146, 1.0009, -0.0024, 1.5496],
                          [-0.0130, -0.0093, 0.9971, 1.1840],
                          [0.0, 0.0, 0.0, 1.0]])
TRANSFORMS = {
    ("mni152", "mni305"): (
        np.linalg.inv(MNI305_TO_152),
        "affine MNI152->MNI305, inverse of FreeSurfer CoordinateSystems item 8 (approximate)",
    ),
}
# camera: direction from the focal point to the camera, and the view-up vector
CAMERAS = {
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "superior": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "anterior": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
}


@dataclass(frozen=True)
class NodePositions:
    """Node coordinates in one declared space, each with where it came from."""

    xyz: dict
    coordinate_space: str
    position_source: dict
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.coordinate_space not in SPACES:
            raise ValueError(f"Unsupported coordinate space {self.coordinate_space!r}; "
                             f"supported: {sorted(SPACES)}.")
        if set(self.position_source) != set(self.xyz):
            raise ValueError("position_source must name exactly the nodes that have coordinates.")
        bad = {k: v for k, v in self.position_source.items() if v not in POSITION_SOURCES}
        if bad:
            raise ValueError(f"Unknown position_source {bad}; use one of {POSITION_SOURCES}.")

    def array(self, names):
        missing = [n for n in names if n not in self.xyz]
        if missing:
            raise ValueError(f"No coordinates for {missing}. Pass them as node positions "
                             f"(the connectivity result does not carry anatomy).")
        return np.array([self.xyz[n] for n in names], float)


def positions(xyz, *, coordinate_space, position_source, provenance=None):
    """position_source is one value for every node or a mapping node -> value."""
    if isinstance(position_source, str):
        position_source = dict.fromkeys(xyz, position_source)
    return NodePositions({k: tuple(map(float, v)) for k, v in xyz.items()}, coordinate_space,
                         dict(position_source), dict(provenance or {}))


def to_space(pos, target):
    if pos.coordinate_space == target:
        return pos
    key = (pos.coordinate_space, target)
    if key not in TRANSFORMS:
        raise ValueError(f"No transform from {pos.coordinate_space!r} to {target!r}.")
    matrix, method = TRANSFORMS[key]
    names = list(pos.xyz)
    points = np.array([pos.xyz[n] for n in names], float)
    moved = (matrix @ np.c_[points, np.ones(len(points))].T).T[:, :3]
    provenance = {n: "; ".join(filter(None, [pos.provenance.get(n), method])) for n in names}
    return NodePositions(dict(zip(names, map(tuple, moved))), target, dict(pos.position_source),
                         provenance)


def merge(*parts):
    spaces = {p.coordinate_space for p in parts}
    if len(spaces) != 1:
        raise ValueError(f"Positions in different spaces {sorted(spaces)}; transform them to one "
                         f"space with to_space() first.")
    xyz, source, provenance = {}, {}, {}
    for p in parts:
        clash = set(xyz) & set(p.xyz)
        if clash:
            raise ValueError(f"Nodes given twice: {sorted(clash)}.")
        xyz.update(p.xyz)
        source.update(p.position_source)
        provenance.update(p.provenance)
    return NodePositions(xyz, spaces.pop(), source, provenance)


def dk_template_positions(names, subjects_dir):
    """Atlas-derived template positions for Desikan-Killiany regions: the vertex at the region's
    centre of mass on the fsaverage white surface, in MNI305. Not subject anatomy.
    """
    import mne

    wanted = set(names)
    labels = mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=Path(subjects_dir),
                                        verbose="ERROR")
    xyz = {}
    for label in labels:
        if label.name in wanted:
            vertex = label.center_of_mass("fsaverage", restrict_vertices=True,
                                          subjects_dir=subjects_dir, surf="white")
            xyz[label.name] = mne.vertex_to_mni(vertex, 0 if label.hemi == "lh" else 1,
                                                "fsaverage", subjects_dir)
    unknown = sorted(wanted - set(xyz))
    if unknown:
        raise ValueError(f"Not Desikan-Killiany regions: {unknown}.")
    note = "DK centre of mass, fsaverage white surface"
    return positions(xyz, coordinate_space="mni305", position_source="atlas",
                     provenance=dict.fromkeys(xyz, note))


# ------------------------------------------------------------------------------ edge geometry
def bend_direction(d, view_directions):
    """Unit vector perpendicular to d whose shortest projection over the given views is longest.
    Depends on the set of views, not on any single view.
    """
    d = np.asarray(d, float) / np.linalg.norm(d)
    helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    axes = [np.asarray(a, float) / np.linalg.norm(a) for a in view_directions]
    best, best_score = u, -1.0
    for angle in np.linspace(0.0, np.pi, 180, endpoint=False):
        o = math.cos(angle) * u + math.sin(angle) * v
        score = min(math.sqrt(max(0.0, 1.0 - float(o @ a) ** 2)) for a in axes)
        if score > best_score:
            best, best_score = o, score
    return best


def edge_path(p0, p1, *, i, j, directed, view_directions, curvature=0.17, n=81):
    """Quadratic Bezier from p0 to p1. Directed: i->j and j->i bend to opposite sides of the same
    plane; undirected: a straight segment.
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    if directed:
        canonical = (p1 - p0) if i < j else (p0 - p1)
        sign = 1.0 if i < j else -1.0
        control = (p0 + p1) / 2 + sign * curvature * np.linalg.norm(p1 - p0) * bend_direction(
            canonical, view_directions)
    else:
        control = (p0 + p1) / 2
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * control + t ** 2 * p1


def project(points, direction, up):
    """Screen coordinates (mm) of 3D points for an orthographic camera."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    up = np.asarray(up, float) / np.linalg.norm(up)
    right = np.cross(up, d)  # camera looks along -d
    return np.c_[points @ right, points @ up]


def reciprocal_separation(xyz, edges, view_names, *, directed=True):
    """For every reciprocal pair: the smallest distance (mm) between the middle halves of the two
    projected curves, per view.
    """
    views = [CAMERAS[v] for v in view_names]
    directions = [c[0] for c in views]
    present = {(i, j) for i, j, _ in edges}
    report = []
    for i, j in sorted(present):
        if i < j and (j, i) in present:
            a = edge_path(xyz[i], xyz[j], i=i, j=j, directed=directed, view_directions=directions)
            b = edge_path(xyz[j], xyz[i], i=j, j=i, directed=directed, view_directions=directions)
            middle = slice(len(a) // 4, 3 * len(a) // 4)
            row = {}
            for name, (direction, up) in zip(view_names, views):
                pa, pb = project(a[middle], direction, up), project(b[middle], direction, up)
                row[name] = float(np.min(np.linalg.norm(pa[:, None] - pb[None], axis=2)))
            report.append(((i, j), row))
    return report
