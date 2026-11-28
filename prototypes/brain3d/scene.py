# ruff: noqa: D102, D103, D105, D205, D401, B905
# (a prototype outside the package; the docstring rules apply once it moves to src/)
"""Rendering part of the 3D brain plot prototype: one PyVista scene, photographed by several
orthographic cameras. Kept apart from brain3d.py, which needs no display.
"""

import brain3d as b
import numpy as np
import pyvista as pv

NODE_RADIUS = 3.2  # mm
HEAD = 6.0  # mm, arrow head length
OUTLINE = {"color": "#303030", "line_width": 1.2}
# depth peeling is off by default: with it, Mesa (EGL, OSMesa and Xvfb on Linux CI) drops the
# translucent surface entirely; plain alpha blending draws it on every backend (CI run 46193570271)


def render_scene(meshes, xyz, colours, edges, *, directed, cmap, norm, view_names,
                 window=(900, 720), parallel_scale=88.0, focal=(0.0, -18.0, 15.0),
                 depth_peeling=False, brain_opacity=0.13, silhouettes=True):
    """Return {view: RGB image} and the name of the VTK render window class that drew them."""
    directions = [b.CAMERAS[v][0] for v in view_names]
    outline = OUTLINE if silhouettes else None
    plotter = pv.Plotter(off_screen=True, window_size=window)
    plotter.set_background("white")
    if depth_peeling:
        plotter.enable_depth_peeling(number_of_peels=10)
    plotter.enable_parallel_projection()
    for mesh in meshes:
        plotter.add_mesh(mesh, color="#c8c8c8", opacity=brain_opacity, smooth_shading=True,
                         specular=0.15)
    for i, j, value in sorted(edges, key=lambda e: e[2]):
        curve = b.edge_path(xyz[i], xyz[j], i=i, j=j, directed=directed,
                            view_directions=directions)
        start = np.linalg.norm(curve - xyz[i], axis=1) >= NODE_RADIUS + 0.6
        end = np.linalg.norm(curve - xyz[j], axis=1)
        body = curve[start & (end >= NODE_RADIUS + 0.6 + (HEAD if directed else 0.0))]
        radius = 0.45 + 1.1 * norm(value)
        colour = cmap(norm(value))[:3]
        plotter.add_mesh(pv.lines_from_points(body).tube(radius=radius, n_sides=18), color=colour,
                         smooth_shading=True, silhouette=outline)
        if directed:
            tip = curve[start & (end >= NODE_RADIUS + 0.6)][-1]
            direction = (tip - body[-1]) / np.linalg.norm(tip - body[-1])
            plotter.add_mesh(pv.Cone(center=tip - direction * HEAD / 2, direction=direction,
                                     height=HEAD, radius=max(1.8, 2.3 * radius), resolution=32),
                             color=colour, smooth_shading=True, silhouette=outline)
    for p, colour in zip(xyz, colours):  # nodes last, outlined, opaque
        plotter.add_mesh(pv.Sphere(radius=NODE_RADIUS, center=p, theta_resolution=32,
                                   phi_resolution=32), color=colour, smooth_shading=True,
                         specular=0.3, silhouette=outline)
    focal = np.asarray(focal, float)
    images = {}
    for view in view_names:
        direction, up = b.CAMERAS[view]
        plotter.camera_position = [tuple(focal + 400 * np.array(direction)), tuple(focal), up]
        plotter.camera.parallel_scale = parallel_scale
        plotter.render()
        images[view] = plotter.screenshot(return_img=True)
    window_class = plotter.render_window.GetClassName()
    plotter.close()
    return images, window_class


def fsaverage_meshes(subjects_dir):
    """The two pial surfaces of fsaverage (MNI305), halved in triangles for speed."""
    import mne

    meshes = []
    for hemi in ("lh", "rh"):
        rr, tris = mne.read_surface(f"{subjects_dir}/fsaverage/surf/{hemi}.pial")
        faces = np.c_[np.full(len(tris), 3), tris].ravel()
        meshes.append(pv.PolyData(rr, faces).decimate(0.5))
    return meshes
