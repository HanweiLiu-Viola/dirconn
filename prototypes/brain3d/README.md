# 3D brain plot prototype (not part of the package)

A prototype of the directed-connectivity plot on the fsaverage surface, kept outside `src/` until
it passes. `brain3d.py` holds what needs no display (positions with their space and source,
the MNI152 to MNI305 affine, edge geometry, cameras) and `test_brain3d.py` tests it.
`scene.py` draws one PyVista scene with three orthographic cameras; `test_render.py` checks that
it renders off screen.

The workflow `.github/workflows/brain3d-headless.yml` runs the computational tests, then the
rendering tests on Linux with three headless backends (Xvfb, EGL, OSMesa), with PyVista and VTK
pinned there only. The rendered views are uploaded as artifacts.
