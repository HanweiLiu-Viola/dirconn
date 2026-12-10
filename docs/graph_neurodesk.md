# Structural connectomes from Neurodesk

This page shows how to analyse a structural connectome made with MRtrix3 in
[Neurodesk](https://neurodesk.org) with the `dirconn-graph` command. dirconn does not
preprocess T1w or diffusion images. MRtrix3 makes the connectivity matrix; dirconn reads it,
tests its graph metrics against a null model and writes the result.

## 1. Make the matrix in Neurodesk

Follow the Neurodesk tutorial "Structural connectivity dMRI"
(<https://neurodesk.org/edu/tutorials/structural-imaging/structuralconnectivity>). As of
2026-12-10 the tutorial uses:

- one subject of the Human Connectome Project (HCP), subject `100307`;
- the modules `mrtrix3/3.0.3`, `fsl/6.0.5.1` and `freesurfer/7.4.1`;
- a SynthSeg parcellation, converted to the node order of MRtrix3 `fs_default.txt` with
  `labelconvert`;
- this command for the matrix (100 000 streamlines with SIFT2 weights):

  ```bash
  tck2connectome tracks_100k.tck nodes_coreg.mif connectome.csv \
      -tck_weights_in sift2_weights.txt -symmetric -zero_diagonal \
      -scale_invnodevol -out_assignments assignments.txt
  ```

The result `connectome.csv` is an 84 × 84 comma-separated matrix. Its rows and columns follow the
order of `fs_default.txt`.

**HCP data.** The HCP data use terms apply to the images and to everything made from them. Do not
put HCP data or matrices made from HCP data into a public repository. The dirconn repository holds
no HCP data, and its tests do not use HCP data.

## 2. Run `dirconn-graph`

Copy `connectome.csv` and the lookup table `fs_default.txt` (in Neurodesk:
`/opt/mrtrix3-3.0.3/share/mrtrix3/labelconvert/fs_default.txt`) to your machine, or install
dirconn in Neurodesk. Then run:

```bash
dirconn-graph connectome.csv --lut fs_default.txt \
    --metrics clustering global_efficiency path_length \
    --seed 1 --participant-label 100307 --datatype dwi -o derivatives
```

- `--lut fs_default.txt` gives the node names. The indices other than 0 must be 1 to 84, one for
  each matrix row.
- The matrix is symmetric because of `-symmetric`. Without `-symmetric`, `tck2connectome` writes
  the upper triangle only: add `--triangle upper`. dirconn never fills a triangle by guessing.
- `--datatype dwi` is required because the matrix comes from diffusion images. The command has no
  default data type: a matrix file does not tell its source.
- `--seed` is required. The same seed gives the same result.
- The default is 1000 null replicates at 6 densities. `docs/graph_validation.md` gives the
  measured run time for 84 nodes.

The command writes four files to `derivatives/dirconn/sub-100307/dwi/`. The page
{doc}`outputs` describes them.

## 3. What the result does and does not show

- A small `p_adj` at a density shows that the thresholded connectome differs from random graphs
  with the same degrees. It does not say why. Brain networks are spatially embedded, and spatial
  structure alone can change clustering and efficiency.
- The AUC rows are descriptive. They have no p-value.
- The result depends on the parcellation, the tractography, SIFT2 and the density grid.

## Not checked

The commands of section 1 are those of the Neurodesk tutorial. The dirconn tests do not run them,
because they need the HCP images. The reading rules of `read_connectome` (comma-separated matrix,
`--lut` with the indices 1 to n, `--triangle upper` without `-symmetric`) are tested with
synthetic files.
