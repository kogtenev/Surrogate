# Antenna lattice S-parameter surrogates

Two surrogate models predict the magnitudes |S_ij| (dB) of all antennas in a planar lattice
from antenna positions and rotations. Both are fitted to full-wave (FEM) results with
Levenberg–Marquardt on |S| in dB. Values below `THRESHOLD_DB` are only penalized when overestimated.

## Models

**`train_surrogate.py` — multipole expansion.** Each antenna is described by one or more poles,
each carrying dipole and higher-order terms. Coupling uses the 3D dyadic Green's function, with
optional ground-plane images. Two variants are fitted:
- a direct-coupling model;
- a full impedance-matrix model, S = (z − E)(z + E)⁻¹, which accounts for multiple scattering.

With a YAML file, pole positions are found by clustering the hot cells of each antenna's VTK field.

**`bem_surrogate.py` — loaded frames + BEM.** Each antenna is replaced by a thin loaded contour (frame)
above the screen: a box, or a polygon in place of a cylinder. The frames are solved with a Galerkin
boundary-element method using the 3D kernel e^{ikR}/(4πR) and screen images. Fitted parameters:
- a port excitation profile and a frame impedance (Fourier series along the contour);
- a port self-admittance ζ per model;
- the screen reflection coefficient Γ.

This model is reciprocal by construction, and multiple scattering and shadowing come from the solve.

## Input data
- **Geometry CSV** (one per pool): `eval_id, ignore, ignore, x0_mm, y0_mm, th0_deg, x1_mm, ...`
- **S-parameter CSV**: `eval_id, freq_idx, freq_GHz, ant_i, ant_j, S_ij_dB`.
  Diagonal S_ii rows (`ant_i = ant_j`) are optional. Add them with
  `python3 merge_diag.py offdiag.csv diag.csv merged.csv`, where the diagonal file has the columns
  `eval_id, freq_idx, freq_GHz, ant_i, S_ii_dB`.
- **YAML + VTK**: antenna-to-model map; per model, a VTK field file, attributes, Origin and Rotation.
  Optional for the multipole model, required for BEM. For BEM, also add `Screen Z Coordinate` and
  `Geometry: Box | Cylinder` per model.

The split is fixed: configurations with `eval_id % 3 == 1` are used for training, the rest for testing.
Other settings (frequency index, threshold, orders, output folder) are at the top of each script.

## Running
```bash
# Multipole model, poles at antenna centres (no YAML)
python3 train_surrogate.py pool1_geom.csv pool1_s.csv pool2_geom.csv pool2_s.csv

# Multipole model, poles found from YAML + VTK
python3 train_surrogate.py antennas.yaml pool1_geom.csv pool1_s.csv pool2_geom.csv pool2_s.csv

# BEM frames model
python3 bem_surrogate.py antennas.yaml pool1_geom.csv pool1_s.csv pool2_geom.csv pool2_s.csv

# All frequencies -> surrogate_models/model_f<freq_idx>.npz; then max |S| for one layout
python3 train_all_freqs.py antennas.yaml pool1_geom.csv pool1_s.csv pool2_geom.csv pool2_s.csv
python3 predict_max_s.py config.json surrogate_models    # config.json: {"positions": [[x, y, angle], ...]}

# BEM frames model, on S files with merged diagonals
python3 bem_surrogate.py antennas.yaml pool1_geom.csv pool1_sfull.csv pool2_geom.csv pool2_sfull.csv
```
Both scripts write their outputs to `OUT_DIR`: predictions CSV, fitted model (`.npz`), plots and
miss diagnostics. They also print timings, including prediction time per lattice configuration.
The multipole model also writes pole VTK files; the BEM model writes frame VTK files for ParaView.
`bem_surrogate.py` imports `train_surrogate.py`, so keep both in the same folder.
Synthetic test data: `python3 make_synthetic_vtk.py out_dir 0.3 60 z -1.0`.
