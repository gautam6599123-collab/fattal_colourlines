# Dehazing Using Color-Lines

A Python implementation of **Raanan Fattal's (2014)** single-image dehazing algorithm, *"Dehazing Using Color-Lines"* (ACM Transactions on Graphics, Vol. 34, No. 1, Article 13).

This implementation accelerates patch-level RANSAC color-line recovery with **Numba** and solves the augmented Gauss-Markov Random Field (GMRF) sparse linear system using **PyAMG** (Algebraic Multigrid) or **SciPy**.

---

## Overview

In hazy scenes, atmospheric scattering attenuates direct scene radiance and adds an ambient airlight layer, modeled as:

$$I(x) = t(x)J(x) + (1 - t(x))A$$

where $I(x)$ is the observed hazy image, $J(x)$ is the haze-free scene radiance, $A$ is the global atmospheric light vector, and $t(x) \in [0, 1]$ is the scene transmission.

Fattal (2014) leverages the **local color-line model**: pixels within a small, monochromatic, nearly planar patch $\Omega$ exhibit a 1D distribution in RGB space shifted from the origin by the airlight:

$$I(x) = l(x)R + (1 - t)A, \quad x \in \Omega$$

### Pipeline

1. **Grid Scanning & RANSAC:** Scans $7 \times 7$ patches across 4 shifted grids and uses RANSAC to fit a dominant 1D color-line $lD + V$ in RGB space.
2. **Model Validation:** Rejects unreliable patches using seven criteria:
   * **Significant line support** ($\ge 40\%$ of patch pixels within $2 \times 10^{-2}$ of the line)
   * **Positive reflectance** (no mixed signs in orientation vector $D$)
   * **Large intersection angle** (angle $\theta \ge 15^\circ$ between $D$ and $A$)
   * **Unimodality** (rejects bimodal edge patches via cosine projection)
   * **Close intersection** (3D distance between color-line and airlight ray $\le 5 \times 10^{-2}$)
   * **Valid transmission** ($0 < t \le 1$)
   * **Sufficient shading variability** (normalized line standard deviation $\ge 2 \times 10^{-2}$)
3. **Augmented GMRF Interpolation & Regularization:** Solves a sparse M-matrix Laplacian system combining inverse-variance weighted data terms ($\sigma_t(\Omega)$), 4-neighbor smoothness weights, and random long-range connections between distant pixels of similar color to resolve isolated regions.
4. **Radiance Recovery:** Recovers the dehazed image $J(x)$ from $I(x)$, $A$, and the regularized transmission map $t(x)$.

---

## Installation

Using [`uv`](https://docs.astral.sh/uv/):

```bash
uv add numpy scipy numba opencv-python pyamg
```

For headless environments (servers without GUI libraries), replace `opencv-python` with `opencv-python-headless`:

```bash
uv add numpy scipy numba opencv-python-headless pyamg
```

> **Note:** `pyamg` is optional but strongly recommended. Without it, the solver falls back to Jacobi-preconditioned Conjugate Gradient (`scipy.sparse.linalg.cg`), which is noticeably slower on high-resolution images.

---

## Usage

### Command-Line Interface

```bash
uv run python dehaze_color_lines.py hazy.png -o dehazed.png --trans transmission.png --gamma 2.2
```

#### CLI Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `input` | *(required)* | Path to the hazy input image. |
| `-o`, `--output` | `dehazed.png` | Output path for the dehazed RGB image. |
| `--trans` | `transmission.png` | Output path for the jet-colormapped transmission map. |
| `--airlight R G B` | `None` | Known atmospheric light vector in $[0, 1]$. If omitted, estimated via Dark Channel Prior. |
| `--gamma` | `1.0` | Input gamma for radiometric linearization (use `2.2` for standard sRGB images). |

#### Example with Known Airlight

```bash
uv run python dehaze_color_lines.py input.png -o out.png --airlight 0.85 0.88 0.92 --gamma 2.2
```

### Python API

```python
import cv2
import numpy as np
from dehaze_color_lines import ColorLinesConfig, dehaze_color_lines

bgr = cv2.imread("hazy.png", cv2.IMREAD_COLOR)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0

cfg = ColorLinesConfig(gamma=2.2, t_min=0.1)
J, t_refined, t_sparse = dehaze_color_lines(rgb, airlight=None, cfg=cfg)

cv2.imwrite("dehazed.png", cv2.cvtColor((J * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
```

---

## Configuration

All algorithm hyperparameters can be customized via `ColorLinesConfig` (defaults match the values reported in Sections 3.4, 3.5, and 4 of the paper):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `patch_size` | `7` | Square patch side length in pixels. |
| `grid_stride` | `3` | Grid shift offset for multi-pass scanning. |
| `max_estimates_per_pixel` | `3` | Skip patch if center pixel already has this many estimates. |
| `ransac_trials` | `30` | Number of random pixel pairs sampled per patch. |
| `line_dist_thresh` | `0.02` | Maximum perpendicular RGB distance for inliers. |
| `min_support_ratio` | `0.40` | Minimum fraction of supporting pixels in a patch. |
| `min_angle_deg` | `15.0` | Minimum angle $\theta$ (degrees) between $D$ and $A$. |
| `unimodality_thresh` | `0.07` | Maximum allowed bimodality score. |
| `intersection_thresh` | `0.05` | Maximum 3D distance at line-airlight intersection. |
| `min_shading_std` | `0.02` | Minimum transmission-normalized shading standard deviation. |
| `sigma` | `1 / 30` | Assumed pixel noise standard deviation $\sigma$. |
| `gmrf_lambda` | `1.0` | Relative weight of the GMRF smoothness term. |
| `long_range_step` | `4` | Grid stride for sampling long-range GMRF connections. |
| `long_range_window_frac` | `0.15` | Search window size as a fraction of image dimensions. |
| `long_range_max_tries` | `5` | Maximum random candidate draws per subsampled pixel. |
| `long_range_color_thresh` | `0.1` | Maximum RGB distance $\|I(x) - I(y)\|$ for long-range links. |
| `t_min` | `0.1` | Lower clamp on transmission during radiance recovery to limit noise amplification. |
| `gamma` | `1.0` | Gamma correction factor applied before/after dehazing. |

---

## Implementation Notes

* **Radiometric Linearity:** The physical haze model assumes linear pixel intensities. Pass `--gamma 2.2` when processing standard sRGB JPEGs or PNGs.
* **Atmospheric Light Estimation:** The original paper assumes $A$ is provided. When `--airlight` is not supplied, the script falls back to the Dark Channel Prior estimator (He et al., 2009).
* **Unimodality Test:** To match the paper's description of a cosine function that is positive at both endpoints and negative in the middle, projected line coordinates $[u_{\min}, u_{\max}]$ are mapped to $[0, 2\pi]$.

---

## Citation

```bibtex
@article{fattal2014dehazing,
  author  = {Fattal, Raanan},
  title   = {Dehazing Using Color-Lines},
  journal = {ACM Transactions on Graphics (TOG)},
  volume  = {34},
  number  = {1},
  pages   = {13:1--13:14},
  year    = {2014},
  doi     = {10.1145/2651362}
}
```
