import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse.linalg import cg

try:
    import torch

    HAS_TORCH_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_TORCH_CUDA = False

try:
    import pyamg

    HAS_PYAMG = True
except ImportError:
    HAS_PYAMG = False


@dataclass
class ColorLinesConfig:
    patch_size: int = 7  # 7x7 patches (Sec. 3.4)
    grid_stride: int = 3  # Half-patch offset (Sec. 3.4)
    max_estimates_per_pixel: int = 3  # Skip patch if center has >= 3 estimates
    ransac_trials: int = 30  # Random pixel pairs per patch
    line_dist_thresh: float = 0.02  # Perpendicular distance threshold
    min_support_ratio: float = 0.40  # Minimum 40% supporting pixels
    min_angle_deg: float = 15.0  # Minimum angle between D and A
    unimodality_thresh: float = 0.07  # Max allowed bimodality score (Eq. 7)
    intersection_thresh: float = 0.05  # Max 3D line-to-line distance (Eq. 5)
    min_shading_std: float = 0.02  # Normalized shading variability (Eq. 8)
    sigma: float = 1.0 / 30.0  # Pixel noise level (Sec. 4)
    gmrf_lambda: float = 1.0  # Smoothness weight relative to data term
    gmrf_eps: float = 1e-4  # Stability term in ||I(x) - I(y)||^2
    long_range_step: int = 4  # Subsample every 4th pixel (Sec. 3.5)
    long_range_window_frac: float = 0.15  # 15% of image dimensions
    long_range_max_tries: int = 5  # Max random samples per subsampled pixel
    long_range_color_thresh: float = 0.1  # ||I(x) - I(y)|| < 0.1
    t_min: float = 0.1  # Floor for radiance recovery
    gamma: float = 1.0  # Set to 2.2 to linearize sRGB inputs
    solver_tol: float = 1e-3  # Relative residual tolerance for GMRF solver
    solver_maxiter: int = 1000  # Max CG iterations
    device: str = "auto"  # "auto", "cuda", or "cpu"
    gmrf_scale: float = 1.0  # < 1.0 enables coarse-to-fine + guided upsampling


def estimate_airlight_dcp(
    img: np.ndarray, top_percent: float = 0.001, patch_size: int = 15
) -> np.ndarray:
    """Fallback atmospheric light estimator using the Dark Channel Prior (He et al. 2009)."""
    min_channel = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)

    num_pixels = dark_channel.size
    num_top = max(int(num_pixels * top_percent), 1)
    flat_dark = dark_channel.ravel()
    flat_img = img.reshape(-1, 3)

    top_indices = np.argpartition(flat_dark, -num_top)[-num_top:]
    return np.median(flat_img[top_indices], axis=0).astype(np.float64)


@njit(cache=True)
def _estimate_sparse_transmission_numba(
    img: np.ndarray,
    A: np.ndarray,
    patch_size: int,
    grid_stride: int,
    max_estimates: int,
    ransac_trials: int,
    line_dist_thresh: float,
    min_support_count: int,
    cos_max_angle: float,
    unimodality_thresh: float,
    intersection_thresh: float,
    min_shading_std: float,
    sigma: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Scans the image on 4 shifted non-overlapping grids, fits color-lines via RANSAC,
    validates them against Fattal's 7 criteria, and accumulates inverse-variance
    weighted transmission estimates.
    """
    np.random.seed(seed)
    H, W, _ = img.shape
    half_p = patch_size // 2
    N_patch = patch_size * patch_size

    data_weight = np.zeros((H, W), dtype=np.float64)
    data_rhs = np.zeros((H, W), dtype=np.float64)
    est_count = np.zeros((H, W), dtype=np.int32)

    A_norm = np.sqrt(A[0] * A[0] + A[1] * A[1] + A[2] * A[2])
    A_unit = A / A_norm
    A_norm_sq = A_norm * A_norm

    pts = np.empty((N_patch, 3), dtype=np.float64)
    support_mask = np.empty(N_patch, dtype=np.uint8)
    best_mask = np.empty(N_patch, dtype=np.uint8)
    proj_vals = np.empty(N_patch, dtype=np.float64)

    offsets = np.array([0, grid_stride], dtype=np.int32)

    for oy in offsets:
        for ox in offsets:
            for y0 in range(oy, H - patch_size + 1, patch_size):
                cy = y0 + half_p
                for x0 in range(ox, W - patch_size + 1, patch_size):
                    cx = x0 + half_p
                    if est_count[cy, cx] >= max_estimates:
                        continue

                    idx = 0
                    for dy in range(patch_size):
                        for dx in range(patch_size):
                            pts[idx, 0] = img[y0 + dy, x0 + dx, 0]
                            pts[idx, 1] = img[y0 + dy, x0 + dx, 1]
                            pts[idx, 2] = img[y0 + dy, x0 + dx, 2]
                            idx += 1

                    # --- RANSAC color-line recovery ---
                    best_count = 0
                    best_D0 = 0.0
                    best_D1 = 0.0
                    best_D2 = 0.0
                    best_V0 = 0.0
                    best_V1 = 0.0
                    best_V2 = 0.0

                    for _ in range(ransac_trials):
                        i1 = np.random.randint(0, N_patch)
                        i2 = np.random.randint(0, N_patch)
                        if i1 == i2:
                            continue

                        v0, v1, v2 = pts[i1, 0], pts[i1, 1], pts[i1, 2]
                        d0 = pts[i2, 0] - v0
                        d1 = pts[i2, 1] - v1
                        d2 = pts[i2, 2] - v2
                        d_norm = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                        if d_norm < 1e-6:
                            continue
                        d0 /= d_norm
                        d1 /= d_norm
                        d2 /= d_norm

                        cnt = 0
                        for k in range(N_patch):
                            rx = pts[k, 0] - v0
                            ry = pts[k, 1] - v1
                            rz = pts[k, 2] - v2
                            dot = rx * d0 + ry * d1 + rz * d2
                            px = rx - dot * d0
                            py = ry - dot * d1
                            pz = rz - dot * d2
                            dist_sq = px * px + py * py + pz * pz
                            if dist_sq < line_dist_thresh * line_dist_thresh:
                                support_mask[k] = 1
                                cnt += 1
                            else:
                                support_mask[k] = 0

                        if cnt > best_count:
                            best_count = cnt
                            best_D0, best_D1, best_D2 = d0, d1, d2
                            best_V0, best_V1, best_V2 = v0, v1, v2
                            for k in range(N_patch):
                                best_mask[k] = support_mask[k]

                    # 1. Significant Line Support (>= 40%)
                    if best_count < min_support_count:
                        continue

                    # 2. Positive Reflectance (no mixed signs in D)
                    all_pos = (best_D0 >= 0.0) and (best_D1 >= 0.0) and (best_D2 >= 0.0)
                    all_neg = (best_D0 <= 0.0) and (best_D1 <= 0.0) and (best_D2 <= 0.0)
                    if not (all_pos or all_neg):
                        continue
                    if all_neg:
                        best_D0 = -best_D0
                        best_D1 = -best_D1
                        best_D2 = -best_D2

                    # 3. Large Intersection Angle (theta >= 15 deg)
                    dot_DA_unit = (
                        best_D0 * A_unit[0] + best_D1 * A_unit[1] + best_D2 * A_unit[2]
                    )
                    if abs(dot_DA_unit) > cos_max_angle:
                        continue

                    # 4. Unimodality (Eq. 7)
                    u_min = 1e30
                    u_max = -1e30
                    m = 0
                    for k in range(N_patch):
                        if best_mask[k] == 1:
                            u = (
                                (pts[k, 0] - best_V0) * best_D0
                                + (pts[k, 1] - best_V1) * best_D1
                                + (pts[k, 2] - best_V2) * best_D2
                            )
                            proj_vals[m] = u
                            if u < u_min:
                                u_min = u
                            if u > u_max:
                                u_max = u
                            m += 1

                    u_span = u_max - u_min
                    if u_span < 1e-6:
                        continue

                    scale = (2.0 * np.pi) / u_span
                    unimod = 0.0
                    for k in range(m):
                        unimod += np.cos(scale * (proj_vals[k] - u_min))
                    unimod /= m
                    if unimod > unimodality_thresh:
                        continue

                    # 5. Line Intersection (Eq. 5 & Eq. 10)
                    dot_AD = A[0] * best_D0 + A[1] * best_D1 + A[2] * best_D2
                    dot_DV = best_D0 * best_V0 + best_D1 * best_V1 + best_D2 * best_V2
                    dot_AV = A[0] * best_V0 + A[1] * best_V1 + A[2] * best_V2

                    det = A_norm_sq - dot_AD * dot_AD
                    if abs(det) < 1e-12:
                        continue

                    l_star = (-A_norm_sq * dot_DV + dot_AD * dot_AV) / det
                    s_star = (-dot_AD * dot_DV + dot_AV) / det

                    ex = l_star * best_D0 + best_V0 - s_star * A[0]
                    ey = l_star * best_D1 + best_V1 - s_star * A[1]
                    ez = l_star * best_D2 + best_V2 - s_star * A[2]
                    err = np.sqrt(ex * ex + ey * ey + ez * ez)
                    if err > intersection_thresh:
                        continue

                    # 6. Valid Transmission (0 <= t <= 1)
                    t_hat = 1.0 - s_star
                    if t_hat <= 0.0 or t_hat > 1.0:
                        continue

                    # 7. Sufficient Shading Variability (Eq. 8)
                    mean_u = 0.0
                    for k in range(m):
                        mean_u += proj_vals[k]
                    mean_u /= m
                    var_u = 0.0
                    for k in range(m):
                        diff = proj_vals[k] - mean_u
                        var_u += diff * diff
                    var_u /= m
                    if (np.sqrt(var_u) / t_hat) < min_shading_std:
                        continue

                    # Confidence / Variance (Eq. 17)
                    px = A_unit[0] - best_D0 * dot_DA_unit
                    py = A_unit[1] - best_D1 * dot_DA_unit
                    pz = A_unit[2] - best_D2 * dot_DA_unit
                    num = np.sqrt(px * px + py * py + pz * pz)
                    den = 1.0 - dot_DA_unit * dot_DA_unit
                    sigma_t = sigma * (num / den) / A_norm
                    inv_var = 1.0 / (sigma_t * sigma_t + 1e-12)

                    idx = 0
                    for dy in range(patch_size):
                        for dx in range(patch_size):
                            if best_mask[idx] == 1:
                                py_idx = y0 + dy
                                px_idx = x0 + dx
                                data_weight[py_idx, px_idx] += inv_var
                                data_rhs[py_idx, px_idx] += inv_var * t_hat
                                est_count[py_idx, px_idx] += 1
                            idx += 1

    return data_weight, data_rhs, est_count


@njit(cache=True)
def _sample_long_range_edges(
    img: np.ndarray,
    step: int,
    window_frac: float,
    max_tries: int,
    color_thresh: float,
    eps: float,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Samples long-range GMRF connections on a subsampled grid (Sec. 3.5)."""
    np.random.seed(seed)
    H, W, _ = img.shape
    half_h = max(int(0.5 * H * window_frac), 1)
    half_w = max(int(0.5 * W * window_frac), 1)
    thresh_sq = color_thresh * color_thresh

    max_edges = ((H + step - 1) // step) * ((W + step - 1) // step)
    rows = np.empty(max_edges, dtype=np.int32)
    cols = np.empty(max_edges, dtype=np.int32)
    weights = np.empty(max_edges, dtype=np.float64)
    count = 0

    for y in range(0, H, step):
        y_lo = max(0, y - half_h)
        y_hi = min(H, y + half_h + 1)
        for x in range(0, W, step):
            x_lo = max(0, x - half_w)
            x_hi = min(W, x + half_w + 1)
            r0, g0, b0 = img[y, x, 0], img[y, x, 1], img[y, x, 2]

            for _ in range(max_tries):
                ny = np.random.randint(y_lo, y_hi)
                nx = np.random.randint(x_lo, x_hi)
                if ny == y and nx == x:
                    continue
                dr = r0 - img[ny, nx, 0]
                dg = g0 - img[ny, nx, 1]
                db = b0 - img[ny, nx, 2]
                dist_sq = dr * dr + dg * dg + db * db
                if dist_sq < thresh_sq:
                    rows[count] = y * W + x
                    cols[count] = ny * W + nx
                    weights[count] = 1.0 / (dist_sq + eps)
                    count += 1
                    break

    return rows[:count], cols[:count], weights[:count]


def solve_gmrf_cuda_pcg(
    A_mat: sparse.csr_matrix,
    b_vec: np.ndarray,
    diag_total: np.ndarray,
    x0_val: float,
    tol: float = 1e-3,
    maxiter: int = 1000,
    check_every: int = 20,
) -> np.ndarray:
    """Jacobi-preconditioned Conjugate Gradient on CUDA in float64."""
    A_mat.sort_indices()
    device = torch.device("cuda")

    with torch.no_grad():
        A_csr = torch.sparse_csr_tensor(
            torch.from_numpy(A_mat.indptr.astype(np.int32)),
            torch.from_numpy(A_mat.indices.astype(np.int32)),
            torch.from_numpy(A_mat.data.astype(np.float64)),
            size=A_mat.shape,
            device=device,
        )
        b = torch.from_numpy(b_vec.astype(np.float64)).to(device)
        M_inv = torch.from_numpy(
            (1.0 / np.maximum(diag_total, 1e-12)).astype(np.float64)
        ).to(device)

        x = torch.full_like(b, x0_val)
        r = b - torch.mv(A_csr, x)
        z = M_inv * r
        p = z.clone()
        rz_old = torch.dot(r, z)
        b_norm_sq = torch.dot(b, b).clamp_min(1e-12)
        tol_sq = (tol * tol) * b_norm_sq

        for it in range(1, maxiter + 1):
            Ap = torch.mv(A_csr, p)
            denom = torch.dot(p, Ap).clamp_min(1e-30)
            alpha = rz_old / denom
            x.add_(p, alpha=alpha)
            r.sub_(Ap, alpha=alpha)

            if it % check_every == 0:
                if torch.dot(r, r).item() < tol_sq.item():
                    break

            z = M_inv * r
            rz_new = torch.dot(r, z)
            beta = rz_new / rz_old.clamp_min(1e-30)
            p.mul_(beta).add_(z)
            rz_old = rz_new

        return x.cpu().numpy()


def guided_upsample(
    guide_rgb: np.ndarray, src_low: np.ndarray, radius: int = 8, eps: float = 1e-3
) -> np.ndarray:
    """Fast edge-aware upsampling using a luminance-guided filter."""
    H, W = guide_rgb.shape[:2]
    I = cv2.cvtColor(guide_rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    p = cv2.resize(src_low.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)

    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(I, -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)
    corr_I = cv2.boxFilter(I * I, -1, ksize)
    corr_Ip = cv2.boxFilter(I * p, -1, ksize)

    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    return np.clip(mean_a * I + mean_b, 0.0, 1.0).astype(np.float64)


def solve_augmented_gmrf(
    img: np.ndarray,
    data_weight: np.ndarray,
    data_rhs: np.ndarray,
    cfg: ColorLinesConfig,
) -> np.ndarray:
    """
    Constructs and solves the augmented GMRF M-matrix linear system (Eq. 9):
        (D_data + lambda * L_aug) t = b_data
    """
    H, W, _ = img.shape
    N = H * W
    idx_grid = np.arange(N, dtype=np.int32).reshape(H, W)

    # 1. Horizontal 4-neighbor edges
    diff_h = img[:, :-1, :] - img[:, 1:, :]
    w_h = 1.0 / (np.sum(diff_h * diff_h, axis=2) + cfg.gmrf_eps)
    u_h = idx_grid[:, :-1].ravel()
    v_h = idx_grid[:, 1:].ravel()
    w_h = w_h.ravel()

    # 2. Vertical 4-neighbor edges
    diff_v = img[:-1, :, :] - img[1:, :, :]
    w_v = 1.0 / (np.sum(diff_v * diff_v, axis=2) + cfg.gmrf_eps)
    u_v = idx_grid[:-1, :].ravel()
    v_v = idx_grid[1:, :].ravel()
    w_v = w_v.ravel()

    # 3. Long-range augmented edges
    u_lr, v_lr, w_lr = _sample_long_range_edges(
        img,
        cfg.long_range_step,
        cfg.long_range_window_frac,
        cfg.long_range_max_tries,
        cfg.long_range_color_thresh,
        cfg.gmrf_eps,
    )

    # Assemble symmetric adjacency matrix W
    u_all = np.concatenate([u_h, u_v, u_lr])
    v_all = np.concatenate([v_h, v_v, v_lr])
    w_all = np.concatenate([w_h, w_v, w_lr]) * cfg.gmrf_lambda

    rows = np.concatenate([u_all, v_all])
    cols = np.concatenate([v_all, u_all])
    vals = np.concatenate([-w_all, -w_all])

    # Graph Laplacian L = D - W
    L = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
    deg = -np.asarray(L.sum(axis=1)).ravel()
    diag_total = deg + data_weight.ravel()
    A_mat = L + sparse.diags(diag_total, format="csr")
    b_vec = data_rhs.ravel()

    # Warm-start value from weighted mean of sparse estimates
    w_sum = float(data_weight.sum())
    x0_val = float(data_rhs.sum() / w_sum) if w_sum > 0.0 else 0.5

    use_cuda = (cfg.device == "cuda") or (cfg.device == "auto" and HAS_TORCH_CUDA)
    if use_cuda:
        if not HAS_TORCH_CUDA:
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        t_flat = solve_gmrf_cuda_pcg(
            A_mat,
            b_vec,
            diag_total,
            x0_val=x0_val,
            tol=cfg.solver_tol,
            maxiter=cfg.solver_maxiter,
        )
    elif HAS_PYAMG:
        ml = pyamg.ruge_stuben_solver(A_mat, max_coarse=500)
        x0 = np.full(N, x0_val, dtype=np.float64)
        t_flat = ml.solve(b_vec, x0=x0, tol=cfg.solver_tol, accel="cg")
    else:
        M_inv = sparse.diags(1.0 / np.maximum(diag_total, 1e-12), format="csr")
        x0 = np.full(N, x0_val, dtype=np.float64)
        t_flat, _ = cg(
            A_mat,
            b_vec,
            x0=x0,
            rtol=cfg.solver_tol,
            maxiter=cfg.solver_maxiter,
            M=M_inv,
        )

    return np.clip(t_flat.reshape(H, W), 0.0, 1.0)


def dehaze_color_lines(
    img_rgb: np.ndarray,
    airlight: Optional[np.ndarray] = None,
    cfg: Optional[ColorLinesConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs Fattal (2014) Color-Lines dehazing on an RGB image in [0, 1].

    Returns:
        J: Dehazed RGB image in [0, 1].
        t_refined: Complete regularized transmission map in [0, 1].
        t_sparse: Sparse raw transmission estimates (NaN where unavailable).
    """
    if cfg is None:
        cfg = ColorLinesConfig()

    img = np.clip(img_rgb.astype(np.float64), 0.0, 1.0)
    if cfg.gamma != 1.0:
        img = np.power(img, cfg.gamma)

    if airlight is None:
        A = estimate_airlight_dcp(img)
    else:
        A = np.asarray(airlight, dtype=np.float64)
        if cfg.gamma != 1.0:
            A = np.power(A, cfg.gamma)

    min_support_count = int(
        np.ceil(cfg.min_support_ratio * cfg.patch_size * cfg.patch_size)
    )
    cos_max_angle = np.cos(np.deg2rad(cfg.min_angle_deg))

    data_weight, data_rhs, est_count = _estimate_sparse_transmission_numba(
        img=img,
        A=A,
        patch_size=cfg.patch_size,
        grid_stride=cfg.grid_stride,
        max_estimates=cfg.max_estimates_per_pixel,
        ransac_trials=cfg.ransac_trials,
        line_dist_thresh=cfg.line_dist_thresh,
        min_support_count=min_support_count,
        cos_max_angle=cos_max_angle,
        unimodality_thresh=cfg.unimodality_thresh,
        intersection_thresh=cfg.intersection_thresh,
        min_shading_std=cfg.min_shading_std,
        sigma=cfg.sigma,
    )

    t_sparse = np.full(img.shape[:2], np.nan, dtype=np.float64)
    valid = data_weight > 0
    t_sparse[valid] = data_rhs[valid] / data_weight[valid]

    if cfg.gmrf_scale < 1.0:
        H, W = img.shape[:2]
        h_s = max(int(H * cfg.gmrf_scale), 32)
        w_s = max(int(W * cfg.gmrf_scale), 32)
        area_factor = (H / h_s) * (W / w_s)

        img_s = cv2.resize(img, (w_s, h_s), interpolation=cv2.INTER_AREA)
        dw_s = (
            cv2.resize(data_weight, (w_s, h_s), interpolation=cv2.INTER_AREA)
            * area_factor
        )
        rhs_s = (
            cv2.resize(data_rhs, (w_s, h_s), interpolation=cv2.INTER_AREA) * area_factor
        )

        t_low = solve_augmented_gmrf(img_s, dw_s, rhs_s, cfg)
        t_refined = guided_upsample(
            img, t_low, radius=max(int(2 / cfg.gmrf_scale), 4), eps=1e-3
        )
    else:
        t_refined = solve_augmented_gmrf(img, data_weight, data_rhs, cfg)

    # Recover haze-free radiance (Eq. 1)
    t_safe = np.maximum(t_refined, cfg.t_min)[..., None]
    J = (img - A[None, None, :]) / t_safe + A[None, None, :]
    J = np.clip(J, 0.0, 1.0)

    if cfg.gamma != 1.0:
        J = np.power(J, 1.0 / cfg.gamma)

    return J, t_refined, t_sparse


def main():
    parser = argparse.ArgumentParser(
        description="Fattal (2014) Dehazing Using Color-Lines"
    )
    parser.add_argument("input", help="Path to hazy input image")
    parser.add_argument(
        "-o", "--output", default="dehazed.png", help="Path to dehazed output"
    )
    parser.add_argument(
        "--trans", default="transmission.png", help="Path to save transmission map"
    )
    parser.add_argument(
        "--airlight",
        type=float,
        nargs=3,
        default=None,
        help="Known RGB airlight in [0,1]",
    )
    parser.add_argument(
        "--gamma", type=float, default=1.0, help="Input gamma (use 2.2 for sRGB)"
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Solver device (default: auto)",
    )
    parser.add_argument(
        "--tol", type=float, default=1e-3, help="GMRF solver tolerance (default: 1e-3)"
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="GMRF solve scale < 1.0 for coarse-to-fine + guided upsampling",
    )
    args = parser.parse_args()

    bgr = cv2.imread(args.input, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.input}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0

    cfg = ColorLinesConfig(
        gamma=args.gamma,
        device=args.device,
        solver_tol=args.tol,
        gmrf_scale=args.scale,
    )
    J, t_map, _ = dehaze_color_lines(rgb, airlight=args.airlight, cfg=cfg)

    cv2.imwrite(
        args.output, cv2.cvtColor((J * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    )
    t_vis = cv2.applyColorMap((t_map * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(args.trans, t_vis)


if __name__ == "__main__":
    main()
