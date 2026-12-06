#!/usr/bin/env python3
"""
High-precision numerical cross-checks and publication-grade vector PDF figure
generator for Exact 2D SU(2) Yang-Mills v2.

NOTE: This module is intentionally separated from `verification/verify_zero_float.py`
(which is strictly AST-audited for zero floating-point operations).
"""
from __future__ import annotations

import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
EXP_DIR = ROOT / "experiments"
FIG_DIR.mkdir(exist_ok=True)
EXP_DIR.mkdir(exist_ok=True)


def cheb_u_angle(n: int, theta: np.ndarray) -> np.ndarray:
    """Singularity-free Chebyshev U_n(cos theta) via recurrence."""
    x = np.cos(theta)
    if n == 0:
        return np.ones_like(x)
    if n == 1:
        return 2.0 * x
    u0 = np.ones_like(x)
    u1 = 2.0 * x
    for _ in range(2, n + 1):
        u0, u1 = u1, 2.0 * x * u1 - u0
    return u1


def heat_kernel_char(t: float, theta: np.ndarray, n_max: int = 80) -> np.ndarray:
    """Character-series evaluation of K_t(theta) = sum_{n=0}^{n_max} (n+1) e^{-t n(n+2)/4} U_n(cos theta)."""
    acc = np.zeros_like(theta, dtype=np.float64)
    for n in range(n_max + 1):
        c_n = 0.25 * n * (n + 2)
        w = (n + 1) * math.exp(-t * c_n)
        if w < 1e-18:
            break
        acc += w * cheb_u_angle(n, theta)
    return acc


def heat_kernel_jacobi(t: float, theta: np.ndarray, m_max: int = 800) -> np.ndarray:
    """Jacobi triple product formula:
       K_t(theta) = [prod_{m>=1} (1 - q^{2m})(1 + 2 q^{2m-1} cos theta + q^{4m-2})]
                    * sum_{m>=1} q^{2m-2} / (1 + 2 q^{2m-1} cos theta + q^{4m-2}),
       where q = exp(-t/4). Strictly positive term-by-term for all t > 0 and theta in [0, pi].
    """
    q = math.exp(-0.25 * t)
    x = np.cos(theta)
    prod = np.ones_like(x, dtype=np.float64)
    log_sum = np.zeros_like(x, dtype=np.float64)
    for m in range(1, m_max + 1):
        q2m = q ** (2 * m)
        q2m1 = q ** (2 * m - 1)
        q2m2 = q ** (2 * m - 2)
        if q2m2 < 1e-18:
            break
        quad = 1.0 + 2.0 * q2m1 * x + q2m1 * q2m1
        prod *= (1.0 - q2m) * quad
        log_sum += q2m2 / quad
    return prod * log_sum


def s2_wilson_expectation(n: int, t_in: float, t_out: float, k_max: int = 40) -> float:
    """Exact closed-sphere S^2 normalized Wilson expectation E_{S^2}[W_n(C)] for interior area t_in
       and exterior area t_out, computed via SU(2) Clebsch-Gordan fusion rules.
    """
    num = 0.0
    for q in range(k_max + 1):
        cq = 0.25 * q * (q + 2)
        wq = math.exp(-t_out * cq)
        if wq < 1e-18:
            break
        # p runs over |q - n|, |q - n| + 2, ..., q + n
        for p in range(abs(q - n), q + n + 1, 2):
            cp = 0.25 * p * (p + 2)
            num += (p + 1) * (q + 1) * math.exp(-t_in * cp) * wq
    num /= (n + 1)
    den = 0.0
    t_tot = t_in + t_out
    for k in range(k_max + 1):
        ck = 0.25 * k * (k + 2)
        wk = (k + 1) ** 2 * math.exp(-t_tot * ck)
        if wk < 1e-18:
            break
        den += wk
    return num / den


def run_diagnostics_and_figures() -> dict[str, object]:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # --- Diagnostics: Character series vs. Jacobi triple product ---
    thetas = np.linspace(0.0, math.pi, 401)
    times = [0.25, 0.5, 1.0, 2.0, 4.0]
    max_diffs: dict[str, float] = {}
    min_vals: dict[str, float] = {}
    weyl_masses: dict[str, float] = {}
    w_weights = (2.0 / math.pi) * np.sin(thetas) ** 2

    for t in times:
        kc = heat_kernel_char(t, thetas, n_max=200)
        kj = heat_kernel_jacobi(t, thetas, m_max=800)
        max_diffs[f"t={t}"] = float(np.max(np.abs(kc - kj)))
        min_vals[f"t={t}"] = float(np.min(kj))
        weyl_masses[f"t={t}"] = float(np.trapezoid(kj * w_weights, thetas))
        assert max_diffs[f"t={t}"] < 1e-12, f"t={t}: max_diff={max_diffs[f't={t}']}"
        assert min_vals[f"t={t}"] > 0.0
        assert abs(weyl_masses[f"t={t}"] - 1.0) < 1e-6

    # --- Figure 1: Heat-kernel density K_t(theta), strict positivity, and exact S^2 -> R^2 limit ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), dpi=300)
    colors = ["#1b4f72", "#2874a6", "#117a65", "#b9770e", "#922b21"]

    for t, col in zip(times, colors):
        kj = heat_kernel_jacobi(t, thetas, m_max=800)
        ax1.semilogy(thetas / math.pi, kj, label=rf"$t = {t:g}$", color=col, linewidth=1.7)
    ax1.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, label=r"Haar limit $K_\infty \equiv 1$")
    ax1.set_xlabel(r"Class angle $\theta / \pi$  ($\frac{1}{2}\mathrm{tr}\,g = \cos\theta$)")
    ax1.set_ylabel(r"Heat kernel density $K_t(\theta)$ (log scale)")
    ax1.set_title(r"(a) Strict Positivity of $K_t(\theta) > 0$ via Jacobi Product")
    ax1.set_xlim(0.0, 1.0)
    ax1.grid(True, which="both", alpha=0.22, linewidth=0.5)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel (b): Exact free-boundary area law vs finite-area S^2 expectation
    t_in_grid = np.linspace(0.0, 3.0, 120)
    for n, col, ls in [(1, "#1b4f72", "-"), (2, "#117a65", "-"), (3, "#922b21", "-")]:
        c_n = 0.25 * n * (n + 2)
        y_disk = np.exp(-c_n * t_in_grid)
        ax2.semilogy(t_in_grid, y_disk, color=col, linestyle=ls, linewidth=1.8,
                     label=rf"Disk / $\mathbb{{R}}^2$: $n={n}$ ($c_{n}={c_n:g}$)")
    # Overlay S^2 finite exterior T_out = 2.0 and T_out = 8.0 for n=1,2
    for n, col in [(1, "#1b4f72"), (2, "#117a65")]:
        y_s2_small = [s2_wilson_expectation(n, float(ti), 2.0) for ti in t_in_grid]
        y_s2_large = [s2_wilson_expectation(n, float(ti), 8.0) for ti in t_in_grid]
        ax2.semilogy(t_in_grid, y_s2_small, color=col, linestyle="--", linewidth=1.2, alpha=0.85,
                     label=rf"$S^2$ ($T_{{\mathrm{{out}}}}=2$): $n={n}$")
        ax2.semilogy(t_in_grid, y_s2_large, color=col, linestyle=":", linewidth=1.3, alpha=0.9,
                     label=rf"$S^2$ ($T_{{\mathrm{{out}}}}=8$): $n={n}$")
    ax2.set_xlabel(r"Dimensionless loop area $T_{\mathrm{in}} = g_{\mathrm{YM}}^2 \mathrm{Area}(C)$")
    ax2.set_ylabel(r"Normalized Wilson expectation $\mathbb{E}[W_n(C)]$")
    ax2.set_title(r"(b) Exact Free-Boundary Area Law vs. Closed $S^2$ Limit")
    ax2.set_xlim(0.0, 3.0)
    ax2.set_ylim(1e-5, 1.3)
    ax2.grid(True, which="both", alpha=0.22, linewidth=0.5)
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92, ncol=1)

    fig.tight_layout(pad=1.3)
    fig1_path = FIG_DIR / "fig1_heat_kernel_and_area_law.pdf"
    fig.savefig(fig1_path, format="pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Tree-Cotree Duality on the 2x2 Disk Cellulation (V=9, E=12, F=4) & Dual Elimination ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=300)

    # Panel (a): 3-spoke K_3 cyclic disk (Regime A)
    ax1.set_aspect("equal")
    ax1.axis("off")
    R = 1.05
    ang = [math.pi / 2, math.pi / 2 + 2 * math.pi / 3, math.pi / 2 + 4 * math.pi / 3]
    pts = [(R * math.cos(a), R * math.sin(a)) for a in ang]
    center = (0.0, 0.0)
    # Boundary arcs (fixed a, b, c)
    circle = plt.Circle(center, R, fill=False, edgecolor="#1b4f72", linewidth=2.2)
    ax1.add_patch(circle)
    # Spoke x (tree edge, trivialized in Regime A)
    ax1.plot([0, pts[0][0]], [0, pts[0][1]], color="#117a65", linewidth=2.6, label=r"Tree edge $T_{\mathrm{int}}$ (gauged to $1$)")
    # Cotree spokes y, z (dual spanning tree edges)
    ax1.plot([0, pts[1][0]], [0, pts[1][1]], color="#c0392b", linewidth=2.2, linestyle="--", label=r"Internal cotree $E_{\mathrm{int}}\setminus T_{\mathrm{int}}$")
    ax1.plot([0, pts[2][0]], [0, pts[2][1]], color="#c0392b", linewidth=2.2, linestyle="--")
    # Vertices
    for idx, (px, py) in enumerate(pts):
        ax1.scatter([px], [py], s=55, color="#1b4f72", zorder=5)
    ax1.scatter([0], [0], s=75, color="#117a65", zorder=6)
    ax1.text(0.08, 0.50, r"$x \to 1$", color="#117a65", fontsize=9.5, fontweight="bold")
    ax1.text(-0.62, -0.18, r"$v = x^{-1}y$", color="#c0392b", fontsize=9)
    ax1.text(0.24, -0.45, r"$w = x^{-1}z$", color="#c0392b", fontsize=9)
    ax1.text(-0.88, 0.72, r"$a$ ($t_1$)", color="#1b4f72", fontsize=9.5)
    ax1.text(0.0, -1.25, r"$b$ ($t_2$)", color="#1b4f72", fontsize=9.5, ha="center")
    ax1.text(0.88, 0.72, r"$c$ ($t_3$)", color="#1b4f72", fontsize=9.5, ha="right")
    ax1.text(-0.48, 0.30, r"$F_1$", fontsize=10, color="#333333", fontweight="bold")
    ax1.text(0.0, -0.58, r"$F_2$", fontsize=10, color="#333333", fontweight="bold", ha="center")
    ax1.text(0.42, 0.30, r"$F_3$", fontsize=10, color="#333333", fontweight="bold")
    # Dual tree path connecting F1 - F2 - F3 across v and w
    ax1.annotate("", xy=(-0.05, -0.46), xytext=(-0.38, 0.20),
                 arrowprops=dict(arrowstyle="->", color="#7d3c98", lw=1.5, ls=":"))
    ax1.annotate("", xy=(0.35, 0.20), xytext=(0.05, -0.46),
                 arrowprops=dict(arrowstyle="->", color="#7d3c98", lw=1.5, ls=":"))
    ax1.set_xlim(-1.45, 1.45)
    ax1.set_ylim(-1.45, 1.35)
    ax1.set_title(r"(a) Cyclic $K_3$ Disk (Regime A: $|T_{\mathrm{int}}|=1, |T^*_{\mathrm{int}}|=2$)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=8.0, frameon=True)

    # Panel (b): 2x2 Grid Disk (Regime B: V=9, E=12, F=4, |T|=8, |E\T|=4)
    ax2.set_aspect("equal")
    ax2.axis("off")
    coords = {
        0: (0, 0), 1: (1, 0), 2: (2, 0),
        3: (0, 1), 4: (1, 1), 5: (2, 1),
        6: (0, 2), 7: (1, 2), 8: (2, 2),
    }
    tree_e = [(0, 1), (1, 2), (2, 5), (5, 8), (8, 7), (7, 6), (6, 3), (1, 4)]
    int_cotree = [(4, 5), (4, 7), (3, 4)]
    bdy_cotree = [(3, 0)]

    for i, (u_v, v_v) in enumerate(tree_e):
        x0, y0 = coords[u_v]
        x1, y1 = coords[v_v]
        ax2.plot([x0, x1], [y0, y1], color="#117a65", linewidth=2.6,
                 label=(r"Spanning tree $T$ ($|T|=8$, gauged to $1$)" if i == 0 else None))
    for i, (u_v, v_v) in enumerate(int_cotree):
        x0, y0 = coords[u_v]
        x1, y1 = coords[v_v]
        ax2.plot([x0, x1], [y0, y1], color="#c0392b", linewidth=2.2, linestyle="--",
                 label=(r"Internal cotree $E_{\mathrm{int}}\setminus T_{\mathrm{int}}$ ($3$ edges)" if i == 0 else None))
    for u_v, v_v in bdy_cotree:
        x0, y0 = coords[u_v]
        x1, y1 = coords[v_v]
        ax2.plot([x0, x1], [y0, y1], color="#1b4f72", linewidth=2.8, linestyle="-.",
                 label=r"Closing boundary edge $e_*$ ($\widetilde{U}_{e_*} = H_\partial$)")

    # Dual spanning tree path: F2 (1.5, 0.5) -> F4 (1.5, 1.5) -> F3 (0.5, 1.5) -> F1 (0.5, 0.5)
    fpos = {"F1": (0.5, 0.5), "F2": (1.5, 0.5), "F3": (0.5, 1.5), "F4": (1.5, 1.5)}
    for name, (fx, fy) in fpos.items():
        ax2.text(fx, fy, f"${name}$", ha="center", va="center", fontsize=10, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#f8f9f9", ec="#7d3c98", lw=0.8))
    for src_f, dst_f in [("F2", "F4"), ("F4", "F3"), ("F3", "F1")]:
        sx, sy = fpos[src_f]
        dx, dy = fpos[dst_f]
        ax2.annotate("", xy=(dx, dy), xytext=(sx, sy),
                     arrowprops=dict(arrowstyle="->", color="#7d3c98", lw=1.6, ls=":", shrinkA=14, shrinkB=14))

    for v_id, (vx, vy) in coords.items():
        col = "#d35400" if v_id == 0 else "#2c3e50"
        ax2.scatter([vx], [vy], s=60 if v_id == 0 else 42, color=col, zorder=6)
        off_x = -0.15 if vx == 0 else (0.14 if vx == 2 else 0.08)
        off_y = -0.15 if vy == 0 else (0.14 if vy == 2 else 0.12)
        lbl = r"$r=0$" if v_id == 0 else str(v_id)
        ax2.text(vx + off_x, vy + off_y, lbl, fontsize=8.2, ha="center", va="center", color=col)

    ax2.set_xlim(-0.45, 2.45)
    ax2.set_ylim(-0.45, 2.38)
    ax2.set_title(r"(b) $2\times 2$ Disk (Regime B: $|T|=8, |T^*_{\mathrm{int}}|=3, + e_*$)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), fontsize=7.6, frameon=True)

    fig.tight_layout(pad=1.3)
    fig2_path = FIG_DIR / "fig2_tree_cotree_gauge_fixing.pdf"
    fig.savefig(fig2_path, format="pdf", bbox_inches="tight")
    plt.close(fig)

    out = {
        "char_vs_jacobi_max_abs_diff": max_diffs,
        "jacobi_min_value": min_vals,
        "weyl_unit_mass_check": weyl_masses,
        "s2_n1_tin1_tout2": s2_wilson_expectation(1, 1.0, 2.0),
        "s2_n1_tin1_tout10": s2_wilson_expectation(1, 1.0, 10.0),
        "disk_n1_tin1_exact": math.exp(-0.75 * 1.0),
        "figures": [str(fig1_path.name), str(fig2_path.name)],
    }
    (EXP_DIR / "numerical_diagnostics.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    res = run_diagnostics_and_figures()
    print(json.dumps(res, indent=2))
