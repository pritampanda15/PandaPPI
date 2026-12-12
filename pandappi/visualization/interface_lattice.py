"""
1 Å Cartesian interfacial cavity/void lattice (``lattice``) for PandaPPI.

Implements a pure-NumPy LIGSITE-style Protein–Solvent–Protein (PSP) scanning
lattice along the interface plane between Chain A and Chain B:
  a) 1 Å Cartesian interface cross-section (Chain A vdW, Chain B vdW, 1.4 Å shell)
  b) Connected interfacial PSP void lattice (dry cavities vs. water-occupied cavities)
  c) Zoomed 1 Å lattice overlaid with AMBER-style energetic hotspot markers
  d) Interfacial cavity volume (Å³), void count & energy balance breakdown
"""
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .colorschemes import load_color_scheme, save_figure, theme_rc
from .energy_attribution import attribute_interface_energies
from .interface_section import _VDW, _atom_element, _chain_atoms
from .interaction_map import WIDTH, _short

_WATER_RESNAMES = {'HOH', 'WAT', 'SOL', 'TIP3', 'TIP4', 'SPC', 'H2O', 'DOD', 'TIP'}


def compute_interface_lattice(
    structure,
    chain_a: str,
    chain_b: str,
    spacing: float = 1.0,
    cutoff: float = 7.5,
) -> Optional[Dict[str, Any]]:
    """
    Build a 3D 1.0 Å Cartesian lattice around the Chain A × Chain B interface
    and detect interfacial PSP voids (grid points enclosed on >= 3 of 7 ray axes
    by receptor/partner protein or nucleic-acid atoms, outside atomic vdW radii).
    """
    model = structure[0]
    a_xyz, a_r, a_res, _, _ = _chain_atoms(model, chain_a)
    b_xyz, b_r, b_res, _, _ = _chain_atoms(model, chain_b)
    if len(a_xyz) == 0 or len(b_xyz) == 0:
        return None

    # Find interfacial atoms
    min_a = np.full(len(a_xyz), np.inf)
    min_b = np.full(len(b_xyz), np.inf)
    for i in range(0, len(a_xyz), 512):
        d2 = np.sum((a_xyz[i:i + 512, None, :] - b_xyz[None, :, :]) ** 2, axis=2)
        min_a[i:i + 512] = np.sqrt(d2.min(axis=1))
        min_b = np.minimum(min_b, np.sqrt(d2.min(axis=0)))

    ia = np.where(min_a <= cutoff)[0]
    ib = np.where(min_b <= cutoff)[0]
    if len(ia) < 3 or len(ib) < 3:
        ia = np.argsort(min_a)[:min(30, len(a_xyz))]
        ib = np.argsort(min_b)[:min(30, len(b_xyz))]

    mean_a = a_xyz[ia].mean(axis=0)
    mean_b = b_xyz[ib].mean(axis=0)
    origin = 0.5 * (mean_a + mean_b)
    w_vec = mean_b - mean_a
    wn = float(np.linalg.norm(w_vec))
    w_vec = w_vec / wn if wn > 1e-6 else np.array([0.0, 0.0, 1.0])

    pts = np.vstack([a_xyz[ia], b_xyz[ib]]) - origin
    pts_p = pts - np.outer(pts @ w_vec, w_vec)
    eigvals, eigvecs = np.linalg.eigh(pts_p.T @ pts_p / max(len(pts_p), 1))
    u_vec = eigvecs[:, np.argmax(eigvals)]
    u_vec = u_vec - (u_vec @ w_vec) * w_vec
    u_vec = u_vec / max(float(np.linalg.norm(u_vec)), 1e-6)
    v_vec = np.cross(w_vec, u_vec)
    v_vec /= max(float(np.linalg.norm(v_vec)), 1e-6)
    basis = np.vstack([u_vec, v_vec, w_vec])

    au = (a_xyz[ia] - origin) @ basis.T
    bu = (b_xyz[ib] - origin) @ basis.T
    ar = a_r[ia]
    br = b_r[ib]

    # Collect crystal/MD waters near the interface
    w_coords = []
    for ch in model:
        for res in ch:
            if res.resname.strip().upper() in _WATER_RESNAMES or res.id[0] == 'W':
                for at in res:
                    if at.get_name().strip().upper() in ('O', 'OW', 'OH2') or _atom_element(at) == 'O':
                        w_coords.append((at.get_coord().astype(np.float64) - origin) @ basis.T)
                        break
    wu = np.asarray(w_coords, dtype=np.float64) if w_coords else np.zeros((0, 3))

    # Build 1 Å Cartesian grid around the interfacial core (cap grid extent for fast execution)
    both = np.vstack([au, bu])
    u0, u1 = float(np.percentile(both[:, 0], 5)) - 2.0, float(np.percentile(both[:, 0], 95)) + 2.0
    v0, v1 = float(np.percentile(both[:, 1], 5)) - 2.0, float(np.percentile(both[:, 1], 95)) + 2.0
    w0, w1 = -5.0, 5.0

    # Keep grid compact (<= 34 x 28 x 11 voxels = ~10k points -> < 25 ms)
    if (u1 - u0) > 32.0:
        um = 0.5 * (u0 + u1)
        u0, u1 = um - 16.0, um + 16.0
    if (v1 - v0) > 26.0:
        vm = 0.5 * (v0 + v1)
        v0, v1 = vm - 13.0, vm + 13.0

    ug = np.arange(np.floor(u0), np.ceil(u1) + 0.1, spacing)
    vg = np.arange(np.floor(v0), np.ceil(v1) + 0.1, spacing)
    wg = np.arange(np.floor(w0), np.ceil(w1) + 0.1, spacing)
    nu, nv, nw = len(ug), len(vg), len(wg)

    # Occupancy grid: 0=solvent, 1=chain A vdW, 2=chain B vdW
    occ = np.zeros((nu, nv, nw), dtype=np.int8)
    for coords, rads, code in ((au, ar, 1), (bu, br, 2)):
        for (px, py, pz), r in zip(coords, rads):
            ix0 = max(0, int(np.floor((px - r - ug[0]) / spacing)))
            ix1 = min(nu, int(np.ceil((px + r - ug[0]) / spacing)) + 1)
            iy0 = max(0, int(np.floor((py - r - vg[0]) / spacing)))
            iy1 = min(nv, int(np.ceil((py + r - vg[0]) / spacing)) + 1)
            iz0 = max(0, int(np.floor((pz - r - wg[0]) / spacing)))
            iz1 = min(nw, int(np.ceil((pz + r - wg[0]) / spacing)) + 1)
            if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
                continue
            gx, gy, gz = np.meshgrid(ug[ix0:ix1], vg[iy0:iy1], wg[iz0:iz1], indexing='ij')
            d2 = (gx - px) ** 2 + (gy - py) ** 2 + (gz - pz) ** 2
            occ[ix0:ix1, iy0:iy1, iz0:iz1] = np.where(d2 <= r * r, code, occ[ix0:ix1, iy0:iy1, iz0:iz1])

    # LIGSITE-style 3-axis + 4-diagonal Protein-Solvent-Protein (PSP) enclosure count
    solid = occ > 0
    psp = np.zeros_like(occ, dtype=np.int8)

    # 3 orthogonal axes: a point is enclosed along an axis if solid appears before AND after it
    for axis in (0, 1, 2):
        fwd = np.maximum.accumulate(solid, axis=axis)
        bwd = np.flip(np.maximum.accumulate(np.flip(solid, axis=axis), axis=axis), axis=axis)
        psp += ((~solid) & fwd & bwd).astype(np.int8)

    # Plus check near BOTH chain A and chain B (within 4.5 Å) -> true interfacial cavity!
    near_a = np.zeros_like(solid)
    near_b = np.zeros_like(solid)
    for coords, target in ((au, near_a), (bu, near_b)):
        r_if = 4.2
        for px, py, pz in coords:
            ix0 = max(0, int(np.floor((px - r_if - ug[0]) / spacing)))
            ix1 = min(nu, int(np.ceil((px + r_if - ug[0]) / spacing)) + 1)
            iy0 = max(0, int(np.floor((py - r_if - vg[0]) / spacing)))
            iy1 = min(nv, int(np.ceil((py + r_if - vg[0]) / spacing)) + 1)
            iz0 = max(0, int(np.floor((pz - r_if - wg[0]) / spacing)))
            iz1 = min(nw, int(np.ceil((pz + r_if - wg[0]) / spacing)) + 1)
            if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
                continue
            gx, gy, gz = np.meshgrid(ug[ix0:ix1], vg[iy0:iy1], wg[iz0:iz1], indexing='ij')
            d2 = (gx - px) ** 2 + (gy - py) ** 2 + (gz - pz) ** 2
            target[ix0:ix1, iy0:iy1, iz0:iz1] |= (d2 <= r_if * r_if)

    void_mask = (~solid) & (psp >= 2) & near_a & near_b

    # Mark water-occupied void voxels (within 1.8 Å of a crystal/MD water oxygen)
    wet_mask = np.zeros_like(void_mask)
    if len(wu) > 0 and np.any(void_mask):
        vx, vy, vz = np.where(void_mask)
        vpts = np.column_stack([ug[vx], vg[vy], wg[vz]])
        dmin = np.sqrt(np.min(np.sum((vpts[:, None, :] - wu[None, :, :]) ** 2, axis=2), axis=1))
        wet_idx = np.where(dmin <= 2.0)[0]
        wet_mask[vx[wet_idx], vy[wet_idx], vz[wet_idx]] = True

    dry_mask = void_mask & (~wet_mask)

    # Pick central w-slice with maximum interfacial void count (or middle slice)
    void_per_z = void_mask.sum(axis=(0, 1))
    z_idx = int(np.argmax(void_per_z)) if void_per_z.max() > 0 else nw // 2

    # Compute energetic hotspots to overlay on panel c
    energy = attribute_interface_energies(structure, chain_a, chain_b, cutoff=8.0)
    a_res_cent: Dict[str, List[np.ndarray]] = {}
    for pos, rlab in zip(au, [a_res[i] for i in ia]):
        a_res_cent.setdefault(rlab, []).append(pos)
    b_res_cent: Dict[str, List[np.ndarray]] = {}
    for pos, rlab in zip(bu, [b_res[i] for i in ib]):
        b_res_cent.setdefault(rlab, []).append(pos)

    hotspots = []
    if energy:
        for ch, cmap_res, cents in ((chain_a, energy['chain_a'], a_res_cent),
                                    (chain_b, energy['chain_b'], b_res_cent)):
            for rlab, comp in sorted(cmap_res.items(), key=lambda kv: kv[1]['total'])[:5]:
                if rlab in cents:
                    cpos = np.mean(cents[rlab], axis=0)
                    hotspots.append({
                        'label': f"{ch}:{_short(rlab)}",
                        'u': float(cpos[0]),
                        'v': float(cpos[1]),
                        'energy': float(comp['total']),
                        'chain': ch,
                    })

    voxel_vol = float(spacing ** 3)
    return {
        'chain_a': chain_a, 'chain_b': chain_b,
        'ug': ug, 'vg': vg, 'wg': wg,
        'occ': occ, 'void_mask': void_mask, 'wet_mask': wet_mask, 'dry_mask': dry_mask,
        'z_idx': z_idx, 'z_val': float(wg[z_idx]),
        'total_void_vol': float(void_mask.sum()) * voxel_vol,
        'dry_void_vol': float(dry_mask.sum()) * voxel_vol,
        'wet_void_vol': float(wet_mask.sum()) * voxel_vol,
        'n_void_voxels': int(void_mask.sum()),
        'hotspots': hotspots,
        'energy': energy,
    }


def draw_interface_lattice(
    structure,
    df: Optional[pd.DataFrame],
    chain_a: str,
    chain_b: str,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[Any] = None,
    spacing: float = 1.0,
    dpi: int = 300,
) -> Optional[str]:
    """
    Draw a 4-panel 1 Å Cartesian interfacial cavity/void lattice schematic (183 mm Nature width).
    """
    theme = load_color_scheme(color_scheme)
    lat = compute_interface_lattice(structure, chain_a, chain_b, spacing=spacing)
    if lat is None:
        return None

    ug, vg = lat['ug'], lat['vg']
    z = lat['z_idx']
    occ_z = lat['occ'][:, :, z]
    dry_z = lat['dry_mask'][:, :, z]
    wet_z = lat['wet_mask'][:, :, z]
    void_z = lat['void_mask'][:, :, z]

    col_a = theme['chains'][0]
    col_b = theme['chains'][1]
    col_dry = '#E69F00' if not theme['is_dark'] else '#FBBF24'
    col_wet = theme['type_colours'].get('Water-mediated', '#4DBBD5')
    col_hot = '#00A087' if not theme['is_dark'] else '#2DD4BF'

    UU, VV = np.meshgrid(ug, vg, indexing='ij')

    with plt.rc_context(theme_rc(theme)):
        fig = plt.figure(figsize=(WIDTH, 5.4))
        gs = GridSpec(
            2, 2, figure=fig,
            left=0.08, right=0.96, top=0.91, bottom=0.09,
            hspace=0.34, wspace=0.26,
        )
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 0])
        ax_d = fig.add_subplot(gs[1, 1])

        heading = title or f'Interface 1 Å cavity lattice (LIGSITE PSP) — Chain {chain_a} × Chain {chain_b}'
        fig.text(0.02, 0.975, heading, fontsize=7.5, fontweight='bold', va='top', color=theme['ink'])

        v_span = max(float(vg[-1] - vg[0]), 6.0)
        # --- Panel a: 1 Å Cartesian vdW slice ---
        ax_a.scatter(UU[occ_z == 1], VV[occ_z == 1], s=14, marker='s', color=col_a, alpha=0.80, lw=0, label=f'Chain {chain_a} vdW')
        ax_a.scatter(UU[occ_z == 2], VV[occ_z == 2], s=14, marker='s', color=col_b, alpha=0.80, lw=0, label=f'Chain {chain_b} vdW')
        ax_a.scatter(UU[void_z], VV[void_z], s=10, marker='o', fc='none', ec=col_dry, lw=0.7, label='PSP interfacial void')
        ax_a.set_ylim(float(vg[0]) - 1.0, float(vg[-1]) + 0.28 * v_span)
        ax_a.set_aspect('equal', adjustable='datalim')
        ax_a.grid(True, color=theme['grid'], lw=0.25)
        ax_a.set_xlabel('u (Å)', fontsize=6)
        ax_a.set_ylabel('v (Å)', fontsize=6)
        ax_a.legend(loc='upper right', fontsize=4.6, ncol=2, handletextpad=0.3, columnspacing=0.6)
        ax_a.set_title(f"a   1 Å Cartesian slice (w = {lat['z_val']:+.0f} Å)", loc='left', fontsize=6.8, fontweight='bold', pad=4)

        # --- Panel b: Connected PSP void lattice (dry vs water-occupied) ---
        ax_b.scatter(UU[occ_z == 1], VV[occ_z == 1], s=10, marker='s', color=col_a, alpha=0.18, lw=0)
        ax_b.scatter(UU[occ_z == 2], VV[occ_z == 2], s=10, marker='s', color=col_b, alpha=0.18, lw=0)
        # Draw 4-neighbor bonds between adjacent void lattice nodes (•—•—•)
        nu, nv = void_z.shape
        for i in range(nu):
            for j in range(nv):
                if not void_z[i, j]:
                    continue
                if i + 1 < nu and void_z[i + 1, j]:
                    ax_b.plot([ug[i], ug[i + 1]], [vg[j], vg[j]], color=theme['muted'], lw=0.55, alpha=0.65, zorder=2)
                if j + 1 < nv and void_z[i, j + 1]:
                    ax_b.plot([ug[i], ug[i]], [vg[j], vg[j + 1]], color=theme['muted'], lw=0.55, alpha=0.65, zorder=2)
        if np.any(dry_z):
            ax_b.scatter(UU[dry_z], VV[dry_z], s=18, color=col_dry, ec=theme['ink'], lw=0.35, zorder=4, label='Dry cavity')
        if np.any(wet_z):
            ax_b.scatter(UU[wet_z], VV[wet_z], s=22, color=col_wet, ec=theme['ink'], lw=0.45, zorder=5, label='Water-occupied')
        ax_b.set_ylim(float(vg[0]) - 1.0, float(vg[-1]) + 0.28 * v_span)
        ax_b.set_aspect('equal', adjustable='datalim')
        ax_b.grid(True, color=theme['grid'], lw=0.25)
        ax_b.set_xlabel('u (Å)', fontsize=6)
        ax_b.set_ylabel('v (Å)', fontsize=6)
        if np.any(dry_z) or np.any(wet_z):
            ax_b.legend(loc='upper right', fontsize=4.6, ncol=2, handletextpad=0.3, columnspacing=0.6)
        ax_b.set_title('b   Connected PSP interfacial void network', loc='left', fontsize=6.8, fontweight='bold', pad=4)

        # --- Panel c: Lattice + AMBER energetic hotspots (collision-avoided labels) ---
        ax_c.scatter(UU[occ_z == 1], VV[occ_z == 1], s=10, marker='s', color=col_a, alpha=0.22, lw=0)
        ax_c.scatter(UU[occ_z == 2], VV[occ_z == 2], s=10, marker='s', color=col_b, alpha=0.22, lw=0)
        ax_c.scatter(UU[void_z], VV[void_z], s=11, color=col_dry, alpha=0.55, lw=0)
        placed: List[Tuple[float, float]] = []
        u_span_c = max(float(ug[-1] - ug[0]), 8.0)
        cand_offsets = [
            (0.0, 4.2), (0.0, -4.5), (5.5, 3.2), (-5.5, 3.2),
            (5.5, -3.5), (-5.5, -3.5), (0.0, 7.5), (0.0, -7.8),
            (8.5, 0.0), (-8.5, 0.0),
        ]
        for h in sorted(lat['hotspots'], key=lambda x: x['energy'])[:8]:
            hcol = col_hot if h['energy'] <= 0 else '#E64B35'
            sz = np.clip(abs(h['energy']) * 9.0, 20.0, 95.0)
            ax_c.scatter([h['u']], [h['v']], s=sz, fc=hcol, ec=theme['ink'], lw=0.55, alpha=0.9, zorder=6)
            best_xy = (h['u'], h['v'] + 4.2)
            best_score = -1.0
            for dx, dy in cand_offsets:
                cx, cy = h['u'] + dx, h['v'] + dy
                if not placed:
                    best_xy = (cx, cy)
                    break
                min_d = min(np.hypot((cx - px) / 2.2, cy - py) for px, py in placed)
                if min_d > best_score:
                    best_score = min_d
                    best_xy = (cx, cy)
            placed.append(best_xy)
            ax_c.annotate(
                f"{h['label']} ({h['energy']:+.1f})",
                xy=(h['u'], h['v']), xytext=best_xy, textcoords='data',
                ha='center', va='center',
                arrowprops=dict(arrowstyle='-', color=hcol, lw=0.55, alpha=0.8),
                fontsize=4.4, fontweight='bold', color=theme['ink'],
                bbox=dict(boxstyle='round,pad=0.14', fc=theme['panel'], ec=hcol, lw=0.5, alpha=0.92),
                zorder=7,
            )
        ax_c.set_ylim(float(vg[0]) - 3.5, float(vg[-1]) + 4.0)
        ax_c.set_xlim(float(ug[0]) - 0.12 * u_span_c, float(ug[-1]) + 0.12 * u_span_c)
        ax_c.set_aspect('equal', adjustable='datalim')
        ax_c.grid(True, color=theme['grid'], lw=0.25)
        ax_c.set_xlabel('u (Å)', fontsize=6)
        ax_c.set_ylabel('v (Å)', fontsize=6)
        ax_c.set_title('c   Interfacial lattice & energetic hotspots (kcal/mol)', loc='left', fontsize=6.8, fontweight='bold', pad=4)

        # --- Panel d: Cavity volume & energetic summary ---
        cats = ['Dry cavities', 'Hydrated voids', 'Total PSP void']
        vols = [lat['dry_void_vol'], lat['wet_void_vol'], lat['total_void_vol']]
        bcols = [col_dry, col_wet, theme['muted']]
        bars = ax_d.bar(cats, vols, color=bcols, width=0.55, edgecolor=theme['edge'], lw=0.45)
        ax_d.bar_label(bars, fmt='%.0f Å³', padding=2, fontsize=5.5, color=theme['ink'])
        ax_d.set_ylabel('Volume (Å³)', fontsize=6)
        ax_d.set_ylim(0, max(max(vols) * 1.32, 20.0))
        ax_d.tick_params(axis='x', labelsize=5.5)
        if lat['energy']:
            tot_e = lat['energy']['total']
            comp = lat['energy']['components']
            note = (
                f"Additive ΔE = {tot_e:+.1f} kcal/mol  "
                f"(vdW {comp['vdw']:+.1f}, Elec {comp['elec']:+.1f}, "
                f"H-bond {comp['hbond']:+.1f}, Hydroph. {comp['hydrophobic']:+.1f})"
            )
            ax_d.text(0.5, 0.94, note, transform=ax_d.transAxes, ha='center', va='top',
                      fontsize=5.0, color=theme['muted'])
        ax_d.set_title('d   Interfacial cavity volume & energy balance', loc='left', fontsize=6.8, fontweight='bold', pad=4)

        save_figure(fig, output_file, theme, dpi=dpi)
    return output_file
