"""
Interface hydration network (``hydration``) for macromolecular complexes.

Identifies 1st-shell bridging waters (H-bonded directly to polar N/O/S atoms on
both chain A and chain B) and 2nd-shell relay waters (H-bonded to a 1st-shell
water and at least one chain), shades every water by burial/B-factor, and renders
a crisp Nature-style two-sided network map between Chain A and Chain B.
"""
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
import pandas as pd

from .colorschemes import load_color_scheme, save_figure, theme_rc
from .interaction_map import RESIDUE_CLASS, WIDTH, _resnum, _short

_WATER_RESNAMES = {'HOH', 'WAT', 'SOL', 'TIP3', 'TIP4', 'SPC', 'H2O', 'DOD', 'TIP'}
_POLAR_ELEMENTS = {'N', 'O', 'S'}


def _atom_el(atom) -> str:
    el = (getattr(atom, 'element', '') or '').strip().upper()
    if el:
        return el
    name = atom.get_name().strip().upper().lstrip('0123456789')
    return name[:1] if name else 'C'


def _collect_polar_atoms(model, chain_id: str) -> List[Dict[str, Any]]:
    out = []
    if chain_id not in model:
        return out
    for res in model[chain_id]:
        if res.id[0] != ' ':
            continue
        rlabel = f"{res.resname.strip()} {res.id[1]}"
        for atom in res:
            el = _atom_el(atom)
            if el in _POLAR_ELEMENTS:
                out.append({
                    'chain': chain_id,
                    'res': rlabel,
                    'resname': res.resname.strip().upper(),
                    'atom': atom.get_name().strip(),
                    'coord': atom.get_coord().astype(np.float64),
                })
    return out


def _collect_waters(model) -> List[Dict[str, Any]]:
    waters = []
    for chain in model:
        for res in chain:
            rn = res.resname.strip().upper()
            if rn not in _WATER_RESNAMES and res.id[0] != 'W':
                continue
            oxy = None
            for atom in res:
                an = atom.get_name().strip().upper()
                if an in ('O', 'OW', 'OH2') or _atom_el(atom) == 'O':
                    oxy = atom
                    break
            if oxy is not None:
                waters.append({
                    'id': f"{chain.id}:W{res.id[1]}",
                    'resnum': int(res.id[1]),
                    'coord': oxy.get_coord().astype(np.float64),
                    'bfactor': float(oxy.get_bfactor()),
                })
    return waters


def detect_interface_hydration(
    structure,
    chain_a: str,
    chain_b: str,
    hbond_cutoff: float = 3.5,
) -> Dict[str, Any]:
    """
    Detect 1st-shell bridging waters and 2nd-shell relay waters between chain_a and chain_b.
    Returns a dict with ``waters_1st``, ``waters_2nd``, ``edges_a``, ``edges_b``, ``edges_ww``.
    """
    model = structure[0]
    pol_a = _collect_polar_atoms(model, chain_a)
    pol_b = _collect_polar_atoms(model, chain_b)
    waters = _collect_waters(model)

    empty = {'waters_1st': [], 'waters_2nd': [], 'edges_a': [], 'edges_b': [], 'edges_ww': [],
             'total_waters': len(waters)}
    if not pol_a or not pol_b or not waters:
        return empty

    wa_xyz = np.asarray([w['coord'] for w in waters], dtype=np.float64)
    a_xyz = np.asarray([p['coord'] for p in pol_a], dtype=np.float64)
    b_xyz = np.asarray([p['coord'] for p in pol_b], dtype=np.float64)

    # Pre-filter waters within 7.5 Å of BOTH chains for speed
    da_min = np.sqrt(np.min(np.sum((wa_xyz[:, None, :] - a_xyz[None, :, :]) ** 2, axis=2), axis=1))
    db_min = np.sqrt(np.min(np.sum((wa_xyz[:, None, :] - b_xyz[None, :, :]) ** 2, axis=2), axis=1))
    cand_idx = np.where((da_min <= hbond_cutoff + 3.6) & (db_min <= hbond_cutoff + 3.6))[0]
    if len(cand_idx) == 0:
        return empty

    c_waters = [waters[i] for i in cand_idx]
    cw_xyz = wa_xyz[cand_idx]

    da = np.sqrt(np.sum((cw_xyz[:, None, :] - a_xyz[None, :, :]) ** 2, axis=2))
    db = np.sqrt(np.sum((cw_xyz[:, None, :] - b_xyz[None, :, :]) ** 2, axis=2))
    dw = np.sqrt(np.sum((cw_xyz[:, None, :] - cw_xyz[None, :, :]) ** 2, axis=2))

    # 1st-shell bridging waters: direct H-bond (<= hbond_cutoff) to BOTH chain A and chain B
    shell1_idx = set()
    for i in range(len(c_waters)):
        if da[i].min() <= hbond_cutoff and db[i].min() <= hbond_cutoff:
            shell1_idx.add(i)

    # 2nd-shell relay waters: not in shell1, H-bonded to a chain (A or B) AND to a shell1 water or
    # another water forming an A-W1-W2-B two-water bridge
    shell2_idx = set()
    has_a = {i for i in range(len(c_waters)) if da[i].min() <= hbond_cutoff}
    has_b = {i for i in range(len(c_waters)) if db[i].min() <= hbond_cutoff}
    for i in range(len(c_waters)):
        if i in shell1_idx:
            continue
        if i not in has_a and i not in has_b:
            continue
        # Connected to a 1st-shell water
        linked_s1 = any(dw[i, j] <= hbond_cutoff for j in shell1_idx if j != i)
        # Or forms a 2-water A-W1-W2-B bridge
        linked_cross = (
            (i in has_a and any(dw[i, j] <= hbond_cutoff for j in has_b if j != i)) or
            (i in has_b and any(dw[i, j] <= hbond_cutoff for j in has_a if j != i))
        )
        if linked_s1 or linked_cross:
            shell2_idx.add(i)

    active = sorted(shell1_idx | shell2_idx)
    if not active:
        return empty

    # Estimate burial (count of nearby heavy polar atoms within 6 Å)
    waters_1st, waters_2nd = [], []
    edges_a, edges_b, edges_ww = [], [], []
    for i in active:
        w = dict(c_waters[i])
        w['shell'] = 1 if i in shell1_idx else 2
        w['burial'] = int(np.sum(da[i] <= 6.0) + np.sum(db[i] <= 6.0))
        if w['shell'] == 1:
            waters_1st.append(w)
        else:
            waters_2nd.append(w)

        # Best H-bond per residue on chain A and chain B
        best_a: Dict[str, Tuple[float, str]] = {}
        for ja in np.where(da[i] <= hbond_cutoff)[0]:
            r = pol_a[ja]['res']
            d = float(da[i, ja])
            if r not in best_a or d < best_a[r][0]:
                best_a[r] = (d, pol_a[ja]['atom'])
        for r, (d, an) in best_a.items():
            edges_a.append({'water': w['id'], 'res': r, 'atom': an, 'dist': d, 'shell': w['shell']})

        best_b: Dict[str, Tuple[float, str]] = {}
        for jb in np.where(db[i] <= hbond_cutoff)[0]:
            r = pol_b[jb]['res']
            d = float(db[i, jb])
            if r not in best_b or d < best_b[r][0]:
                best_b[r] = (d, pol_b[jb]['atom'])
        for r, (d, an) in best_b.items():
            edges_b.append({'water': w['id'], 'res': r, 'atom': an, 'dist': d, 'shell': w['shell']})

    for idx_i, i in enumerate(active):
        for j in active[idx_i + 1:]:
            if dw[i, j] <= hbond_cutoff:
                edges_ww.append({
                    'w1': c_waters[i]['id'],
                    'w2': c_waters[j]['id'],
                    'dist': float(dw[i, j]),
                })

    return {
        'waters_1st': waters_1st,
        'waters_2nd': waters_2nd,
        'edges_a': edges_a,
        'edges_b': edges_b,
        'edges_ww': edges_ww,
        'total_waters': len(waters),
    }


def draw_hydration_map(
    structure,
    df: Optional[pd.DataFrame],
    chain_a: str,
    chain_b: str,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[Any] = None,
    hbond_cutoff: float = 3.5,
    max_waters: int = 24,
    dpi: int = 300,
) -> str:
    """
    Draw a Nature-style 1st- and 2nd-shell interface hydration network map
    between Chain A (left) and Chain B (right).
    """
    theme = load_color_scheme(color_scheme)
    hyd = detect_interface_hydration(structure, chain_a, chain_b, hbond_cutoff=hbond_cutoff)
    w1 = sorted(hyd['waters_1st'], key=lambda w: (-w['burial'], w['bfactor']))
    w2 = sorted(hyd['waters_2nd'], key=lambda w: (-w['burial'], w['bfactor']))
    waters = (w1 + w2)[:max_waters]
    kept_ids = {w['id'] for w in waters}

    edges_a = [e for e in hyd['edges_a'] if e['water'] in kept_ids]
    edges_b = [e for e in hyd['edges_b'] if e['water'] in kept_ids]
    edges_ww = [e for e in hyd['edges_ww'] if e['w1'] in kept_ids and e['w2'] in kept_ids]

    res_a = sorted({e['res'] for e in edges_a}, key=_resnum)
    res_b = sorted({e['res'] for e in edges_b}, key=_resnum)

    col_w = theme['type_colours'].get('Water-mediated', '#4DBBD5')
    col_a = theme['chains'][0]
    col_b = theme['chains'][1]

    with plt.rc_context(theme_rc(theme)):
        n_rows = max(len(res_a), len(res_b), len(waters), 4)
        fig_h = max(3.6, min(7.2, 1.55 + 0.28 * n_rows))
        fig, ax = plt.subplots(figsize=(WIDTH, fig_h))
        fig.subplots_adjust(left=0.04, right=0.96, top=0.86, bottom=0.14)

        heading = title or f'Interface hydration network — Chain {chain_a} × Chain {chain_b} (cutoff {hbond_cutoff:.1f} Å)'
        fig.text(0.03, 0.965, heading, fontsize=7.5, fontweight='bold', va='top', color=theme['ink'])
        fig.text(
            0.03, 0.915,
            f"1st-shell bridging waters: {len(hyd['waters_1st'])}   ·   "
            f"2nd-shell relay waters: {len(hyd['waters_2nd'])}   ·   "
            f"Water–water H-bonds: {len(hyd['edges_ww'])}   ·   "
            f"Total waters in structure: {hyd['total_waters']}",
            fontsize=5.8, va='top', color=theme['muted'],
        )

        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(-0.6, float(n_rows) + 0.6)
        ax.axis('off')

        if not waters:
            ax.text(
                5.0, 0.5 * n_rows,
                f"No interfacial bridging or relay waters found between Chain {chain_a} and Chain {chain_b} "
                f"within {hbond_cutoff:.1f} Å.\n"
                f"(Total waters in structure: {hyd['total_waters']})",
                ha='center', va='center', fontsize=7, color=theme['muted'],
            )
            save_figure(fig, output_file, theme, dpi=dpi)
            return output_file

        # Column headers
        ax.text(1.3, n_rows + 0.35, f'Chain {chain_a} polar residues', ha='center', va='bottom',
                fontsize=6.5, fontweight='bold', color=col_a)
        ax.text(5.0, n_rows + 0.35, 'Interfacial water shells', ha='center', va='bottom',
                fontsize=6.5, fontweight='bold', color=col_w)
        ax.text(8.7, n_rows + 0.35, f'Chain {chain_b} polar residues', ha='center', va='bottom',
                fontsize=6.5, fontweight='bold', color=col_b)

        # Y-positions for left/right residues
        ya_vals = np.linspace(n_rows - 0.3, 0.3, len(res_a)) if len(res_a) > 1 else [0.5 * n_rows]
        yb_vals = np.linspace(n_rows - 0.3, 0.3, len(res_b)) if len(res_b) > 1 else [0.5 * n_rows]
        pos_a = {r: (1.3, float(y)) for r, y in zip(res_a, ya_vals)}
        pos_b = {r: (8.7, float(y)) for r, y in zip(res_b, yb_vals)}

        # Order waters by mean y of their connected residues to minimize crossings
        w_target_y = {}
        for w in waters:
            ys = [pos_a[e['res']][1] for e in edges_a if e['water'] == w['id']] + \
                 [pos_b[e['res']][1] for e in edges_b if e['water'] == w['id']]
            w_target_y[w['id']] = float(np.mean(ys)) if ys else 0.5 * n_rows
        waters_sorted = sorted(waters, key=lambda w: -w_target_y[w['id']])
        yw_vals = np.linspace(n_rows - 0.3, 0.3, len(waters_sorted)) if len(waters_sorted) > 1 else [0.5 * n_rows]

        # Stagger 1st-shell at x=5.0, 2nd-shell slightly toward its anchored chain (x=4.1 or x=5.9)
        pos_w: Dict[str, Tuple[float, float]] = {}
        for w, y in zip(waters_sorted, yw_vals):
            if w['shell'] == 1:
                xw = 5.0
            else:
                na = sum(1 for e in edges_a if e['water'] == w['id'])
                nb = sum(1 for e in edges_b if e['water'] == w['id'])
                xw = 4.05 if na >= nb else 5.95
            pos_w[w['id']] = (xw, float(y))

        # Draw water–water H-bonds (thin dashed)
        for e in edges_ww:
            x1, y1 = pos_w[e['w1']]
            x2, y2 = pos_w[e['w2']]
            ax.plot([x1, x2], [y1, y2], color=col_w, ls=':', lw=0.85, alpha=0.85, zorder=2)

        # Draw chain–water H-bonds (bold solid for 1st-shell, thinner dashed for 2nd-shell)
        for e in edges_a:
            x1, y1 = pos_a[e['res']]
            x2, y2 = pos_w[e['water']]
            is_s1 = e['shell'] == 1
            ax.plot([x1 + 0.95, x2], [y1, y2], color=col_w, ls='-' if is_s1 else '--',
                    lw=1.3 if is_s1 else 0.85, alpha=0.9 if is_s1 else 0.72, zorder=3)
            mx, my = 0.55 * (x1 + 0.95) + 0.45 * x2, 0.55 * y1 + 0.45 * y2
            ax.text(mx, my + 0.08, f"{e['dist']:.1f}", fontsize=4.5, ha='center', va='bottom',
                    color=theme['muted'], zorder=6)

        for e in edges_b:
            x1, y1 = pos_w[e['water']]
            x2, y2 = pos_b[e['res']]
            is_s1 = e['shell'] == 1
            ax.plot([x1, x2 - 0.95], [y1, y2], color=col_w, ls='-' if is_s1 else '--',
                    lw=1.3 if is_s1 else 0.85, alpha=0.9 if is_s1 else 0.72, zorder=3)
            mx, my = 0.45 * x1 + 0.55 * (x2 - 0.95), 0.45 * y1 + 0.55 * y2
            ax.text(mx, my + 0.08, f"{e['dist']:.1f}", fontsize=4.5, ha='center', va='bottom',
                    color=theme['muted'], zorder=6)

        # Draw Chain A and Chain B residue pills
        for side_pos, side_col in ((pos_a, col_a), (pos_b, col_b)):
            for rlab, (x, y) in side_pos.items():
                rclass = RESIDUE_CLASS.get(rlab.split()[0], 'Other')
                fill = theme['class_fills'].get(rclass, theme['panel'])
                box = FancyBboxPatch(
                    (x - 0.95, y - 0.24), 1.90, 0.48,
                    boxstyle='round,pad=0.05,rounding_size=0.12',
                    fc=fill, ec=side_col, lw=0.8, zorder=4,
                )
                ax.add_patch(box)
                ax.text(x, y, _short(rlab), ha='center', va='center',
                        fontsize=5.8, fontweight='bold', color=theme['ink'], zorder=5)

        # Draw water nodes shaded by burial/B-factor
        bfactors = [w['bfactor'] for w in waters_sorted if w['bfactor'] > 0]
        b_lo, b_hi = (min(bfactors), max(bfactors)) if len(bfactors) >= 2 else (10.0, 50.0)
        span_b = max(b_hi - b_lo, 1.0)
        for w in waters_sorted:
            xw, yw = pos_w[w['id']]
            # Higher burial / lower B-factor -> deeper saturation
            norm_order = 1.0 - np.clip((w['bfactor'] - b_lo) / span_b, 0.0, 1.0) if bfactors else min(1.0, w['burial'] / 8.0)
            alpha = 0.45 + 0.50 * float(norm_order)
            is_s1 = w['shell'] == 1
            ax.scatter([xw], [yw], s=230 if is_s1 else 160,
                       fc=col_w, ec=theme['ink'] if is_s1 else col_w,
                       lw=1.1 if is_s1 else 0.7, alpha=alpha, zorder=5)
            ax.text(xw, yw, f"W{w['resnum']}", ha='center', va='center',
                    fontsize=4.9, fontweight='bold',
                    color='#FFFFFF' if (alpha > 0.65 and not theme['is_dark']) or theme['is_dark'] else theme['ink'],
                    zorder=6)

        handles = [
            Line2D([0], [0], color=col_w, lw=1.4, ls='-', label='1st-shell direct bridge'),
            Line2D([0], [0], color=col_w, lw=0.9, ls='--', label='2nd-shell relay H-bond'),
            Line2D([0], [0], color=col_w, lw=0.9, ls=':', label='Water–water H-bond'),
            Line2D([0], [0], marker='o', ls='', mfc=col_w, mec=theme['ink'], ms=6, label='Ordered / buried water (darker)'),
        ]
        fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.02),
                   fontsize=5.5, frameon=False)
        save_figure(fig, output_file, theme, dpi=dpi)
    return output_file
