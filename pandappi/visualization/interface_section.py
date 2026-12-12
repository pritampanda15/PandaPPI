"""
Interface tomographic cross-section (``section``) and 3-view orthographic
architectural blueprint (``atlas``) for macromolecular interfaces in PandaPPI.

Uses pure NumPy height-field rolling-probe (1.4 Å) Connolly SES projection
along the principal interface axes (u = length, v = width, w = depth normal
from receptor chain A toward partner chain B) — zero extra dependencies.
"""
import html as _html
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

from .colorschemes import load_color_scheme, save_figure, theme_rc, type_style
from .interaction_map import ELEMENT_COLOR, WIDTH, _resnum, _short

_VDW = {
    'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'P': 1.80,
    'F': 1.47, 'CL': 1.75, 'BR': 1.85, 'I': 1.98, 'H': 1.20,
    'ZN': 1.39, 'MG': 1.73, 'CA': 2.31, 'FE': 1.40,
}

_BACKBONE_ATOMS = {'CA', 'P', "C4'"}


def _atom_element(atom) -> str:
    el = (getattr(atom, 'element', '') or '').strip().upper()
    if el and el in _VDW:
        return el
    name = atom.get_name().strip().upper().lstrip('0123456789')
    if len(name) >= 2 and name[:2] in _VDW:
        return name[:2]
    return name[:1] if name else 'C'


def _chain_atoms(model, chain_id: str) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], List[str]]:
    """Return heavy-atom coords, vdW radii, residue labels, atom names, elements for a chain."""
    coords, radii, rlabels, anames, elems = [], [], [], [], []
    if chain_id not in model:
        return np.zeros((0, 3)), np.zeros(0), [], [], []
    for res in model[chain_id]:
        if res.id[0] != ' ':
            continue
        rlabel = f"{res.resname.strip()} {res.id[1]}"
        for atom in res:
            el = _atom_element(atom)
            if el == 'H':
                continue
            coords.append(atom.get_coord().astype(np.float64))
            radii.append(_VDW.get(el, 1.70))
            rlabels.append(rlabel)
            anames.append(atom.get_name().strip())
            elems.append(el)
    if not coords:
        return np.zeros((0, 3)), np.zeros(0), [], [], []
    return np.asarray(coords, dtype=np.float64), np.asarray(radii, dtype=np.float64), rlabels, anames, elems


def _pair_df(df: Optional[pd.DataFrame], chain_a: str, chain_b: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    m1 = (df['Chain1'] == chain_a) & (df['Chain2'] == chain_b)
    m2 = (df['Chain1'] == chain_b) & (df['Chain2'] == chain_a)
    sub = df[m1 | m2].copy()
    if sub.empty:
        return sub
    swap = sub['Chain1'] == chain_b
    for c1, c2 in (('Chain1', 'Chain2'), ('Residue1', 'Residue2'), ('Atom1', 'Atom2')):
        a = sub.loc[swap, c1].copy()
        sub.loc[swap, c1] = sub.loc[swap, c2]
        sub.loc[swap, c2] = a
    return sub


def _build_interface_frame(structure, df: Optional[pd.DataFrame], chain_a: str, chain_b: str,
                           cutoff: float = 8.5, grid_step: float = 0.35) -> Optional[Dict[str, Any]]:
    """
    Build a PCA-aligned local coordinate frame (u, v, w) for the chain_a / chain_b
    interface and compute the rolling-probe (1.4 Å) height-field Connolly SES
    of receptor chain_a under partner chain_b.
    """
    model = structure[0]
    ca_xyz, ca_r, ca_res, ca_an, ca_el = _chain_atoms(model, chain_a)
    cb_xyz, cb_r, cb_res, cb_an, cb_el = _chain_atoms(model, chain_b)
    if len(ca_xyz) == 0 or len(cb_xyz) == 0:
        return None

    # Pairwise distances to identify interfacial region
    # Chunk to stay memory-light on large complexes
    min_a = np.full(len(ca_xyz), np.inf)
    min_b = np.full(len(cb_xyz), np.inf)
    chunk = 512
    for i in range(0, len(ca_xyz), chunk):
        d2 = np.sum((ca_xyz[i:i + chunk, None, :] - cb_xyz[None, :, :]) ** 2, axis=2)
        min_a[i:i + chunk] = np.sqrt(d2.min(axis=1))
        min_b = np.minimum(min_b, np.sqrt(d2.min(axis=0)))

    sel_a = np.where(min_a <= cutoff)[0]
    sel_b = np.where(min_b <= cutoff)[0]
    if len(sel_a) < 3 or len(sel_b) < 3:
        # Relax to nearest atoms
        sel_a = np.argsort(min_a)[:min(40, len(ca_xyz))]
        sel_b = np.argsort(min_b)[:min(40, len(cb_xyz))]

    core_a = sel_a[min_a[sel_a] <= min(5.5, max(5.5, float(min_a[sel_a].min()) + 2.5))]
    core_b = sel_b[min_b[sel_b] <= min(5.5, max(5.5, float(min_b[sel_b].min()) + 2.5))]
    if len(core_a) < 3:
        core_a = sel_a
    if len(core_b) < 3:
        core_b = sel_b

    mean_a = ca_xyz[core_a].mean(axis=0)
    mean_b = cb_xyz[core_b].mean(axis=0)
    origin = 0.5 * (mean_a + mean_b)

    # Normal vector w pointing from receptor (A) -> partner (B)
    w_vec = mean_b - mean_a
    wn = float(np.linalg.norm(w_vec))
    if wn < 1e-6:
        w_vec = np.array([0.0, 0.0, 1.0])
    else:
        w_vec = w_vec / wn

    # PCA in the plane orthogonal to w_vec using interfacial partner + receptor atoms
    pts = np.vstack([ca_xyz[core_a], cb_xyz[core_b]]) - origin
    pts_plane = pts - np.outer(pts @ w_vec, w_vec)
    cov = pts_plane.T @ pts_plane / max(len(pts_plane), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Largest eigenvector orthogonal to w_vec -> u_vec
    u_vec = None
    for idx in np.argsort(eigvals)[::-1]:
        cand = eigvecs[:, idx]
        cand = cand - (cand @ w_vec) * w_vec
        cn = float(np.linalg.norm(cand))
        if cn > 1e-4:
            u_vec = cand / cn
            break
    if u_vec is None:
        ref = np.array([1.0, 0.0, 0.0]) if abs(w_vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u_vec = np.cross(w_vec, ref)
        u_vec /= np.linalg.norm(u_vec)
    v_vec = np.cross(w_vec, u_vec)
    v_vec /= np.linalg.norm(v_vec)

    basis = np.vstack([u_vec, v_vec, w_vec])  # (3, 3) rows = u, v, w
    a_uvw = (ca_xyz[sel_a] - origin) @ basis.T
    b_uvw = (cb_xyz[sel_b] - origin) @ basis.T
    a_r = ca_r[sel_a]
    b_r = cb_r[sel_b]
    a_res = [ca_res[i] for i in sel_a]
    b_res = [cb_res[i] for i in sel_b]
    a_an = [ca_an[i] for i in sel_a]
    b_an = [cb_an[i] for i in sel_b]
    a_el = [ca_el[i] for i in sel_a]
    b_el = [cb_el[i] for i in sel_b]

    # Grid bounding box focused tightly on partner interfacial footprint + margin
    core_b_uvw = (cb_xyz[core_b] - origin) @ basis.T
    pad = 4.2
    u_min = float(core_b_uvw[:, 0].min()) - pad
    u_max = float(core_b_uvw[:, 0].max()) + pad
    v_min = float(core_b_uvw[:, 1].min()) - pad
    v_max = float(core_b_uvw[:, 1].max()) + pad

    # Cap grid resolution to <= 150x120 for speed
    nu = int(np.clip(np.ceil((u_max - u_min) / grid_step), 64, 145))
    nv = int(np.clip(np.ceil((v_max - v_min) / grid_step), 56, 120))
    ug = np.linspace(u_min, u_max, nu)
    vg = np.linspace(v_min, v_max, nv)
    du = float(ug[1] - ug[0]) if nu > 1 else grid_step
    dv = float(vg[1] - vg[0]) if nv > 1 else grid_step
    UU, VV = np.meshgrid(ug, vg)  # shape (nv, nu)

    # Height-field SAS of receptor chain A with probe = 1.4 Å
    probe = 1.4
    w_sas = np.full((nv, nu), -np.inf, dtype=np.float64)
    w_vdw = np.full((nv, nu), -np.inf, dtype=np.float64)
    for (ua, va, wa), ra in zip(a_uvw, a_r):
        rp = ra + probe
        if ua + rp < u_min or ua - rp > u_max or va + rp < v_min or va - rp > v_max:
            continue
        iu0 = max(0, int(np.floor((ua - rp - u_min) / du)))
        iu1 = min(nu, int(np.ceil((ua + rp - u_min) / du)) + 1)
        iv0 = max(0, int(np.floor((va - rp - v_min) / dv)))
        iv1 = min(nv, int(np.ceil((va + rp - v_min) / dv)) + 1)
        sub_u = UU[iv0:iv1, iu0:iu1] - ua
        sub_v = VV[iv0:iv1, iu0:iu1] - va
        d2 = sub_u * sub_u + sub_v * sub_v
        mask_p = d2 < rp * rp
        if np.any(mask_p):
            h = np.where(mask_p, wa + np.sqrt(np.maximum(0.0, rp * rp - d2)), -np.inf)
            w_sas[iv0:iv1, iu0:iu1] = np.maximum(w_sas[iv0:iv1, iu0:iu1], h)
        mask_v = d2 < ra * ra
        if np.any(mask_v):
            hv = np.where(mask_v, wa + np.sqrt(np.maximum(0.0, ra * ra - d2)), -np.inf)
            w_vdw[iv0:iv1, iu0:iu1] = np.maximum(w_vdw[iv0:iv1, iu0:iu1], hv)

    # Rolling-ball downward spherical erosion by probe=1.4 Å -> Connolly SES height field
    valid = np.isfinite(w_sas)
    w_ses = np.full_like(w_sas, np.nan)
    if np.any(valid):
        w_fill = np.where(valid, w_sas, np.nanmin(w_sas[valid]) - 3.0)
        eroded = np.full_like(w_fill, np.inf)
        max_di = max(1, int(np.ceil(probe / dv)))
        max_dj = max(1, int(np.ceil(probe / du)))
        for di in range(-max_di, max_di + 1):
            for dj in range(-max_dj, max_dj + 1):
                r2 = (di * dv) ** 2 + (dj * du) ** 2
                if r2 > probe * probe:
                    continue
                dz = np.sqrt(max(0.0, probe * probe - r2))
                shifted = np.pad(w_fill, ((max_di, max_di), (max_dj, max_dj)), mode='edge')
                sl = shifted[max_di + di:max_di + di + nv, max_dj + dj:max_dj + dj + nu] - dz
                eroded = np.minimum(eroded, sl)
        w_ses = np.where(valid, eroded, np.nan)

    # Map contacting atoms & pairs from df
    sub_df = _pair_df(df, chain_a, chain_b)
    a_lookup: Dict[Tuple[str, str], np.ndarray] = {}
    a_res_cent: Dict[str, List[np.ndarray]] = {}
    for pos, rlab, an in zip(a_uvw, a_res, a_an):
        a_lookup[(rlab, an)] = pos
        a_res_cent.setdefault(rlab, []).append(pos)
    b_lookup: Dict[Tuple[str, str], np.ndarray] = {}
    b_res_cent: Dict[str, List[np.ndarray]] = {}
    for pos, rlab, an in zip(b_uvw, b_res, b_an):
        b_lookup[(rlab, an)] = pos
        b_res_cent.setdefault(rlab, []).append(pos)

    a_cent = {k: np.mean(v, axis=0) for k, v in a_res_cent.items()}
    b_cent = {k: np.mean(v, axis=0) for k, v in b_res_cent.items()}

    contacts = []
    if not sub_df.empty:
        spec = sub_df[sub_df['Interaction_Type'] != 'Van der Waals']
        use_df = spec if not spec.empty else sub_df
        for _, row in use_df.iterrows():
            r1, a1 = str(row['Residue1']), str(row['Atom1'])
            r2, a2 = str(row['Residue2']), str(row['Atom2'])
            p1 = a_lookup.get((r1, a1), a_cent.get(r1))
            p2 = b_lookup.get((r2, a2), b_cent.get(r2))
            if p1 is not None and p2 is not None:
                contacts.append({
                    'type': str(row['Interaction_Type']),
                    'res_a': r1, 'atom_a': a1, 'p_a': p1,
                    'res_b': r2, 'atom_b': a2, 'p_b': p2,
                    'dist': float(row['Distance_Å']) if pd.notna(row['Distance_Å']) else np.nan,
                })

    # Partner backbone trace ordered by residue number
    b_bb_by_res: Dict[int, Tuple[str, np.ndarray]] = {}
    for pos, rlab, an in zip(b_uvw, b_res, b_an):
        rn = _resnum(rlab)
        if an in _BACKBONE_ATOMS or rn not in b_bb_by_res:
            if rn not in b_bb_by_res or an in _BACKBONE_ATOMS:
                b_bb_by_res[rn] = (rlab, pos)
    b_trace_items = [b_bb_by_res[k] for k in sorted(b_bb_by_res)]

    # Metrics
    finite_ses = w_ses[np.isfinite(w_ses)]
    cleft_depth = float(np.percentile(finite_ses, 95) - np.percentile(finite_ses, 5)) if len(finite_ses) > 4 else 0.0
    # Fraction of partner interfacial atoms seated below the rim (90th pct of receptor SES)
    rim = float(np.percentile(finite_ses, 90)) if len(finite_ses) > 4 else 0.0
    buried_frac = float(np.mean(core_b_uvw[:, 2] <= rim + 1.5)) * 100.0 if len(core_b_uvw) else 0.0

    return {
        'chain_a': chain_a, 'chain_b': chain_b,
        'ug': ug, 'vg': vg, 'UU': UU, 'VV': VV,
        'w_ses': w_ses, 'w_vdw': w_vdw,
        'a_uvw': a_uvw, 'b_uvw': b_uvw,
        'a_r': a_r, 'b_r': b_r,
        'a_res': a_res, 'b_res': b_res,
        'a_an': a_an, 'b_an': b_an,
        'a_el': a_el, 'b_el': b_el,
        'a_cent': a_cent, 'b_cent': b_cent,
        'b_trace': b_trace_items,
        'contacts': contacts,
        'sub_df': sub_df,
        'cleft_depth': cleft_depth,
        'buried_frac': buried_frac,
        'span_u': float(u_max - u_min),
        'span_v': float(v_max - v_min),
    }


def _place_perimeter_labels(ax, items: List[Tuple[str, float, float, str]],
                            u_min: float, u_max: float, v_min: float, v_max: float,
                            theme: Dict[str, Any]):
    """Place residue callouts cleanly along top/bottom/left/right margins with zero overlap."""
    if not items:
        return
    u_mid = 0.5 * (u_min + u_max)
    v_mid = 0.5 * (v_min + v_max)
    du = u_max - u_min
    dv = v_max - v_min

    # Partition into top and bottom strips (max 7 per strip)
    top_items = sorted([it for it in items if it[2] >= v_mid], key=lambda x: x[1])[:7]
    bot_items = sorted([it for it in items if it[2] < v_mid], key=lambda x: x[1])[:7]

    for strip, y_lab, va in ((top_items, v_max - 0.04 * dv, 'top'),
                             (bot_items, v_min + 0.04 * dv, 'bottom')):
        if not strip:
            continue
        xs = np.linspace(u_min + 0.07 * du, u_max - 0.07 * du, len(strip)) if len(strip) > 1 else [u_mid]
        for (label, px, py, col), lx in zip(strip, xs):
            ax.plot([px, lx], [py, y_lab], color=col, lw=0.55, alpha=0.75, zorder=5)
            ax.text(
                lx, y_lab, label, fontsize=5.2, fontweight='bold',
                ha='center', va=va, color=theme['ink'],
                bbox=dict(boxstyle='round,pad=0.18', fc=theme['panel'], ec=col, lw=0.65, alpha=0.94),
                zorder=8,
            )


def _write_section_html(frame: Dict[str, Any], img_file: str, html_file: str,
                        title: str, theme: Dict[str, Any]) -> str:
    """Write a self-contained offline interactive HTML companion with embedded PNG & contact depth table."""
    import base64
    with open(img_file, 'rb') as fh:
        b64 = base64.b64encode(fh.read()).decode('ascii')

    rows_html = []
    for c in sorted(frame['contacts'], key=lambda x: (x['dist'] if np.isfinite(x['dist']) else 99.0))[:80]:
        col, _, _ = type_style(c['type'], theme)
        rows_html.append(
            f"<tr>"
            f"<td><span class='dot' style='background:{col}'></span>{_html.escape(c['type'])}</td>"
            f"<td>{frame['chain_a']}:{_html.escape(c['res_a'])} ({_html.escape(c['atom_a'])})</td>"
            f"<td>{frame['chain_b']}:{_html.escape(c['res_b'])} ({_html.escape(c['atom_b'])})</td>"
            f"<td>{c['dist']:.2f} Å</td>"
            f"<td>{c['p_a'][2]:+.1f} Å</td>"
            f"<td>{c['p_b'][2]:+.1f} Å</td>"
            f"</tr>"
        )

    bg = theme['paper']
    fg = theme['ink']
    card = theme['panel']
    border = theme['grid']
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{_html.escape(title)}</title>
<style>
body{{margin:0;padding:20px;font-family:Arial,Helvetica,sans-serif;background:{bg};color:{fg};}}
.wrap{{max-width:1100px;margin:0 auto;}}
h1{{font-size:18px;margin:0 0 8px 0;}}
.meta{{font-size:12px;color:{theme['muted']};margin-bottom:14px;}}
.fig{{background:{card};border:1px solid {border};border-radius:8px;padding:10px;text-align:center;}}
.fig img{{max-width:100%;height:auto;border-radius:4px;}}
input{{margin:14px 0 8px;padding:6px 10px;width:280px;border:1px solid {border};border-radius:4px;background:{card};color:{fg};}}
table{{width:100%;border-collapse:collapse;font-size:12px;margin-top:4px;}}
th,td{{padding:6px 8px;border-bottom:1px solid {border};text-align:left;}}
th{{font-weight:700;}}
.dot{{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;}}
</style></head><body><div class="wrap">
<h1>{_html.escape(title)}</h1>
<div class="meta">Receptor chain {frame['chain_a']} vs Partner chain {frame['chain_b']} &middot;
Cleft depth {frame['cleft_depth']:.1f} Å &middot; Interface span {frame['span_u']:.1f} × {frame['span_v']:.1f} Å &middot;
Buried partner fraction {frame['buried_frac']:.0f}% &middot; {len(frame['contacts'])} mapped contacts</div>
<div class="fig"><img src="data:image/png;base64,{b64}" alt="Interface figure"/></div>
<input id="q" type="search" placeholder="Filter residue, atom, or interaction type..." oninput="flt()"/>
<table id="tbl"><thead><tr><th>Interaction</th><th>Chain {frame['chain_a']}</th><th>Chain {frame['chain_b']}</th><th>Distance</th><th>Depth A (w)</th><th>Depth B (w)</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>
</div>
<script>
function flt(){{
  var v=document.getElementById('q').value.toLowerCase();
  var trs=document.querySelectorAll('#tbl tbody tr');
  trs.forEach(function(tr){{tr.style.display=tr.textContent.toLowerCase().indexOf(v)>=0?'':'none';}});
}}
</script></body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(html_file)), exist_ok=True)
    with open(html_file, 'w', encoding='utf-8') as fh:
        fh.write(doc)
    return html_file


def draw_interface_section(
    structure,
    df: pd.DataFrame,
    chain_a: str,
    chain_b: str,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[Any] = None,
    write_html: bool = True,
    dpi: int = 300,
) -> Optional[str]:
    """
    Draw a 4-panel tomographic interface cross-section (183 mm Nature width):
      a) Side-view receptor/partner cut plane silhouette (u vs w)
      b) Contact chemistry breakdown & burial telemetry
      c) Architectural rolling-probe (1.4 Å) Connolly SES cross-section with
         2 Å topographic contours, partner sticks, interaction lines & callouts
      d) Longitudinal 1:1 Å cleft depth profile along the u-axis
    """
    theme = load_color_scheme(color_scheme)
    frame = _build_interface_frame(structure, df, chain_a, chain_b)
    if frame is None:
        return None

    ug, vg, UU, VV, w_ses = frame['ug'], frame['vg'], frame['UU'], frame['VV'], frame['w_ses']
    col_a = theme['chains'][0]
    col_b = theme['chains'][1]
    cmap = 'cividis' if theme['is_dark'] else 'GnBu_r'
    contour_col = '#CBD5E1' if theme['is_dark'] else '#334155'

    with plt.rc_context(theme_rc(theme)):
        fig = plt.figure(figsize=(WIDTH, 5.6))
        gs = GridSpec(
            3, 2, figure=fig,
            height_ratios=[1.0, 2.35, 1.15],
            width_ratios=[1.25, 1.0],
            left=0.08, right=0.96, top=0.92, bottom=0.08,
            hspace=0.38, wspace=0.28,
        )
        ax_side = fig.add_subplot(gs[0, 0])
        ax_stat = fig.add_subplot(gs[0, 1])
        ax_main = fig.add_subplot(gs[1, :])
        ax_prof = fig.add_subplot(gs[2, :])

        heading = title or f'Interface tomographic cross-section — Chain {chain_a} (surface) × Chain {chain_b} (partner)'
        fig.text(0.02, 0.975, heading, fontsize=7.5, fontweight='bold', va='top', color=theme['ink'])

        # --- Panel a: Side-view cut silhouette (u vs w) ---
        ax_side.scatter(frame['a_uvw'][:, 0], frame['a_uvw'][:, 2], s=6, color=col_a, alpha=0.35, lw=0, label=f'Chain {chain_a}')
        ax_side.scatter(frame['b_uvw'][:, 0], frame['b_uvw'][:, 2], s=8, color=col_b, alpha=0.65, lw=0, label=f'Chain {chain_b}')
        ax_side.axhline(0.0, color='#E64B35' if not theme['is_dark'] else '#FB7185', lw=0.9, ls='--', label='Cut plane (w=0)')
        all_w = np.concatenate([frame['a_uvw'][:, 2], frame['b_uvw'][:, 2]])
        w_lo_s, w_hi_s = float(all_w.min()), float(all_w.max())
        w_span_s = max(w_hi_s - w_lo_s, 4.0)
        ax_side.set_ylim(w_lo_s - 0.08 * w_span_s, w_hi_s + 0.30 * w_span_s)
        ax_side.set_xlabel('Interface length u (Å)', fontsize=6)
        ax_side.set_ylabel('Depth w (Å)', fontsize=6)
        ax_side.legend(loc='upper right', fontsize=5, ncol=3, handletextpad=0.3, columnspacing=0.8)
        ax_side.set_title('a   Side-view cut plane', loc='left', fontsize=7, fontweight='bold', pad=4)

        # --- Panel b: Interface telemetry & contact chemistry strip ---
        type_counts: Dict[str, int] = {}
        for c in frame['contacts']:
            type_counts[c['type']] = type_counts.get(c['type'], 0) + 1
        if type_counts:
            ordered = sorted(type_counts.items(), key=lambda kv: -kv[1])[:6]
            labels = [k for k, _ in ordered]
            vals = [v for _, v in ordered]
            cols = [type_style(k, theme)[0] for k in labels]
            bars = ax_stat.barh(range(len(labels)), vals, color=cols, height=0.62, edgecolor=theme['edge'], lw=0.35)
            ax_stat.set_yticks(range(len(labels)), labels, fontsize=5.3)
            ax_stat.invert_yaxis()
            ax_stat.bar_label(bars, padding=2, fontsize=5.2, color=theme['ink'])
            ax_stat.set_xlabel('Mapped contacts (n)', fontsize=6)
        else:
            ax_stat.axis('off')
            ax_stat.text(0.5, 0.5, 'No specific contacts', ha='center', va='center', fontsize=6, color=theme['muted'])
        ax_stat.set_title(
            f"b   Cleft depth {frame['cleft_depth']:.1f} Å · Buried {frame['buried_frac']:.0f}%",
            loc='left', fontsize=7, fontweight='bold', pad=4,
        )

        # --- Panel c: Main Connolly SES cross-section (u vs v) ---
        finite = w_ses[np.isfinite(w_ses)]
        if len(finite) > 4:
            vmin, vmax = float(np.percentile(finite, 5)), float(np.percentile(finite, 98))
            im = ax_main.pcolormesh(UU, VV, w_ses, shading='auto', cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.85, zorder=1)
            step = 2.0
            levels = np.arange(np.floor(vmin / step) * step, np.ceil(vmax / step) * step + 0.1, step)
            if len(levels) >= 2:
                cs = ax_main.contour(UU, VV, w_ses, levels=levels, colors=contour_col, linewidths=0.45, alpha=0.65, zorder=2)
                ax_main.clabel(cs, fmt='%.0f Å', fontsize=4.6, inline=True, inline_spacing=2)
            cbar = fig.colorbar(im, ax=ax_main, fraction=0.025, pad=0.015)
            cbar.set_label(f'Receptor {chain_a} SES elevation w (Å)', fontsize=5.5)
            cbar.ax.tick_params(labelsize=5, width=0.4, length=2)

        # Partner backbone trace
        if len(frame['b_trace']) >= 2:
            pts = np.asarray([p for _, p in frame['b_trace']])
            ax_main.plot(pts[:, 0], pts[:, 1], color=col_b, lw=1.8, alpha=0.85, zorder=4, label=f'Chain {chain_b} trace')
            ax_main.scatter(pts[:, 0], pts[:, 1], s=14, fc=theme['panel'], ec=col_b, lw=0.9, zorder=5)

        # Partner interfacial heavy atoms (subtle)
        ax_main.scatter(frame['b_uvw'][:, 0], frame['b_uvw'][:, 1], s=5, color=col_b, alpha=0.28, lw=0, zorder=3)

        # Interaction lines + residue callouts
        seen_types = []
        a_hit_counts: Dict[str, int] = {}
        for c in frame['contacts']:
            tcol, tls, _ = type_style(c['type'], theme)
            if c['type'] not in seen_types:
                seen_types.append(c['type'])
            ax_main.plot(
                [c['p_a'][0], c['p_b'][0]], [c['p_a'][1], c['p_b'][1]],
                color=tcol, ls=tls, lw=0.95, alpha=0.88, zorder=6,
            )
            a_hit_counts[c['res_a']] = a_hit_counts.get(c['res_a'], 0) + 1

        # Top receptor contacting residues placed cleanly on perimeter
        callout_items = []
        for rlab, _cnt in sorted(a_hit_counts.items(), key=lambda kv: -kv[1])[:12]:
            pos = frame['a_cent'].get(rlab)
            if pos is not None:
                ax_main.scatter([pos[0]], [pos[1]], s=24, fc=col_a, ec=theme['paper'], lw=0.6, zorder=7)
                callout_items.append((f"{chain_a}:{_short(rlab)}", float(pos[0]), float(pos[1]), col_a))

        ax_main.set_xlim(float(ug[0]), float(ug[-1]))
        ax_main.set_ylim(float(vg[0]), float(vg[-1]))
        ax_main.set_aspect('equal', adjustable='datalim')
        _place_perimeter_labels(ax_main, callout_items, float(ug[0]), float(ug[-1]), float(vg[0]), float(vg[-1]), theme)
        ax_main.set_xlabel('Interface length u (Å)', fontsize=6)
        ax_main.set_ylabel('Interface width v (Å)', fontsize=6)
        ax_main.set_title(
            f'c   Connolly SES cross-section (1.4 Å probe, 2 Å depth contours)',
            loc='left', fontsize=7, fontweight='bold', pad=4,
        )

        # --- Panel d: Longitudinal 1:1 Å cleft depth profile along u ---
        col_ok = np.any(np.isfinite(w_ses), axis=0)
        if np.any(col_ok):
            sub_w = w_ses[:, col_ok]
            w_med = np.nanmedian(sub_w, axis=0)
            w_hi = np.nanpercentile(sub_w, 90, axis=0)
            w_lo = np.nanpercentile(sub_w, 15, axis=0)
            ax_prof.fill_between(ug[col_ok], w_lo, w_hi, color=col_a, alpha=0.22, label=f'Chain {chain_a} SES envelope')
            ax_prof.plot(ug[col_ok], w_med, color=col_a, lw=1.2, label=f'Chain {chain_a} median SES')

        if len(frame['b_trace']) >= 2:
            pts = np.asarray([p for _, p in frame['b_trace']])
            ax_prof.plot(pts[:, 0], pts[:, 2], color=col_b, lw=1.2, alpha=0.9, marker='o', ms=2.5,
                         label=f'Chain {chain_b} backbone')

        for c in frame['contacts'][:40]:
            tcol, tls, _ = type_style(c['type'], theme)
            ax_prof.plot([c['p_a'][0], c['p_b'][0]], [c['p_a'][2], c['p_b'][2]],
                         color=tcol, ls=tls, lw=0.75, alpha=0.75)

        ax_prof.set_xlim(float(ug[0]), float(ug[-1]))
        ylo_p, yhi_p = ax_prof.get_ylim()
        ax_prof.set_ylim(ylo_p, yhi_p + 0.28 * max(yhi_p - ylo_p, 4.0))
        ax_prof.set_xlabel('Interface length u (Å)', fontsize=6)
        ax_prof.set_ylabel('Depth w (Å)', fontsize=6)
        ax_prof.grid(True, color=theme['grid'], lw=0.35, alpha=0.7)
        ax_prof.legend(loc='upper right', fontsize=5, ncol=3, handletextpad=0.4)
        ax_prof.set_title('d   Longitudinal interface depth profile', loc='left', fontsize=7, fontweight='bold', pad=4)

        save_figure(fig, output_file, theme, dpi=dpi)

    if write_html and output_file.lower().endswith('.png'):
        _write_section_html(frame, output_file, os.path.splitext(output_file)[0] + '.html', heading, theme)
    return output_file


def draw_interface_atlas(
    structure,
    df: pd.DataFrame,
    chain_a: str,
    chain_b: str,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[Any] = None,
    write_html: bool = True,
    dpi: int = 300,
) -> Optional[str]:
    """
    Draw a 3-view architectural orthographic interface atlas (183 mm Nature width):
      a) XY bathymetric SES plan (top-left)
      b) YZ transverse elevation locked in Y (top-right)
      c) XZ longitudinal elevation locked in X (bottom-left)
      d) Interface telemetry card & elevation key (bottom-right)
    """
    theme = load_color_scheme(color_scheme)
    frame = _build_interface_frame(structure, df, chain_a, chain_b)
    if frame is None:
        return None

    ug, vg, UU, VV, w_ses = frame['ug'], frame['vg'], frame['UU'], frame['VV'], frame['w_ses']
    col_a = theme['chains'][0]
    col_b = theme['chains'][1]
    cmap = 'cividis' if theme['is_dark'] else 'YlGnBu_r'
    contour_col = '#E2E8F0' if theme['is_dark'] else '#334155'

    with plt.rc_context(theme_rc(theme)):
        fig = plt.figure(figsize=(WIDTH, 5.8))
        gs = GridSpec(
            2, 2, figure=fig,
            width_ratios=[2.05, 1.0],
            height_ratios=[1.85, 1.0],
            left=0.08, right=0.96, top=0.92, bottom=0.08,
            wspace=0.14, hspace=0.18,
        )
        ax_xy = fig.add_subplot(gs[0, 0])
        ax_yz = fig.add_subplot(gs[0, 1], sharey=ax_xy)
        ax_xz = fig.add_subplot(gs[1, 0], sharex=ax_xy)
        ax_card = fig.add_subplot(gs[1, 1])

        heading = title or f'Interface orthographic atlas — Chain {chain_a} × Chain {chain_b}'
        fig.text(0.02, 0.975, heading, fontsize=7.5, fontweight='bold', va='top', color=theme['ink'])

        # --- a: XY Plan View ---
        finite = w_ses[np.isfinite(w_ses)]
        if len(finite) > 4:
            vmin, vmax = float(np.percentile(finite, 5)), float(np.percentile(finite, 98))
            ax_xy.pcolormesh(UU, VV, w_ses, shading='auto', cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.86, zorder=1)
            levels = np.arange(np.floor(vmin / 2.0) * 2.0, np.ceil(vmax / 2.0) * 2.0 + 0.1, 2.0)
            if len(levels) >= 2:
                ax_xy.contour(UU, VV, w_ses, levels=levels, colors=contour_col, linewidths=0.4, alpha=0.6, zorder=2)

        if len(frame['b_trace']) >= 2:
            pts = np.asarray([p for _, p in frame['b_trace']])
            ax_xy.plot(pts[:, 0], pts[:, 1], color=col_b, lw=1.7, alpha=0.88, zorder=4)
            ax_xy.scatter(pts[:, 0], pts[:, 1], s=12, fc=theme['panel'], ec=col_b, lw=0.8, zorder=5)

        a_hits: Dict[str, int] = {}
        for c in frame['contacts']:
            tcol, tls, _ = type_style(c['type'], theme)
            ax_xy.plot([c['p_a'][0], c['p_b'][0]], [c['p_a'][1], c['p_b'][1]],
                       color=tcol, ls=tls, lw=0.9, alpha=0.85, zorder=6)
            a_hits[c['res_a']] = a_hits.get(c['res_a'], 0) + 1

        callouts = []
        for rlab, _ in sorted(a_hits.items(), key=lambda kv: -kv[1])[:10]:
            pos = frame['a_cent'].get(rlab)
            if pos is not None:
                ax_xy.scatter([pos[0]], [pos[1]], s=20, fc=col_a, ec=theme['paper'], lw=0.5, zorder=7)
                callouts.append((f"{chain_a}:{_short(rlab)}", float(pos[0]), float(pos[1]), col_a))
        ax_xy.set_xlim(float(ug[0]), float(ug[-1]))
        ax_xy.set_ylim(float(vg[0]), float(vg[-1]))
        _place_perimeter_labels(ax_xy, callouts, float(ug[0]), float(ug[-1]), float(vg[0]), float(vg[-1]), theme)
        ax_xy.set_ylabel('Transverse v (Å)', fontsize=6)
        plt.setp(ax_xy.get_xticklabels(), visible=False)
        ax_xy.set_title('a   XY bathymetric SES plan (2 Å contours)', loc='left', fontsize=7, fontweight='bold', pad=4)

        # --- b: YZ Transverse Elevation (locked Y with XY) ---
        row_ok = np.any(np.isfinite(w_ses), axis=1)
        if np.any(row_ok):
            sub_r = w_ses[row_ok, :]
            wy_med = np.nanmedian(sub_r, axis=1)
            wy_hi = np.nanpercentile(sub_r, 90, axis=1)
            wy_lo = np.nanpercentile(sub_r, 15, axis=1)
            ax_yz.fill_betweenx(vg[row_ok], wy_lo, wy_hi, color=col_a, alpha=0.25)
            ax_yz.plot(wy_med, vg[row_ok], color=col_a, lw=1.1)
        ax_yz.scatter(frame['b_uvw'][:, 2], frame['b_uvw'][:, 1], s=7, color=col_b, alpha=0.55, lw=0)
        for c in frame['contacts'][:35]:
            tcol, tls, _ = type_style(c['type'], theme)
            ax_yz.plot([c['p_a'][2], c['p_b'][2]], [c['p_a'][1], c['p_b'][1]], color=tcol, ls=tls, lw=0.7, alpha=0.7)
        ax_yz.axvline(0.0, color=theme['grid'], lw=0.6, ls='--')
        ax_yz.set_xlabel('Depth w (Å)', fontsize=6)
        plt.setp(ax_yz.get_yticklabels(), visible=False)
        ax_yz.grid(True, color=theme['grid'], lw=0.3, alpha=0.7)
        ax_yz.set_title('b   YZ elevation', loc='left', fontsize=7, fontweight='bold', pad=4)

        # --- c: XZ Longitudinal Elevation (locked X with XY) ---
        col_ok = np.any(np.isfinite(w_ses), axis=0)
        if np.any(col_ok):
            sub_c = w_ses[:, col_ok]
            wx_med = np.nanmedian(sub_c, axis=0)
            wx_hi = np.nanpercentile(sub_c, 90, axis=0)
            wx_lo = np.nanpercentile(sub_c, 15, axis=0)
            ax_xz.fill_between(ug[col_ok], wx_lo, wx_hi, color=col_a, alpha=0.25)
            ax_xz.plot(ug[col_ok], wx_med, color=col_a, lw=1.1)
        ax_xz.scatter(frame['b_uvw'][:, 0], frame['b_uvw'][:, 2], s=7, color=col_b, alpha=0.55, lw=0)
        for c in frame['contacts'][:35]:
            tcol, tls, _ = type_style(c['type'], theme)
            ax_xz.plot([c['p_a'][0], c['p_b'][0]], [c['p_a'][2], c['p_b'][2]], color=tcol, ls=tls, lw=0.7, alpha=0.7)
        ax_xz.axhline(0.0, color=theme['grid'], lw=0.6, ls='--')
        ax_xz.set_xlabel('Longitudinal u (Å)', fontsize=6)
        ax_xz.set_ylabel('Depth w (Å)', fontsize=6)
        ax_xz.grid(True, color=theme['grid'], lw=0.3, alpha=0.7)
        ax_xz.set_title('c   XZ longitudinal elevation', loc='left', fontsize=7, fontweight='bold', pad=4)

        # --- d: Telemetry Card ---
        ax_card.axis('off')
        box = FancyBboxPatch(
            (0.02, 0.02), 0.96, 0.94, boxstyle='round,pad=0.03',
            fc=theme['panel'], ec=theme['grid'], lw=0.8, transform=ax_card.transAxes,
        )
        ax_card.add_patch(box)
        ax_card.text(0.07, 0.89, 'd   Interface telemetry', fontsize=7, fontweight='bold',
                     color=theme['ink'], transform=ax_card.transAxes, va='top')

        type_counts: Dict[str, int] = {}
        for c in frame['contacts']:
            type_counts[c['type']] = type_counts.get(c['type'], 0) + 1
        top_types = sorted(type_counts.items(), key=lambda kv: -kv[1])[:4]
        lines = [
            f"Receptor surface:  Chain {chain_a}",
            f"Partner chain:     Chain {chain_b}",
            f"Footprint (u × v): {frame['span_u']:.1f} × {frame['span_v']:.1f} Å",
            f"Cleft depth Δw:    {frame['cleft_depth']:.1f} Å",
            f"Buried partner:    {frame['buried_frac']:.0f}%",
            f"Mapped contacts:   {len(frame['contacts'])}",
        ]
        y = 0.78
        for ln in lines:
            ax_card.text(0.07, y, ln, fontsize=5.3, color=theme['ink'], transform=ax_card.transAxes, va='top')
            y -= 0.074
        if top_types:
            y -= 0.015
            for tname, cnt in top_types:
                tcol, _, _ = type_style(tname, theme)
                ax_card.scatter([0.09], [y - 0.022], s=16, color=tcol, transform=ax_card.transAxes)
                ax_card.text(0.14, y, f"{tname}: {cnt}", fontsize=5.0, color=theme['muted'],
                             transform=ax_card.transAxes, va='top')
                y -= 0.064

        save_figure(fig, output_file, theme, dpi=dpi)

    if write_html and output_file.lower().endswith('.png'):
        _write_section_html(frame, output_file, os.path.splitext(output_file)[0] + '.html', heading, theme)
    return output_file
