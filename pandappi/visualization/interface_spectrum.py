"""
5-track residue-resolved Interface Biophysical Spectrum (``spectrum``) for PandaPPI.

Tracks along the interfacial residues of partner chain B (or the shorter chain):
  a) Contact leverage & stacked chemistry breakdown
  b) Buried surface area (ΔSASA, Å²) vs. outward receptor clearance (Å)
  c) Distance-based geometric optimality score (0–100%)
  d) Normalized B-factor / mobility (or AF3/Boltz/Chai pLDDT when confidence is supplied)
     + red warning flags on buried unsatisfied polar residues
  e) Interface biophysical scorecard + offline interactive HTML table
"""
import html as _html
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .colorschemes import load_color_scheme, save_figure, theme_rc, type_style
from .interaction_map import RESIDUE_CLASS, WIDTH, _resnum, _short

# Ideal center distances (Å) for geometric optimality scoring
_IDEAL_DIST = {
    'Hydrogen bond': 2.85,
    'Salt bridge / ionic': 3.10,
    'Disulfide': 2.05,
    'Pi-pi stacking': 3.80,
    'Cation-pi': 4.10,
    'CH-pi': 3.90,
    'Hydrophobic': 3.85,
    'Water-mediated': 3.00,
    'Metal coordination': 2.25,
    'Halogen bond': 3.10,
    'Sulfur-aromatic': 4.50,
    'Amide-aromatic': 3.80,
    'Amide-amide': 3.10,
    'Van der Waals': 3.60,
}

_POLAR_RES = {'ARG', 'ASN', 'ASP', 'GLN', 'GLU', 'HIS', 'LYS', 'SER', 'THR', 'TYR',
              'DA', 'DT', 'DG', 'DC', 'A', 'U', 'G', 'C'}
_HBOND_TYPES = {'Hydrogen bond', 'Salt bridge / ionic', 'Water-mediated', 'Amide-amide'}


def _orient_df(df: pd.DataFrame, chain_a: str, chain_b: str) -> pd.DataFrame:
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


def compute_interface_spectrum(
    structure,
    df: pd.DataFrame,
    chain_a: str,
    chain_b: str,
    buried: Optional[Dict[Tuple[str, str], float]] = None,
    confidence: Optional[Dict[str, Any]] = None,
    max_residues: int = 28,
) -> Optional[Dict[str, Any]]:
    """Compute the 5-track per-residue biophysical metrics along chain_b's interface residues."""
    sub = _orient_df(df, chain_a, chain_b)
    if sub.empty:
        return None
    spec = sub[sub['Interaction_Type'] != 'Van der Waals']
    work = spec if not spec.empty else sub

    model = structure[0]
    if chain_a not in model or chain_b not in model:
        return None

    # Receptor heavy atoms for clearance measurement
    rec_xyz = np.asarray([
        a.get_coord() for r in model[chain_a] if r.id[0] == ' '
        for a in r if (getattr(a, 'element', '') or a.get_name()[:1]).upper() != 'H'
    ], dtype=np.float64)
    if len(rec_xyz) == 0:
        return None

    # Gather partner residues sorted by sequence number, prioritized by contact count if > max_residues
    counts_by_res = work.groupby('Residue2').size().to_dict()
    if len(counts_by_res) > max_residues:
        keep = set(sorted(counts_by_res, key=lambda r: -counts_by_res[r])[:max_residues])
    else:
        keep = set(counts_by_res)
    ordered_res = sorted(keep, key=_resnum)

    # Chain B mean B-factor for relative mobility normalization
    all_b = [
        float(a.get_bfactor()) for r in model[chain_b] if r.id[0] == ' '
        for a in r if (getattr(a, 'element', '') or a.get_name()[:1]).upper() != 'H'
    ]
    mean_b = float(np.mean(all_b)) if all_b and np.mean(all_b) > 0 else 30.0
    plddt_map = (confidence or {}).get('per_residue_plddt', {})
    use_plddt = any((chain_b, _resnum(r)) in plddt_map for r in ordered_res)

    res_lookup = {f"{r.resname.strip()} {r.id[1]}": r for r in model[chain_b] if r.id[0] == ' '}
    rows = []
    for rlab in ordered_res:
        rdf = work[work['Residue2'] == rlab]
        type_counts = rdf['Interaction_Type'].value_counts().to_dict()
        # Geometric optimality: 100 * exp(-((d - d_ideal)/0.9)^2) averaged over residue contacts
        scores = []
        for _, row in rdf.iterrows():
            d = row['Distance_Å']
            if pd.notna(d):
                ideal = _IDEAL_DIST.get(str(row['Interaction_Type']), 3.5)
                scores.append(100.0 * float(np.exp(-((float(d) - ideal) / 1.05) ** 2)))
        geom_opt = float(np.mean(scores)) if scores else 0.0

        res_obj = res_lookup.get(rlab)
        clearance = 4.0
        bfac = mean_b
        if res_obj is not None:
            pts = np.asarray([
                a.get_coord() for a in res_obj
                if (getattr(a, 'element', '') or a.get_name()[:1]).upper() != 'H'
            ], dtype=np.float64)
            if len(pts):
                dmat = np.sqrt(np.sum((pts[:, None, :] - rec_xyz[None, :, :]) ** 2, axis=2))
                clearance = float(np.min(dmat))
                bfac = float(np.mean([a.get_bfactor() for a in res_obj]))

        dsasa = float((buried or {}).get((chain_b, rlab), 0.0))
        # Fallback estimate if ΔSASA not precomputed: proportional to nearby receptor heavy atoms
        if buried is None and res_obj is not None:
            pts = np.asarray([
                a.get_coord() for a in res_obj
                if (getattr(a, 'element', '') or a.get_name()[:1]).upper() != 'H'
            ], dtype=np.float64)
            if len(pts):
                dmat = np.sqrt(np.sum((pts[:, None, :] - rec_xyz[None, :, :]) ** 2, axis=2))
                dsasa = float(np.sum(np.min(dmat, axis=1) <= 4.8) * 11.5)

        rn = _resnum(rlab)
        rname = rlab.split()[0].upper()
        has_hbond = any(t in _HBOND_TYPES for t in type_counts)
        unsatisfied_polar = (rname in _POLAR_RES) and (dsasa >= 25.0) and (not has_hbond)
        plddt = float(plddt_map.get((chain_b, rn), np.nan)) if use_plddt else np.nan

        rows.append({
            'residue': rlab,
            'short': _short(rlab),
            'resname': rname,
            'total_contacts': int(len(rdf)),
            'type_counts': type_counts,
            'dsasa': dsasa,
            'clearance': clearance,
            'geom_opt': geom_opt,
            'rel_bfactor': bfac / max(mean_b, 1e-3),
            'bfactor': bfac,
            'plddt': plddt,
            'unsatisfied_polar': unsatisfied_polar,
        })

    all_types = sorted({t for r in rows for t in r['type_counts']},
                       key=lambda t: -sum(r['type_counts'].get(t, 0) for r in rows))
    return {
        'chain_a': chain_a,
        'chain_b': chain_b,
        'rows': rows,
        'types': all_types,
        'use_plddt': use_plddt,
        'total_dsasa': float(sum(r['dsasa'] for r in rows)),
        'mean_opt': float(np.mean([r['geom_opt'] for r in rows])) if rows else 0.0,
        'n_unsatisfied': int(sum(1 for r in rows if r['unsatisfied_polar'])),
    }


def _write_spectrum_html(spec: Dict[str, Any], img_file: str, html_file: str,
                         title: str, theme: Dict[str, Any]) -> str:
    import base64
    with open(img_file, 'rb') as fh:
        b64 = base64.b64encode(fh.read()).decode('ascii')

    tr = []
    for r in spec['rows']:
        flag = '<span style="color:#E64B35;font-weight:700">Unsatisfied</span>' if r['unsatisfied_polar'] else 'OK'
        conf_txt = f"{r['plddt']:.1f}" if spec['use_plddt'] and np.isfinite(r['plddt']) else f"{r['rel_bfactor']:.2f}×"
        tr.append(
            f"<tr><td>{spec['chain_b']}:{_html.escape(r['short'])}</td>"
            f"<td>{r['total_contacts']}</td><td>{r['dsasa']:.1f} Å²</td>"
            f"<td>{r['clearance']:.2f} Å</td><td>{r['geom_opt']:.0f}%</td>"
            f"<td>{conf_txt}</td><td>{flag}</td></tr>"
        )
    col_hdr = 'pLDDT' if spec['use_plddt'] else 'Rel. B-factor'
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{_html.escape(title)}</title>
<style>
body{{margin:0;padding:20px;font-family:Arial,Helvetica,sans-serif;background:{theme['paper']};color:{theme['ink']};}}
.wrap{{max-width:1100px;margin:0 auto;}}
h1{{font-size:18px;margin:0 0 8px 0;}}
.fig img{{max-width:100%;height:auto;border:1px solid {theme['grid']};border-radius:6px;}}
table{{width:100%;border-collapse:collapse;font-size:12px;margin-top:14px;}}
th,td{{padding:6px 8px;border-bottom:1px solid {theme['grid']};text-align:left;}}
</style></head><body><div class="wrap">
<h1>{_html.escape(title)}</h1>
<div class="fig"><img src="data:image/png;base64,{b64}"/></div>
<table><thead><tr><th>Residue</th><th>Contacts</th><th>ΔSASA</th><th>Min Clearance</th><th>Geom. Opt.</th><th>{col_hdr}</th><th>Polar Check</th></tr></thead>
<tbody>{''.join(tr)}</tbody></table></div></body></html>"""
    with open(html_file, 'w', encoding='utf-8') as fh:
        fh.write(doc)
    return html_file


def draw_interface_spectrum(
    structure,
    df: pd.DataFrame,
    chain_a: str,
    chain_b: str,
    output_file: str,
    buried: Optional[Dict[Tuple[str, str], float]] = None,
    confidence: Optional[Dict[str, Any]] = None,
    title: Optional[str] = None,
    color_scheme: Optional[Any] = None,
    write_html: bool = True,
    dpi: int = 300,
) -> Optional[str]:
    """
    Draw a 5-track Nature-width (183 mm) residue-resolved Interface Biophysical Spectrum.
    """
    theme = load_color_scheme(color_scheme)
    spec = compute_interface_spectrum(structure, df, chain_a, chain_b, buried=buried, confidence=confidence)
    if spec is None or not spec['rows']:
        return None

    rows = spec['rows']
    x = np.arange(len(rows))
    labels = [r['short'] for r in rows]
    col_a = theme['chains'][0]
    col_b = theme['chains'][1]
    warn_col = '#E64B35' if not theme['is_dark'] else '#FB7185'

    with plt.rc_context(theme_rc(theme)):
        fig = plt.figure(figsize=(WIDTH, 6.2))
        gs = GridSpec(
            5, 1, figure=fig,
            height_ratios=[1.35, 1.15, 1.0, 1.05, 0.42],
            left=0.10, right=0.92, top=0.90, bottom=0.11,
            hspace=0.34,
        )
        ax_a = fig.add_subplot(gs[0])
        ax_b = fig.add_subplot(gs[1], sharex=ax_a)
        ax_c = fig.add_subplot(gs[2], sharex=ax_a)
        ax_d = fig.add_subplot(gs[3], sharex=ax_a)
        ax_e = fig.add_subplot(gs[4])

        heading = title or f'Interface biophysical spectrum — Chain {chain_b} residues contacting Chain {chain_a}'
        fig.text(0.02, 0.975, heading, fontsize=7.5, fontweight='bold', va='top', color=theme['ink'])

        # --- Track a: Stacked contact chemistry leverage ---
        bottom = np.zeros(len(rows))
        for itype in spec['types']:
            vals = np.asarray([r['type_counts'].get(itype, 0) for r in rows], dtype=float)
            tcol, _, _ = type_style(itype, theme)
            ax_a.bar(x, vals, bottom=bottom, width=0.68, color=tcol, edgecolor=theme['paper'], lw=0.3, label=itype)
            bottom += vals
        ax_a.set_ylim(0, max(float(bottom.max()) * 1.30, 2.0))
        ax_a.set_ylabel('Contacts (n)', fontsize=6)
        ax_a.legend(loc='upper right', fontsize=4.8, ncol=min(4, len(spec['types'])), handlelength=1.1, columnspacing=0.8)
        ax_a.set_title('a   Per-residue contact leverage & interaction chemistry', loc='left', fontsize=6.8, fontweight='bold', pad=3)
        plt.setp(ax_a.get_xticklabels(), visible=False)

        # --- Track b: ΔSASA (bars) vs. minimum clearance (line on twin axis) ---
        dsasa = [r['dsasa'] for r in rows]
        clr = [r['clearance'] for r in rows]
        ax_b.bar(x, dsasa, width=0.62, color=col_a, alpha=0.68, edgecolor=col_a, lw=0.4, label='ΔSASA (Å²)')
        ax_b.set_ylabel('ΔSASA (Å²)', fontsize=6, color=col_a)
        ax_b2 = ax_b.twinx()
        ax_b2.spines['top'].set_visible(False)
        ax_b2.spines['right'].set_color(col_b)
        ax_b2.plot(x, clr, color=col_b, lw=1.1, marker='o', ms=2.6, label='Min clearance (Å)')
        ax_b2.set_ylabel('Clearance (Å)', fontsize=6, color=col_b)
        ax_b2.tick_params(axis='y', colors=col_b, labelsize=5.2)
        ax_b.set_title('b   Buried surface area (ΔSASA) & receptor clearance', loc='left', fontsize=6.8, fontweight='bold', pad=3)
        plt.setp(ax_b.get_xticklabels(), visible=False)

        # --- Track c: Geometric optimality score ---
        opt = [r['geom_opt'] for r in rows]
        opt_cols = [
            theme['type_colours'].get('Hydrogen bond', '#00A087') if v >= 75 else
            ('#E69F00' if v >= 50 else warn_col)
            for v in opt
        ]
        ax_c.axhspan(75, 100, color=theme['grid'], alpha=0.45, zorder=0)
        ax_c.bar(x, opt, width=0.58, color=opt_cols, edgecolor=theme['edge'], lw=0.3, zorder=2)
        ax_c.axhline(75, color=theme['muted'], ls='--', lw=0.55)
        ax_c.set_ylim(0, 108)
        ax_c.set_ylabel('Opt. (%)', fontsize=6)
        ax_c.set_title('c   Contact distance geometric optimality (ideal-range score)', loc='left', fontsize=6.8, fontweight='bold', pad=3)
        plt.setp(ax_c.get_xticklabels(), visible=False)

        # --- Track d: Mobility (rel. B-factor) or pLDDT + Unsatisfied buried polar flags ---
        if spec['use_plddt']:
            vals = [r['plddt'] for r in rows]
            ax_d.plot(x, vals, color=col_a, lw=1.15, marker='s', ms=3.0, label='pLDDT')
            ax_d.axhline(70, color=theme['muted'], ls='--', lw=0.55)
            ax_d.set_ylim(0, 105)
            ax_d.set_ylabel('pLDDT', fontsize=6)
            track_title = 'd   Predicted local confidence (pLDDT) & buried unsatisfied polars'
        else:
            vals = [r['rel_bfactor'] for r in rows]
            ax_d.plot(x, vals, color=col_a, lw=1.15, marker='o', ms=3.0, label='Rel. B-factor')
            ax_d.axhline(1.0, color=theme['muted'], ls='--', lw=0.55)
            ax_d.set_ylabel('Rel. B-factor', fontsize=6)
            track_title = 'd   Relative crystallographic B-factor & buried unsatisfied polars'

        unsat_x = [i for i, r in enumerate(rows) if r['unsatisfied_polar']]
        if unsat_x:
            unsat_y = [vals[i] for i in unsat_x]
            ax_d.scatter(unsat_x, unsat_y, s=42, fc='none', ec=warn_col, lw=1.3, zorder=6,
                         label='Buried unsatisfied polar')
            ax_d.legend(loc='upper right', fontsize=5)
        ax_d.set_xticks(x, labels, rotation=45, ha='right', fontsize=5.3)
        ax_d.set_title(track_title, loc='left', fontsize=6.8, fontweight='bold', pad=3)

        # --- Track e: Summary KPI ribbon ---
        ax_e.axis('off')
        kpis = [
            f"Interface residues ({chain_b}): {len(rows)}",
            f"Total ΔSASA: {spec['total_dsasa']:.0f} Å²",
            f"Mean geom. optimality: {spec['mean_opt']:.0f}%",
            f"Unsatisfied buried polars: {spec['n_unsatisfied']}",
        ]
        ax_e.text(
            0.0, 0.5, '   ·   '.join(kpis),
            fontsize=6.0, fontweight='bold', color=theme['ink'],
            va='center', ha='left', transform=ax_e.transAxes,
            bbox=dict(boxstyle='round,pad=0.35', fc=theme['panel'], ec=theme['grid'], lw=0.7),
        )

        save_figure(fig, output_file, theme, dpi=dpi)

    if write_html and output_file.lower().endswith('.png'):
        _write_spectrum_html(spec, output_file, os.path.splitext(output_file)[0] + '.html', heading, theme)
    return output_file
