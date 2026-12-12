"""
Journal-width multi-panel Publication Plates (``pub_figure``) + ready-to-paste
manuscript captions for PandaPPI.

Journal presets (width × height in mm):
  - ``nature``:  183 × 146 mm (Nature double-column)
  - ``jmc``:     178 × 142 mm (J. Med. Chem. double-column)
  - ``acs``:     178 × 142 mm (ACS double-column)
  - ``science``: 175 × 140 mm (Science full-width)
  - ``cell``:    174 × 139 mm (Cell double-column)
"""
import os
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

from ..confidence import load_confidence
from .colorschemes import load_color_scheme, save_figure, theme_rc, type_style
from .contact_plots import IDEAL_RANGES
from .energy_attribution import attribute_interface_energies
from .interaction_map import RESIDUE_CLASS, _resnum, _short

MM_TO_IN = 1.0 / 25.4

JOURNAL_PRESETS: Dict[str, Tuple[float, float]] = {
    'nature': (183.0, 146.0),
    'jmc': (178.0, 142.0),
    'acs': (178.0, 142.0),
    'science': (175.0, 140.0),
    'cell': (174.0, 139.0),
}


def _orient_pair(df: pd.DataFrame, chain_a: str, chain_b: str) -> pd.DataFrame:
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


def draw_pub_figure(
    structure,
    df: pd.DataFrame,
    chain_a: str,
    chain_b: str,
    output_file: str,
    buried: Optional[Dict[Tuple[str, str], float]] = None,
    confidence: Optional[Dict[str, Any]] = None,
    journal: str = 'nature',
    structure_name: str = 'complex',
    color_scheme: Optional[Any] = None,
    dpi: int = 300,
) -> Optional[Dict[str, str]]:
    """
    Render a journal-width 4-panel publication plate + manuscript caption text file:
      a) Interface contact schematic (Chain A vs Chain B bipartite layout)
      b) Additive per-residue interface energy hotspots (AMBER ff14SB / nucleic)
      c) Contact distance geometry check vs. canonical ideal ranges
      d) Adaptive profile: ΔSASA + AF3/Boltz/Chai pLDDT & ipTM/PAE (or relative B-factor)

    Returns ``{'figure': png_path, 'pdf': pdf_path, 'caption': caption_path}``.
    """
    jkey = str(journal or 'nature').strip().lower()
    if jkey not in JOURNAL_PRESETS:
        raise ValueError(f"Unknown journal preset {journal!r}. Choose one of: {', '.join(sorted(JOURNAL_PRESETS))}")
    w_mm, h_mm = JOURNAL_PRESETS[jkey]
    theme = load_color_scheme(color_scheme)

    sub = _orient_pair(df, chain_a, chain_b)
    if sub.empty:
        return None
    spec = sub[sub['Interaction_Type'] != 'Van der Waals']
    work = spec if not spec.empty else sub

    conf = confidence if confidence is not None else load_confidence(structure, None)
    energy = attribute_interface_energies(structure, chain_a, chain_b, cutoff=8.0)

    col_a = theme['chains'][0]
    col_b = theme['chains'][1]

    with plt.rc_context(theme_rc(theme)):
        fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN))
        gs = GridSpec(
            2, 2, figure=fig,
            left=0.085, right=0.955, top=0.905, bottom=0.095,
            wspace=0.34, hspace=0.38,
        )
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 0])
        ax_d = fig.add_subplot(gs[1, 1])

        fig.text(
            0.02, 0.975,
            f"{structure_name} — Chain {chain_a} × Chain {chain_b} interface ({jkey.upper()} {w_mm:.0f} × {h_mm:.0f} mm)",
            fontsize=7.2, fontweight='bold', va='top', color=theme['ink'],
        )

        # --- Panel a: Compact bipartite interface contact diagram ---
        top_a = work['Residue1'].value_counts().head(10).index.tolist()
        top_b = work['Residue2'].value_counts().head(10).index.tolist()
        res_a = sorted(top_a, key=_resnum)
        res_b = sorted(top_b, key=_resnum)
        ya = np.linspace(0.92, 0.08, len(res_a)) if len(res_a) > 1 else [0.5]
        yb = np.linspace(0.92, 0.08, len(res_b)) if len(res_b) > 1 else [0.5]
        pos_a = {r: float(y) for r, y in zip(res_a, ya)}
        pos_b = {r: float(y) for r, y in zip(res_b, yb)}

        sub_top = work[work['Residue1'].isin(pos_a) & work['Residue2'].isin(pos_b)]
        seen_t = []
        drawn_pairs = set()
        for _, row in sub_top.iterrows():
            r1, r2, it = row['Residue1'], row['Residue2'], row['Interaction_Type']
            key = (r1, r2, it)
            if key in drawn_pairs:
                continue
            drawn_pairs.add(key)
            tcol, tls, _ = type_style(it, theme)
            if it not in seen_t:
                seen_t.append(it)
            ax_a.plot([0.27, 0.73], [pos_a[r1], pos_b[r2]], color=tcol, ls=tls, lw=0.95, alpha=0.85, zorder=2)

        for r, y in pos_a.items():
            rc = RESIDUE_CLASS.get(r.split()[0], 'Other')
            box = FancyBboxPatch((0.02, y - 0.042), 0.25, 0.084, boxstyle='round,pad=0.01',
                                 fc=theme['class_fills'].get(rc, theme['panel']), ec=col_a, lw=0.65, zorder=4)
            ax_a.add_patch(box)
            ax_a.text(0.145, y, _short(r), ha='center', va='center', fontsize=4.9, fontweight='bold',
                      color=theme['ink'], zorder=5)
        for r, y in pos_b.items():
            rc = RESIDUE_CLASS.get(r.split()[0], 'Other')
            box = FancyBboxPatch((0.73, y - 0.042), 0.25, 0.084, boxstyle='round,pad=0.01',
                                 fc=theme['class_fills'].get(rc, theme['panel']), ec=col_b, lw=0.65, zorder=4)
            ax_a.add_patch(box)
            ax_a.text(0.855, y, _short(r), ha='center', va='center', fontsize=4.9, fontweight='bold',
                      color=theme['ink'], zorder=5)

        ax_a.text(0.145, 1.01, f'Chain {chain_a}', ha='center', va='bottom', fontsize=5.6, fontweight='bold', color=col_a)
        ax_a.text(0.855, 1.01, f'Chain {chain_b}', ha='center', va='bottom', fontsize=5.6, fontweight='bold', color=col_b)
        ax_a.set_xlim(0, 1)
        ax_a.set_ylim(-0.02, 1.07)
        ax_a.axis('off')
        if seen_t:
            handles = [Line2D([0], [0], color=type_style(t, theme)[0], ls=type_style(t, theme)[1], lw=1.1, label=t)
                       for t in seen_t[:4]]
            ax_a.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.09),
                        ncol=2, fontsize=4.6, handlelength=1.4, columnspacing=0.7)
        ax_a.set_title('a   Interface contact map', loc='left', fontsize=6.6, fontweight='bold', pad=4)

        # --- Panel b: Top additive energetic hotspots ---
        if energy and (energy['chain_a'] or energy['chain_b']):
            combined = (
                [(f"{chain_a}:{_short(r)}", v['total'], col_a) for r, v in energy['chain_a'].items()] +
                [(f"{chain_b}:{_short(r)}", v['total'], col_b) for r, v in energy['chain_b'].items()]
            )
            combined.sort(key=lambda x: x[1])
            top_e = combined[:10]
            labs = [x[0] for x in top_e]
            vals = [x[1] for x in top_e]
            cols = [x[2] for x in top_e]
            bars = ax_b.barh(range(len(labs)), vals, color=cols, height=0.65, edgecolor=theme['edge'], lw=0.35)
            ax_b.axvline(0.0, color=theme['ink'], lw=0.5)
            ax_b.set_yticks(range(len(labs)), labs, fontsize=5.0)
            ax_b.invert_yaxis()
            ax_b.set_xlabel('Additive ΔE (kcal/mol)', fontsize=5.8)
            ax_b.set_title(
                f"b   Energetic hotspots (total {energy['total']:+.1f} kcal/mol)",
                loc='left', fontsize=6.6, fontweight='bold', pad=4,
            )
        else:
            ax_b.axis('off')
            ax_b.text(0.5, 0.5, 'Energy attribution unavailable', ha='center', va='center', fontsize=6, color=theme['muted'])

        # --- Panel c: Contact geometry validation ---
        types_present = [t for t in work['Interaction_Type'].value_counts().index
                         if work.loc[work['Interaction_Type'] == t, 'Distance_Å'].notna().any()][:7]
        rng = np.random.default_rng(7)
        for idx, itype in enumerate(types_present):
            tcol, _, _ = type_style(itype, theme)
            lo, hi, cut = IDEAL_RANGES.get(itype, (2.5, 4.5, 5.0))
            ax_c.barh(idx, hi - lo, left=lo, height=0.58, color=tcol, alpha=0.16, zorder=1)
            ax_c.plot([cut, cut], [idx - 0.3, idx + 0.3], color=theme['muted'], lw=0.7, ls='--', zorder=2)
            dists = work.loc[work['Interaction_Type'] == itype, 'Distance_Å'].dropna().values.astype(float)
            jy = idx + rng.uniform(-0.16, 0.16, size=len(dists))
            ok = (dists >= lo) & (dists <= cut)
            if np.any(ok):
                ax_c.scatter(dists[ok], jy[ok], s=11, fc=tcol, ec=theme['paper'], lw=0.25, alpha=0.88, zorder=4)
            if np.any(~ok):
                ax_c.scatter(dists[~ok], jy[~ok], s=18, fc='none', ec='#E64B35', lw=0.9, zorder=5)
        ax_c.set_yticks(range(len(types_present)), types_present, fontsize=5.0)
        ax_c.invert_yaxis()
        ax_c.set_xlabel('Measured distance (Å)', fontsize=5.8)
        ax_c.grid(axis='x', color=theme['grid'], lw=0.3)
        ax_c.set_title('c   Geometry check vs. canonical ranges', loc='left', fontsize=6.6, fontweight='bold', pad=4)

        # --- Panel d: Adaptive ΔSASA + Confidence (pLDDT/ipTM/PAE) or B-factor ---
        b_res = sorted(work['Residue2'].unique(), key=_resnum)[:14]
        x = np.arange(len(b_res))
        dsasa_vals = [float((buried or {}).get((chain_b, r), 0.0)) for r in b_res]
        if sum(dsasa_vals) <= 0.1:
            # Fallback to contact count per residue if ΔSASA wasn't provided
            dsasa_vals = [float((work['Residue2'] == r).sum()) for r in b_res]
            y1_label = 'Contacts (n)'
        else:
            y1_label = 'ΔSASA (Å²)'
        ax_d.bar(x, dsasa_vals, width=0.62, color=col_b, alpha=0.65, edgecolor=col_b, lw=0.35)
        ax_d.set_ylabel(y1_label, fontsize=5.8, color=col_b)
        ax_d.set_xticks(x, [_short(r) for r in b_res], rotation=45, ha='right', fontsize=4.7)

        plddt_map = conf.get('per_residue_plddt', {})
        has_plddt = any((chain_b, _resnum(r)) in plddt_map for r in b_res)
        ax_d2 = ax_d.twinx()
        ax_d2.spines['top'].set_visible(False)
        ax_d2.spines['right'].set_color(col_a)
        if has_plddt:
            pvals = [float(plddt_map.get((chain_b, _resnum(r)), np.nan)) for r in b_res]
            ax_d2.plot(x, pvals, color=col_a, lw=1.1, marker='s', ms=2.6)
            ax_d2.set_ylim(0, 105)
            ax_d2.set_ylabel('pLDDT', fontsize=5.8, color=col_a)
            ax_d2.tick_params(axis='y', colors=col_a, labelsize=5.0)
            extras = []
            if conf.get('iptm') is not None:
                extras.append(f"ipTM={conf['iptm']:.2f}")
            if conf.get('ptm') is not None:
                extras.append(f"pTM={conf['ptm']:.2f}")
            if conf.get('interface_pae') is not None:
                extras.append(f"iPAE={conf['interface_pae']:.1f}Å")
            extra_txt = f" ({', '.join(extras)})" if extras else ''
            ax_d.set_title(f'd   Burial & pLDDT confidence{extra_txt}', loc='left', fontsize=6.4, fontweight='bold', pad=4)
        else:
            # Plot crystallographic B-factor from structure
            model = structure[0]
            res_map = {f"{r.resname.strip()} {r.id[1]}": r for r in model[chain_b] if r.id[0] == ' '} if chain_b in model else {}
            bvals = [
                float(np.mean([a.get_bfactor() for a in res_map[r]])) if r in res_map else np.nan
                for r in b_res
            ]
            if any(np.isfinite(bvals)):
                ax_d2.plot(x, bvals, color=col_a, lw=1.1, marker='o', ms=2.6)
            ax_d2.set_ylabel('B-factor (Å²)', fontsize=5.8, color=col_a)
            ax_d2.tick_params(axis='y', colors=col_a, labelsize=5.0)
            ax_d.set_title(f'd   Chain {chain_b} burial & B-factor profile', loc='left', fontsize=6.6, fontweight='bold', pad=4)

        save_figure(fig, output_file, theme, dpi=dpi)

    # Write ready-to-paste manuscript caption
    stem = os.path.splitext(output_file)[0]
    caption_path = f"{stem}_caption.txt"
    total_contacts = int(len(work))
    type_summary = ', '.join(f"{cnt} {t.lower()}" for t, cnt in work['Interaction_Type'].value_counts().head(4).items())
    total_bsa = sum(buried.values()) if buried else 0.0
    e_txt = f" Additive AMBER-style interface interaction energy sums to {energy['total']:+.1f} kcal/mol." if energy else ''
    conf_parts = []
    if conf.get('iptm') is not None:
        conf_parts.append(f"ipTM = {conf['iptm']:.2f}")
    if conf.get('ptm') is not None:
        conf_parts.append(f"pTM = {conf['ptm']:.2f}")
    if conf.get('interface_pae') is not None:
        conf_parts.append(f"interface PAE = {conf['interface_pae']:.1f} Å")
    conf_txt = f" Model confidence ({conf['source']}): {', '.join(conf_parts)}." if conf_parts else ''

    caption = (
        f"Figure X | Macromolecular interface analysis of {structure_name} (Chain {chain_a} × Chain {chain_b}).\n"
        f"(a) Bipartite non-covalent contact map highlighting the top interacting residues across "
        f"{total_contacts} specific interface contacts ({type_summary}). "
        f"(b) Per-residue additive energetic hotspots computed with a distance-dependent dielectric AMBER model.{e_txt} "
        f"(c) Measured heavy-atom interaction distances plotted against canonical chemical ranges (shaded bands) "
        f"and detection cutoffs (dashed ticks); geometric outliers are ringed in red. "
        f"(d) Per-residue burial profile for Chain {chain_b}"
        f"{f' (total interface ΔSASA = {total_bsa:.0f} Å²)' if total_bsa > 0 else ''} "
        f"paired with {'predicted local confidence (pLDDT)' if conf.get('per_residue_plddt') else 'mean crystallographic B-factor'}.{conf_txt} "
        f"Rendered with PandaPPI ({jkey.upper()} double-column preset, {w_mm:.0f} × {h_mm:.0f} mm).\n"
    )
    with open(caption_path, 'w', encoding='utf-8') as fh:
        fh.write(caption)

    return {
        'figure': output_file,
        'pdf': f"{stem}.pdf" if output_file.lower().endswith('.png') else output_file,
        'caption': caption_path,
    }
