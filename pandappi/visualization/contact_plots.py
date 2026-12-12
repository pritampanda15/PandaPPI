"""
Four analytical contact chart views for PandaPPI (adapted from PandaMap v4.10.0):

* ``draw_contact_matrix``: ``Chain A × Chain B`` distance bubble matrix with
  marginal per-residue contact counts (readable even at 100+ contacts).
* ``draw_sequence_track``: Collapsed sequence tracks per chain (``// 42 aa``)
  highlighting epitopes, CDR loops, peptides, and DNA/RNA motifs with
  interaction ticks and 1-letter residue/base codes.
* ``draw_contact_flow``: Alluvial (Sankey) flow diagram from ``Chain A``
  residues -> ``Interaction Type`` -> ``Chain B`` residues.
* ``draw_geometry_check``: Observed contact distances against shaded canonical
  ideal windows and detection cutoffs, flagging geometric outliers with red rings.
"""
import logging
import os
from collections import defaultdict
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

from .colorschemes import load_color_scheme, save_figure, theme_rc, type_style
from .interaction_map import RESIDUE_CLASS, TYPE_STYLE, WIDTH, _pair_table, _resnum, _short

logger = logging.getLogger("pandappi")

_AA3TO1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'DA': 'dA', 'DT': 'dT', 'DG': 'dG', 'DC': 'dC',
    'A': 'A', 'U': 'U', 'G': 'G', 'C': 'C',
}

# Canonical ideal distance ranges (Å) & default PandaPPI detection cutoffs
IDEAL_RANGES = {
    'Disulfide': (1.9, 2.2, 2.2),
    'Metal coordination': (1.9, 2.8, 3.0),
    'Hydrogen bond': (2.5, 3.3, 3.5),
    'Water-mediated': (2.5, 3.4, 3.5),
    'Salt bridge / ionic': (2.5, 4.0, 4.5),
    'Halogen bond': (2.7, 3.8, 4.5),
    'Amide-amide': (2.6, 3.5, 4.5),
    'Hydrophobic': (3.3, 4.2, 4.5),
    'CH-pi': (3.2, 4.2, 4.5),
    'Pi-pi stacking': (3.4, 4.5, 4.5),
    'Cation-pi': (3.4, 4.5, 4.5),
    'Sulfur-aromatic': (3.4, 4.5, 4.5),
    'Amide-aromatic': (3.3, 4.4, 4.5),
}


def draw_contact_matrix(
    df: pd.DataFrame,
    chain_a: str,
    chain_b: str,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[str] = None,
    max_residues: int = 24,
    dpi: int = 300,
) -> Optional[str]:
    """Draw a ``Chain A × Chain B`` bubble distance matrix with marginal bars."""
    if df is None or df.empty:
        return None
    t = _pair_table(df, chain_a, chain_b)
    spec = t[t['type'] != 'Van der Waals']
    t = spec if len(spec) else t
    if t.empty:
        return None

    # Keep busiest residues per side
    for side in ('left', 'right'):
        top = t[side].value_counts().index[:max_residues]
        t = t[t[side].isin(top)]

    rows_l = sorted(t['left'].unique(), key=_resnum)
    cols_r = sorted(t['right'].unique(), key=_resnum)
    li = {r: i for i, r in enumerate(rows_l)}
    ci = {r: i for i, r in enumerate(cols_r)}

    theme = load_color_scheme(color_scheme)
    fig_w = max(WIDTH, min(10.5, 2.2 + len(cols_r) * 0.30))
    fig_h = max(4.2, min(9.2, 2.2 + len(rows_l) * 0.28))

    with plt.rc_context(theme_rc(theme)):
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor=theme['paper'])
        gs = fig.add_gridspec(
            2, 2,
            width_ratios=[5.5, 1.0],
            height_ratios=[1.0, 5.5],
            wspace=0.06, hspace=0.06,
            left=0.14, right=0.95, top=0.87, bottom=0.16,
        )
        ax_top = fig.add_subplot(gs[0, 0])
        ax_mat = fig.add_subplot(gs[1, 0], sharex=ax_top)
        ax_right = fig.add_subplot(gs[1, 1], sharey=ax_mat)

        # Background grid
        ax_mat.set_facecolor(theme['panel'])
        for x in range(len(cols_r)):
            ax_mat.axvline(x, color=theme['grid'], lw=0.4, zorder=0)
        for y in range(len(rows_l)):
            ax_mat.axhline(y, color=theme['grid'], lw=0.4, zorder=0)

        # Plot bubbles (closeness -> larger radius; multi-type cells slightly offset)
        used_types = []
        for (l_res, r_res), grp in t.groupby(['left', 'right']):
            y0, x0 = li[l_res], ci[r_res]
            n_g = len(grp)
            for k, row in enumerate(grp.itertuples(index=False)):
                col, _, _ = type_style(row.type, theme)
                if row.type not in used_types:
                    used_types.append(row.type)
                dx = (k - (n_g - 1) / 2.0) * 0.16 if n_g > 1 else 0.0
                dist = 3.5 if np.isnan(row.dist) else float(row.dist)
                size = np.clip((5.4 - dist) * 42.0, 28.0, 145.0)
                ax_mat.scatter(
                    x0 + dx, y0, s=size, color=col,
                    edgecolors=theme['paper'], linewidths=0.55, alpha=0.92, zorder=3,
                )

        ax_mat.set_xticks(range(len(cols_r)))
        ax_mat.set_xticklabels([_short(r) for r in cols_r], rotation=48, ha='right', fontsize=5.8)
        ax_mat.set_yticks(range(len(rows_l)))
        ax_mat.set_yticklabels([_short(r) for r in rows_l], fontsize=5.8)
        ax_mat.set_xlim(-0.6, len(cols_r) - 0.4)
        ax_mat.set_ylim(len(rows_l) - 0.4, -0.6)
        ax_mat.set_xlabel(f"Chain {chain_b} residues", fontsize=7.0, fontweight='bold')
        ax_mat.set_ylabel(f"Chain {chain_a} residues", fontsize=7.0, fontweight='bold')

        # Marginal bar counts
        col_counts = [int((t['right'] == r).sum()) for r in cols_r]
        row_counts = [int((t['left'] == r).sum()) for r in rows_l]
        ax_top.bar(range(len(cols_r)), col_counts, width=0.62, color=theme['chains'][1], alpha=0.85)
        ax_top.set_ylabel('n', fontsize=6.0)
        ax_top.tick_params(axis='x', labelbottom=False, length=0)
        ax_top.spines['bottom'].set_color(theme['edge'])
        ax_top.grid(axis='y', color=theme['grid'], lw=0.4)

        ax_right.barh(range(len(rows_l)), row_counts, height=0.62, color=theme['chains'][0], alpha=0.85)
        ax_right.set_xlabel('n', fontsize=6.0)
        ax_right.tick_params(axis='y', labelleft=False, length=0)
        ax_right.spines['left'].set_color(theme['edge'])
        ax_right.grid(axis='x', color=theme['grid'], lw=0.4)

        hdr = title or f"Contact Distance Matrix · Chains {chain_a}–{chain_b} ({len(t)} contacts · size = closeness)"
        fig.suptitle(hdr, fontsize=8.4, fontweight='bold', color=theme['ink'], y=0.96)

        handles = [
            Line2D([], [], marker='o', ls='', ms=5.5, color=type_style(tp, theme)[0], label=tp)
            for tp in TYPE_STYLE if tp in used_types
        ]
        if handles:
            leg = fig.legend(handles=handles, loc='lower center', ncol=min(len(handles), 5),
                             frameon=False, fontsize=5.6, bbox_to_anchor=(0.5, 0.01))
            for txt in leg.get_texts():
                txt.set_color(theme['ink'])

        save_figure(fig, output_file, theme=theme, dpi=dpi)
    return output_file


def draw_sequence_track(
    structure,
    df: pd.DataFrame,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[str] = None,
    pad_flank: int = 2,
    collapse_min: int = 6,
    dpi: int = 300,
) -> Optional[str]:
    """
    Collapsed multi-chain sequence track highlighting every binding residue,
    epitope, CDR segment, peptide, or DNA/RNA motif. Long uncontacted stretches
    are collapsed as ``// N``.
    """
    if df is None or df.empty:
        return None
    spec = df[df['Interaction_Type'] != 'Van der Waals']
    work = spec if len(spec) else df

    # Gather contacting types per (chain, resnum)
    contacts_by_res: Dict[tuple, List[str]] = defaultdict(list)
    for r in work.itertuples(index=False):
        contacts_by_res[(str(r.Chain1), _resnum(str(r.Residue1)))].append(str(r.Interaction_Type))
        contacts_by_res[(str(r.Chain2), _resnum(str(r.Residue2)))].append(str(r.Interaction_Type))

    active_chains = sorted({k[0] for k in contacts_by_res})
    if not active_chains:
        return None

    # Build collapsed track tokens per chain
    tracks = []
    max_slots = 1
    for cid in active_chains:
        if cid not in structure[0]:
            continue
        std_res = [r for r in structure[0][cid] if r.id[0] == ' ']
        if not std_res:
            continue
        contact_flags = [(cid, r.id[1]) in contacts_by_res for r in std_res]
        keep = [False] * len(std_res)
        for i, hit in enumerate(contact_flags):
            if hit:
                for j in range(max(0, i - pad_flank), min(len(std_res), i + pad_flank + 1)):
                    keep[j] = True

        tokens = []
        i = 0
        while i < len(std_res):
            if keep[i]:
                r = std_res[i]
                rn = r.resname.strip().upper()
                tokens.append({
                    'kind': 'res',
                    'resnum': r.id[1],
                    'resname': rn,
                    'code': _AA3TO1.get(rn, rn[:2]),
                    'types': list(dict.fromkeys(contacts_by_res.get((cid, r.id[1]), []))),
                })
                i += 1
            else:
                j = i
                while j < len(std_res) and not keep[j]:
                    j += 1
                gap = j - i
                if gap >= collapse_min:
                    tokens.append({'kind': 'gap', 'count': gap})
                else:
                    for k in range(i, j):
                        r = std_res[k]
                        rn = r.resname.strip().upper()
                        tokens.append({
                            'kind': 'res',
                            'resnum': r.id[1],
                            'resname': rn,
                            'code': _AA3TO1.get(rn, rn[:2]),
                            'types': [],
                        })
                i = j
        tracks.append((cid, len(std_res), tokens))
        max_slots = max(max_slots, len(tokens))

    if not tracks:
        return None

    theme = load_color_scheme(color_scheme)
    fig_w = max(WIDTH, min(12.0, 2.2 + max_slots * 0.22))
    fig_h = max(2.8, 1.3 + len(tracks) * 1.15)
    used_types = []

    with plt.rc_context(theme_rc(theme)):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=theme['paper'])
        ax.set_facecolor(theme['paper'])

        for row_i, (cid, n_res, tokens) in enumerate(tracks):
            y = (len(tracks) - 1 - row_i) * 1.5
            chain_col = theme['chains'][row_i % len(theme['chains'])]
            ax.text(-0.9, y, f"Chain {cid}\n({n_res})", ha='right', va='center',
                    fontsize=6.5, fontweight='bold', color=chain_col)

            for x, tok in enumerate(tokens):
                if tok['kind'] == 'gap':
                    ax.text(x, y, f"//{tok['count']}", ha='center', va='center',
                            fontsize=5.2, color=theme['muted'], style='italic')
                    continue
                hit_types = tok['types']
                cls = RESIDUE_CLASS.get(tok['resname'], 'Other')
                fc = theme['class_fills'].get(cls, theme['panel']) if hit_types else theme['paper']
                ec = chain_col if hit_types else theme['grid']
                lw = 1.0 if hit_types else 0.45
                ax.add_patch(Rectangle((x - 0.42, y - 0.28), 0.84, 0.56, fc=fc, ec=ec, lw=lw, zorder=2))
                ax.text(x, y, tok['code'], ha='center', va='center', fontsize=5.3,
                        fontweight='bold' if hit_types else 'normal',
                        color=theme['ink'] if hit_types else theme['muted'], zorder=3)
                if hit_types or x % 5 == 0:
                    ax.text(x, y - 0.42, str(tok['resnum']), ha='center', va='top',
                            fontsize=4.3, color=theme['muted'])
                for k, tp in enumerate(hit_types[:4]):
                    col, _, _ = type_style(tp, theme)
                    if tp not in used_types:
                        used_types.append(tp)
                    ax.scatter(x + (k - (min(len(hit_types), 4) - 1) / 2.0) * 0.20,
                               y + 0.44, s=16, color=col, edgecolors='none', zorder=4)

        ax.set_xlim(-3.2, max_slots + 0.6)
        ax.set_ylim(-0.9, len(tracks) * 1.5 + 0.2)
        ax.axis('off')

        hdr = title or "PandaPPI Interface Sequence Track (binding segments expanded, non-contacting regions collapsed)"
        fig.suptitle(hdr, fontsize=8.2, fontweight='bold', color=theme['ink'], y=0.97)
        handles = [
            Line2D([], [], marker='o', ls='', ms=5.0, color=type_style(tp, theme)[0], label=tp)
            for tp in TYPE_STYLE if tp in used_types
        ]
        if handles:
            leg = fig.legend(handles=handles, loc='lower center', ncol=min(len(handles), 5),
                             frameon=False, fontsize=5.5, bbox_to_anchor=(0.5, 0.015))
            for txt in leg.get_texts():
                txt.set_color(theme['ink'])
        fig.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.14)
        save_figure(fig, output_file, theme=theme, dpi=dpi)
    return output_file


def draw_contact_flow(
    df: pd.DataFrame,
    chain_a: str,
    chain_b: str,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[str] = None,
    max_residues: int = 14,
    dpi: int = 300,
) -> Optional[str]:
    """Alluvial (Sankey) flow diagram: Chain A residues -> Interaction Type -> Chain B residues."""
    if df is None or df.empty:
        return None
    t = _pair_table(df, chain_a, chain_b)
    spec = t[t['type'] != 'Van der Waals']
    t = spec if len(spec) else t
    if t.empty:
        return None

    for side in ('left', 'right'):
        top = t[side].value_counts().index[:max_residues]
        t = t[t[side].isin(top)]
    if t.empty:
        return None

    theme = load_color_scheme(color_scheme)

    def _stack(counts_dict, order, gap=0.025):
        total = sum(counts_dict[k] for k in order) or 1
        avail = 1.0 - gap * max(len(order) - 1, 0)
        spans = {}
        y = 1.0
        for k in order:
            h = avail * (counts_dict[k] / total)
            spans[k] = (y - h, y)
            y -= h + gap
        return spans

    l_cnt = t['left'].value_counts().to_dict()
    m_cnt = t['type'].value_counts().to_dict()
    r_cnt = t['right'].value_counts().to_dict()

    l_ord = sorted(l_cnt, key=lambda k: (-l_cnt[k], _resnum(k)))
    m_ord = sorted(m_cnt, key=lambda k: -m_cnt[k])
    r_ord = sorted(r_cnt, key=lambda k: (-r_cnt[k], _resnum(k)))

    l_span = _stack(l_cnt, l_ord, gap=0.018)
    m_span = _stack(m_cnt, m_ord, gap=0.032)
    r_span = _stack(r_cnt, r_ord, gap=0.018)

    l_cur = {k: v[1] for k, v in l_span.items()}
    m_cur_l = {k: v[1] for k, v in m_span.items()}
    m_cur_r = {k: v[1] for k, v in m_span.items()}
    r_cur = {k: v[1] for k, v in r_span.items()}

    def _draw_band(ax, x0, y0_lo, y0_hi, x1, y1_lo, y1_hi, color):
        s = np.linspace(0.0, 1.0, 32)
        ease = 3 * s ** 2 - 2 * s ** 3
        xs = x0 + (x1 - x0) * s
        top = y0_hi + (y1_hi - y0_hi) * ease
        bot = y0_lo + (y1_lo - y0_lo) * ease
        poly = np.vstack([np.column_stack([xs, top]), np.column_stack([xs[::-1], bot[::-1]])])
        ax.add_patch(Polygon(poly, closed=True, fc=color, ec='none', alpha=0.45, zorder=1))

    with plt.rc_context(theme_rc(theme)):
        fig, ax = plt.subplots(figsize=(WIDTH, 5.2), facecolor=theme['paper'])
        ax.set_facecolor(theme['paper'])

        x_l, x_m, x_r = 0.14, 0.50, 0.86
        bw = 0.028

        # Left -> Middle ribbons
        for (l_res, tp), cnt in t.groupby(['left', 'type']).size().items():
            col, _, _ = type_style(tp, theme)
            hl = (l_span[l_res][1] - l_span[l_res][0]) * (cnt / l_cnt[l_res])
            hm = (m_span[tp][1] - m_span[tp][0]) * (cnt / m_cnt[tp])
            _draw_band(ax, x_l + bw, l_cur[l_res] - hl, l_cur[l_res],
                       x_m - bw / 2, m_cur_l[tp] - hm, m_cur_l[tp], col)
            l_cur[l_res] -= hl
            m_cur_l[tp] -= hm

        # Middle -> Right ribbons
        for (tp, r_res), cnt in t.groupby(['type', 'right']).size().items():
            col, _, _ = type_style(tp, theme)
            hm = (m_span[tp][1] - m_span[tp][0]) * (cnt / m_cnt[tp])
            hr = (r_span[r_res][1] - r_span[r_res][0]) * (cnt / r_cnt[r_res])
            _draw_band(ax, x_m + bw / 2, m_cur_r[tp] - hm, m_cur_r[tp],
                       x_r - bw, r_cur[r_res] - hr, r_cur[r_res], col)
            m_cur_r[tp] -= hm
            r_cur[r_res] -= hr

        # Draw vertical bars and labels
        for k, (lo, hi) in l_span.items():
            ax.add_patch(Rectangle((x_l, lo), bw, hi - lo, fc=theme['chains'][0], ec=theme['paper'], lw=0.4, zorder=3))
            ax.text(x_l - 0.015, 0.5 * (lo + hi), f"{_short(k)} ({l_cnt[k]})",
                    ha='right', va='center', fontsize=5.8, fontweight='bold', color=theme['ink'])
        for k, (lo, hi) in m_span.items():
            col, _, _ = type_style(k, theme)
            ax.add_patch(Rectangle((x_m - bw / 2, lo), bw, hi - lo, fc=col, ec=theme['paper'], lw=0.5, zorder=3))
            ax.text(x_m, 0.5 * (lo + hi), f"{k} ({m_cnt[k]})",
                    ha='center', va='center', fontsize=5.6, fontweight='bold', color=theme['ink'],
                    bbox=dict(boxstyle='round,pad=0.16', fc=theme['paper'], ec=col, lw=0.5, alpha=0.92), zorder=4)
        for k, (lo, hi) in r_span.items():
            ax.add_patch(Rectangle((x_r - bw, lo), bw, hi - lo, fc=theme['chains'][1], ec=theme['paper'], lw=0.4, zorder=3))
            ax.text(x_r + 0.015, 0.5 * (lo + hi), f"{_short(k)} ({r_cnt[k]})",
                    ha='left', va='center', fontsize=5.8, fontweight='bold', color=theme['ink'])

        ax.text(x_l, 1.04, f"Chain {chain_a}", ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=theme['chains'][0])
        ax.text(x_m, 1.04, "Interaction Chemistry", ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=theme['ink'])
        ax.text(x_r, 1.04, f"Chain {chain_b}", ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=theme['chains'][1])

        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.04, 1.10)
        ax.axis('off')
        hdr = title or f"Interface Contact Flow · Chains {chain_a}–{chain_b} ({len(t)} contacts)"
        fig.suptitle(hdr, fontsize=8.5, fontweight='bold', color=theme['ink'], y=0.97)
        fig.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.04)
        save_figure(fig, output_file, theme=theme, dpi=dpi)
    return output_file


def draw_geometry_check(
    df: pd.DataFrame,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[str] = None,
    dpi: int = 300,
) -> Optional[str]:
    """
    Contact geometry validation plot: every contact's distance against the
    shaded canonical ideal range for its interaction type and detection cutoff.
    Contacts outside the ideal window are ringed in red.
    """
    if df is None or df.empty:
        return None
    spec = df[(df['Interaction_Type'] != 'Van der Waals') & df['Distance_Å'].notna()]
    if spec.empty:
        return None

    types_present = [t for t in TYPE_STYLE if t in set(spec['Interaction_Type']) and t != 'Van der Waals']
    if not types_present:
        return None

    theme = load_color_scheme(color_scheme)
    rng = np.random.default_rng(7)
    fig_h = max(3.6, 1.4 + len(types_present) * 0.48)

    with plt.rc_context(theme_rc(theme)):
        fig, ax = plt.subplots(figsize=(WIDTH, fig_h), facecolor=theme['paper'])
        ax.set_facecolor(theme['panel'])
        n_out = 0

        for yi, tp in enumerate(types_present):
            sub = spec[spec['Interaction_Type'] == tp]
            dists = sub['Distance_Å'].to_numpy(dtype=float)
            lo, hi, cut = IDEAL_RANGES.get(tp, (2.5, 4.5, 4.5))
            col, _, _ = type_style(tp, theme)

            # Shaded canonical ideal window + cutoff tick
            ax.barh(yi, hi - lo, left=lo, height=0.52, color=col, alpha=0.18, edgecolor='none', zorder=1)
            ax.plot([cut, cut], [yi - 0.30, yi + 0.30], color=theme['ink'], lw=1.2, zorder=2)

            jitter = rng.uniform(-0.15, 0.15, size=len(dists))
            outside = (dists < lo) | (dists > hi)
            n_out += int(outside.sum())

            ax.scatter(dists[~outside], yi + jitter[~outside], s=18, color=col, alpha=0.88,
                       edgecolors=theme['paper'], linewidths=0.35, zorder=3)
            if np.any(outside):
                ax.scatter(dists[outside], yi + jitter[outside], s=26, color=col,
                           edgecolors='#E64B35', linewidths=1.1, zorder=4)

            ax.text(max(cut, float(dists.max())) + 0.12, yi,
                    f"n={len(dists)} · med {np.median(dists):.2f} Å",
                    va='center', ha='left', fontsize=5.6, color=theme['muted'])

        ax.set_yticks(range(len(types_present)))
        ax.set_yticklabels(types_present, fontsize=6.4, fontweight='bold')
        ax.invert_yaxis()
        xmax = max(float(spec['Distance_Å'].max()), 4.8) + 1.3
        ax.set_xlim(1.5, xmax)
        ax.set_xlabel('Observed Inter-Atomic / Centroid Distance (Å)', fontsize=7.0)
        ax.grid(axis='x', color=theme['grid'], lw=0.45)

        hdr = title or f"Contact Geometry Validation · {len(spec)} specific contacts ({n_out} outside ideal window)"
        fig.suptitle(hdr, fontsize=8.4, fontweight='bold', color=theme['ink'], y=0.97)
        handles = [
            Patch(fc=theme['chains'][0], alpha=0.22, ec='none', label='Canonical ideal range'),
            Line2D([], [], color=theme['ink'], lw=1.2, label='Detection cutoff'),
            Line2D([], [], marker='o', ls='', ms=5.5, mfc=theme['panel'], mec='#E64B35', mew=1.1,
                   label='Outside ideal window'),
        ]
        leg = ax.legend(handles=handles, loc='lower right', frameon=False, fontsize=5.6)
        for txt in leg.get_texts():
            txt.set_color(theme['ink'])
        fig.subplots_adjust(left=0.22, right=0.96, top=0.88, bottom=0.14)
        save_figure(fig, output_file, theme=theme, dpi=dpi)
    return output_file
