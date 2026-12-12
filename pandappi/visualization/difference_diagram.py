"""
Interface Difference Diagram (``compare_interfaces``, ``draw_difference_diagram``)
for PandaPPI: compare two complexes side-by-side on one unified layout
(wild-type vs. mutant, antibody escape variant, apo vs. holo, or two MD frames).

Contacts are matched by ``(chain1, resnum1, chain2, resnum2, interaction_type)``
and coloured by status:
* **grey / ink** — conserved in both structures (shows Δd in Å)
* **blue** — only in Complex A (lost in B)
* **orange** — only in Complex B (gained in B)

Mutated residues at the same chain & sequence position are automatically
annotated as ``ARG/ALA 49``.
"""
import logging
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .colorschemes import load_color_scheme, save_figure, theme_rc
from .interaction_map import RESIDUE_CLASS, TYPE_STYLE, WIDTH, _pair_table, _resnum, _short

logger = logging.getLogger("pandappi")

STATUS_COLOURS = {
    'only_a': '#1C7ED6',
    'only_b': '#E8590C',
    'both': '#7A828E',
}


def compare_interfaces(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    chain_a: str,
    chain_b: str,
) -> Dict:
    """
    Compare specific (non-vdW) contacts between ``chain_a`` and ``chain_b`` in
    ``df_a`` vs. ``df_b``. Matches contacts by sequence number so point
    mutations are cleanly linked (e.g. ``ARG/ALA 49``).
    """
    def _extract(df):
        if df is None or df.empty:
            return {}, {}, {}
        t = _pair_table(df, chain_a, chain_b)
        spec = t[t['type'] != 'Van der Waals']
        t = spec if len(spec) else t
        contacts = {}
        names_l, names_r = {}, {}
        for r in t.itertuples(index=False):
            nl, nr = _resnum(r.left), _resnum(r.right)
            names_l[nl] = r.left.split()[0]
            names_r[nr] = r.right.split()[0]
            key = (nl, nr, r.type)
            if key not in contacts or r.dist < contacts[key]:
                contacts[key] = float(r.dist)
        return contacts, names_l, names_r

    ca, la, ra = _extract(df_a)
    cb, lb, rb = _extract(df_b)

    all_keys = sorted(set(ca) | set(cb))
    rows = []
    for k in all_keys:
        nl, nr, tp = k
        in_a, in_b = k in ca, k in cb
        status = 'both' if (in_a and in_b) else ('only_a' if in_a else 'only_b')
        na_l, nb_l = la.get(nl), lb.get(nl)
        na_r, nb_r = ra.get(nr), rb.get(nr)
        lbl_l = f"{na_l}/{nb_l} {nl}" if (na_l and nb_l and na_l != nb_l) else f"{(na_l or nb_l)} {nl}"
        lbl_r = f"{na_r}/{nb_r} {nr}" if (na_r and nb_r and na_r != nb_r) else f"{(na_r or nb_r)} {nr}"
        rows.append({
            'resnum_l': nl,
            'resnum_r': nr,
            'left': lbl_l,
            'right': lbl_r,
            'mutated_l': bool(na_l and nb_l and na_l != nb_l),
            'mutated_r': bool(na_r and nb_r and na_r != nb_r),
            'type': tp,
            'status': status,
            'dist_a': ca.get(k, float('nan')),
            'dist_b': cb.get(k, float('nan')),
        })

    return {
        'chain_a': chain_a,
        'chain_b': chain_b,
        'rows': rows,
        'n_both': sum(1 for r in rows if r['status'] == 'both'),
        'n_only_a': sum(1 for r in rows if r['status'] == 'only_a'),
        'n_only_b': sum(1 for r in rows if r['status'] == 'only_b'),
    }


def draw_difference_diagram(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    chain_a: str,
    chain_b: str,
    output_file: str,
    label_a: str = "Complex A",
    label_b: str = "Complex B",
    color_scheme: Optional[str] = None,
    max_residues: int = 18,
    dpi: int = 300,
) -> Optional[str]:
    """
    Draw a 2-panel Interface Difference Diagram:
      a) Unified two-column contact map coloured by conserved / lost / gained
      b) Contact count delta by interaction type (lost in B vs. conserved vs. gained)
    """
    diff = compare_interfaces(df_a, df_b, chain_a, chain_b)
    rows = diff['rows']
    if not rows:
        return None

    # Keep busiest residues per side (prioritize changed contacts first!)
    l_score, r_score = defaultdict(float), defaultdict(float)
    for r in rows:
        w = 2.0 if r['status'] != 'both' else 1.0
        l_score[r['left']] += w
        r_score[r['right']] += w
    keep_l = set(sorted(l_score, key=l_score.get, reverse=True)[:max_residues])
    keep_r = set(sorted(r_score, key=r_score.get, reverse=True)[:max_residues])
    shown = [r for r in rows if r['left'] in keep_l and r['right'] in keep_r]
    if not shown:
        return None

    theme = load_color_scheme(color_scheme)
    col_a = '#38BDF8' if theme['is_dark'] else STATUS_COLOURS['only_a']
    col_b = '#FB923C' if theme['is_dark'] else STATUS_COLOURS['only_b']
    col_both = '#64748B' if theme['is_dark'] else STATUS_COLOURS['both']
    scol = {'only_a': col_a, 'only_b': col_b, 'both': col_both}

    lefts = sorted({r['left'] for r in shown}, key=_resnum)
    lpos = {r: i for i, r in enumerate(lefts)}
    rights = sorted(
        {r['right'] for r in shown},
        key=lambda rr: (float(np.mean([lpos[x['left']] for x in shown if x['right'] == rr])), _resnum(rr)),
    )
    n = max(len(lefts), len(rights), 1)
    ly = {r: float(n - 1 - i * (n - 1) / max(len(lefts) - 1, 1)) for i, r in enumerate(lefts)}
    ry = {r: float(n - 1 - i * (n - 1) / max(len(rights) - 1, 1)) for i, r in enumerate(rights)}
    if len(lefts) == 1:
        ly[lefts[0]] = (n - 1) / 2.0
    if len(rights) == 1:
        ry[rights[0]] = (n - 1) / 2.0

    mut_l = {r['left'] for r in shown if r['mutated_l']}
    mut_r = {r['right'] for r in shown if r['mutated_r']}

    fig_h = max(4.2, min(8.2, n * 0.36 + 1.8))
    with plt.rc_context(theme_rc(theme)):
        fig = plt.figure(figsize=(WIDTH * 1.12, fig_h), facecolor=theme['paper'])
        gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.28,
                              left=0.06, right=0.97, top=0.86, bottom=0.12)
        ax_map = fig.add_subplot(gs[0])
        ax_bar = fig.add_subplot(gs[1])
        ax_map.set_facecolor(theme['paper'])
        ax_bar.set_facecolor(theme['panel'])

        # Panel a: Difference contact map
        s = np.linspace(0.0, 1.0, 50)
        grouped = defaultdict(list)
        for r in shown:
            grouped[(r['left'], r['right'])].append(r)

        for idx, ((l_res, r_res), grp) in enumerate(grouped.items()):
            for k, r in enumerate(grp):
                bend = (k - (len(grp) - 1) / 2.0) * 0.45
                y0, y1 = ly[l_res], ry[r_res]
                ys = (1 - s) ** 2 * y0 + 2 * (1 - s) * s * (0.5 * (y0 + y1) + bend) + s ** 2 * y1
                c = scol[r['status']]
                ls = '-' if r['status'] != 'both' else '--'
                lw = 1.45 if r['status'] != 'both' else 0.75
                alpha = 0.92 if r['status'] != 'both' else 0.48
                ax_map.plot(s, ys, color=c, ls=ls, lw=lw, alpha=alpha, zorder=2 if r['status'] != 'both' else 1)
                badge = TYPE_STYLE.get(r['type'], (c, '-', '?'))[2]
                j = int(len(s) * (0.26 + 0.48 * ((idx * 0.618 + k * 0.31) % 1.0)))
                ax_map.text(
                    s[j], ys[j], badge,
                    fontsize=4.8, fontweight='bold', color=c, ha='center', va='center', zorder=3,
                    bbox=dict(boxstyle='circle,pad=0.18', fc=theme['paper'], ec=c, lw=0.55),
                )

        for side_map, x, ha, muts in ((ly, 0.0, 'right', mut_l), (ry, 1.0, 'left', mut_r)):
            for res, y in side_map.items():
                first_aa = res.split()[0].split('/')[0]
                cls = RESIDUE_CLASS.get(first_aa, 'Other')
                fc = theme['class_fills'].get(cls, theme['panel'])
                is_mut = res in muts
                ax_map.text(
                    x, y, res if '/' in res else _short(res),
                    ha=ha, va='center', fontsize=5.8, fontweight='bold',
                    color='#E64B35' if is_mut else theme['ink'], zorder=4,
                    bbox=dict(boxstyle='round,pad=0.26', fc=fc,
                              ec='#E64B35' if is_mut else theme['edge'], lw=1.2 if is_mut else 0.45),
                )

        ax_map.text(0.0, n + 0.15, f"Chain {chain_a}", ha='right', va='bottom', fontsize=6.8, fontweight='bold')
        ax_map.text(1.0, n + 0.15, f"Chain {chain_b}", ha='left', va='bottom', fontsize=6.8, fontweight='bold')
        ax_map.set_xlim(-0.42, 1.42)
        ax_map.set_ylim(-0.65, n + 0.55)
        ax_map.axis('off')
        ax_map.set_title("a  Interface contact differences", loc='left', fontsize=7.4, fontweight='bold')

        # Panel b: Counts by interaction type (only_a, both, only_b)
        types_present = [t for t in TYPE_STYLE if any(r['type'] == t for r in rows)]
        ys_t = np.arange(len(types_present))
        n_a = np.array([sum(1 for r in rows if r['type'] == t and r['status'] == 'only_a') for t in types_present])
        n_b = np.array([sum(1 for r in rows if r['type'] == t and r['status'] == 'only_b') for t in types_present])
        n_both = np.array([sum(1 for r in rows if r['type'] == t and r['status'] == 'both') for t in types_present])

        ax_bar.barh(ys_t - 0.22, n_a, height=0.22, color=col_a, label=f"Only {label_a} ({diff['n_only_a']})")
        ax_bar.barh(ys_t, n_both, height=0.22, color=col_both, label=f"Conserved ({diff['n_both']})")
        ax_bar.barh(ys_t + 0.22, n_b, height=0.22, color=col_b, label=f"Only {label_b} ({diff['n_only_b']})")
        ax_bar.set_yticks(ys_t)
        ax_bar.set_yticklabels(types_present, fontsize=5.8)
        ax_bar.invert_yaxis()
        ax_bar.set_xlabel('Contacts (n)', fontsize=6.5)
        ax_bar.set_title("b  Lost / Conserved / Gained", loc='left', fontsize=7.4, fontweight='bold')
        ax_bar.grid(axis='x', color=theme['grid'], lw=0.4)
        leg = ax_bar.legend(frameon=False, fontsize=5.5, loc='lower right')
        for txt in leg.get_texts():
            txt.set_color(theme['ink'])

        fig.suptitle(
            f"Interface Difference · Chains {chain_a}–{chain_b}  ·  {label_a} vs. {label_b}  "
            f"(−{diff['n_only_a']} lost · {diff['n_both']} conserved · +{diff['n_only_b']} gained)",
            fontsize=8.0, fontweight='bold', color=theme['ink'], y=0.96,
        )
        save_figure(fig, output_file, theme=theme, dpi=dpi)
    return output_file
