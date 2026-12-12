"""
Circos-style Chord Diagram for PandaPPI — static PNG/PDF/SVG, self-contained
offline interactive HTML, MD trajectory occupancy chord, and animated MD chord
movie (.gif / .mp4).

Every chain in the complex occupies an outer arc around the circle in sequence
order (e.g., antibody heavy H, light L, antigen W; or protein A, B + DNA M, N).
Each contacting residue is sized by its contact count or MD occupancy, and
translucent cubic-Bezier ribbons connect interacting residue pairs across chains,
coloured by interaction type.
"""
import csv
import html as _html
import json
import logging
import math
import os
import shutil
import subprocess
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from .colorschemes import load_color_scheme, save_figure, theme_rc, type_style
from .interaction_map import TYPE_STYLE, _resnum, _short
from .movie import _load_fingerprints, _render_frame_rgb
from .occupancy_map import RUST_TO_LABEL, load_contact_occupancy

logger = logging.getLogger("pandappi")

_R_OUTER = 1.08
_R_INNER = 1.00
_R_RIBBON = 0.985


def _arc_points(theta0: float, theta1: float, radius: float, n: int = 24) -> np.ndarray:
    ts = np.linspace(theta0, theta1, max(n, 4))
    return np.column_stack([radius * np.cos(ts), radius * np.sin(ts)])


def _bezier_curve(p0: np.ndarray, p1: np.ndarray, pull: float = 0.25, n: int = 28) -> np.ndarray:
    """Quadratic Bezier pulled toward the circle centre for clean chord ribbons."""
    ctrl = pull * 0.5 * (p0 + p1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p1


def _ribbon_polygon(a0: float, a1: float, b0: float, b1: float, radius: float = _R_RIBBON) -> np.ndarray:
    arc_a = _arc_points(a0, a1, radius, n=10)
    curve_ab = _bezier_curve(arc_a[-1], np.array([radius * math.cos(b0), radius * math.sin(b0)]), pull=0.18, n=26)
    arc_b = _arc_points(b0, b1, radius, n=10)
    curve_ba = _bezier_curve(arc_b[-1], arc_a[0], pull=0.18, n=26)
    return np.vstack([arc_a, curve_ab[1:], arc_b[1:], curve_ba[1:]])


def _layout_chord_nodes(
    links: List[Dict],
    max_residues_per_chain: int = 20,
    chain_gap_deg: float = 9.0,
    res_gap_deg: float = 1.1,
) -> Tuple[List[Dict], List[Dict], Dict[str, Tuple[float, float]]]:
    """
    Compute angular slots (radians) for every chain and contacting residue.
    Returns ``(nodes, filtered_links, chain_spans)``.
    """
    # Score residues per chain by total link weight
    res_weights: Dict[Tuple[str, str], float] = defaultdict(float)
    for lk in links:
        res_weights[(lk['c1'], lk['r1'])] += lk['weight']
        res_weights[(lk['c2'], lk['r2'])] += lk['weight']

    by_chain: Dict[str, List[str]] = defaultdict(list)
    for (c, r) in res_weights:
        by_chain[c].append(r)

    kept_set = set()
    ordered_chains = sorted(by_chain.keys())
    chain_residues: Dict[str, List[str]] = {}
    for c in ordered_chains:
        top = sorted(by_chain[c], key=lambda r: res_weights[(c, r)], reverse=True)[:max_residues_per_chain]
        top.sort(key=_resnum)
        chain_residues[c] = top
        for r in top:
            kept_set.add((c, r))

    filtered = [lk for lk in links if (lk['c1'], lk['r1']) in kept_set and (lk['c2'], lk['r2']) in kept_set]
    if not filtered:
        return [], [], {}

    # Recompute exact weights on filtered links
    res_w = defaultdict(float)
    for lk in filtered:
        res_w[(lk['c1'], lk['r1'])] += lk['weight']
        res_w[(lk['c2'], lk['r2'])] += lk['weight']

    active_chains = [c for c in ordered_chains if any(res_w[(c, r)] > 0 for r in chain_residues[c])]
    n_chains = len(active_chains)
    n_res_total = sum(sum(1 for r in chain_residues[c] if res_w[(c, r)] > 0) for c in active_chains)
    if n_res_total == 0:
        return [], [], {}

    total_gap = n_chains * chain_gap_deg + max(n_res_total - n_chains, 0) * res_gap_deg
    avail_deg = max(360.0 - total_gap, 120.0)
    total_w = sum(res_w.values()) or 1.0

    nodes: List[Dict] = []
    chain_spans: Dict[str, Tuple[float, float]] = {}
    cursor_deg = 90.0  # start at 12 o'clock and go clockwise

    for c in active_chains:
        c_res = [r for r in chain_residues[c] if res_w[(c, r)] > 0]
        c_start = math.radians(cursor_deg)
        for idx_r, r in enumerate(c_res):
            span_deg = max(avail_deg * (res_w[(c, r)] / total_w), 1.6)
            t0 = math.radians(cursor_deg)
            t1 = math.radians(cursor_deg - span_deg)
            nodes.append({
                'chain': c,
                'residue': r,
                'label': _short(r),
                'key': (c, r),
                'weight': res_w[(c, r)],
                't0': t0,
                't1': t1,
                'mid': 0.5 * (t0 + t1),
                'cursor': t0,
            })
            cursor_deg -= span_deg
            if idx_r + 1 < len(c_res):
                cursor_deg -= res_gap_deg
        c_end = math.radians(cursor_deg)
        chain_spans[c] = (c_start, c_end)
        cursor_deg -= chain_gap_deg

    return nodes, filtered, chain_spans


def _write_chord_html(
    nodes: List[Dict],
    links: List[Dict],
    chain_spans: Dict[str, Tuple[float, float]],
    output_html: str,
    title: str,
    theme: Dict,
) -> str:
    """Write a self-contained zero-CDN interactive SVG Circos Chord HTML explorer."""
    chains = list(chain_spans.keys())
    chain_col = {c: theme['chains'][i % len(theme['chains'])] for i, c in enumerate(chains)}
    node_idx = {n['key']: i for i, n in enumerate(nodes)}

    # Allocate sub-arc offsets per link on each node
    cursors = [n['t0'] for n in nodes]
    svg_ribbons = []
    used_types = []
    for li, lk in enumerate(links):
        i1 = node_idx[(lk['c1'], lk['r1'])]
        i2 = node_idx[(lk['c2'], lk['r2'])]
        n1, n2 = nodes[i1], nodes[i2]
        w1 = (n1['t0'] - n1['t1']) * (lk['weight'] / max(n1['weight'], 1e-6))
        w2 = (n2['t0'] - n2['t1']) * (lk['weight'] / max(n2['weight'], 1e-6))
        a0, a1 = cursors[i1], cursors[i1] - w1
        b0, b1 = cursors[i2], cursors[i2] - w2
        cursors[i1] = a1
        cursors[i2] = b1
        col, _, _ = type_style(lk['type'], theme)
        if lk['type'] not in used_types:
            used_types.append(lk['type'])
        pts = _ribbon_polygon(a0, a1, b0, b1, radius=240.0)
        d = "M " + " L ".join(f"{x:.1f},{(-y):.1f}" for x, y in pts) + " Z"
        tip = (
            f"{lk['c1']}:{lk['r1']} ↔ {lk['c2']}:{lk['r2']} · {lk['type']} · {lk['detail']}"
        )
        svg_ribbons.append({
            'id': li,
            'd': d,
            'color': col,
            'type': lk['type'],
            'c1': lk['c1'],
            'c2': lk['c2'],
            'r1': f"{lk['c1']}:{lk['r1']}",
            'r2': f"{lk['c2']}:{lk['r2']}",
            'tip': tip,
        })

    svg_nodes = []
    for n in nodes:
        col = chain_col[n['chain']]
        outer = _arc_points(n['t0'], n['t1'], 262.0, n=12)
        inner = _arc_points(n['t1'], n['t0'], 244.0, n=12)
        poly = np.vstack([outer, inner])
        d = "M " + " L ".join(f"{x:.1f},{(-y):.1f}" for x, y in poly) + " Z"
        mid = n['mid']
        lx, ly = 278.0 * math.cos(mid), -278.0 * math.sin(mid)
        ang = -math.degrees(mid)
        flip = math.cos(mid) < 0
        if flip:
            ang += 180.0
        svg_nodes.append({
            'id': f"{n['chain']}:{n['residue']}",
            'label': n['label'],
            'chain': n['chain'],
            'd': d,
            'color': col,
            'lx': round(lx, 1),
            'ly': round(ly, 1),
            'ang': round(ang, 1),
            'anchor': 'end' if flip else 'start',
        })

    bg = theme['paper']
    panel = theme['panel']
    ink = theme['ink']
    muted = theme['muted']
    legend_items = [
        {'type': t, 'color': type_style(t, theme)[0]} for t in used_types
    ]

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{_html.escape(title)}</title>
<style>
body{{margin:0;background:{bg};color:{ink};font-family:-apple-system,BlinkMacSystemFont,Arial,Helvetica,sans-serif;display:flex;flex-direction:column;align-items:center;min-height:100vh}}
header{{width:100%;max-width:980px;padding:18px 24px 6px;box-sizing:border-box;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px}}
h1{{margin:0;font-size:17px;font-weight:700}}
.controls{{display:flex;gap:8px;flex-wrap:wrap;align-items:center}}
button{{background:{panel};color:{ink};border:1px solid {muted};border-radius:6px;padding:5px 10px;font-size:12px;cursor:pointer}}
button.active{{outline:2px solid #00A087}}
.wrap{{position:relative;width:100%;max-width:860px;display:flex;justify-content:center}}
svg{{width:100%;height:auto;max-width:780px}}
.ribbon{{fill-opacity:0.48;transition:fill-opacity 0.14s}}
.ribbon.dim{{fill-opacity:0.05}}
.ribbon.hi{{fill-opacity:0.88}}
.node-arc{{cursor:pointer}}
#tip{{position:fixed;pointer-events:none;background:#0F1B2D;color:#F8FAFC;padding:6px 10px;border-radius:6px;font-size:12px;opacity:0;transition:opacity 0.1s;box-shadow:0 4px 12px rgba(0,0,0,0.28);z-index:20}}
.legend{{max-width:920px;display:flex;flex-wrap:wrap;gap:8px;justify-content:center;padding:8px 16px 24px}}
.pill{{display:inline-flex;align-items:center;gap:6px;padding:4px 9px;border-radius:999px;font-size:12px;border:1px solid {muted};cursor:pointer;user-select:none}}
.pill.off{{opacity:0.35}}
.dot{{width:10px;height:10px;border-radius:50%;display:inline-block}}
</style></head><body>
<header>
  <h1>{_html.escape(title)}</h1>
  <div class="controls">
    <button onclick="resetAll()">Reset filter</button>
    <button onclick="downloadSvg()">Download SVG</button>
  </div>
</header>
<div class="wrap">
  <svg id="chordSvg" viewBox="-370 -370 740 740" xmlns="http://www.w3.org/2000/svg"></svg>
</div>
<div class="legend" id="legend"></div>
<div id="tip"></div>
<script>
const NODES = {json.dumps(svg_nodes)};
const RIBBONS = {json.dumps(svg_ribbons)};
const LEGEND = {json.dumps(legend_items)};
const INK = {json.dumps(ink)};
const activeTypes = new Set(LEGEND.map(x => x.type));
let pinnedNode = null;

const svg = document.getElementById('chordSvg');
const tip = document.getElementById('tip');
const ns = 'http://www.w3.org/2000/svg';

function el(tag, attrs) {{
  const e = document.createElementNS(ns, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}}

const gRib = el('g', {{}});
const gNod = el('g', {{}});
svg.appendChild(gRib);
svg.appendChild(gNod);

const ribEls = RIBBONS.map(r => {{
  const p = el('path', {{d: r.d, fill: r.color, class: 'ribbon'}});
  p.addEventListener('mousemove', ev => {{
    tip.textContent = r.tip;
    tip.style.left = (ev.clientX + 12) + 'px';
    tip.style.top = (ev.clientY + 12) + 'px';
    tip.style.opacity = 1;
  }});
  p.addEventListener('mouseleave', () => tip.style.opacity = 0);
  gRib.appendChild(p);
  return {{el: p, data: r}};
}});

NODES.forEach(n => {{
  const p = el('path', {{d: n.d, fill: n.color, class: 'node-arc'}});
  p.addEventListener('mouseenter', () => {{ if (!pinnedNode) highlightNode(n.id); }});
  p.addEventListener('mouseleave', () => {{ if (!pinnedNode) applyFilters(); }});
  p.addEventListener('click', () => {{
    pinnedNode = (pinnedNode === n.id) ? null : n.id;
    applyFilters();
  }});
  gNod.appendChild(p);
  const t = el('text', {{
    x: n.lx, y: n.ly, fill: INK, 'font-size': '10', 'font-weight': '600',
    'text-anchor': n.anchor, 'dominant-baseline': 'central',
    transform: `rotate(${{n.ang}} ${{n.lx}} ${{n.ly}})`
  }});
  t.textContent = n.label + ' (' + n.chain + ')';
  gNod.appendChild(t);
}});

const legDiv = document.getElementById('legend');
LEGEND.forEach(item => {{
  const d = document.createElement('div');
  d.className = 'pill';
  d.innerHTML = `<span class="dot" style="background:${{item.color}}"></span>${{item.type}}`;
  d.onclick = () => {{
    if (activeTypes.has(item.type)) activeTypes.delete(item.type);
    else activeTypes.add(item.type);
    d.classList.toggle('off', !activeTypes.has(item.type));
    applyFilters();
  }};
  legDiv.appendChild(d);
}});

function highlightNode(nid) {{
  ribEls.forEach(r => {{
    const vis = activeTypes.has(r.data.type);
    const hit = vis && (r.data.r1 === nid || r.data.r2 === nid);
    r.el.style.display = vis ? '' : 'none';
    r.el.classList.toggle('hi', hit);
    r.el.classList.toggle('dim', !hit);
  }});
}}

function applyFilters() {{
  if (pinnedNode) {{ highlightNode(pinnedNode); return; }}
  ribEls.forEach(r => {{
    const vis = activeTypes.has(r.data.type);
    r.el.style.display = vis ? '' : 'none';
    r.el.classList.remove('hi', 'dim');
  }});
}}

function resetAll() {{
  pinnedNode = null;
  LEGEND.forEach(x => activeTypes.add(x.type));
  document.querySelectorAll('.pill').forEach(p => p.classList.remove('off'));
  applyFilters();
}}

function downloadSvg() {{
  const blob = new Blob([svg.outerHTML], {{type: 'image/svg+xml'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'pandappi_chord.svg';
  a.click();
}}
</script></body></html>"""

    os.makedirs(os.path.dirname(os.path.abspath(output_html)), exist_ok=True)
    with open(output_html, 'w', encoding='utf-8') as fh:
        fh.write(page)
    return output_html


def _render_chord_ax(
    ax,
    nodes: List[Dict],
    links: List[Dict],
    chain_spans: Dict[str, Tuple[float, float]],
    theme: Dict,
    active_link_mask: Optional[List[bool]] = None,
):
    """Draw a Circos chord onto ``ax``."""
    chains = list(chain_spans.keys())
    chain_col = {c: theme['chains'][i % len(theme['chains'])] for i, c in enumerate(chains)}
    node_idx = {n['key']: i for i, n in enumerate(nodes)}
    cursors = [n['t0'] for n in nodes]
    active_nodes = set()

    used_types = []
    for li, lk in enumerate(links):
        i1 = node_idx[(lk['c1'], lk['r1'])]
        i2 = node_idx[(lk['c2'], lk['r2'])]
        n1, n2 = nodes[i1], nodes[i2]
        w1 = (n1['t0'] - n1['t1']) * (lk['weight'] / max(n1['weight'], 1e-6))
        w2 = (n2['t0'] - n2['t1']) * (lk['weight'] / max(n2['weight'], 1e-6))
        a0, a1 = cursors[i1], cursors[i1] - w1
        b0, b1 = cursors[i2], cursors[i2] - w2
        cursors[i1] = a1
        cursors[i2] = b1
        is_on = True if active_link_mask is None else bool(active_link_mask[li])
        if not is_on:
            continue
        active_nodes.add(i1)
        active_nodes.add(i2)
        col, _, _ = type_style(lk['type'], theme)
        if lk['type'] not in used_types:
            used_types.append(lk['type'])
        poly = _ribbon_polygon(a0, a1, b0, b1, radius=_R_RIBBON)
        alpha = 0.55 if active_link_mask is None else 0.78
        ax.add_patch(Polygon(poly, closed=True, fc=col, ec=col, lw=0.2, alpha=alpha, zorder=2))

    # Draw outer chain bracket bands
    for c, (s0, s1) in chain_spans.items():
        col = chain_col[c]
        outer = _arc_points(s0, s1, 1.135, n=28)
        inner = _arc_points(s1, s0, 1.105, n=28)
        ax.add_patch(Polygon(np.vstack([outer, inner]), closed=True, fc=col, ec='none', alpha=0.85, zorder=3))
        cmid = 0.5 * (s0 + s1)
        ax.text(
            1.40 * math.cos(cmid),
            1.40 * math.sin(cmid),
            f"Chain {c}",
            ha='center',
            va='center',
            fontsize=7.2,
            fontweight='bold',
            color=col,
            zorder=5,
        )

    # Draw residue arcs and radial labels
    for ni, n in enumerate(nodes):
        col = chain_col[n['chain']]
        on = (active_link_mask is None) or (ni in active_nodes)
        outer = _arc_points(n['t0'], n['t1'], _R_OUTER, n=12)
        inner = _arc_points(n['t1'], n['t0'], _R_INNER, n=12)
        ax.add_patch(
            Polygon(
                np.vstack([outer, inner]),
                closed=True,
                fc=col,
                ec=theme['paper'],
                lw=0.45,
                alpha=0.95 if on else 0.25,
                zorder=4,
            )
        )
        mid = n['mid']
        deg = math.degrees(mid)
        flip = math.cos(mid) < 0
        rot = deg + 180.0 if flip else deg
        ha = 'right' if flip else 'left'
        ax.text(
            1.16 * math.cos(mid),
            1.16 * math.sin(mid),
            n['label'],
            rotation=rot,
            rotation_mode='anchor',
            ha=ha,
            va='center',
            fontsize=5.4,
            fontweight='bold' if on else 'normal',
            color=theme['ink'],
            alpha=1.0 if on else 0.30,
            zorder=5,
        )

    ax.set_xlim(-1.54, 1.54)
    ax.set_ylim(-1.54, 1.54)
    ax.set_aspect('equal')
    ax.axis('off')
    return used_types


def draw_chord_diagram(
    df: pd.DataFrame,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[str] = None,
    max_residues_per_chain: int = 18,
    write_html: bool = True,
    dpi: int = 300,
) -> Optional[str]:
    """
    Draw a multi-chain Circos Chord diagram from a PandaPPI interaction table
    (``reports.generator.create_interaction_report``), plus an offline
    interactive HTML companion (``<stem>_chord.html``).
    """
    if df is None or df.empty:
        return None
    spec = df[df['Interaction_Type'] != 'Van der Waals']
    work = spec if len(spec) else df

    # Aggregate unique (Chain1, Residue1, Chain2, Residue2, Interaction_Type) links
    grouped = (
        work.groupby(['Chain1', 'Residue1', 'Chain2', 'Residue2', 'Interaction_Type'], as_index=False)
        .agg(count=('Distance_Å', 'size'), min_dist=('Distance_Å', 'min'))
    )
    links = []
    for r in grouped.itertuples(index=False):
        if r.Chain1 == r.Chain2 and r.Residue1 == r.Residue2:
            continue
        links.append({
            'c1': str(r.Chain1),
            'r1': str(r.Residue1),
            'c2': str(r.Chain2),
            'r2': str(r.Residue2),
            'type': str(r.Interaction_Type),
            'weight': float(r.count),
            'detail': f"{r.min_dist:.2f} Å" if not np.isnan(r.min_dist) else f"n={r.count}",
        })

    nodes, filtered, chain_spans = _layout_chord_nodes(links, max_residues_per_chain=max_residues_per_chain)
    if not nodes:
        return None

    theme = load_color_scheme(color_scheme)
    header = title or f"PandaPPI Circos Interaction Chord · {len(chain_spans)} chains · {len(filtered)} contacts"

    with plt.rc_context(theme_rc(theme)):
        fig, ax = plt.subplots(figsize=(7.2, 7.6), facecolor=theme['paper'])
        ax.set_facecolor(theme['paper'])
        used_types = _render_chord_ax(ax, nodes, filtered, chain_spans, theme)
        fig.suptitle(header, fontsize=8.8, fontweight='bold', color=theme['ink'], y=0.97)

        handles = [
            Patch(fc=type_style(t, theme)[0], ec='none', alpha=0.8, label=t)
            for t in TYPE_STYLE
            if t in used_types
        ]
        if handles:
            leg = fig.legend(
                handles=handles,
                loc='lower center',
                ncol=min(len(handles), 4),
                frameon=False,
                fontsize=5.8,
                bbox_to_anchor=(0.5, 0.015),
            )
            for txt in leg.get_texts():
                txt.set_color(theme['ink'])
        fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.09)
        save_figure(fig, output_file, theme=theme, dpi=dpi)

    if write_html:
        html_path = os.path.splitext(output_file)[0] + '.html'
        _write_chord_html(nodes, filtered, chain_spans, html_path, header, theme)

    logger.info("Circos chord diagram saved to: %s", output_file)
    return output_file


def draw_occupancy_chord(
    contact_occupancy_csv: str,
    output_file: str,
    min_occupancy: float = 15.0,
    max_residues_per_chain: int = 16,
    color_scheme: Optional[str] = None,
    title: Optional[str] = None,
    write_html: bool = True,
    dpi: int = 300,
) -> Optional[str]:
    """Draw a trajectory occupancy-weighted multi-chain Circos Chord diagram."""
    rows = load_contact_occupancy(contact_occupancy_csv)
    rows = [r for r in rows if r['interaction_type'] != 'van_der_waals']
    if not rows:
        return None
    kept = [r for r in rows if r['occupancy_pct'] >= min_occupancy]
    if not kept:
        kept = sorted(rows, key=lambda r: r['occupancy_pct'], reverse=True)[:30]

    links = [
        {
            'c1': r['chain1'],
            'r1': f"{r['residue1']} {r['resnum1']}",
            'c2': r['chain2'],
            'r2': f"{r['residue2']} {r['resnum2']}",
            'type': r['display_type'],
            'weight': max(r['occupancy_pct'] / 100.0, 0.05),
            'detail': f"{r['occupancy_pct']:.1f}% occ · {r['mean_dist_A']:.2f} Å",
        }
        for r in kept
    ]

    nodes, filtered, chain_spans = _layout_chord_nodes(links, max_residues_per_chain=max_residues_per_chain)
    if not nodes:
        return None

    theme = load_color_scheme(color_scheme)
    header = title or f"MD Trajectory Circos Occupancy Chord · occupancy >= {min_occupancy:.0f}%"

    with plt.rc_context(theme_rc(theme)):
        fig, ax = plt.subplots(figsize=(7.2, 7.6), facecolor=theme['paper'])
        ax.set_facecolor(theme['paper'])
        used_types = _render_chord_ax(ax, nodes, filtered, chain_spans, theme)
        fig.suptitle(header, fontsize=8.8, fontweight='bold', color=theme['ink'], y=0.97)
        handles = [
            Patch(fc=type_style(t, theme)[0], ec='none', alpha=0.8, label=t)
            for t in TYPE_STYLE
            if t in used_types
        ]
        if handles:
            leg = fig.legend(
                handles=handles,
                loc='lower center',
                ncol=min(len(handles), 4),
                frameon=False,
                fontsize=5.8,
                bbox_to_anchor=(0.5, 0.015),
            )
            for txt in leg.get_texts():
                txt.set_color(theme['ink'])
        fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.09)
        save_figure(fig, output_file, theme=theme, dpi=dpi)

    if write_html:
        html_path = os.path.splitext(output_file)[0] + '.html'
        _write_chord_html(nodes, filtered, chain_spans, html_path, header, theme)

    return output_file


def create_chord_movie(
    fingerprints_csv: str,
    contact_occupancy_csv: str,
    output_file: str,
    summary_csv: Optional[str] = None,
    fps: int = 8,
    max_frames: int = 60,
    min_occupancy: float = 15.0,
    max_residues_per_chain: int = 14,
    color_scheme: Optional[str] = None,
    title: Optional[str] = None,
    dpi: int = 100,
) -> str:
    """
    Render an animated multi-chain Circos MD Chord movie (``.gif`` or ``.mp4``)
    with a locked circular layout and synced live contact timeline sparkline.
    """
    ext = os.path.splitext(output_file)[1].lower()
    if ext not in ('.gif', '.mp4'):
        raise ValueError(f"Unsupported movie format '{ext}'. Use '.gif' or '.mp4'.")
    if ext == '.mp4' and not shutil.which('ffmpeg'):
        raise RuntimeError("Rendering '.mp4' requires 'ffmpeg' on PATH.")

    rows = [r for r in load_contact_occupancy(contact_occupancy_csv) if r['interaction_type'] != 'van_der_waals']
    kept = [r for r in rows if r['occupancy_pct'] >= min_occupancy]
    if not kept:
        kept = sorted(rows, key=lambda r: r['occupancy_pct'], reverse=True)[:30]
    if not kept:
        raise ValueError("No contacts available to animate chord movie.")

    links = [
        {
            'c1': r['chain1'],
            'r1': f"{r['residue1']} {r['resnum1']}",
            'c2': r['chain2'],
            'r2': f"{r['residue2']} {r['resnum2']}",
            'type': r['display_type'],
            'raw_type': r['interaction_type'],
            'weight': max(r['occupancy_pct'] / 100.0, 0.05),
            'detail': f"{r['occupancy_pct']:.1f}%",
        }
        for r in kept
    ]

    nodes, filtered, chain_spans = _layout_chord_nodes(links, max_residues_per_chain=max_residues_per_chain)
    frame_idxs, times_ns, specs, mat = _load_fingerprints(fingerprints_csv)
    if not nodes or len(frame_idxs) == 0:
        raise ValueError("Insufficient data for animated chord movie.")

    # Map each filtered link to its column index in the fingerprint matrix
    col_lookup = {}
    for ci, (c1, r1, c2, r2, raw_t) in enumerate(specs):
        disp = RUST_TO_LABEL.get(raw_t, raw_t)
        col_lookup[(c1, r1, c2, r2, disp)] = ci
        col_lookup[(c2, r2, c1, r1, disp)] = ci
    link_cols = [col_lookup.get((lk['c1'], lk['r1'], lk['c2'], lk['r2'], lk['type'])) for lk in filtered]

    n_total = len(frame_idxs)
    sample_pos = (
        list(range(n_total))
        if n_total <= max_frames
        else sorted(set(int(round(v)) for v in np.linspace(0, n_total - 1, max_frames)))
    )

    t_arr = np.array(times_ns, dtype=float)
    use_frame_axis = float(np.ptp(t_arr)) < 1e-6 if len(t_arr) > 1 else True
    x_all = np.arange(n_total, dtype=float) if use_frame_axis else t_arr
    total_series = mat.sum(axis=1).astype(float)
    if summary_csv and os.path.isfile(summary_csv):
        with open(summary_csv, encoding='utf-8') as fh:
            smap = {int(r['frame_idx']): float(r['n_specific']) for r in csv.DictReader(fh)}
        total_series = np.array([smap.get(fi, total_series[i]) for i, fi in enumerate(frame_idxs)], dtype=float)

    theme = load_color_scheme(color_scheme)
    rgb_frames = []
    with plt.rc_context(theme_rc(theme)):
        fig = plt.figure(figsize=(7.6, 8.2), dpi=dpi, facecolor=theme['paper'])
        gs = fig.add_gridspec(2, 1, height_ratios=[4.4, 1.0], hspace=0.14,
                              left=0.05, right=0.95, top=0.92, bottom=0.08)
        ax_c = fig.add_subplot(gs[0])
        ax_t = fig.add_subplot(gs[1])

        for pos in sample_pos:
            ax_c.clear()
            ax_t.clear()
            ax_c.set_facecolor(theme['paper'])
            ax_t.set_facecolor(theme['panel'])
            bits = mat[pos]
            mask = [bool(bits[ci]) if ci is not None else False for ci in link_cols]
            _render_chord_ax(ax_c, nodes, filtered, chain_spans, theme, active_link_mask=mask)

            ax_t.plot(x_all, total_series, color=theme['chains'][0], lw=1.2)
            cx = float(x_all[pos])
            ax_t.axvline(cx, color='#FB7185' if theme['is_dark'] else '#E64B35', lw=1.4)
            ax_t.scatter([cx], [total_series[pos]], color='#FB7185' if theme['is_dark'] else '#E64B35', s=22, zorder=5)
            ax_t.set_xlabel('Frame' if use_frame_axis else 'Simulation Time (ns)', fontsize=6.5)
            ax_t.set_ylabel('Contacts', fontsize=6.5)
            ax_t.grid(color=theme['grid'], lw=0.4)

            tstr = f"frame {frame_idxs[pos]}" if use_frame_axis else f"t = {times_ns[pos]:.2f} ns (frame {frame_idxs[pos]})"
            hdr = title or "PandaPPI Animated MD Circos Chord"
            fig.suptitle(f"{hdr}  ·  {tstr}  ·  {sum(mask)} active ribbons",
                         fontsize=8.5, fontweight='bold', color=theme['ink'], y=0.97)
            rgb_frames.append(_render_frame_rgb(fig))
        plt.close(fig)

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    if ext == '.gif':
        from PIL import Image
        pils = [Image.fromarray(a).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for a in rgb_frames]
        pils[0].save(output_file, save_all=True, append_images=pils[1:],
                     duration=max(20, int(round(1000.0 / max(fps, 1)))), loop=0, optimize=True)
    else:
        h, w, _ = rgb_frames[0].shape
        cmd = [
            'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', f'{w}x{h}', '-pix_fmt', 'rgb24', '-r', str(max(fps, 1)), '-i', '-',
            '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', output_file,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        for arr in rgb_frames:
            proc.stdin.write(arr.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode('utf-8', errors='replace')
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err}")

    logger.info("Animated chord movie saved to: %s (%d frames)", output_file, len(rgb_frames))
    return output_file
