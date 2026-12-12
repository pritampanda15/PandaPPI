"""
Portable interactive and publication exporters for PandaPPI:
  - ``network``: Zero-CDN offline draggable force-directed 2D interface network HTML
  - ``tikz``:    Editable LaTeX/TikZ source (``.tex``) with named NPG colours
  - ``vega``:    Vega-Lite v5 specification JSON (``.vl.json``)
  - ``plotly``:  Plotly JSON + self-contained HTML viewer (``.plotly.json`` & ``.plotly.html``)
"""
import html as _html
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .colorschemes import load_color_scheme, type_style
from .interaction_map import RESIDUE_CLASS, _resnum, _short


def _filter_specific(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    spec = df[df['Interaction_Type'] != 'Van der Waals']
    return spec if not spec.empty else df


def export_interactive_network_html(
    df: pd.DataFrame,
    output_file: str,
    title: Optional[str] = None,
    color_scheme: Optional[Any] = None,
    max_nodes: int = 80,
) -> str:
    """
    Write a zero-CDN offline interactive force-directed 2D interface network HTML
    with drag-and-drop nodes, chain & interaction-type filters, hover tooltips,
    and one-click SVG download.
    """
    theme = load_color_scheme(color_scheme)
    work = _filter_specific(df)
    heading = title or 'PandaPPI Interactive Interface Network'

    # Build node & edge payload
    node_counts: Dict[str, int] = {}
    for _, row in work.iterrows():
        n1 = f"{row['Chain1']}:{row['Residue1']}"
        n2 = f"{row['Chain2']}:{row['Residue2']}"
        node_counts[n1] = node_counts.get(n1, 0) + 1
        node_counts[n2] = node_counts.get(n2, 0) + 1

    kept_nodes = set(sorted(node_counts, key=lambda k: -node_counts[k])[:max_nodes])
    chains = sorted({n.split(':', 1)[0] for n in kept_nodes})
    chain_col_map = {c: theme['chains'][i % len(theme['chains'])] for i, c in enumerate(chains)}

    nodes = []
    node_idx = {}
    for i, nid in enumerate(sorted(kept_nodes, key=lambda s: (s.split(':')[0], _resnum(s.split(':')[1])))):
        ch, res = nid.split(':', 1)
        node_idx[nid] = i
        rclass = RESIDUE_CLASS.get(res.split()[0], 'Other')
        nodes.append({
            'id': nid,
            'label': f"{ch}:{_short(res)}",
            'chain': ch,
            'rclass': rclass,
            'deg': node_counts[nid],
            'color': chain_col_map[ch],
        })

    edge_map: Dict[tuple, Dict[str, Any]] = {}
    types_present = []
    for _, row in work.iterrows():
        n1 = f"{row['Chain1']}:{row['Residue1']}"
        n2 = f"{row['Chain2']}:{row['Residue2']}"
        if n1 not in node_idx or n2 not in node_idx or n1 == n2:
            continue
        it = str(row['Interaction_Type'])
        if it not in types_present:
            types_present.append(it)
        key = (min(node_idx[n1], node_idx[n2]), max(node_idx[n1], node_idx[n2]), it)
        d = float(row['Distance_Å']) if pd.notna(row['Distance_Å']) else 0.0
        if key not in edge_map:
            col, ls, _ = type_style(it, theme)
            edge_map[key] = {
                'source': key[0], 'target': key[1], 'type': it,
                'color': col, 'dash': '' if ls == '-' else ('5,3' if ls == '--' else '2,2'),
                'count': 1, 'min_dist': d,
                'atoms': f"{row['Atom1']}–{row['Atom2']}",
            }
        else:
            edge_map[key]['count'] += 1
            if d > 0 and (edge_map[key]['min_dist'] == 0 or d < edge_map[key]['min_dist']):
                edge_map[key]['min_dist'] = d

    payload = {
        'nodes': nodes,
        'edges': list(edge_map.values()),
        'types': [{'name': t, 'color': type_style(t, theme)[0]} for t in types_present],
        'chains': [{'name': c, 'color': chain_col_map[c]} for c in chains],
    }

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{_html.escape(heading)}</title>
<style>
body{{margin:0;font-family:Arial,Helvetica,sans-serif;background:{theme['paper']};color:{theme['ink']};overflow:hidden;}}
.bar{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:10px 14px;border-bottom:1px solid {theme['grid']};background:{theme['panel']};font-size:12px;}}
.bar strong{{font-size:14px;margin-right:8px;}}
.chip{{display:inline-flex;align-items:center;gap:5px;padding:3px 8px;border-radius:12px;border:1px solid {theme['grid']};cursor:pointer;user-select:none;font-size:11px;}}
.chip.off{{opacity:0.35;}}
.dot{{width:8px;height:8px;border-radius:50%;display:inline-block;}}
button{{padding:4px 10px;border-radius:6px;border:1px solid {theme['grid']};background:{theme['paper']};color:{theme['ink']};cursor:pointer;font-size:11px;}}
#stage{{width:100vw;height:calc(100vh - 52px);display:block;}}
#tip{{position:fixed;pointer-events:none;background:{theme['panel']};color:{theme['ink']};border:1px solid {theme['grid']};padding:6px 9px;border-radius:6px;font-size:11px;display:none;box-shadow:0 4px 14px rgba(0,0,0,0.18);}}
</style></head><body>
<div class="bar">
  <strong>{_html.escape(heading)}</strong>
  <div id="filters" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
  <button onclick="downloadSVG()">Download SVG</button>
  <button onclick="resetLayout()">Reset Layout</button>
</div>
<svg id="stage"></svg>
<div id="tip"></div>
<script>
const DATA = {json.dumps(payload)};
const svg = document.getElementById('stage');
const tip = document.getElementById('tip');
const NS = 'http://www.w3.org/2000/svg';
let activeTypes = new Set(DATA.types.map(t => t.name));
let W = window.innerWidth, H = window.innerHeight - 52;
svg.setAttribute('viewBox', `0 0 ${{W}} ${{H}}`);

function initPos(){{
  const byChain = {{}};
  DATA.nodes.forEach(n => (byChain[n.chain] = byChain[n.chain] || []).push(n));
  const ckeys = Object.keys(byChain);
  ckeys.forEach((ck, ci) => {{
    const arr = byChain[ck];
    const x = W * (0.2 + 0.6 * (ckeys.length > 1 ? ci / (ckeys.length - 1) : 0.5));
    arr.forEach((n, idx) => {{
      n.x = x + (Math.random() - 0.5) * 40;
      n.y = H * (0.12 + 0.76 * (arr.length > 1 ? idx / (arr.length - 1) : 0.5));
      n.vx = 0; n.vy = 0;
    }});
  }});
}}
initPos();

// Build filter chips
const fdiv = document.getElementById('filters');
DATA.types.forEach(t => {{
  const el = document.createElement('span');
  el.className = 'chip';
  el.innerHTML = `<span class="dot" style="background:${{t.color}}"></span>${{t.name}}`;
  el.onclick = () => {{
    if (activeTypes.has(t.name)) {{ activeTypes.delete(t.name); el.classList.add('off'); }}
    else {{ activeTypes.add(t.name); el.classList.remove('off'); }}
    render();
  }};
  fdiv.appendChild(el);
}});

// Lightweight force relaxation (120 steps)
function relax(steps=120){{
  const N = DATA.nodes.length;
  for(let s=0; s<steps; s++){{
    for(let i=0;i<N;i++) for(let j=i+1;j<N;j++){{
      const a=DATA.nodes[i], b=DATA.nodes[j];
      let dx=b.x-a.x, dy=b.y-a.y, d2=dx*dx+dy*dy+1;
      let f = 1400 / d2;
      a.vx -= f*dx; a.vy -= f*dy; b.vx += f*dx; b.vy += f*dy;
    }}
    DATA.edges.forEach(e => {{
      const a=DATA.nodes[e.source], b=DATA.nodes[e.target];
      let dx=b.x-a.x, dy=b.y-a.y, d=Math.sqrt(dx*dx+dy*dy)+0.1;
      let f = (d - 115) * 0.012;
      a.vx += f*dx/d; a.vy += f*dy/d; b.vx -= f*dx/d; b.vy -= f*dy/d;
    }});
    DATA.nodes.forEach(n => {{
      n.vx = (n.vx + (W/2 - n.x)*0.002) * 0.75;
      n.vy = (n.vy + (H/2 - n.y)*0.002) * 0.75;
      n.x = Math.max(48, Math.min(W-48, n.x + n.vx));
      n.y = Math.max(36, Math.min(H-36, n.y + n.vy));
    }});
  }}
}}
relax(120);

let dragNode = null;
svg.addEventListener('pointermove', ev => {{
  if(!dragNode) return;
  const rect = svg.getBoundingClientRect();
  dragNode.x = ev.clientX - rect.left;
  dragNode.y = ev.clientY - rect.top;
  render();
}});
window.addEventListener('pointerup', () => dragNode = null);

function render(){{
  svg.innerHTML = '';
  const gE = document.createElementNS(NS, 'g');
  const gN = document.createElementNS(NS, 'g');
  svg.appendChild(gE); svg.appendChild(gN);

  DATA.edges.forEach(e => {{
    if(!activeTypes.has(e.type)) return;
    const a=DATA.nodes[e.source], b=DATA.nodes[e.target];
    const line = document.createElementNS(NS, 'line');
    line.setAttribute('x1', a.x); line.setAttribute('y1', a.y);
    line.setAttribute('x2', b.x); line.setAttribute('y2', b.y);
    line.setAttribute('stroke', e.color);
    line.setAttribute('stroke-width', Math.min(4, 1.2 + 0.5*e.count));
    if(e.dash) line.setAttribute('stroke-dasharray', e.dash);
    line.setAttribute('opacity', '0.82');
    line.onmouseenter = ev => {{
      tip.style.display='block'; tip.style.left=(ev.clientX+12)+'px'; tip.style.top=(ev.clientY+12)+'px';
      tip.innerHTML = `<strong>${{e.type}}</strong><br>${{a.label}} &harr; ${{b.label}}<br>Atoms: ${{e.atoms}} &middot; ${{e.min_dist.toFixed(2)}} &Aring; (${{e.count}}&times;)`;
    }};
    line.onmouseleave = () => tip.style.display='none';
    gE.appendChild(line);
  }});

  DATA.nodes.forEach(n => {{
    const g = document.createElementNS(NS, 'g');
    g.style.cursor = 'grab';
    const r = Math.min(20, 9 + Math.sqrt(n.deg) * 2.5);
    const c = document.createElementNS(NS, 'circle');
    c.setAttribute('cx', n.x); c.setAttribute('cy', n.y); c.setAttribute('r', r);
    c.setAttribute('fill', n.color); c.setAttribute('stroke', '{theme["paper"]}'); c.setAttribute('stroke-width', '1.8');
    const txt = document.createElementNS(NS, 'text');
    txt.setAttribute('x', n.x); txt.setAttribute('y', n.y - r - 4);
    txt.setAttribute('text-anchor', 'middle'); txt.setAttribute('font-size', '10');
    txt.setAttribute('font-weight', '700'); txt.setAttribute('fill', '{theme["ink"]}');
    txt.textContent = n.label;
    g.appendChild(c); g.appendChild(txt);
    g.onpointerdown = () => dragNode = n;
    g.onmouseenter = ev => {{
      tip.style.display='block'; tip.style.left=(ev.clientX+12)+'px'; tip.style.top=(ev.clientY+12)+'px';
      tip.innerHTML = `<strong>${{n.label}}</strong> (${{n.rclass}})<br>Contacts: ${{n.deg}}`;
    }};
    g.onmouseleave = () => tip.style.display='none';
    gN.appendChild(g);
  }});
}}
render();

function resetLayout(){{ initPos(); relax(120); render(); }}
function downloadSVG(){{
  const blob = new Blob([svg.outerHTML], {{type:'image/svg+xml'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'pandappi_network.svg'; a.click();
}}
</script></body></html>"""

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as fh:
        fh.write(doc)
    return output_file


def export_tikz(
    df: pd.DataFrame,
    chain_a: str,
    chain_b: str,
    output_file: str,
    color_scheme: Optional[Any] = None,
    max_residues: int = 16,
) -> str:
    """Export an editable standalone LaTeX/TikZ bipartite interface diagram (``.tex``)."""
    theme = load_color_scheme(color_scheme)
    work = _filter_specific(df)
    m1 = (work['Chain1'] == chain_a) & (work['Chain2'] == chain_b)
    m2 = (work['Chain1'] == chain_b) & (work['Chain2'] == chain_a)
    sub = work[m1 | m2].copy()
    if not sub.empty:
        swap = sub['Chain1'] == chain_b
        for c1, c2 in (('Chain1', 'Chain2'), ('Residue1', 'Residue2'), ('Atom1', 'Atom2')):
            a = sub.loc[swap, c1].copy()
            sub.loc[swap, c1] = sub.loc[swap, c2]
            sub.loc[swap, c2] = a

    res_a = sorted(sub['Residue1'].value_counts().head(max_residues).index.tolist(), key=_resnum) if not sub.empty else []
    res_b = sorted(sub['Residue2'].value_counts().head(max_residues).index.tolist(), key=_resnum) if not sub.empty else []

    def _hex_to_rgb(hx: str) -> str:
        hx = hx.lstrip('#')
        return f"{int(hx[0:2], 16)},{int(hx[2:4], 16)},{int(hx[4:6], 16)}"

    color_defs = [
        f"\\definecolor{{ppChainA}}{{RGB}}{{{_hex_to_rgb(theme['chains'][0])}}}",
        f"\\definecolor{{ppChainB}}{{RGB}}{{{_hex_to_rgb(theme['chains'][1])}}}",
        f"\\definecolor{{ppInk}}{{RGB}}{{{_hex_to_rgb(theme['ink'])}}}",
    ]
    type_names = sorted(sub['Interaction_Type'].unique()) if not sub.empty else []
    t_alias = {}
    for idx, t in enumerate(type_names):
        col, ls, _ = type_style(t, theme)
        cname = f"ppType{idx}"
        t_alias[t] = (cname, 'dashed' if ls == '--' else ('dotted' if ls == ':' else 'solid'))
        color_defs.append(f"\\definecolor{{{cname}}}{{RGB}}{{{_hex_to_rgb(col)}}}")

    lines = [
        "% Generated by PandaPPI — editable LaTeX/TikZ interface diagram",
        "\\documentclass[tikz,border=6pt]{standalone}",
        "\\usepackage{tikz}",
        "\\usepackage[T1]{fontenc}",
        "\\usepackage{helvet}",
        "\\renewcommand{\\familydefault}{\\sfdefault}",
        *color_defs,
        "\\begin{document}",
        "\\begin{tikzpicture}[",
        "  resA/.style={rectangle,rounded corners=2pt,draw=ppChainA,fill=ppChainA!12,minimum width=1.8cm,minimum height=0.45cm,font=\\scriptsize\\bfseries,text=ppInk},",
        "  resB/.style={rectangle,rounded corners=2pt,draw=ppChainB,fill=ppChainB!12,minimum width=1.8cm,minimum height=0.45cm,font=\\scriptsize\\bfseries,text=ppInk},",
        "]",
        f"  \\node[font=\\footnotesize\\bfseries,text=ppChainA] at (0,0.8) {{Chain {chain_a}}};",
        f"  \\node[font=\\footnotesize\\bfseries,text=ppChainB] at (5.6,0.8) {{Chain {chain_b}}};",
    ]

    for i, r in enumerate(res_a):
        lines.append(f"  \\node[resA] (A{i}) at (0,{-i * 0.65:.2f}) {{{_short(r)}}};")
    for j, r in enumerate(res_b):
        lines.append(f"  \\node[resB] (B{j}) at (5.6,{-j * 0.65:.2f}) {{{_short(r)}}};")

    a_idx = {r: i for i, r in enumerate(res_a)}
    b_idx = {r: j for j, r in enumerate(res_b)}
    seen = set()
    for _, row in sub.iterrows():
        r1, r2, it = row['Residue1'], row['Residue2'], row['Interaction_Type']
        if r1 in a_idx and r2 in b_idx and (r1, r2, it) not in seen:
            seen.add((r1, r2, it))
            cname, style = t_alias[it]
            lines.append(f"  \\draw[draw={cname},{style},line width=0.9pt] (A{a_idx[r1]}.east) -- (B{b_idx[r2]}.west);")

    lines.extend(["\\end{tikzpicture}", "\\end{document}", ""])
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
    return output_file


def export_vega_lite(
    df: pd.DataFrame,
    output_file: str,
    title: str = 'PandaPPI Interface Contacts',
    color_scheme: Optional[Any] = None,
) -> str:
    """Export a Vega-Lite v5 JSON specification (``.vl.json``) of the interface contact matrix."""
    theme = load_color_scheme(color_scheme)
    work = _filter_specific(df)
    values = []
    for _, row in work.iterrows():
        values.append({
            'interaction_type': str(row['Interaction_Type']),
            'chain1': str(row['Chain1']),
            'residue1': f"{row['Chain1']}:{_short(str(row['Residue1']))}",
            'atom1': str(row['Atom1']),
            'chain2': str(row['Chain2']),
            'residue2': f"{row['Chain2']}:{_short(str(row['Residue2']))}",
            'atom2': str(row['Atom2']),
            'distance_A': round(float(row['Distance_Å']), 3) if pd.notna(row['Distance_Å']) else None,
        })

    types = sorted({v['interaction_type'] for v in values})
    spec = {
        '$schema': 'https://vega.github.io/schema/vega-lite/v5.json',
        'description': 'PandaPPI macromolecular interface contacts specification',
        'title': title,
        'background': theme['paper'],
        'width': 560,
        'height': 420,
        'data': {'values': values},
        'mark': {'type': 'circle', 'opacity': 0.85, 'stroke': theme['paper'], 'strokeWidth': 0.6},
        'encoding': {
            'x': {'field': 'residue1', 'type': 'nominal', 'title': 'Partner 1 Residue'},
            'y': {'field': 'residue2', 'type': 'nominal', 'title': 'Partner 2 Residue'},
            'color': {
                'field': 'interaction_type', 'type': 'nominal', 'title': 'Interaction Type',
                'scale': {'domain': types, 'range': [type_style(t, theme)[0] for t in types]},
            },
            'size': {'field': 'distance_A', 'type': 'quantitative', 'title': 'Distance (Å)', 'scale': {'reverse': True}},
            'tooltip': [
                {'field': 'interaction_type', 'type': 'nominal'},
                {'field': 'residue1', 'type': 'nominal'},
                {'field': 'atom1', 'type': 'nominal'},
                {'field': 'residue2', 'type': 'nominal'},
                {'field': 'atom2', 'type': 'nominal'},
                {'field': 'distance_A', 'type': 'quantitative'},
            ],
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as fh:
        json.dump(spec, fh, indent=2)
    return output_file


def export_plotly(
    df: pd.DataFrame,
    output_file: str,
    title: str = 'PandaPPI Interface Contacts',
    color_scheme: Optional[Any] = None,
) -> Dict[str, str]:
    """
    Export a Plotly figure JSON spec (``output_file``) and an HTML viewer companion
    (``<stem>.html``) without requiring the ``plotly`` Python package.
    """
    theme = load_color_scheme(color_scheme)
    work = _filter_specific(df)
    traces = []
    for itype, grp in work.groupby('Interaction_Type'):
        col, _, _ = type_style(str(itype), theme)
        dists = grp['Distance_Å'].fillna(4.0).astype(float).tolist()
        traces.append({
            'type': 'scatter',
            'mode': 'markers',
            'name': str(itype),
            'x': [f"{r.Chain1}:{_short(str(r.Residue1))}" for r in grp.itertuples()],
            'y': [f"{r.Chain2}:{_short(str(r.Residue2))}" for r in grp.itertuples()],
            'text': [
                f"{itype}<br>{r.Chain1}:{r.Residue1} ({r.Atom1}) ↔ {r.Chain2}:{r.Residue2} ({r.Atom2})<br>{r.Distance_Å:.2f} Å"
                if pd.notna(r.Distance_Å) else f"{itype}"
                for r in grp.itertuples()
            ],
            'hoverinfo': 'text',
            'marker': {
                'color': col,
                'size': [max(7.0, 16.0 - 2.0 * d) for d in dists],
                'line': {'width': 0.8, 'color': theme['paper']},
            },
        })

    figure = {
        'data': traces,
        'layout': {
            'title': {'text': title, 'font': {'family': 'Arial', 'size': 15, 'color': theme['ink']}},
            'paper_bgcolor': theme['paper'],
            'plot_bgcolor': theme['panel'],
            'font': {'family': 'Arial', 'color': theme['ink']},
            'xaxis': {'title': 'Partner 1 Residue', 'gridcolor': theme['grid']},
            'yaxis': {'title': 'Partner 2 Residue', 'gridcolor': theme['grid']},
            'hovermode': 'closest',
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as fh:
        json.dump(figure, fh, indent=2)

    html_file = os.path.splitext(output_file)[0] + '.html'
    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{_html.escape(title)}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>body{{margin:0;padding:16px;background:{theme['paper']};color:{theme['ink']};font-family:Arial,sans-serif;}}#chart{{width:100%;height:88vh;}}</style>
</head><body><div id="chart"></div>
<script>
const FIG = {json.dumps(figure)};
if (window.Plotly) {{ Plotly.newPlot('chart', FIG.data, FIG.layout, {{responsive: true}}); }}
else {{ document.getElementById('chart').innerText = 'Plotly JSON loaded (offline preview requires Plotly.js).'; }}
</script></body></html>"""
    with open(html_file, 'w', encoding='utf-8') as fh:
        fh.write(html_doc)

    return {'json': output_file, 'html': html_file}
