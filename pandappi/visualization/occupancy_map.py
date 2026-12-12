"""
Dynamic 2D Interface Occupancy Map for MD trajectories and multi-model ensembles.

Summarizes an entire trajectory (hundreds to tens of thousands of frames) for a
chain-pair interface in a single Nature-style 2D figure:

* Protein–protein & antibody–antigen interfaces use a clean two-column layout
  ordered to minimize line crossings.
* Protein–peptide and DNA/RNA–protein interfaces automatically switch to a
  radial layout with the peptide or nucleic-acid strand along the centre and
  the partner chain's residues arranged around it.
* Every persistent contacting residue displays its name and trajectory
  occupancy (%), with a heavier border for hotspot residues (>= 70% occupancy).
* Contact curves scale in line width and opacity with contact persistence (%)
  and carry rounded pill badges with the interaction badge and occupancy %
  (e.g. ``H 96%``, ``I 82%``, ``+π 71%``, ``W 44%``).
* Writes both 300 dpi PNG and editable vector PDF (or SVG when requested).
"""
import csv
import logging
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .colorschemes import load_color_scheme, theme_rc, type_style
from .interaction_map import (
    CLASS_COLOR,
    INK,
    NATURE_RC,
    PEPTIDE_MAX,
    RESIDUE_CLASS,
    TYPE_STYLE,
    WIDTH,
    _resnum,
    _short,
)

logger = logging.getLogger("pandappi")

# Map Rust engine snake_case interaction names -> PandaPPI canonical display labels
RUST_TO_LABEL = {
    "hydrogen_bonds": "Hydrogen bond",
    "salt_bridges": "Salt bridge / ionic",
    "ionic_interactions": "Salt bridge / ionic",
    "hydrophobic": "Hydrophobic",
    "hydrophobic_interactions": "Hydrophobic",
    "pi_stacking": "Pi-pi stacking",
    "cation_pi": "Cation-pi",
    "pi_cation": "Cation-pi",
    "ch_pi": "CH-pi",
    "disulfide": "Disulfide",
    "disulfide_bridges": "Disulfide",
    "sulfur_aromatic": "Sulfur-aromatic",
    "water_mediated": "Water-mediated",
    "metal_coordination": "Metal coordination",
    "halogen_bonds": "Halogen bond",
    "amide_aromatic": "Amide-aromatic",
    "amide_amide": "Amide-amide",
    "van_der_waals": "Van der Waals",
}


def load_contact_occupancy(contact_occupancy_csv: str) -> List[Dict]:
    """Read rows from ``contact_occupancy.csv`` produced by ``pandappi-engine``."""
    rows = []
    with open(contact_occupancy_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw_type = (row.get("interaction_type") or "").strip()
            rows.append({
                "chain_pair": (row.get("chain_pair") or "").strip(),
                "chain1": (row.get("chain1") or "").strip(),
                "residue1": (row.get("residue1") or "").strip(),
                "resnum1": int(row["resnum1"]),
                "label1": (row.get("label1") or "").strip(),
                "atom1": (row.get("atom1") or "").strip(),
                "chain2": (row.get("chain2") or "").strip(),
                "residue2": (row.get("residue2") or "").strip(),
                "resnum2": int(row["resnum2"]),
                "label2": (row.get("label2") or "").strip(),
                "atom2": (row.get("atom2") or "").strip(),
                "interaction_type": raw_type,
                "display_type": RUST_TO_LABEL.get(raw_type, raw_type),
                "n_frames": int(row.get("n_frames", 0)),
                "occupancy_pct": float(row.get("occupancy_pct", 0.0)),
                "res1_occupancy_pct": float(row.get("res1_occupancy_pct", 0.0)),
                "res2_occupancy_pct": float(row.get("res2_occupancy_pct", 0.0)),
                "mean_dist_A": float(row.get("mean_dist_A", 0.0)),
            })
    return rows


def _style_for(display_type: str) -> Tuple[str, str, str]:
    return TYPE_STYLE.get(display_type, (INK, "-", "?"))


def _res_key(resname: str, resnum: int) -> str:
    return f"{resname} {resnum}"


def _select_pair_contacts(
    rows: List[Dict],
    chain_a: str,
    chain_b: str,
    min_occupancy: float = 10.0,
    max_residues: int = 16,
) -> Tuple[List[Dict], Dict[str, float], Dict[str, float], bool]:
    """Filter contact rows for pair (chain_a, chain_b) with adaptive fallback."""
    pair_rows = []
    for r in rows:
        if r["interaction_type"] == "van_der_waals":
            continue
        if r["chain1"] == chain_a and r["chain2"] == chain_b:
            pair_rows.append({
                "left": _res_key(r["residue1"], r["resnum1"]),
                "right": _res_key(r["residue2"], r["resnum2"]),
                "left_occ": r["res1_occupancy_pct"],
                "right_occ": r["res2_occupancy_pct"],
                "type": r["display_type"],
                "raw_type": r["interaction_type"],
                "occ": r["occupancy_pct"],
                "dist": r["mean_dist_A"],
                "label1": r["label1"],
                "label2": r["label2"],
            })
        elif r["chain1"] == chain_b and r["chain2"] == chain_a:
            pair_rows.append({
                "left": _res_key(r["residue2"], r["resnum2"]),
                "right": _res_key(r["residue1"], r["resnum1"]),
                "left_occ": r["res2_occupancy_pct"],
                "right_occ": r["res1_occupancy_pct"],
                "type": r["display_type"],
                "raw_type": r["interaction_type"],
                "occ": r["occupancy_pct"],
                "dist": r["mean_dist_A"],
                "label1": r["label2"],
                "label2": r["label1"],
            })

    if not pair_rows:
        return [], {}, {}, False

    fallback = False
    kept = [r for r in pair_rows if r["occ"] >= min_occupancy]
    if not kept:
        kept = sorted(pair_rows, key=lambda r: r["occ"], reverse=True)[:12]
        fallback = True

    # Keep the most persistent residues on each side so the diagram stays crisp
    left_score = defaultdict(float)
    right_score = defaultdict(float)
    left_occ = {}
    right_occ = {}
    for r in kept:
        left_score[r["left"]] += r["occ"]
        right_score[r["right"]] += r["occ"]
        left_occ[r["left"]] = max(left_occ.get(r["left"], 0.0), r["left_occ"])
        right_occ[r["right"]] = max(right_occ.get(r["right"], 0.0), r["right_occ"])

    top_left = set(sorted(left_score, key=left_score.get, reverse=True)[:max_residues])
    top_right = set(sorted(right_score, key=right_score.get, reverse=True)[:max_residues])
    kept = [r for r in kept if r["left"] in top_left and r["right"] in top_right]
    return kept, left_occ, right_occ, fallback


def _draw_node(ax, x: float, y: float, res: str, occ_pct: float, ha: str = "center", theme: Optional[Dict] = None):
    t = load_color_scheme(theme)
    resname = res.split()[0]
    fc = t["class_fills"].get(RESIDUE_CLASS.get(resname, "Other"), t["panel"])
    hotspot = occ_pct >= 70.0
    text = f"{_short(res)}\n{occ_pct:.0f}%"
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=5.6,
        fontweight="bold",
        color=t["ink"],
        linespacing=1.15,
        zorder=4,
        bbox=dict(
            boxstyle="round,pad=0.28",
            fc=fc,
            ec=t["edge"],
            lw=1.25 if hotspot else 0.45,
        ),
    )


def _draw_occ_badge(ax, x: float, y: float, badge: str, occ_pct: float, color: str, theme: Optional[Dict] = None):
    t = load_color_scheme(theme)
    ax.text(
        x,
        y,
        f"{badge} {occ_pct:.0f}%",
        fontsize=4.7,
        fontweight="bold",
        color=color,
        ha="center",
        va="center",
        zorder=3,
        bbox=dict(
            boxstyle="round,pad=0.16",
            fc=t["panel"],
            ec=color,
            lw=0.55,
            alpha=0.95,
        ),
    )


def compute_interface_layout(
    contacts: List[Dict],
    chain_a: str,
    chain_b: str,
    short_chains: Optional[set] = None,
) -> Dict:
    """
    Compute deterministic 2D coordinates for all residues of an interface.
    Shared by both ``draw_interface_occupancy_map`` and ``create_interface_movie``
    so animated movies keep residue seats rock-steady across frames.
    """
    short = short_chains or set()
    use_radial = (chain_a != chain_b) and ((chain_a in short) ^ (chain_b in short))

    if use_radial:
        centre_chain = chain_a if chain_a in short else chain_b
        partner_chain = chain_b if centre_chain == chain_a else chain_a
        c_key = "left" if centre_chain == chain_a else "right"
        p_key = "right" if centre_chain == chain_a else "left"

        centre_res = sorted({r[c_key] for r in contacts}, key=_resnum)
        cpos = {r: i for i, r in enumerate(centre_res)}
        partners = sorted(
            {r[p_key] for r in contacts},
            key=lambda p: (
                float(np.mean([cpos[r[c_key]] for r in contacts if r[p_key] == p])),
                _resnum(p),
            ),
        )
        n = max(len(centre_res), 1)
        xs = np.linspace(-(n - 1) / 2.0, (n - 1) / 2.0, len(centre_res))
        centre_xy = {r: (float(x), 0.0) for r, x in zip(centre_res, xs)}

        # Split partner residues into top & bottom arcs
        top, bot = [], []
        for idx, p in enumerate(partners):
            (top if idx % 2 == 0 else bot).append(p)
        span = max(n * 0.55, 2.2)
        partner_xy = {}
        for sign, row in ((1.0, top), (-1.0, bot)):
            if not row:
                continue
            pxs = np.linspace(-span, span, len(row)) if len(row) > 1 else [0.0]
            for p, px in zip(row, pxs):
                partner_xy[p] = (float(px), sign * 1.45)

        left_xy = centre_xy if centre_chain == chain_a else partner_xy
        right_xy = partner_xy if centre_chain == chain_a else centre_xy
        return {
            "mode": "radial",
            "centre_chain": centre_chain,
            "partner_chain": partner_chain,
            "centre_order": centre_res,
            "left_xy": left_xy,
            "right_xy": right_xy,
            "xlim": (-max(span, (n - 1) / 2.0) - 1.15, max(span, (n - 1) / 2.0) + 1.15),
            "ylim": (-2.15, 2.25),
        }

    # Two-column layout
    left = sorted({r["left"] for r in contacts}, key=_resnum)
    lpos = {r: i for i, r in enumerate(left)}
    right = sorted(
        {r["right"] for r in contacts},
        key=lambda r: (
            float(np.mean([lpos[c["left"]] for c in contacts if c["right"] == r])),
            _resnum(r),
        ),
    )
    n = max(len(left), len(right), 1)
    if len(left) == 1:
        ly = {left[0]: (n - 1) / 2.0}
    else:
        ly = {r: float(n - 1 - i * (n - 1) / (len(left) - 1)) for i, r in enumerate(left)}
    if len(right) == 1:
        ry = {right[0]: (n - 1) / 2.0}
    else:
        ry = {r: float(n - 1 - i * (n - 1) / (len(right) - 1)) for i, r in enumerate(right)}

    left_xy = {r: (0.0, y) for r, y in ly.items()}
    right_xy = {r: (1.0, y) for r, y in ry.items()}
    return {
        "mode": "columns",
        "left_xy": left_xy,
        "right_xy": right_xy,
        "n_rows": n,
        "xlim": (-0.42, 1.42),
        "ylim": (-0.85, n + 0.65),
    }


def draw_interface_occupancy_map(
    contact_occupancy_csv: str,
    chain_a: str,
    chain_b: str,
    output_file: str,
    min_occupancy: float = 10.0,
    max_residues: int = 16,
    short_chains: Optional[set] = None,
    chain_types: Optional[Dict[str, str]] = None,
    n_frames: Optional[int] = None,
    time_span_ns: Optional[float] = None,
    title: Optional[str] = None,
    dpi: int = 300,
    color_scheme=None,
) -> Optional[str]:
    """
    Draw a Dynamic 2D Interface Occupancy Map for chain pair ``chain_a``–``chain_b``.
    Saves PNG (plus editable PDF alongside it) or SVG if ``output_file`` ends in ``.svg``.
    """
    t = load_color_scheme(color_scheme)
    rows = load_contact_occupancy(contact_occupancy_csv)
    contacts, left_occ, right_occ, fallback = _select_pair_contacts(
        rows, chain_a, chain_b, min_occupancy=min_occupancy, max_residues=max_residues
    )
    if not contacts:
        return None

    ct = chain_types or {}
    inferred_short = set(short_chains or ())
    for cid, ctype in ct.items():
        if ctype in ("peptide", "dna", "rna"):
            inferred_short.add(cid)

    layout = compute_interface_layout(contacts, chain_a, chain_b, short_chains=inferred_short)
    mode = layout["mode"]

    if mode == "radial":
        fig_h = 4.6
    else:
        n_rows = layout["n_rows"]
        fig_h = max(3.6, min(8.2, n_rows * 0.44 + 1.5))

    with plt.rc_context(theme_rc(t)):
        fig, ax = plt.subplots(figsize=(WIDTH, fig_h), facecolor=t["paper"])
        ax.set_facecolor(t["panel"])

        # Group contacts by (left, right) to fan out multi-type bonds neatly
        grouped = defaultdict(list)
        for c in contacts:
            grouped[(c["left"], c["right"])].append(c)

        rank = list(TYPE_STYLE)
        s = np.linspace(0.0, 1.0, 60)
        used_types = []

        if mode == "radial":
            centre_order = layout["centre_order"]
            c_xy = layout["left_xy"] if layout["centre_chain"] == chain_a else layout["right_xy"]
            if len(centre_order) > 1:
                bxs = [c_xy[r][0] for r in centre_order]
                ax.plot(bxs, [0.0] * len(bxs), color="#CFCFCF", lw=2.4, zorder=0)

        for idx, ((l_res, r_res), grp) in enumerate(grouped.items()):
            grp.sort(key=lambda c: (-c["occ"], rank.index(c["type"]) if c["type"] in rank else 99))
            x0, y0 = layout["left_xy"][l_res]
            x1, y1 = layout["right_xy"][r_res]
            dx, dy = x1 - x0, y1 - y0
            seg_len = max(float(np.hypot(dx, dy)), 1e-6)
            nx, ny = -dy / seg_len, dx / seg_len

            for k, c in enumerate(grp):
                occ = c["occ"]
                color, ls, badge = type_style(c["type"], t)
                if c["type"] not in used_types:
                    used_types.append(c["type"])

                # Scale line width & opacity smoothly by trajectory occupancy
                lw = 0.65 + 1.85 * (occ / 100.0)
                alpha = 0.35 + 0.63 * (occ / 100.0)

                bend_scale = 0.45 if mode == "columns" else 0.25
                bend = (k - (len(grp) - 1) / 2.0) * bend_scale
                cx = 0.5 * (x0 + x1) + nx * bend
                cy = 0.5 * (y0 + y1) + ny * bend

                xs = (1 - s) ** 2 * x0 + 2 * (1 - s) * s * cx + s ** 2 * x1
                ys = (1 - s) ** 2 * y0 + 2 * (1 - s) * s * cy + s ** 2 * y1
                ax.plot(xs, ys, color=color, ls=ls, lw=lw, alpha=alpha, zorder=1)

                j = int(len(s) * (0.28 + 0.44 * ((idx * 0.618 + k * 0.29) % 1.0)))
                _draw_occ_badge(ax, xs[j], ys[j], badge, occ, color, theme=t)

        # Draw residue boxes
        if mode == "columns":
            for r, (x, y) in layout["left_xy"].items():
                _draw_node(ax, x, y, r, left_occ.get(r, 0.0), ha="right", theme=t)
            for r, (x, y) in layout["right_xy"].items():
                _draw_node(ax, x, y, r, right_occ.get(r, 0.0), ha="left", theme=t)
            t_a = f" ({ct[chain_a]})" if chain_a in ct else ""
            t_b = f" ({ct[chain_b]})" if chain_b in ct else ""
            ax.text(0.0, layout["n_rows"] + 0.12, f"Chain {chain_a}{t_a}",
                    ha="right", va="bottom", fontsize=7, fontweight="bold", color=t["ink"])
            ax.text(1.0, layout["n_rows"] + 0.12, f"Chain {chain_b}{t_b}",
                    ha="left", va="bottom", fontsize=7, fontweight="bold", color=t["ink"])
        else:
            for r, (x, y) in layout["left_xy"].items():
                _draw_node(ax, x, y, r, left_occ.get(r, 0.0), ha="center", theme=t)
            for r, (x, y) in layout["right_xy"].items():
                _draw_node(ax, x, y, r, right_occ.get(r, 0.0), ha="center", theme=t)
            cc = layout["centre_chain"]
            pc = layout["partner_chain"]
            ct_c = ct.get(cc, "peptide/nucleic")
            ct_p = ct.get(pc, "partner")
            ax.text(
                0.0, 2.02,
                f"Chain {pc} ({ct_p}) surrounding Chain {cc} ({ct_c} backbone)",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=t["ink"],
            )

        ax.set_xlim(*layout["xlim"])
        ax.set_ylim(*layout["ylim"])
        ax.axis("off")

        # Title & subtitle
        sub_parts = [f"Chains {chain_a}–{chain_b}"]
        if n_frames is not None:
            sub_parts.append(f"{n_frames:,} frames")
        if time_span_ns is not None and time_span_ns > 1e-6:
            sub_parts.append(f"{time_span_ns:.1f} ns")
        if fallback:
            sub_parts.append(f"top contacts (none >= {min_occupancy:.0f}%)")
        else:
            sub_parts.append(f"occupancy >= {min_occupancy:.0f}%")
        header = title or f"Dynamic 2D Interface Occupancy Map  ·  {' · '.join(sub_parts)}"
        fig.suptitle(header, fontsize=8.0, fontweight="bold", y=0.98, color=t["ink"])

        # Compact legend for interaction types + residue classes
        handles = []
        for ut in used_types:
            col, ls, badge = type_style(ut, t)
            handles.append(Line2D([0], [0], color=col, ls=ls, lw=1.4, label=f"{badge}  {ut}"))
        handles.append(Patch(fc=t["panel"], ec=t["edge"], lw=1.25, label="Hotspot (>=70% occ.)"))
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.06),
            ncol=min(len(handles), 5),
            frameon=False,
            fontsize=5.3,
            handlelength=1.8,
            columnspacing=1.0,
        )

        fig.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.12)
        ext = os.path.splitext(output_file)[1].lower()
        fig.savefig(output_file, dpi=dpi, facecolor=t["paper"])
        if ext == ".png":
            fig.savefig(os.path.splitext(output_file)[0] + ".pdf", facecolor=t["paper"])
        plt.close(fig)

    logger.info("Interface occupancy map saved to: %s", output_file)
    return output_file
