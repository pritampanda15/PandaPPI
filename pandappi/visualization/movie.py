"""
Animated 2D MD Interface Contact Movie generator (.gif / .mp4) for PandaPPI.

Turns a GROMACS XTC trajectory (or multi-MODEL PDB ensemble) for any
protein-protein, protein-peptide, antibody-antigen, or DNA/RNA-protein
interface into a rock-steady 2D animation:

* Residue seats stay **locked** in place across every frame (computed once from
  trajectory occupancy so nothing jumps or flickers; uses radial layout for
  peptides & DNA/RNA strands and two-column layout for protein/antibody pairs).
* Active contacts light up frame-by-frame with interaction lines and pill
  badges as H-bonds, salt bridges, hydrophobic, π-stacking, cation-π, and
  water bridges form and break, while inactive residue seats softly dim.
* A synced live timeline sparkline underneath tracks interface contacts and
  hydrogen bonds with a moving playhead cursor and simulation timestamp.

Supports ``.gif`` with zero external binaries (via Pillow) and ``.mp4`` when
``ffmpeg`` is available on ``PATH``.
"""
import csv
import logging
import os
import shutil
import subprocess
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .colorschemes import load_color_scheme, type_style
from .interaction_map import (
    CLASS_COLOR,
    INK,
    NATURE_RC,
    RED,
    RESIDUE_CLASS,
    TEAL,
    NAVY,
    TYPE_STYLE,
    _short,
)
from .occupancy_map import (
    RUST_TO_LABEL,
    _select_pair_contacts,
    compute_interface_layout,
    load_contact_occupancy,
)

logger = logging.getLogger("pandappi")

_DARK_BG = "#0F1B2D"
_DARK_PANEL = "#152338"
_DARK_FG = "#F1F5F9"
_DARK_MUTED = "#94A3B8"
_DARK_GRID = "#22344D"
_DARK_SPINE = "#334155"

_DARK_TYPE_STYLE = {
    "Hydrogen bond": ("#2DD4BF", "-", "H"),
    "Salt bridge / ionic": ("#FB7185", "-", "I"),
    "Disulfide": ("#FBBF24", "-", "SS"),
    "Pi-pi stacking": ("#818CF8", "-", "ππ"),
    "Cation-pi": ("#F97316", "--", "+π"),
    "CH-pi": ("#A78BFA", "--", "Cπ"),
    "Hydrophobic": ("#94A3B8", ":", "h"),
    "Water-mediated": ("#38BDF8", "--", "W"),
    "Metal coordination": ("#FACC15", "--", "M"),
    "Halogen bond": ("#FB923C", "-", "X"),
    "Sulfur-aromatic": ("#C084FC", "-.", "Sπ"),
    "Amide-aromatic": ("#60A5FA", ":", "Aπ"),
    "Amide-amide": ("#34D399", ":", "A"),
    "Van der Waals": ("#64748B", ":", "v"),
}

_DARK_CLASS_COLOR = {
    "Hydrophobic": "#1E293B",
    "Aromatic": "#272546",
    "Polar": "#12343B",
    "Positive": "#15324B",
    "Negative": "#3D1F2B",
    "Nucleotide": "#3B2820",
    "Other": "#1E293B",
}


def _load_fingerprints(fingerprints_csv: str):
    """Return (frame_idxs, times_ns, col_specs, matrix_bool).

    Each col_spec is ``(chain1, res1_key, chain2, res2_key, raw_type)``.
    Header columns look like ``A:ARG49--N:DG10:hydrogen_bonds``.
    """
    with open(fingerprints_csv, encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or len(header) < 2:
            return [], [], [], np.zeros((0, 0), dtype=bool)
        feat_cols = header[2:]
        specs = []
        for col in feat_cols:
            # Parse "C1:RES1--C2:RES2:itype"
            if "--" in col and ":" in col:
                left_part, rest = col.split("--", 1)
                right_part, raw_type = rest.rsplit(":", 1)
                c1, r1 = _split_label(left_part)
                c2, r2 = _split_label(right_part)
                specs.append((c1, r1, c2, r2, raw_type.strip()))
            else:
                specs.append(("", "", "", "", col))

        frame_idxs, times_ns, rows = [], [], []
        for row in reader:
            if not row:
                continue
            frame_idxs.append(int(row[0]))
            times_ns.append(float(row[1]))
            rows.append([c == "1" for c in row[2 : 2 + len(feat_cols)]])

    mat = np.array(rows, dtype=bool) if rows else np.zeros((0, len(feat_cols)), dtype=bool)
    return frame_idxs, times_ns, specs, mat


def _split_label(lbl: str) -> Tuple[str, str]:
    """Convert 'A:ARG49' -> ('A', 'ARG 49')."""
    lbl = lbl.strip()
    if ":" in lbl:
        chain, rest = lbl.split(":", 1)
    else:
        chain, rest = "", lbl
    # Split letters prefix from numeric suffix (including negative resnums)
    idx = len(rest)
    for i, ch in enumerate(rest):
        if ch.isdigit() or (ch == "-" and i + 1 < len(rest) and rest[i + 1].isdigit()):
            idx = i
            break
    resname = rest[:idx]
    resnum = rest[idx:]
    return chain.strip(), f"{resname} {resnum}".strip()


def _load_summary_counts(summary_csv: Optional[str], chain_a: str, chain_b: str):
    """Return dict frame_idx -> (pair_contacts, total_hbonds)."""
    out = {}
    if not summary_csv or not os.path.isfile(summary_csv):
        return out
    pair_key_1 = f"pair_{chain_a}-{chain_b}"
    pair_key_2 = f"pair_{chain_b}-{chain_a}"
    with open(summary_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fidx = int(row["frame_idx"])
            p_cnt = int(row.get(pair_key_1, row.get(pair_key_2, row.get("n_specific", 0))))
            hb = int(row.get("hydrogen_bonds", 0))
            out[fidx] = (p_cnt, hb)
    return out


def _render_frame_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    arr = buf.reshape((h, w, 4))[:, :, :3].copy()
    return arr


def create_interface_movie(
    fingerprints_csv: str,
    contact_occupancy_csv: str,
    chain_a: str,
    chain_b: str,
    output_file: str,
    summary_csv: Optional[str] = None,
    fps: int = 8,
    max_frames: int = 80,
    min_occupancy: float = 10.0,
    max_residues: int = 14,
    short_chains: Optional[set] = None,
    chain_types: Optional[Dict[str, str]] = None,
    title: Optional[str] = None,
    dpi: int = 110,
    theme: str = "light",
    color_scheme=None,
) -> str:
    """
    Render an animated 2D interface contact movie (``.gif`` or ``.mp4``) for
    chain pair ``chain_a``–``chain_b``.
    """
    ext = os.path.splitext(output_file)[1].lower()
    if ext not in (".gif", ".mp4"):
        raise ValueError(
            f"Unsupported movie format '{ext}'. Use '.gif' (Pillow) or '.mp4' (requires ffmpeg)."
        )
    if ext == ".mp4" and not shutil.which("ffmpeg"):
        raise RuntimeError(
            "Rendering '.mp4' requires 'ffmpeg' on PATH. Use '.gif' for zero-dependency animated output."
        )

    rows = load_contact_occupancy(contact_occupancy_csv)
    contacts, left_occ, right_occ, _ = _select_pair_contacts(
        rows, chain_a, chain_b, min_occupancy=min_occupancy, max_residues=max_residues
    )
    if not contacts:
        raise ValueError(f"No contacts found for chain pair {chain_a}-{chain_b} to animate.")

    frame_idxs, times_ns, specs, mat = _load_fingerprints(fingerprints_csv)
    if len(frame_idxs) == 0:
        raise ValueError(f"No frames found in {fingerprints_csv}")

    ct = chain_types or {}
    inferred_short = set(short_chains or ())
    for cid, ctype in ct.items():
        if ctype in ("peptide", "dna", "rna"):
            inferred_short.add(cid)

    layout = compute_interface_layout(contacts, chain_a, chain_b, short_chains=inferred_short)
    mode = layout["mode"]
    left_set = set(layout["left_xy"].keys())
    right_set = set(layout["right_xy"].keys())

    # Map fingerprint columns relevant to (chain_a, chain_b) & displayed residues
    active_cols = []
    for ci, (c1, r1, c2, r2, raw_type) in enumerate(specs):
        disp = RUST_TO_LABEL.get(raw_type, raw_type)
        if c1 == chain_a and c2 == chain_b and r1 in left_set and r2 in right_set:
            active_cols.append((ci, r1, r2, disp))
        elif c1 == chain_b and c2 == chain_a and r2 in left_set and r1 in right_set:
            active_cols.append((ci, r2, r1, disp))

    # Evenly sample up to max_frames frames across the full trajectory
    n_total = len(frame_idxs)
    if n_total <= max_frames:
        sample_positions = list(range(n_total))
    else:
        sample_positions = sorted(
            set(int(round(v)) for v in np.linspace(0, n_total - 1, max_frames))
        )

    summary_map = _load_summary_counts(summary_csv, chain_a, chain_b)
    t_arr = np.array(times_ns, dtype=float)
    use_frame_axis = float(np.ptp(t_arr)) < 1e-6 if len(t_arr) > 1 else True
    x_all = np.arange(n_total, dtype=float) if use_frame_axis else t_arr

    pair_series = np.array(
        [summary_map.get(fi, (int(mat[pos].sum()), 0))[0] for pos, fi in enumerate(frame_idxs)],
        dtype=float,
    )
    hb_series = np.array(
        [summary_map.get(fi, (0, 0))[1] for fi in frame_idxs],
        dtype=float,
    )

    s = np.linspace(0.0, 1.0, 48)
    rank = list(TYPE_STYLE)
    rgb_frames = []

    resolved = load_color_scheme(color_scheme if color_scheme is not None else ("dark" if str(theme or "light").lower() == "dark" else "default"))
    is_dark = bool(resolved["is_dark"])
    bg_color = resolved["paper"]
    panel_bg = resolved["panel"]
    fg_color = resolved["ink"]
    edge_color = resolved["edge"]
    backbone_color = "#475569" if is_dark else "#D5D5D5"
    grid_color = resolved["grid"]
    style_map = {k: type_style(k, resolved) for k in TYPE_STYLE}
    class_palette = resolved["class_fills"]
    tl_pair_col = resolved["chains"][0] if is_dark else NAVY
    tl_hb_col = "#2DD4BF" if is_dark else TEAL
    tl_cursor_col = "#FB7185" if is_dark else RED

    rc = dict(NATURE_RC)
    if is_dark:
        rc.update({
            "figure.facecolor": bg_color,
            "axes.facecolor": panel_bg,
            "text.color": fg_color,
            "axes.labelcolor": _DARK_MUTED,
            "axes.edgecolor": _DARK_SPINE,
            "xtick.color": _DARK_MUTED,
            "ytick.color": _DARK_MUTED,
        })

    with plt.rc_context(rc):
        fig = plt.figure(figsize=(8.0, 5.8), dpi=dpi, facecolor=bg_color)
        gs = fig.add_gridspec(2, 1, height_ratios=[3.6, 1.0], hspace=0.22,
                              left=0.05, right=0.95, top=0.90, bottom=0.10)
        ax_map = fig.add_subplot(gs[0])
        ax_tl = fig.add_subplot(gs[1])

        for pos in sample_positions:
            ax_map.clear()
            ax_tl.clear()
            ax_map.set_facecolor(bg_color)
            ax_tl.set_facecolor(panel_bg)

            fidx = frame_idxs[pos]
            t_ns = times_ns[pos]
            row_bits = mat[pos]

            # Gather active contacts in this frame
            frame_grouped = defaultdict(list)
            active_left = set()
            active_right = set()
            used_types = []
            for ci, l_res, r_res, disp in active_cols:
                if row_bits[ci]:
                    frame_grouped[(l_res, r_res)].append(disp)
                    active_left.add(l_res)
                    active_right.add(r_res)
                    if disp not in used_types:
                        used_types.append(disp)

            if mode == "radial":
                centre_order = layout["centre_order"]
                c_xy = layout["left_xy"] if layout["centre_chain"] == chain_a else layout["right_xy"]
                if len(centre_order) > 1:
                    bxs = [c_xy[r][0] for r in centre_order]
                    ax_map.plot(bxs, [0.0] * len(bxs), color=backbone_color, lw=2.6, zorder=0)

            # Draw active contact lines
            n_active_contacts = 0
            for idx_p, ((l_res, r_res), types_list) in enumerate(frame_grouped.items()):
                types_list.sort(key=lambda t: rank.index(t) if t in rank else 99)
                x0, y0 = layout["left_xy"][l_res]
                x1, y1 = layout["right_xy"][r_res]
                dx, dy = x1 - x0, y1 - y0
                seg_len = max(float(np.hypot(dx, dy)), 1e-6)
                nx, ny = -dy / seg_len, dx / seg_len
                for k, disp in enumerate(types_list):
                    n_active_contacts += 1
                    col, ls, badge = style_map.get(disp, (fg_color, "-", "?"))
                    bend_scale = 0.42 if mode == "columns" else 0.24
                    bend = (k - (len(types_list) - 1) / 2.0) * bend_scale
                    cx = 0.5 * (x0 + x1) + nx * bend
                    cy = 0.5 * (y0 + y1) + ny * bend
                    xs = (1 - s) ** 2 * x0 + 2 * (1 - s) * s * cx + s ** 2 * x1
                    ys = (1 - s) ** 2 * y0 + 2 * (1 - s) * s * cy + s ** 2 * y1
                    ax_map.plot(xs, ys, color=col, ls=ls, lw=1.7, alpha=0.94, zorder=1)
                    j = int(len(s) * (0.30 + 0.40 * ((idx_p * 0.618 + k * 0.29) % 1.0)))
                    ax_map.text(
                        xs[j], ys[j], badge,
                        fontsize=5.2, fontweight="bold", color=col,
                        ha="center", va="center", zorder=3,
                        bbox=dict(boxstyle="circle,pad=0.18", fc=bg_color, ec=col, lw=0.7),
                    )

            # Draw locked residue seats (dim inactive seats smoothly)
            ha_l = "right" if mode == "columns" else "center"
            ha_r = "left" if mode == "columns" else "center"
            for r, (x, y) in layout["left_xy"].items():
                is_on = r in active_left
                fc = class_palette.get(RESIDUE_CLASS.get(r.split()[0], "Other"), bg_color)
                ax_map.text(
                    x, y, _short(r),
                    ha=ha_l, va="center", fontsize=6.0, color=fg_color,
                    fontweight="bold" if is_on else "normal",
                    alpha=1.0 if is_on else 0.30, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.28", fc=fc, ec="#94A3B8" if (is_dark and is_on) else edge_color,
                              lw=1.1 if is_on else 0.4, alpha=1.0 if is_on else 0.30),
                )
            for r, (x, y) in layout["right_xy"].items():
                is_on = r in active_right
                fc = class_palette.get(RESIDUE_CLASS.get(r.split()[0], "Other"), bg_color)
                ax_map.text(
                    x, y, _short(r),
                    ha=ha_r, va="center", fontsize=6.0, color=fg_color,
                    fontweight="bold" if is_on else "normal",
                    alpha=1.0 if is_on else 0.30, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.28", fc=fc, ec="#94A3B8" if (is_dark and is_on) else edge_color,
                              lw=1.1 if is_on else 0.4, alpha=1.0 if is_on else 0.30),
                )

            if mode == "columns":
                ax_map.text(0.0, layout["n_rows"] + 0.12, f"Chain {chain_a}",
                            ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=fg_color)
                ax_map.text(1.0, layout["n_rows"] + 0.12, f"Chain {chain_b}",
                            ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=fg_color)

            ax_map.set_xlim(*layout["xlim"])
            ax_map.set_ylim(*layout["ylim"])
            ax_map.axis("off")

            # Live timeline sparkline with moving playhead
            ax_tl.plot(x_all, pair_series, color=tl_pair_col, lw=1.2, alpha=0.9, label=f"{chain_a}-{chain_b} contacts")
            if np.any(hb_series > 0):
                ax_tl.plot(x_all, hb_series, color=tl_hb_col, lw=1.0, alpha=0.82, label="Total H-bonds")
            cur_x = float(x_all[pos])
            ax_tl.axvline(cur_x, color=tl_cursor_col, lw=1.4, zorder=5)
            ax_tl.scatter([cur_x], [pair_series[pos]], color=tl_cursor_col, s=24, zorder=6)
            ax_tl.set_xlabel("Frame" if use_frame_axis else "Simulation Time (ns)", fontsize=6.5)
            ax_tl.set_ylabel("Contacts", fontsize=6.5)
            leg = ax_tl.legend(frameon=False, fontsize=5.5, loc="upper right")
            if is_dark and leg:
                for txt in leg.get_texts():
                    txt.set_color(_DARK_FG)
            ax_tl.grid(color=grid_color, lw=0.4)

            time_str = f"frame {fidx}" if use_frame_axis else f"t = {t_ns:.2f} ns (frame {fidx})"
            header = title or f"PandaPPI MD Interface {chain_a}–{chain_b}"
            fig.suptitle(
                f"{header}   ·   {time_str}   ·   {n_active_contacts} active contacts",
                fontsize=8.5, fontweight="bold", color=fg_color, y=0.97,
            )

            rgb_frames.append(_render_frame_rgb(fig))

        plt.close(fig)

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    if ext == ".gif":
        from PIL import Image

        pil_frames = [
            Image.fromarray(arr).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
            for arr in rgb_frames
        ]
        duration_ms = max(20, int(round(1000.0 / max(fps, 1))))
        pil_frames[0].save(
            output_file,
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
    else:
        h, w, _ = rgb_frames[0].shape
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24",
            "-r", str(max(fps, 1)), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "20", output_file,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        for arr in rgb_frames:
            proc.stdin.write(arr.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace")
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while encoding {output_file}:\n{stderr}")

    logger.info("Animated interface movie saved to: %s (%d frames)", output_file, len(rgb_frames))
    return output_file
