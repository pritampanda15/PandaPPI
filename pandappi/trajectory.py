"""
Rust-accelerated GROMACS XTC trajectory & multi-MODEL PDB ensemble analysis
for PandaPPI across protein-protein, protein-peptide, antibody-antigen, and
DNA/RNA-protein complexes.
"""
import csv
import logging
import os
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .rust_engine import run_rust_trajectory
from .visualization.chord_diagram import create_chord_movie, draw_occupancy_chord
from .visualization.colorschemes import load_color_scheme, theme_rc
from .visualization.interaction_map import (
    BLUE,
    CHAIN_CYCLE,
    NATURE_RC,
    NAVY,
    RED,
    TEAL,
    WIDTH,
)
from .visualization.movie import create_interface_movie
from .visualization.occupancy_map import draw_interface_occupancy_map

logger = logging.getLogger("pandappi")


def _draw_trajectory_timeline(
    summary_csv: str,
    occupancy_csv: str,
    interfaces: List[Dict],
    snapshots: List[Dict],
    output_file: str,
    title: Optional[str] = None,
    dpi: int = 300,
    color_scheme=None,
) -> Optional[str]:
    """
    Render a Nature-style three-panel MD trajectory overview figure:
      a) Top interface residue contact occupancy (%) across all frames
      b) Specific contacts, hydrogen bonds & salt/water bridges vs time (ns)
         (dotted red vertical lines mark exported snapshot timestamps)
      c) Per-interface contact counts along the trajectory (top chain pairs)
    """
    times_ns, specific, hbonds, salt_b, water_b = [], [], [], [], []
    pair_cols: List[str] = []
    pair_series: Dict[str, List[int]] = {}

    with open(summary_csv, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames:
            pair_cols = [c for c in reader.fieldnames if c.startswith("pair_")]
            for c in pair_cols:
                pair_series[c] = []
        for row in reader:
            times_ns.append(float(row["time_ns"]))
            specific.append(int(row["n_specific"]))
            hbonds.append(int(row.get("hydrogen_bonds", 0)))
            salt_b.append(int(row.get("salt_bridges", 0)))
            water_b.append(int(row.get("water_mediated", 0)))
            for c in pair_cols:
                pair_series[c].append(int(row.get(c, 0)))

    if not times_ns:
        return None

    occ_rows = []
    if os.path.isfile(occupancy_csv):
        with open(occupancy_csv, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                occ_rows.append((row["label"], float(row["occupancy_pct"])))
    occ_rows = occ_rows[:18]

    t = np.array(times_ns, dtype=float)
    use_frame_axis = float(np.ptp(t)) < 1e-6 if len(t) > 1 else True
    x = np.arange(len(t), dtype=float) if use_frame_axis else t
    xlabel = "Frame / Model Index" if use_frame_axis else "Simulation Time (ns)"
    snap_xs = [
        float(s["frame_idx"]) if use_frame_axis else float(s["time_ns"])
        for s in snapshots
    ]

    t_theme = load_color_scheme(color_scheme)
    with plt.rc_context(theme_rc(t_theme)):
        fig = plt.figure(figsize=(WIDTH * 1.45, 6.4), facecolor=t_theme["paper"])
        gs = fig.add_gridspec(
            2, 2,
            width_ratios=[1.0, 1.35],
            height_ratios=[1.0, 1.0],
            wspace=0.28,
            hspace=0.34,
            left=0.11,
            right=0.97,
            top=0.89,
            bottom=0.09,
        )
        ax_occ = fig.add_subplot(gs[:, 0])
        ax_cnt = fig.add_subplot(gs[0, 1])
        ax_ifc = fig.add_subplot(gs[1, 1], sharex=ax_cnt)

        # Panel a: Top residue contact occupancy
        if occ_rows:
            labels = [r[0] for r in occ_rows]
            vals = [r[1] for r in occ_rows]
            ys = np.arange(len(labels))
            colors = [TEAL if v >= 70 else (NAVY if v >= 35 else "#8491B4") for v in vals]
            ax_occ.barh(ys, vals, height=0.68, color=colors, edgecolor="none")
            for y, v in zip(ys, vals):
                ax_occ.text(min(v + 1.5, 102), y, f"{v:.1f}%", va="center", fontsize=5.8)
            ax_occ.set_yticks(ys)
            ax_occ.set_yticklabels(labels, fontsize=6.2)
            ax_occ.invert_yaxis()
            ax_occ.set_xlim(0, 114)
            ax_occ.set_xlabel("Contact Occupancy (%)")
        else:
            ax_occ.text(0.5, 0.5, "No contacts detected", ha="center", va="center",
                        transform=ax_occ.transAxes)
        ax_occ.set_title("a  Top Interface Residue Occupancy", loc="left", fontsize=7.5, fontweight="bold")
        ax_occ.grid(axis="x", color="#EAEAEA", lw=0.4)
        ax_occ.set_axisbelow(True)

        # Panel b: Contacts by type over time
        ax_cnt.plot(x, specific, color=NAVY, lw=1.1, alpha=0.88, label="Specific contacts")
        ax_cnt.plot(x, hbonds, color=TEAL, lw=1.2, label="Hydrogen bonds")
        if any(salt_b):
            ax_cnt.plot(x, salt_b, color=RED, lw=1.0, ls="--", label="Salt bridges / ionic")
        if any(water_b):
            ax_cnt.plot(x, water_b, color=BLUE, lw=1.0, ls=":", label="Water-mediated")
        for sx in snap_xs:
            ax_cnt.axvline(sx, color=RED, lw=0.6, ls=":", alpha=0.55)
        ax_cnt.set_ylabel("Contacts (n)")
        ax_cnt.set_title("b  Interface Contacts Along Trajectory", loc="left", fontsize=7.5, fontweight="bold")
        cnt_max = max(max(specific), 1)
        ax_cnt.set_ylim(0, cnt_max * 1.26)
        ax_cnt.legend(frameon=False, fontsize=5.8, loc="upper right", ncol=2)
        ax_cnt.grid(color="#EFEFEF", lw=0.4)

        # Panel c: Top chain-pair interfaces over time
        ordered_pairs = [f"pair_{ifc['pair']}" for ifc in interfaces if f"pair_{ifc['pair']}" in pair_series]
        if not ordered_pairs:
            ordered_pairs = pair_cols
        ifc_max = 1
        for idx, col in enumerate(ordered_pairs[:6]):
            pname = col[len("pair_"):]
            vals = pair_series[col]
            if vals:
                ifc_max = max(ifc_max, max(vals))
            ax_ifc.plot(
                x,
                vals,
                color=CHAIN_CYCLE[idx % len(CHAIN_CYCLE)],
                lw=1.1,
                label=f"Chains {pname}",
            )
        for sx in snap_xs:
            ax_ifc.axvline(sx, color=RED, lw=0.6, ls=":", alpha=0.55)
        ax_ifc.set_xlabel(xlabel)
        ax_ifc.set_ylabel("Interface Contacts (n)")
        ax_ifc.set_ylim(0, ifc_max * 1.32)
        ax_ifc.set_title("c  Contacts by Chain-Pair Interface", loc="left", fontsize=7.5, fontweight="bold")
        if ordered_pairs:
            ax_ifc.legend(frameon=False, fontsize=5.8, loc="upper right", ncol=3)
        ax_ifc.grid(color="#EFEFEF", lw=0.4)

        suptitle = title or f"PandaPPI Trajectory Analysis ({len(times_ns):,} frames)"
        if snap_xs:
            suptitle += f" · {len(snap_xs)} exported snapshots (dotted red)"
        fig.suptitle(suptitle, fontsize=9.0, fontweight="bold", y=0.96, color=t_theme["ink"])
        fig.savefig(output_file, dpi=dpi, facecolor=t_theme["paper"])
        if output_file.lower().endswith(".png"):
            fig.savefig(os.path.splitext(output_file)[0] + ".pdf", facecolor=t_theme["paper"])
        plt.close(fig)

    logger.info("Trajectory timeline saved to: %s", output_file)
    return output_file


def analyze_md_trajectory(
    topology_file: str,
    traj_file: Optional[str] = None,
    output_dir: str = "pandappi_traj",
    chains: Optional[Sequence[str]] = None,
    distance_cutoff: float = 4.5,
    hbond_cutoff: float = 3.5,
    include_intrachain: bool = False,
    include_vdw: bool = False,
    water_angle_check: bool = False,
    every: Optional[str] = None,
    stride: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    dt_ps: float = 0.0,
    water_shell_a: float = 8.0,
    threads: int = 0,
    write_fingerprints: bool = True,
    write_timeline: bool = True,
    write_occupancy_map: bool = True,
    min_occupancy: float = 10.0,
    max_occupancy_pairs: int = 6,
    max_occupancy_residues: int = 16,
    movie=False,
    movie_fps: int = 8,
    movie_frames: int = 80,
    write_occupancy_chord: bool = False,
    chord_movie=False,
    color_scheme=None,
    snapshot_outputs: Optional[Sequence[str]] = None,
    dpi: int = 300,
) -> Dict:
    """
    Fast Rust-accelerated GROMACS XTC trajectory (PDB/GRO + XTC) or multi-MODEL
    PDB ensemble analysis for protein-protein, protein-peptide, antibody-antigen,
    and DNA/RNA-protein complexes.

    Stage 1 (Rust ``pandappi-engine``):
        Uses 3D spatial hashing + multi-core frame parallelism to fingerprint
        every frame and write:
          - ``trajectory_summary.csv``
          - ``interface_occupancy.csv``
          - ``residue_occupancy.csv``
          - ``contact_occupancy.csv``
          - ``trajectory_fingerprints.csv`` (ML-ready contact matrix)
          - ``snapshots/<label>/<label>.pdb`` at the requested interval
            (e.g. ``every="10ns"`` or ``every="1ns"``)

    Stage 2 (PandaPPI Python renderers):
        - Draws Nature-style ``trajectory_timeline.png`` (+ ``.pdf``)
        - Draws per-interface Dynamic 2D Occupancy Maps
          ``trajectory_occupancy_map_<A>-<B>.png`` (+ ``.pdf``)
        - Optionally renders animated 2D contact movies (``.gif`` / ``.mp4``)
        - Optionally renders full PandaPPI static outputs (interface reports,
          3D contact views, dashboard, CSVs, HTML, viewer scripts) on each
          exported snapshot under ``<output_dir>/snapshots/<label>/``.
    """
    from .core import PandaPPI

    os.makedirs(output_dir, exist_ok=True)
    snap_modes = set(snapshot_outputs or ())
    wants_snapshots = bool(snap_modes or every is not None or stride is not None)
    need_fingerprints = bool(write_fingerprints or movie or chord_movie)

    manifest = run_rust_trajectory(
        topology_file=topology_file,
        traj_file=traj_file,
        output_dir=output_dir,
        chains=chains,
        distance_cutoff=distance_cutoff,
        hbond_cutoff=hbond_cutoff,
        include_intrachain=include_intrachain,
        include_vdw=include_vdw,
        water_angle_check=water_angle_check,
        every=every,
        stride=stride,
        start=start,
        end=end,
        dt_ps=dt_ps,
        water_shell_a=water_shell_a,
        threads=threads,
        write_fingerprints=need_fingerprints,
        export_snapshots=wants_snapshots,
    )

    chain_types = {c["id"]: c["type"] for c in manifest.get("chains", [])}
    short_chains = {
        c["id"]
        for c in manifest.get("chains", [])
        if c["type"] in ("peptide", "dna", "rna") or int(c["n_residues"]) <= 30
    }
    interfaces = manifest.get("interfaces", [])

    # Render requested PandaPPI outputs on each exported snapshot PDB
    rendered_snapshots = []
    if manifest.get("snapshots"):
        for idx, snap in enumerate(manifest["snapshots"], 1):
            snap_out = dict(snap)
            snap_out["outputs"] = {}
            if not snap_modes:
                snap_out["status"] = "exported"
                rendered_snapshots.append(snap_out)
                continue

            label = snap["label"]
            pdb_path = snap["pdb_path"]
            snap_dir = os.path.dirname(pdb_path)
            prefix = os.path.join(snap_dir, label)
            logger.info(
                "[%d/%d] Rendering PandaPPI snapshot %s (t=%.2f ns)...",
                idx,
                len(manifest["snapshots"]),
                label,
                float(snap["time_ns"]),
            )
            try:
                analyzer = PandaPPI(pdb_path, chains=list(chains) if chains else None)
                analyzer.map_interactions(
                    distance_cutoff=distance_cutoff,
                    include_intrachain=include_intrachain,
                )
                if "all" in snap_modes or "html_report" in snap_modes:
                    snap_out["outputs"].update(analyzer.generate_full_report(prefix))
                else:
                    if "report" in snap_modes:
                        csv_f = f"{prefix}_report.csv"
                        analyzer.generate_report(csv_f)
                        snap_out["outputs"]["interactions_csv"] = csv_f
                    if "map" in snap_modes:
                        snap_out["outputs"]["maps"] = analyzer.create_interaction_maps(prefix)
                    if "interface_report" in snap_modes:
                        snap_out["outputs"]["interface_reports"] = analyzer.create_interface_reports(prefix)
                    if "contacts_3d" in snap_modes:
                        snap_out["outputs"]["contacts_3d"] = analyzer.create_contact_views(prefix)
                    if "dashboard" in snap_modes:
                        snap_out["outputs"]["dashboard"] = analyzer.create_dashboard(f"{prefix}_dashboard.png")
                if "all" in snap_modes or "network" in snap_modes:
                    net_f = f"{prefix}_network.png"
                    analyzer.create_interaction_network(net_f)
                    snap_out["outputs"]["network"] = net_f
                if "all" in snap_modes or "plot_3d" in snap_modes:
                    html3d = f"{prefix}_3d.html"
                    analyzer.visualize_3d(html3d)
                    snap_out["outputs"]["html_3d"] = html3d
                if "all" in snap_modes or "export_vis" in snap_modes:
                    snap_out["outputs"]["viewer_scripts"] = analyzer.export_visualization_scripts(prefix)
                snap_out["status"] = "ok"
            except Exception as exc:
                snap_out["status"] = "failed"
                snap_out["error"] = str(exc)
                logger.warning("  Snapshot %s failed: %s", label, exc)
            rendered_snapshots.append(snap_out)

    # Timeline figure
    timeline_png = None
    if write_timeline:
        try:
            timeline_png = _draw_trajectory_timeline(
                manifest["summary_csv"],
                manifest["occupancy_csv"],
                interfaces,
                manifest.get("snapshots", []),
                os.path.join(output_dir, "trajectory_timeline.png"),
                title=(
                    f"PandaPPI MD Analysis: {os.path.basename(topology_file)} "
                    f"({manifest['complex_type']})"
                ),
                dpi=max(150, min(dpi, 300)),
                color_scheme=color_scheme,
            )
        except Exception as exc:
            logger.warning("Could not draw trajectory timeline: %s", exc)

    # Dynamic 2D Interface Occupancy Maps (one per active chain pair, up to max_occupancy_pairs)
    occupancy_maps: Dict[str, str] = {}
    contact_occ_csv = manifest.get("contact_occupancy_csv")
    if write_occupancy_map and contact_occ_csv and os.path.isfile(contact_occ_csv):
        t0 = float(manifest.get("time_start_ns", 0.0))
        t1 = float(manifest.get("time_end_ns", 0.0))
        span = max(0.0, t1 - t0)
        for ifc in interfaces[:max_occupancy_pairs]:
            c1, c2, pair = ifc["chain1"], ifc["chain2"], ifc["pair"]
            if c1 == c2 and not include_intrachain:
                continue
            out_png = os.path.join(output_dir, f"trajectory_occupancy_map_{pair}.png")
            try:
                res_path = draw_interface_occupancy_map(
                    contact_occupancy_csv=contact_occ_csv,
                    chain_a=c1,
                    chain_b=c2,
                    output_file=out_png,
                    min_occupancy=min_occupancy,
                    max_residues=max_occupancy_residues,
                    short_chains=short_chains,
                    chain_types=chain_types,
                    n_frames=manifest["n_frames"],
                    time_span_ns=span if span > 1e-6 else None,
                    dpi=max(150, min(dpi, 300)),
                    color_scheme=color_scheme,
                )
                if res_path:
                    occupancy_maps[pair] = res_path
            except Exception as exc:
                logger.warning("Could not draw occupancy map for %s: %s", pair, exc)

    # Animated 2D MD Contact Movie for the primary active interface
    movie_file = None
    fp_csv = manifest.get("fingerprints_csv")
    if movie and fp_csv and contact_occ_csv and interfaces and os.path.isfile(fp_csv):
        primary = next(
            (ifc for ifc in interfaces if ifc["chain1"] != ifc["chain2"] or include_intrachain),
            interfaces[0],
        )
        c1, c2, pair = primary["chain1"], primary["chain2"], primary["pair"]
        movie_out = (
            movie
            if isinstance(movie, str)
            else os.path.join(output_dir, f"trajectory_movie_{pair}.gif")
        )
        movie_file = create_interface_movie(
            fingerprints_csv=fp_csv,
            contact_occupancy_csv=contact_occ_csv,
            chain_a=c1,
            chain_b=c2,
            output_file=movie_out,
            summary_csv=manifest["summary_csv"],
            fps=movie_fps,
            max_frames=movie_frames,
            min_occupancy=min_occupancy,
            max_residues=min(max_occupancy_residues, 14),
            short_chains=short_chains,
            chain_types=chain_types,
            title=f"PandaPPI MD Interface {pair} ({manifest['complex_type']})",
            color_scheme=color_scheme,
        )

    # Multi-chain occupancy Circos chord diagram
    occupancy_chord_file = None
    if write_occupancy_chord and contact_occ_csv and os.path.isfile(contact_occ_csv):
        try:
            occupancy_chord_file = draw_occupancy_chord(
                contact_occupancy_csv=contact_occ_csv,
                output_file=os.path.join(output_dir, "trajectory_occupancy_chord.png"),
                min_occupancy=min_occupancy,
                title=f"PandaPPI MD Occupancy Chord — {os.path.basename(topology_file)}",
                color_scheme=color_scheme,
                dpi=max(150, min(dpi, 300)),
            )
        except Exception as exc:
            logger.warning("Could not draw occupancy chord diagram: %s", exc)

    # Animated multi-chain Circos chord movie
    chord_movie_file = None
    if chord_movie and fp_csv and contact_occ_csv and os.path.isfile(fp_csv):
        cm_out = (
            chord_movie
            if isinstance(chord_movie, str)
            else os.path.join(output_dir, "trajectory_chord_movie.gif")
        )
        chord_movie_file = create_chord_movie(
            fingerprints_csv=fp_csv,
            contact_occupancy_csv=contact_occ_csv,
            output_file=cm_out,
            summary_csv=manifest["summary_csv"],
            fps=movie_fps,
            max_frames=movie_frames,
            min_occupancy=min_occupancy,
            title=f"PandaPPI MD Circos Chord ({manifest['complex_type']})",
            color_scheme=color_scheme,
        )

    return {
        "engine": manifest["engine"],
        "complex_type": manifest["complex_type"],
        "n_frames": manifest["n_frames"],
        "elapsed_sec": manifest["elapsed_sec"],
        "frames_per_sec": manifest["frames_per_sec"],
        "chains": manifest["chains"],
        "interfaces": interfaces,
        "summary_csv": manifest["summary_csv"],
        "interface_occupancy_csv": manifest["interface_occupancy_csv"],
        "occupancy_csv": manifest["occupancy_csv"],
        "contact_occupancy_csv": contact_occ_csv,
        "fingerprints_csv": fp_csv,
        "manifest_json": manifest["manifest_json"],
        "timeline_png": timeline_png,
        "occupancy_maps": occupancy_maps,
        "occupancy_chord": occupancy_chord_file,
        "movie_file": movie_file,
        "chord_movie_file": chord_movie_file,
        "snapshots": rendered_snapshots,
        "output_dir": output_dir,
    }
