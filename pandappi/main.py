# pandappi/main.py
"""
Command-line interface for PandaPPI (static PDB/GRO complexes & Rust-accelerated
GROMACS XTC MD trajectory / multi-MODEL PDB ensemble analysis).
"""

import argparse
import os
import sys

from .core import PandaPPI
from .trajectory import analyze_md_trajectory

# CLI flag -> (interaction key, help text)
INTERACTION_FLAGS = {
    'hydrogen-bonds': ('hydrogen_bonds', 'hydrogen bonds'),
    'ionic': ('ionic_interactions', 'ionic interactions'),
    'hydrophobic': ('hydrophobic_interactions', 'hydrophobic interactions'),
    'pi-stacking': ('pi_stacking', 'pi-pi stacking interactions'),
    'pi-cation': ('pi_cation', 'pi-cation interactions'),
    'salt-bridges': ('salt_bridges', 'salt bridges'),
    'cation-pi': ('cation_pi', 'cation-pi interactions'),
    'ch-pi': ('ch_pi', 'CH-pi interactions'),
    'disulfide': ('disulfide_bridges', 'disulfide bridges'),
    'sulfur-aromatic': ('sulfur_aromatic', 'sulfur-aromatic interactions'),
    'water-mediated': ('water_mediated', 'water-mediated interactions'),
    'metal-coordination': ('metal_coordination', 'metal-coordinated bonds'),
    'halogen-bonds': ('halogen_bonds', 'halogen bonds'),
    'amide-aromatic': ('amide_aromatic', 'amide-aromatic interactions'),
    'van-der-waals': ('van_der_waals', 'van der Waals interactions'),
    'amide-amide': ('amide_amide', 'amide-amide hydrogen bonds'),
}
STANDARD = ['hydrogen_bonds', 'ionic_interactions', 'hydrophobic_interactions',
            'pi_stacking', 'pi_cation', 'salt_bridges']


def build_parser():
    parser = argparse.ArgumentParser(
        description='PandaPPI: Comprehensive Protein-Protein, Protein-Peptide, '
                    'Antibody-Antigen & Protein-DNA/RNA Interaction Mapper'
    )
    parser.add_argument('pdb_file', help='Path to PDB or GROMACS GRO structure/topology file')

    parser.add_argument('--chains', nargs='+', help='Chains to analyze (e.g., A B)')
    parser.add_argument('--output', '-o', default='pandappi',
                        help='Output file prefix (default: pandappi)')
    parser.add_argument('--outdir', '-O', metavar='DIR',
                        help='Output directory for trajectory mode (default: pandappi_traj)')
    parser.add_argument('--all-outputs', action='store_true',
                        help='Generate everything: reports, interface maps, dashboard, network, 3D view, viewer scripts')

    out = parser.add_argument_group('Outputs')
    out.add_argument('--map', action='store_true', help='2D interface map (PNG) for every chain pair')
    out.add_argument('--interface-report', action='store_true',
                     help='Multi-panel report figure per chain pair: map, contact types, distances, '
                          'residue profile, buried surface area')
    out.add_argument('--contacts-3d', action='store_true', dest='contacts_3d',
                     help='Atom-level 3D contacts figure per chain pair (side chains, contacting atoms, distances)')
    out.add_argument('--dashboard', action='store_true', help='Summary dashboard figure (PNG)')
    out.add_argument('--html-report', action='store_true',
                     help='Full report: HTML page, text report, CSVs, dashboard and interface reports')
    out.add_argument('--report', action='store_true', help='Interaction table (CSV)')
    out.add_argument('--residue-summary', action='store_true', help='Per-residue interaction counts (CSV)')
    out.add_argument('--statistics', action='store_true', help='Print interaction statistics and save them as text')
    out.add_argument('--network', action='store_true', help='Residue interaction network (PNG + GML)')
    out.add_argument('--3d-plot', action='store_true', dest='plot_3d', help='Interactive 3D visualization (HTML)')
    out.add_argument('--export-vis', action='store_true',
                     help='Export scripts for PyMOL (.pml), ChimeraX (.cxc), Chimera (.cmd), VMD (.tcl) and Mol* (.molj)')

    styles = parser.add_argument_group('Extended Figure Styles, Themes & Exporters')
    styles.add_argument(
        '--diagrams', nargs='+', metavar='STYLE',
        choices=['chord', 'matrix', 'sequence', 'flow', 'geometry', 'energy',
                 'section', 'atlas', 'hydration', 'spectrum', 'lattice', 'all'],
        help='Extended publication diagram styles to render (one or more, or "all")',
    )
    styles.add_argument(
        '--color-scheme', default=None, metavar='THEME',
        help='Color theme: default, publication, colorblind, monochrome, dark, or path to a JSON theme file',
    )
    styles.add_argument(
        '--compare', metavar='OTHER_PDB',
        help='Compare interfaces against a second PDB/GRO structure (e.g. WT vs mutant) and render difference diagrams',
    )
    styles.add_argument(
        '--pub-figure', action='store_true',
        help='Generate journal-width 4-panel publication plate(s) + ready-to-paste manuscript caption(s)',
    )
    styles.add_argument(
        '--journal', default='nature', choices=['nature', 'jmc', 'acs', 'science', 'cell'],
        help='Journal preset width for --pub-figure (default: nature 183 mm)',
    )
    styles.add_argument(
        '--confidence', metavar='JSON',
        help='AlphaFold 3 / Boltz / Chai-1 confidence JSON (pLDDT, ipTM, pTM, PAE) for spectrum & pub-figure',
    )
    styles.add_argument(
        '--export', nargs='+', metavar='FMT',
        choices=['network', 'tikz', 'vega', 'plotly', 'all'],
        help='Export portable formats: network (offline HTML), tikz (.tex), vega (.vl.json), plotly (.json/.html), or all',
    )

    parser.add_argument('--distance-cutoff', type=float, default=4.5,
                        help='Distance cutoff for interaction detection (default: 4.5Å)')
    parser.add_argument('--include-intrachain', action='store_true', help='Include intra-chain interactions')

    types = parser.add_argument_group('Interaction Types (default: all)')
    types.add_argument('--all-interactions', action='store_true', help='Map all interaction types (default)')
    types.add_argument('--standard-only', action='store_true',
                       help='Only standard interactions (H-bonds, ionic, hydrophobic, pi-stacking, pi-cation, salt bridges)')
    for flag, (_, text) in INTERACTION_FLAGS.items():
        types.add_argument(f'--{flag}', action='store_true', help=f'Map {text}')

    traj = parser.add_argument_group('MD Trajectory / Multi-Model Ensemble (Rust XTC Engine)')
    traj.add_argument('--traj', '-x', metavar='FILE',
                      help='GROMACS XTC trajectory file (.xtc) to analyse with the input PDB/GRO as topology '
                           'using PandaPPI\'s parallel Rust spatial-hash engine')
    traj.add_argument('--every', metavar='INTERVAL',
                      help='Export snapshots at this simulation time interval, e.g. 1ns, 10ns, 500ps')
    traj.add_argument('--stride', type=int, default=None, metavar='N',
                      help='Export every Nth frame/model (also activates Rust engine on multi-MODEL PDB)')
    traj.add_argument('--start', metavar='TIME',
                      help='Start of trajectory time window (e.g. 10ns, 5000ps)')
    traj.add_argument('--end', metavar='TIME',
                      help='End of trajectory time window (e.g. 100ns, 50000ps)')
    traj.add_argument('--dt-ps', type=float, default=0.0, metavar='PS',
                      help='Frame timestep in ps for multi-MODEL PDB without timestamps')
    traj.add_argument('--water-shell', type=float, default=8.0, metavar='A',
                      help='Water shell radius (Å) around polar interface atoms in exported snapshots (default: 8.0)')
    traj.add_argument('--threads', type=int, default=0, metavar='N',
                      help='Worker threads for the Rust trajectory engine (default: 0 = auto)')
    traj.add_argument('--include-vdw', action='store_true',
                      help='Include van der Waals contacts in trajectory mode')
    traj.add_argument('--water-angle-check', action='store_true',
                      help='Enforce 71-140° donor-water-acceptor angle filter on water bridges in trajectory mode')
    traj.add_argument('--no-fingerprints', action='store_true',
                      help='Skip writing trajectory_fingerprints.csv in trajectory mode')
    traj.add_argument('--no-timeline', action='store_true',
                      help='Skip drawing trajectory_timeline.png in trajectory mode')
    traj.add_argument('--no-occupancy-map', action='store_true',
                      help='Skip drawing per-interface trajectory_occupancy_map_<A>-<B>.png figures')
    traj.add_argument('--min-occupancy', type=float, default=10.0, metavar='PCT',
                      help='Minimum contact occupancy (%%) shown on occupancy maps (default: 10.0)')
    traj.add_argument('--movie', nargs='?', const=True, default=False, metavar='FILE',
                      help='Render an animated 2D MD interface movie (.gif or .mp4)')
    traj.add_argument('--occupancy-chord', action='store_true',
                      help='Render a multi-chain MD occupancy-weighted Circos chord diagram (+ HTML)')
    traj.add_argument('--chord-movie', nargs='?', const=True, default=False, metavar='FILE',
                      help='Render an animated multi-chain MD Circos chord movie (.gif or .mp4)')
    traj.add_argument('--movie-fps', type=int, default=8, metavar='FPS',
                      help='Frames per second for --movie (default: 8)')
    traj.add_argument('--movie-frames', type=int, default=80, metavar='N',
                      help='Maximum frames sampled across the trajectory for --movie (default: 80)')
    traj.add_argument('--dpi', type=int, default=300,
                      help='DPI for trajectory figures (default: 300)')

    return parser


def _snapshot_modes_from_args(args):
    if args.all_outputs:
        return ['all']
    modes = []
    if args.html_report:
        modes.append('html_report')
    if args.report:
        modes.append('report')
    if args.map:
        modes.append('map')
    if args.interface_report:
        modes.append('interface_report')
    if args.contacts_3d:
        modes.append('contacts_3d')
    if args.dashboard:
        modes.append('dashboard')
    if args.network:
        modes.append('network')
    if args.plot_3d:
        modes.append('plot_3d')
    if args.export_vis:
        modes.append('export_vis')
    return modes


def _run_trajectory_cli(args):
    if args.traj and not os.path.exists(args.traj):
        print(f"Error: Trajectory file not found: {args.traj}", file=sys.stderr)
        return 1
    outdir = args.outdir or (args.output if args.output != 'pandappi' else 'pandappi_traj')
    snap_modes = _snapshot_modes_from_args(args)

    res = analyze_md_trajectory(
        topology_file=args.pdb_file,
        traj_file=args.traj,
        output_dir=outdir,
        chains=args.chains,
        distance_cutoff=args.distance_cutoff,
        include_intrachain=args.include_intrachain,
        include_vdw=args.include_vdw,
        water_angle_check=args.water_angle_check,
        every=args.every,
        stride=args.stride,
        start=args.start,
        end=args.end,
        dt_ps=args.dt_ps,
        water_shell_a=args.water_shell,
        threads=args.threads,
        write_fingerprints=not args.no_fingerprints,
        write_timeline=not args.no_timeline,
        write_occupancy_map=not args.no_occupancy_map,
        min_occupancy=args.min_occupancy,
        movie=args.movie,
        movie_fps=args.movie_fps,
        movie_frames=args.movie_frames,
        write_occupancy_chord=args.occupancy_chord,
        chord_movie=args.chord_movie,
        color_scheme=args.color_scheme,
        snapshot_outputs=snap_modes,
        dpi=args.dpi,
    )

    print(
        f"Trajectory analysis complete ({res['complex_type']}): "
        f"{res['n_frames']} frames in {res['elapsed_sec']:.3f}s ({res['frames_per_sec']:.0f} frames/s)"
    )
    print(f"  Summary CSV:     {res['summary_csv']}")
    print(f"  Interfaces CSV:  {res['interface_occupancy_csv']}")
    print(f"  Residues CSV:    {res['occupancy_csv']}")
    print(f"  Contacts CSV:    {res['contact_occupancy_csv']}")
    if res.get('fingerprints_csv'):
        print(f"  Fingerprints:    {res['fingerprints_csv']}")
    if res.get('timeline_png'):
        print(f"  Timeline figure: {res['timeline_png']}")
    if res.get('occupancy_maps'):
        print(f"  Occupancy maps:  {len(res['occupancy_maps'])} interface map(s) under {outdir}")
    if res.get('occupancy_chord'):
        print(f"  Occupancy chord: {res['occupancy_chord']}")
    if res.get('movie_file'):
        print(f"  Contact movie:   {res['movie_file']}")
    if res.get('chord_movie_file'):
        print(f"  Chord movie:     {res['chord_movie_file']}")
    if res.get('snapshots'):
        print(f"  Snapshots:       {len(res['snapshots'])} exported under {os.path.join(outdir, 'snapshots')}")
    return 0


def main():
    """Main function for command-line interface."""
    parser = build_parser()
    args = parser.parse_args()

    # Trajectory / multi-model mode triggered by --traj, --every, --stride, --movie, or --chord-movie
    if args.traj or args.every or args.stride is not None or args.movie or args.chord_movie or args.occupancy_chord:
        return _run_trajectory_cli(args)

    prefix = args.output

    analyzer = PandaPPI(args.pdb_file, args.chains)
    analyzer.map_interactions(distance_cutoff=args.distance_cutoff, include_intrachain=args.include_intrachain)

    selected = STANDARD if args.standard_only else [
        key for flag, (key, _) in INTERACTION_FLAGS.items() if getattr(args, flag.replace('-', '_'))]
    if selected and not args.all_interactions:
        print(f"Keeping selected interaction types: {', '.join(selected)}")
        analyzer.interactions = {k: v for k, v in analyzer.interactions.items() if k in selected}

    if not any(analyzer.interactions.values()):
        print("No interactions found - nothing to write.")
        return 0

    everything = args.all_outputs
    if args.html_report or everything:
        analyzer.generate_full_report(prefix)  # includes CSVs, interface reports and dashboard
    else:
        if args.report:
            analyzer.generate_report(f"{prefix}_report.csv")
        if args.residue_summary:
            from .reports import generator
            generator.export_to_csv(generator.create_residue_summary(analyzer.interactions),
                                    f"{prefix}_residue_summary.csv")
        if args.map:
            analyzer.create_interaction_maps(prefix)
        if args.interface_report:
            analyzer.create_interface_reports(prefix)
        if args.contacts_3d:
            analyzer.create_contact_views(prefix)
        if args.dashboard:
            analyzer.create_dashboard(f"{prefix}_dashboard.png")

    if args.network or everything:
        analyzer.create_interaction_network(f"{prefix}_network.png")
    if args.plot_3d or everything:
        analyzer.visualize_3d(f"{prefix}_3d.html")
    if args.export_vis or everything:
        vis_files = analyzer.export_visualization_scripts(prefix)
        print("\nExported visualization files:")
        for program, filename in vis_files.items():
            print(f" - {program}: {filename}")

    if args.diagrams:
        diag_files = analyzer.create_diagrams(
            args.diagrams, output_prefix=prefix,
            color_scheme=args.color_scheme, confidence_file=args.confidence,
            dpi=args.dpi,
        )
        print(f"\nGenerated {len(diag_files)} extended diagram(s):")
        for k, v in diag_files.items():
            print(f" - {k}: {v}")

    if args.compare:
        diff_files = analyzer.compare_with(
            args.compare, output_prefix=prefix,
            chains=args.chains, distance_cutoff=args.distance_cutoff,
            include_intrachain=args.include_intrachain,
            color_scheme=args.color_scheme, dpi=args.dpi,
        )
        print(f"\nGenerated {len(diff_files)} interface difference diagram(s):")
        for k, v in diff_files.items():
            print(f" - {k}: {v}")

    if args.pub_figure:
        pub_files = analyzer.create_pub_figure(
            output_prefix=prefix, journal=args.journal,
            confidence_file=args.confidence, color_scheme=args.color_scheme,
            dpi=args.dpi,
        )
        print(f"\nGenerated {len(pub_files)} publication plate(s) ({args.journal}):")
        for pair, info in pub_files.items():
            print(f" - {pair}: {info['figure']} (caption: {info['caption']})")

    if args.export:
        exp_files = analyzer.export_extra(
            args.export, output_prefix=prefix, color_scheme=args.color_scheme,
        )
        print(f"\nExported {len(exp_files)} portable representation(s):")
        for k, v in exp_files.items():
            print(f" - {k}: {v}")

    if args.statistics or everything:
        stats = analyzer.get_interaction_statistics()
        lines = ["Interaction Statistics:", f"Total interactions: {stats['total_interactions']}", "",
                 "Interactions by type:"]
        lines += [f"  - {k}: {v}" for k, v in stats['by_type'].items()]
        lines += ["", "Average distances:"]
        lines += [f"  - {k}: {v:.2f}Å" for k, v in stats['avg_distances'].items()]
        lines += ["", "Most interactive residues:"]
        residues = [f"  - {k}: {v} interactions" for k, v in stats['residue_frequencies'].items()]
        print("\n" + "\n".join(lines + residues[:10]))
        with open(f"{prefix}_stats.txt", 'w') as f:
            f.write("\n".join(lines + residues) + "\n")
        print(f"Statistics saved to {prefix}_stats.txt")

    print("Analysis complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
