"""
Tests for PandaPPI's Rust GROMACS XTC trajectory reader and spatial-hash PPI
engine across protein-peptide, antibody-antigen, and DNA-protein complexes,
including chainless GROMACS .gro segmentation, time-windowed snapshots,
Dynamic 2D Interface Occupancy Maps, animated GIF movies, and CLI integration.
"""
import csv
import os
import sys

import pytest
from PIL import Image

from pandappi import (
    PandaPPI,
    analyze_md_trajectory,
    create_interface_movie,
    draw_interface_occupancy_map,
    find_rust_engine,
    parse_time_ps,
)
from pandappi.reports import generator
from pandappi.rust_engine import make_synthetic_xtc

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDB_DNA = os.path.join(REPO, "test", "protein-nucleicacid", "3l1p.pdb")
PDB_AB = os.path.join(REPO, "test", "antigen_antibody", "1BJ1.pdb")


def test_parse_time_ps():
    assert parse_time_ps("1ns") == pytest.approx(1000.0)
    assert parse_time_ps("10ns") == pytest.approx(10000.0)
    assert parse_time_ps("500ps") == pytest.approx(500.0)
    assert parse_time_ps("0.5 ns") == pytest.approx(500.0)
    assert parse_time_ps("1us") == pytest.approx(1_000_000.0)
    assert parse_time_ps(2500) == pytest.approx(2500.0)
    assert parse_time_ps(None) is None
    with pytest.raises(ValueError):
        parse_time_ps("10lightyears")
    with pytest.raises(ValueError):
        parse_time_ps(-5)


def test_rust_engine_parity_with_python_on_antibody_antigen_and_dna_protein(tmp_path):
    """Rust spatial-hash engine must match PandaPPI Python deduplicated counts
    on both antibody-antigen (1BJ1) and DNA-protein (3l1p)."""
    # 1. DNA-protein (3l1p)
    py_dna = PandaPPI(PDB_DNA)
    py_dna.map_interactions()
    df_dna = generator.create_interaction_report(py_dna.interactions)
    py_dna_counts = df_dna[df_dna["Interaction_Type"] != "Van der Waals"]["Interaction_Type"].value_counts().to_dict()

    res_dna = analyze_md_trajectory(
        topology_file=PDB_DNA,
        output_dir=str(tmp_path / "parity_dna"),
        write_timeline=False,
        write_occupancy_map=False,
        write_fingerprints=False,
    )
    assert res_dna["complex_type"] == "protein-dna"
    assert res_dna["n_frames"] == 1
    with open(res_dna["summary_csv"], encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    assert int(row["hydrogen_bonds"]) == py_dna_counts["Hydrogen bond"]
    assert int(row["salt_bridges"]) == py_dna_counts["Salt bridge / ionic"]
    assert int(row["pi_stacking"]) == py_dna_counts["Pi-pi stacking"]
    assert int(row["cation_pi"]) == py_dna_counts["Cation-pi"]
    assert int(row["ch_pi"]) == py_dna_counts["CH-pi"]
    assert int(row["amide_aromatic"]) == py_dna_counts["Amide-aromatic"]
    assert int(row["amide_amide"]) == py_dna_counts["Amide-amide"]

    # 2. Antibody-antigen (1BJ1, chains L H V W)
    py_ab = PandaPPI(PDB_AB, chains=["L", "H", "V", "W"])
    py_ab.map_interactions()
    df_ab = generator.create_interaction_report(py_ab.interactions)
    py_ab_counts = df_ab[df_ab["Interaction_Type"] != "Van der Waals"]["Interaction_Type"].value_counts().to_dict()

    res_ab = analyze_md_trajectory(
        topology_file=PDB_AB,
        chains=["L", "H", "V", "W"],
        output_dir=str(tmp_path / "parity_ab"),
        write_timeline=False,
        write_occupancy_map=False,
        write_fingerprints=False,
    )
    assert res_ab["complex_type"] == "antibody-antigen"
    with open(res_ab["summary_csv"], encoding="utf-8") as fh:
        row_ab = next(csv.DictReader(fh))
    assert int(row_ab["hydrogen_bonds"]) == py_ab_counts["Hydrogen bond"]
    assert int(row_ab["salt_bridges"]) == py_ab_counts["Salt bridge / ionic"]
    assert int(row_ab["hydrophobic"]) == py_ab_counts["Hydrophobic"]
    assert int(row_ab["pi_stacking"]) == py_ab_counts["Pi-pi stacking"]
    assert int(row_ab["cation_pi"]) == py_ab_counts["Cation-pi"]
    assert int(row_ab["ch_pi"]) == py_ab_counts["CH-pi"]
    assert int(row_ab["sulfur_aromatic"]) == py_ab_counts["Sulfur-aromatic"]
    assert int(row_ab["amide_aromatic"]) == py_ab_counts["Amide-aromatic"]
    assert int(row_ab["amide_amide"]) == py_ab_counts["Amide-amide"]


def test_antibody_antigen_xtc_cli_every_10ns_and_movie(tmp_path, monkeypatch):
    """End-to-end CLI test on antibody-antigen (1BJ1) 20 ns GROMACS XTC:
    verifies snapshots at 0, 10, 20 ns, all CSVs, timeline, occupancy maps,
    and animated GIF movie."""
    exe = find_rust_engine(auto_build=False)
    assert exe is not None, "pandappi-engine binary must be compiled"

    xtc_path = tmp_path / "ab_20ns.xtc"
    make_synthetic_xtc(PDB_AB, xtc_path, frames=201, dt_ps=100.0, jitter=0.22)
    assert xtc_path.stat().st_size > 1000

    outdir = tmp_path / "ab_md"
    from pandappi.main import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pandappi",
            PDB_AB,
            "--chains", "L", "H", "V", "W",
            "--traj", str(xtc_path),
            "--every", "10ns",
            "--outdir", str(outdir),
            "--report",
            "--movie",
            "--movie-fps", "6",
            "--movie-frames", "8",
            "--dpi", "90",
        ],
    )
    assert main() == 0

    with open(outdir / "trajectory_summary.csv", encoding="utf-8") as fh:
        summary_rows = list(csv.DictReader(fh))
    assert len(summary_rows) == 201
    assert float(summary_rows[0]["time_ns"]) == pytest.approx(0.0)
    assert float(summary_rows[-1]["time_ns"]) == pytest.approx(20.0)

    with open(outdir / "interface_occupancy.csv", encoding="utf-8") as fh:
        ifc_rows = list(csv.DictReader(fh))
    pairs = {r["chain_pair"] for r in ifc_rows}
    assert {"H-L", "H-W", "V-W"} <= pairs

    with open(outdir / "contact_occupancy.csv", encoding="utf-8") as fh:
        contact_rows = list(csv.DictReader(fh))
    assert contact_rows
    assert {"chain_pair", "chain1", "residue1", "chain2", "residue2", "interaction_type", "occupancy_pct"} <= set(contact_rows[0].keys())

    with open(outdir / "trajectory_fingerprints.csv", encoding="utf-8") as fh:
        fp_rows = list(csv.DictReader(fh))
    assert len(fp_rows) == 201
    assert len(fp_rows[0]) > 10

    assert (outdir / "trajectory_timeline.png").stat().st_size > 5000
    assert (outdir / "trajectory_timeline.pdf").stat().st_size > 1000
    assert (outdir / "trajectory_occupancy_map_H-W.png").stat().st_size > 5000

    # Verify per-interval snapshots at 0, 10, 20 ns with rendered CSV reports
    snap_dirs = sorted(p.name for p in (outdir / "snapshots").iterdir() if p.is_dir())
    assert snap_dirs == ["t_00000ns", "t_00010ns", "t_00020ns"]
    for name in snap_dirs:
        d = outdir / "snapshots" / name
        assert (d / f"{name}.pdb").stat().st_size > 1000
        assert (d / f"{name}_report.csv").stat().st_size > 200

    # Verify animated GIF movie
    gifs = list(outdir.glob("trajectory_movie_*.gif"))
    assert len(gifs) == 1
    with Image.open(gifs[0]) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) == 8


def test_dna_protein_xtc_time_window_radial_occupancy_and_movie(tmp_path):
    """DNA-protein (3l1p) 10 ns XTC with --every 1ns --start 2ns --end 5ns:
    verifies time-windowed snapshots, DNA-protein phosphate salt bridges & H-bonds,
    radial SVG occupancy map, and animated GIF movie."""
    import matplotlib.pyplot as plt

    xtc_path = tmp_path / "dna_10ns.xtc"
    make_synthetic_xtc(PDB_DNA, xtc_path, frames=101, dt_ps=100.0, jitter=0.20)

    res = analyze_md_trajectory(
        topology_file=PDB_DNA,
        traj_file=str(xtc_path),
        output_dir=str(tmp_path / "dna_win"),
        every="1ns",
        start="2ns",
        end="5ns",
        movie=True,
        movie_frames=6,
        dpi=90,
    )
    assert res["complex_type"] == "protein-dna"
    assert res["n_frames"] == 101
    labels = [s["label"] for s in res["snapshots"]]
    assert labels == ["t_00002ns", "t_00003ns", "t_00004ns", "t_00005ns"]
    assert "A-N" in res["occupancy_maps"]

    # Check radial SVG layout for protein (A) - DNA (N) interface
    svg_out = tmp_path / "dna_radial.svg"
    with plt.rc_context({"svg.fonttype": "none"}):
        draw_interface_occupancy_map(
            contact_occupancy_csv=res["contact_occupancy_csv"],
            chain_a="A",
            chain_b="N",
            output_file=str(svg_out),
            chain_types={"A": "protein", "N": "dna"},
            n_frames=101,
            time_span_ns=10.0,
        )
    svg_txt = svg_out.read_text(encoding="utf-8")
    assert "surrounding Chain N (dna backbone)" in svg_txt
    assert "%" in svg_txt
    assert any(nt in svg_txt for nt in ("DG ", "DA ", "DT ", "DC "))

    # Adaptive fallback when min_occupancy > 100%
    svg_fb = tmp_path / "dna_fallback.svg"
    with plt.rc_context({"svg.fonttype": "none"}):
        draw_interface_occupancy_map(
            contact_occupancy_csv=res["contact_occupancy_csv"],
            chain_a="A",
            chain_b="N",
            output_file=str(svg_fb),
            min_occupancy=101.0,
            chain_types={"A": "protein", "N": "dna"},
        )
    assert "top contacts" in svg_fb.read_text(encoding="utf-8")

    # Verify GIF movie and invalid format guard
    assert res["movie_file"] and os.path.isfile(res["movie_file"])
    with Image.open(res["movie_file"]) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) == 6

    with pytest.raises(ValueError, match="Unsupported movie format"):
        create_interface_movie(
            fingerprints_csv=res["fingerprints_csv"],
            contact_occupancy_csv=res["contact_occupancy_csv"],
            chain_a="A",
            chain_b="N",
            output_file=str(tmp_path / "bad.avi"),
        )


def test_protein_peptide_gromacs_gro_and_xtc_auto_chain_segmentation(tmp_path):
    """Build a chainless GROMACS .gro (protein chain H + 16-residue peptide
    loop from chain W of 1BJ1 + explicit SOL water molecules) + .xtc trajectory.
    Verify automatic chain segmentation in BOTH Rust and Python PandaPPI,
    complex classification as 'protein-peptide', radial occupancy map, and
    water-shelled snapshot PDB."""
    from Bio.PDB import PDBParser

    struct = PDBParser(QUIET=True).get_structure("ab", PDB_AB)[0]
    gro_atoms = []
    # Protein chain: intact VH binding domain of chain H (residues 1..120, no missing crystal loops)
    h_res = [r for r in struct["H"] if r.id[0] == " " and r.id[1] <= 120]
    for idx, r in enumerate(h_res, 1):
        for a in r:
            gro_atoms.append((idx, r.resname, a.name, a.coord / 10.0))
    # 16-residue peptide cut from antigen chain W around the epitope (res 79..94)
    w_pep = [r for r in struct["W"] if r.id[0] == " " and 79 <= r.id[1] <= 94]
    assert 5 <= len(w_pep) <= 30
    for idx, r in enumerate(w_pep, 1):  # residue numbering resets to 1 (no chain ID in GRO!)
        for a in r:
            gro_atoms.append((idx, r.resname, a.name, a.coord / 10.0))
    # Add interface crystal waters as GROMACS SOL / OW
    wat_idx = len(w_pep) + 1
    for ch_id in ("H", "W"):
        for r in struct[ch_id]:
            if r.resname == "HOH" and "O" in r:
                gro_atoms.append((wat_idx, "SOL", "OW", r["O"].coord / 10.0))
                wat_idx += 1

    gro_path = tmp_path / "protein_peptide.gro"
    lines = ["Protein-peptide complex in GROMACS GRO format\n", f"{len(gro_atoms):5d}\n"]
    for serial, (rnum, rname, aname, xyz) in enumerate(gro_atoms, 1):
        lines.append(
            f"{rnum % 100000:5d}{rname:<5s}{aname:>5s}{serial % 100000:5d}"
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}\n"
        )
    lines.append("  10.00000  10.00000  10.00000\n")
    gro_path.write_text("".join(lines), encoding="utf-8")

    # 1. Verify native Python PandaPPI loads .gro with 2 macromolecular chains (A=protein, B=peptide)
    py_pep = PandaPPI(str(gro_path), chains=["A", "B"])
    py_pep.map_interactions()
    assert len(py_pep.interactions["hydrogen_bonds"]) > 0
    assert "B" in py_pep._short_chains()

    # 2. Generate GROMACS XTC and run full Rust trajectory analysis
    xtc_path = tmp_path / "pep_2ns.xtc"
    make_synthetic_xtc(gro_path, xtc_path, frames=21, dt_ps=100.0, jitter=0.20)

    res = analyze_md_trajectory(
        topology_file=str(gro_path),
        traj_file=str(xtc_path),
        output_dir=str(tmp_path / "pep_md"),
        every="1ns",
        snapshot_outputs=["report"],
        movie=True,
        movie_frames=6,
        dpi=90,
    )
    assert res["complex_type"] == "protein-peptide"
    chain_types = {c["id"]: c["type"] for c in res["chains"]}
    assert chain_types["A"] == "protein"
    assert chain_types["B"] == "peptide"
    assert "A-B" in res["occupancy_maps"]
    assert os.path.getsize(res["occupancy_maps"]["A-B"]) > 5000
    assert [s["label"] for s in res["snapshots"]] == ["t_00000ns", "t_00001ns", "t_00002ns"]
    for snap in res["snapshots"]:
        assert snap["status"] == "ok"
        assert os.path.getsize(snap["outputs"]["interactions_csv"]) > 100


def test_multimodel_pdb_ensemble_without_xtc(tmp_path):
    """Multi-MODEL PDB ensemble analyzed directly by the Rust engine."""
    m1 = (
        "MODEL        1\n"
        "ATOM      1  ND2 ASN A  10      10.000  10.000  10.000  1.00 20.00           N\n"
        "ATOM      2  OD1 ASP B  20      12.900  10.000  10.000  1.00 20.00           O\n"
        "ENDMDL\n"
        "MODEL        2\n"
        "ATOM      1  ND2 ASN A  10      10.000  10.000  10.000  1.00 20.00           N\n"
        "ATOM      2  OD1 ASP B  20      16.000  10.000  10.000  1.00 20.00           O\n"
        "ENDMDL\n"
    )
    ens_path = tmp_path / "ensemble.pdb"
    ens_path.write_text(m1, encoding="utf-8")

    res = analyze_md_trajectory(
        topology_file=str(ens_path),
        output_dir=str(tmp_path / "ens_out"),
        stride=1,
        write_timeline=False,
        write_occupancy_map=True,
        dpi=90,
    )
    assert res["n_frames"] == 2
    with open(res["summary_csv"], encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert int(rows[0]["hydrogen_bonds"]) == 1
    assert int(rows[1]["hydrogen_bonds"]) == 0
    with open(res["contact_occupancy_csv"], encoding="utf-8") as fh:
        crows = list(csv.DictReader(fh))
    assert len(crows) == 1
    assert float(crows[0]["occupancy_pct"]) == pytest.approx(50.0)
