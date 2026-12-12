"""
Comprehensive test suite for PandaPPI extended figure styles (Phase 1 & Phase 2),
unified color themes, interface comparison, publication plates, AF3/Boltz/Chai
confidence loading, portable exporters, and MD Circos chord movies.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pandappi import (
    COLOR_SCHEMES,
    JOURNAL_PRESETS,
    PandaPPI,
    analyze_md_trajectory,
    attribute_interface_energies,
    compare_interfaces,
    compute_interface_lattice,
    compute_interface_spectrum,
    create_chord_movie,
    detect_interface_hydration,
    draw_chord_diagram,
    draw_contact_flow,
    draw_contact_matrix,
    draw_difference_diagram,
    draw_energy_attribution,
    draw_geometry_check,
    draw_hydration_map,
    draw_interface_atlas,
    draw_interface_lattice,
    draw_interface_section,
    draw_interface_spectrum,
    draw_occupancy_chord,
    draw_pub_figure,
    draw_sequence_track,
    export_interactive_network_html,
    export_plotly,
    export_tikz,
    export_vega_lite,
    load_color_scheme,
    load_confidence,
)
from pandappi.reports import generator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DNA_PDB = os.path.join(ROOT, "test", "protein-nucleicacid", "3l1p.pdb")
AB_PDB = os.path.join(ROOT, "test", "antigen_antibody", "1BJ1.pdb")


@pytest.fixture(scope="module")
def dna_analyzer():
    p = PandaPPI(DNA_PDB, chains=["A", "N"])
    p.map_interactions()
    return p


@pytest.fixture(scope="module")
def dna_df(dna_analyzer):
    return generator.create_interaction_report(dna_analyzer.interactions)


@pytest.fixture(scope="module")
def ab_analyzer():
    p = PandaPPI(AB_PDB, chains=["H", "L", "W"])
    p.map_interactions()
    return p


@pytest.fixture(scope="module")
def ab_df(ab_analyzer):
    return generator.create_interaction_report(ab_analyzer.interactions)


def test_color_schemes_and_custom_json(tmp_path):
    for name in COLOR_SCHEMES:
        theme = load_color_scheme(name)
        assert theme["name"] == name
        assert "type_colours" in theme and "class_fills" in theme
        assert len(theme["chains"]) >= 4
    assert load_color_scheme("dark")["is_dark"] is True
    assert load_color_scheme("publication")["is_dark"] is False

    custom = tmp_path / "my_theme.json"
    custom.write_text(json.dumps({
        "paper": "#101820",
        "ink": "#FFFFFF",
        "type_colours": {"Hydrogen bond": "#FF00AA"},
    }))
    loaded = load_color_scheme(str(custom))
    assert loaded["is_dark"] is True
    assert loaded["type_colours"]["Hydrogen bond"] == "#FF00AA"

    with pytest.raises(ValueError):
        load_color_scheme("nonexistent_palette")


def test_phase1_chord_and_contact_plots(dna_analyzer, dna_df, tmp_path):
    chord_png = str(tmp_path / "chord.png")
    assert draw_chord_diagram(dna_df, chord_png, color_scheme="publication") == chord_png
    assert os.path.getsize(chord_png) > 5000
    assert os.path.getsize(str(tmp_path / "chord.pdf")) > 1000
    assert os.path.getsize(str(tmp_path / "chord.html")) > 2000

    mat_png = str(tmp_path / "matrix.png")
    assert draw_contact_matrix(dna_df, "A", "N", mat_png, color_scheme="colorblind") == mat_png
    assert os.path.getsize(mat_png) > 4000

    seq_png = str(tmp_path / "seq.png")
    assert draw_sequence_track(dna_analyzer.structure, dna_df, seq_png, color_scheme="dark") == seq_png
    assert os.path.getsize(seq_png) > 4000

    flow_png = str(tmp_path / "flow.png")
    assert draw_contact_flow(dna_df, "A", "N", flow_png, color_scheme="monochrome") == flow_png
    assert os.path.getsize(flow_png) > 4000

    geom_png = str(tmp_path / "geom.png")
    assert draw_geometry_check(dna_df, geom_png, color_scheme="default") == geom_png
    assert os.path.getsize(geom_png) > 4000


def test_energy_attribution_additive_identity(dna_analyzer, tmp_path):
    res = attribute_interface_energies(dna_analyzer.structure, "A", "N", cutoff=8.0)
    assert res is not None
    sum_a = sum(v["total"] for v in res["chain_a"].values())
    sum_b = sum(v["total"] for v in res["chain_b"].values())
    sum_p = sum(res["pairs"].values())
    # Exact additive identity: E_total == sum(E_a) == sum(E_b) == sum(E_pairs)
    assert np.isclose(res["total"], sum_a, atol=1e-6)
    assert np.isclose(res["total"], sum_b, atol=1e-6)
    assert np.isclose(res["total"], sum_p, atol=1e-6)
    assert res["total"] < 0.0  # DNA-protein complex is net stabilizing

    out_png = str(tmp_path / "energy.png")
    assert draw_energy_attribution(dna_analyzer.structure, "A", "N", out_png, color_scheme="publication") == out_png
    assert os.path.getsize(out_png) > 5000
    assert os.path.getsize(str(tmp_path / "energy.html")) > 1000


def test_difference_diagram_and_mutation_annotation(dna_df, tmp_path):
    # Create a synthetic mutant DataFrame: mutate ARG 49 -> ALA 49, drop one specific contact, and add one gained contact
    import pandas as pd
    mut_df = dna_df.copy()
    mask_arg49_1 = (mut_df["Chain1"] == "A") & (mut_df["Residue1"] == "ARG 49")
    mask_arg49_2 = (mut_df["Chain2"] == "A") & (mut_df["Residue2"] == "ARG 49")
    assert mask_arg49_1.any() or mask_arg49_2.any()
    mut_df.loc[mask_arg49_1, "Residue1"] = "ALA 49"
    mut_df.loc[mask_arg49_2, "Residue2"] = "ALA 49"
    # Drop all specific contacts of the first non-ARG-49 residue on chain A to create a lost contact
    spec = mut_df[(mut_df["Interaction_Type"] != "Van der Waals") & (mut_df["Chain1"] == "A") & (mut_df["Residue1"] != "ALA 49")]
    lost_res = spec["Residue1"].iloc[0]
    mut_df = mut_df[~((mut_df["Chain1"] == "A") & (mut_df["Residue1"] == lost_res))].copy()
    # Add one synthetic gained contact
    extra = mut_df[mut_df["Interaction_Type"] != "Van der Waals"].iloc[[0]].copy()
    extra["Residue1"] = "LYS 52"
    extra["Residue2"] = "DG 12"
    extra["Interaction_Type"] = "Salt bridge / ionic"
    mut_df = pd.concat([mut_df, extra], ignore_index=True)

    diff = compare_interfaces(dna_df, mut_df, "A", "N")
    assert diff["n_both"] > 0
    assert diff["n_only_a"] >= 1
    assert diff["n_only_b"] >= 1
    assert any("ARG/ALA" in row["left"] for row in diff["rows"])

    diff_png = str(tmp_path / "diff.png")
    assert draw_difference_diagram(dna_df, mut_df, "A", "N", diff_png, label_a="WT", label_b="R49A") == diff_png
    assert os.path.getsize(diff_png) > 5000


def test_phase2_section_atlas_hydration_spectrum_lattice(dna_analyzer, dna_df, ab_analyzer, ab_df, tmp_path):
    # Section & Atlas on DNA-protein complex
    sec_png = str(tmp_path / "section.png")
    assert draw_interface_section(dna_analyzer.structure, dna_df, "A", "N", sec_png, color_scheme="publication") == sec_png
    assert os.path.getsize(sec_png) > 5000
    assert os.path.getsize(str(tmp_path / "section.html")) > 2000

    atl_png = str(tmp_path / "atlas.png")
    assert draw_interface_atlas(dna_analyzer.structure, dna_df, "A", "N", atl_png, color_scheme="dark") == atl_png
    assert os.path.getsize(atl_png) > 5000
    assert os.path.getsize(str(tmp_path / "atlas.html")) > 2000

    # Hydration network on 1BJ1 (which contains crystallographic HOH waters)
    hyd = detect_interface_hydration(ab_analyzer.structure, "H", "W", hbond_cutoff=3.5)
    assert hyd["total_waters"] > 0
    hyd_png = str(tmp_path / "hydration.png")
    assert draw_hydration_map(ab_analyzer.structure, ab_df, "H", "W", hyd_png, color_scheme="colorblind") == hyd_png
    assert os.path.getsize(hyd_png) > 4000

    # Spectrum with ΔSASA & synthetic confidence
    buried = dna_analyzer.buried_surface("A", "N")
    spec_data = compute_interface_spectrum(dna_analyzer.structure, dna_df, "A", "N", buried=buried)
    assert spec_data is not None and len(spec_data["rows"]) > 0
    spec_png = str(tmp_path / "spectrum.png")
    assert draw_interface_spectrum(
        dna_analyzer.structure, dna_df, "A", "N", spec_png, buried=buried, color_scheme="publication"
    ) == spec_png
    assert os.path.getsize(spec_png) > 5000
    assert os.path.getsize(str(tmp_path / "spectrum.html")) > 1000

    # 1 Å Cartesian cavity lattice
    lat_data = compute_interface_lattice(ab_analyzer.structure, "H", "W")
    assert lat_data is not None
    assert lat_data["total_void_vol"] >= 0.0
    lat_png = str(tmp_path / "lattice.png")
    assert draw_interface_lattice(ab_analyzer.structure, ab_df, "H", "W", lat_png, color_scheme="default") == lat_png
    assert os.path.getsize(lat_png) > 5000


def test_confidence_and_pub_figure(dna_analyzer, dna_df, tmp_path):
    # Synthetic AF3/Boltz-style confidence JSON
    conf_json = tmp_path / "af3_summary.json"
    conf_json.write_text(json.dumps({
        "iptm": 0.87,
        "ptm": 0.91,
        "ranking_score": 0.88,
        "interface_pae": 3.4,
        "per_residue_plddt": {"N:10": 93.2, "N:11": 89.5, "N:12": 91.0, "A:49": 96.1},
    }))
    conf = load_confidence(dna_analyzer.structure, str(conf_json))
    assert conf["iptm"] == pytest.approx(0.87)
    assert conf["ptm"] == pytest.approx(0.91)
    assert conf["interface_pae"] == pytest.approx(3.4)
    assert conf["per_residue_plddt"][("N", 10)] == pytest.approx(93.2)

    for j in ("nature", "science", "cell", "acs", "jmc"):
        assert j in JOURNAL_PRESETS

    pub_png = str(tmp_path / "pub_nature.png")
    res = draw_pub_figure(
        dna_analyzer.structure, dna_df, "A", "N", pub_png,
        buried=dna_analyzer.buried_surface("A", "N"),
        confidence=conf,
        journal="nature",
        structure_name="3L1P",
        color_scheme="publication",
    )
    assert res is not None
    assert os.path.getsize(res["figure"]) > 5000
    assert os.path.getsize(res["pdf"]) > 1000
    caption_txt = open(res["caption"], encoding="utf-8").read()
    assert "ipTM = 0.87" in caption_txt
    assert "NATURE" in caption_txt


def test_portable_exporters(dna_df, tmp_path):
    net_html = str(tmp_path / "net.html")
    assert export_interactive_network_html(dna_df, net_html, color_scheme="dark") == net_html
    txt = open(net_html, encoding="utf-8").read()
    assert "<svg" in txt and "downloadSVG" in txt

    tex = str(tmp_path / "iface.tex")
    assert export_tikz(dna_df, "A", "N", tex) == tex
    tex_txt = open(tex, encoding="utf-8").read()
    assert "\\begin{tikzpicture}" in tex_txt and "\\definecolor" in tex_txt

    vl = str(tmp_path / "contacts.vl.json")
    assert export_vega_lite(dna_df, vl) == vl
    vl_data = json.loads(open(vl, encoding="utf-8").read())
    assert "vega-lite/v5" in vl_data["$schema"]
    assert len(vl_data["data"]["values"]) > 0

    pl = str(tmp_path / "contacts.plotly.json")
    pl_res = export_plotly(dna_df, pl, color_scheme="colorblind")
    assert os.path.getsize(pl_res["json"]) > 200
    assert os.path.getsize(pl_res["html"]) > 200


def test_md_occupancy_chord_and_chord_movie(tmp_path):
    # Build a tiny 4-frame multi-MODEL PDB ensemble from 3l1p.pdb (chains A & N)
    lines = []
    with open(DNA_PDB, encoding="utf-8") as fh:
        atom_lines = [ln for ln in fh if ln.startswith("ATOM") and ln[21] in ("A", "N")]
    ens_pdb = tmp_path / "ens.pdb"
    with open(ens_pdb, "w", encoding="utf-8") as fh:
        for m in range(1, 5):
            fh.write(f"MODEL        {m}\n")
            for ln in atom_lines:
                fh.write(ln)
            fh.write("ENDMDL\n")

    outdir = str(tmp_path / "md_out")
    res = analyze_md_trajectory(
        topology_file=str(ens_pdb),
        output_dir=outdir,
        stride=1,
        write_timeline=True,
        write_occupancy_map=True,
        write_occupancy_chord=True,
        chord_movie=True,
        movie_fps=4,
        movie_frames=4,
        color_scheme="dark",
    )
    assert res["occupancy_chord"] and os.path.getsize(res["occupancy_chord"]) > 5000
    assert res["chord_movie_file"] and os.path.getsize(res["chord_movie_file"]) > 5000


def test_core_api_and_cli_end_to_end(tmp_path):
    prefix = str(tmp_path / "cli_out")
    cmd = [
        sys.executable, "-m", "pandappi.main",
        DNA_PDB,
        "--chains", "A", "N",
        "--diagrams", "chord", "matrix", "geometry", "energy", "section",
        "--color-scheme", "colorblind",
        "--pub-figure", "--journal", "science",
        "--export", "network", "tikz", "vega", "plotly",
        "-o", prefix,
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    assert "Analysis complete!" in proc.stdout
    for fname in (
        "cli_out_chord.png",
        "cli_out_chord.html",
        "cli_out_matrix_A-N.png",
        "cli_out_geometry.png",
        "cli_out_energy_A-N.png",
        "cli_out_section_A-N.png",
        "cli_out_pub_science_A-N.png",
        "cli_out_pub_science_A-N_caption.txt",
        "cli_out_network_interactive.html",
        "cli_out_tikz_A-N.tex",
        "cli_out_contacts.vl.json",
        "cli_out_contacts.plotly.json",
    ):
        fpath = tmp_path / fname
        assert fpath.is_file() and fpath.stat().st_size > 200, f"Missing or empty: {fname}"
