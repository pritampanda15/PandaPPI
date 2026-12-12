<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/logo/pandappi-logo-dark.svg?v=2.2.0">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/logo/pandappi-logo.svg?v=2.2.0">
    <img src="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/logo/pandappi-logo.svg?v=2.2.0" alt="PandaPPI" width="260">
  </picture>
</p>

<p align="center">
  <b>P</b>rotein <b>AND</b> protein/nucleic-acid/antibody <b>I</b>nterface mapper:
  static complexes &amp; Rust-accelerated GROMACS MD trajectories in one command.
</p>

<p align="center">
  <a href="https://pypi.org/project/pandappi/"><img src="https://img.shields.io/pypi/v/pandappi" alt="PyPI version"></a>
  <a href="https://github.com/pritampanda15/PandaPPI/actions/workflows/ci.yml"><img src="https://github.com/pritampanda15/PandaPPI/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-3776ab?logo=python&logoColor=white" alt="Python 3.9 or newer">
  <a href="https://github.com/pritampanda15/PandaPPI/blob/main/LICENSE"><img src="https://img.shields.io/github/license/pritampanda15/PandaPPI" alt="MIT license"></a>
  <a href="https://github.com/pritampanda15/PandaPPI/commits/main"><img src="https://img.shields.io/github/last-commit/pritampanda15/PandaPPI" alt="Last commit"></a>
  <a href="https://github.com/pritampanda15/PandaPPI/issues"><img src="https://img.shields.io/github/issues/pritampanda15/PandaPPI" alt="Open issues"></a>
  <a href="https://github.com/pritampanda15/PandaPPI/stargazers"><img src="https://img.shields.io/github/stars/pritampanda15/PandaPPI?style=social" alt="GitHub stars"></a>
  <a href="https://github.com/pritampanda15/PandaPPI/network/members"><img src="https://img.shields.io/github/forks/pritampanda15/PandaPPI?style=social" alt="GitHub forks"></a>
</p>

**PandaPPI** reads a PDB file and maps the non-covalent contacts between its chains: protein-protein, antibody-antigen, protein-peptide and protein-nucleic acid. One command gives you publication-style figures and tables for every interface in the structure.

```bash
pandappi complex.pdb --all-outputs -o results
```

<p align="center">
  <a href="https://github.com/pritampanda15/PandaPPI/blob/main/docs/pandappi_demo.mp4"><img src="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/docs/pandappi_demo.gif" alt="30-second demo: pandappi run on a peptide, a protein-DNA complex and an antibody-antigen complex, each command followed by the figures it writes" width="800"></a>
</p>
<p align="center"><sub>30-second demo. Click it for the <a href="https://github.com/pritampanda15/PandaPPI/blob/main/docs/pandappi_demo.mp4">full-resolution video with sound</a>.</sub></p>

## Contents

- [What you get](#what-you-get)
- [Install](#install)
- [Quick start](#quick-start)
- [Outputs](#outputs)
- [MD Trajectories (Rust GROMACS XTC Engine)](#md-trajectories-rust-gromacs-xtc-engine)
- [Python API](#python-api)
- [Interaction types](#interaction-types)
- [Command-line reference](#command-line-reference)
- [Citation](#citation)

## What you get

### Interface report

One page per chain pair. Panel **a** is the residue contact map, with a badge on each line for the interaction type. Panels **b** and **c** count the contacts and show their distances. Panel **d** shows which residue makes which kind of contact, and panel **e** ranks residues by the surface they bury on binding. The header gives the buried surface area of the interface and its closest hydrogen bond.

<p align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/test/antigen_antibody/antigen_antibody_interface_H-W.png" alt="Interface report for antibody heavy chain H and antigen chain W of 1BJ1: contact map, contacts by type, contact distances, residue profile and most buried residues" width="880">
</p>

### 3D contacts view

The same interface at atom level: side chains drawn from their real coordinates, the contacting atoms named, and each contact labelled with its true distance.

<p align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/test/antigen_antibody/antigen_antibody_contacts3d_H-W.png" alt="Atom-level contacts between antibody heavy chain H and antigen chain W: side chains as sticks, contacting atoms as labelled dots, contact lines with distances" width="820">
</p>

### Peptides and oligonucleotides

When one chain of a pair has 30 residues or fewer, the map switches to a radial layout: the short chain is drawn as a backbone in the centre, with its partner's residues around it.

<p align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/docs/peptide_map_example.png" alt="Radial map of a 16-residue peptide in the centre with antibody heavy-chain residues around it" width="760">
</p>

<sub>Example: a 16-residue antigen loop cut from 1BJ1 and treated as a peptide. A DNA strand drawn the same way is in <a href="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/test/protein-nucleicacid/protein_DNA_interface_A-N.png">the 3L1P example</a>.</sub>

### Summary dashboard

The whole structure at a glance: contacts by type, which chains touch, distance distributions and hotspot residues.

<p align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/test/antigen_antibody/antigen_antibody_dashboard.png" alt="Dashboard: interaction counts by type, chain contact matrix, distance distributions and hotspot residues" width="820">
</p>

### Publication-ready figures

Every figure follows Nature figure conventions, so it can go into a manuscript without redrawing:

- 183 mm wide (double column), with 5-7 pt Arial/Helvetica text and 8 pt bold lowercase panel letters.
- The NPG colour palette, with colour meaning the same thing in every panel: teal for polar contacts, red for charged, navy for aromatic, charcoal for apolar. Line style and the badge letter separate the types within a colour.
- Each figure is written twice: a 300 dpi PNG and a vector PDF with editable text, under the same name.

## Install

PandaPPI needs Python 3.9 or newer.

```bash
pip install pandappi
```

For the development version, install from GitHub:

```bash
pip install git+https://github.com/pritampanda15/PandaPPI.git
```

Dependencies (installed automatically): Biopython, NumPy, pandas, Matplotlib, NetworkX and py3Dmol.

## Quick start

Everything for an antibody-antigen complex, restricted to six chains:

```bash
pandappi 1BJ1.pdb --chains L H V W J K --all-outputs -o antigen_antibody
```

Only the interface reports and the 3D contacts views:

```bash
pandappi complex.pdb --interface-report --contacts-3d -o results
```

Only hydrogen bonds and salt bridges, as a table:

```bash
pandappi complex.pdb --hydrogen-bonds --salt-bridges --report -o polar
```

The input files for these examples, and every output they produce, are in [`test/`](https://github.com/pritampanda15/PandaPPI/tree/main/test).

## Outputs

`<prefix>` is whatever you pass to `-o` (default `pandappi`). Each `.png` figure below also comes as a vector `.pdf` with the same name.

| Flag | What it writes | File |
|------|----------------|------|
| `--interface-report` | Interface report per chain pair | `<prefix>_interface_<A>-<B>.png` |
| `--contacts-3d` | Atom-level contacts per chain pair | `<prefix>_contacts3d_<A>-<B>.png` |
| `--map` | Contact map only, per chain pair | `<prefix>_map_<A>-<B>.png` |
| `--dashboard` | Summary dashboard | `<prefix>_dashboard.png` |
| `--html-report` | One self-contained HTML page with all figures and tables, plus the text report, both CSVs, the dashboard, interface reports and 3D contacts views | `<prefix>_report.html`, `<prefix>_report.txt` |
| `--report` | Every interaction, one row each | `<prefix>_report.csv` |
| `--residue-summary` | Interaction counts per residue | `<prefix>_residue_summary.csv` |
| `--statistics` | Totals and average distances | `<prefix>_stats.txt` |
| `--network` | Residue interaction network | `<prefix>_network.png`, `<prefix>_network.gml` |
| `--3d-plot` | Interactive 3D viewer | `<prefix>_3d.html` |
| `--export-vis` | Scripts that rebuild the interface in PyMOL, ChimeraX, Chimera, VMD and Mol* | `<prefix>.pml`, `.cxc`, `.cmd`, `.tcl`, `.molj` |
| `--all-outputs` | All of the above | |

The interaction table has one row per contact:

| Interaction_Type | Chain1 | Residue1 | Atom1 | Chain2 | Residue2 | Atom2 | Distance_Å |
|---|---|---|---|---|---|---|---|
| Hydrogen bond | H | TYR 99 | OH | W | GLN 87 | O | 2.63 |

## MD Trajectories (Rust GROMACS XTC Engine)

PandaPPI includes a zero-dependency **Rust GROMACS XTC trajectory reader and spatial-hash PPI engine** (`pandappi-engine`, implementing the exact XDR / `xdrfile` 3dfcoord XTC & XTC64 codec with multi-core parallelism). It analyses **protein–protein**, **protein–peptide**, **antibody–antigen**, and **DNA/RNA–protein** MD trajectories directly from `.pdb` or GROMACS `.gro` + `.xtc` files (as well as multi-MODEL PDB ensembles) at thousands of frames per second — with automatic multi-chain segmentation for chainless `.gro` files.

```bash
# Antibody–antigen MD trajectory with snapshots every 10 ns + animated contact movie
pandappi 1BJ1.pdb --traj prod.xtc --chains L H V W --every 10ns --movie --outdir ab_md

# DNA–protein GROMACS trajectory (GRO + XTC; auto-segments protein & DNA chains)
pandappi system.gro --traj md.xtc --every 5ns --interface-report --outdir dna_md

# Protein–peptide trajectory over a specific time window
pandappi complex.pdb --traj prod.xtc --start 20ns --end 100ns --every 10ns --movie --outdir pep_md
```

Each trajectory run writes:

- `trajectory_summary.csv` — per-frame contact counts by interaction type and chain-pair interface
- `interface_occupancy.csv` — persistence (%) and contact statistics per chain pair (`H-W`, `A-N`, etc.)
- `residue_occupancy.csv` — per-residue contact persistence (%) and dominant interaction types
- `contact_occupancy.csv` — per residue-pair & interaction-type occupancy and mean distance
- `trajectory_fingerprints.csv` — ML-ready binary contact matrix across all frames
- `trajectory_timeline.png` (+ `.pdf`) — Nature-style three-panel overview (top residue occupancy, contact counts over time, per-interface trajectories)
- `trajectory_occupancy_map_<A>-<B>.png` (+ `.pdf`) — Dynamic 2D Interface Occupancy Map (radial layout for peptides & DNA/RNA strands, two-column layout for protein/antibody pairs)
- `trajectory_occupancy_chord.png` (+ `.html` with `--occupancy-chord`) — Multi-chain occupancy-weighted Circos chord diagram
- `trajectory_movie_<A>-<B>.gif` (or `.mp4` with `--movie`) — animated 2D contact movie with locked residue seats and live playhead sparkline
- `trajectory_chord_movie.gif` (or `.mp4` with `--chord-movie`) — animated multi-chain Circos chord movie synced to the trajectory timeline
- `snapshots/<label>/<label>.pdb` — compact water-shelled snapshots at `--every` / `--stride` intervals, optionally rendered with any static PandaPPI output flag (`--interface-report`, `--contacts-3d`, `--all-outputs`, etc.)

## Extended Publication Figure Styles, Themes & Exporters

<p align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/PandaPPI/main/docs/pandappi_all_figures.gif" alt="PandaPPI gallery of static and GROMACS MD trajectory figures" width="760">
</p>

PandaPPI supports 11 additional publication-grade figure styles (PNG at 300 dpi + editable vector PDF, plus offline HTML companions where noted), 5 unified color themes (`default`, `publication`, `colorblind`, `monochrome`, `dark`, or a custom JSON file), WT-vs-mutant comparison diagrams, journal-width publication plates with AlphaFold 3 / Boltz / Chai-1 confidence overlays, and portable exporters:

```bash
# Render selected styles (or "all") in any color scheme
pandappi 1BJ1.pdb --chains H L W --diagrams chord matrix sequence flow geometry energy section atlas hydration spectrum lattice --color-scheme colorblind -o ab_fig

# Compare two structures (e.g., WT vs mutant or apo vs holo)
pandappi wt.pdb --compare mutant.pdb --chains A N -o wt_vs_mut

# Journal-width 4-panel publication plate (nature / jmc / acs / science / cell) + caption + AF3/Boltz/Chai confidence
pandappi complex.pdb --pub-figure --journal nature --confidence summary_confidences.json -o fig1

# Export offline draggable HTML network, editable LaTeX/TikZ, Vega-Lite v5, and Plotly
pandappi 3l1p.pdb --export network tikz vega plotly -o dna_export
```

| Style / Mode | Flag | Description |
|---|---|---|
| Circos chord | `--diagrams chord` | Multi-chain interaction chord diagram (+ offline interactive HTML) |
| Contact matrix | `--diagrams matrix` | Chain A × Chain B distance bubble matrix with marginal histograms |
| Sequence track | `--diagrams sequence` | Collapsed multi-chain sequence tracks with 1-letter AA / 2-letter DNA codes |
| Contact flow | `--diagrams flow` | Alluvial / Sankey flow (`Chain A → Interaction Type → Chain B`) |
| Geometry check | `--diagrams geometry` | Contact distances vs. shaded canonical ideal ranges & outlier flags |
| Energy attribution | `--diagrams energy` | Additive AMBER ff14SB / nucleic interface energy hotspots + pairwise heatmap (+ HTML) |
| Tomographic section | `--diagrams section` | Rolling-probe (1.4 Å) Connolly SES cross-section & 1:1 Å longitudinal depth profile (+ HTML) |
| Orthographic atlas | `--diagrams atlas` | 3-view locked XY/YZ/XZ architectural elevation blueprint + telemetry card (+ HTML) |
| Hydration network | `--diagrams hydration` | 1st-shell bridging & 2nd-shell relay interfacial water network |
| Biophysical spectrum | `--diagrams spectrum` | 5-track residue profile: contacts, ΔSASA vs clearance, geometry score, B-factor/pLDDT & unsatisfied polars (+ HTML) |
| Cavity lattice | `--diagrams lattice` | 1 Å Cartesian LIGSITE-style PSP interfacial void lattice (dry vs hydrated) + energetic hotspots |
| Difference map | `--compare OTHER` | Unified lost (blue), conserved (grey), and gained (orange) contact diff + mutation labels |
| Publication plate | `--pub-figure` | Journal-width 4-panel plate + ready-to-paste manuscript caption |
| Portable exports | `--export ...` | Zero-CDN draggable network HTML, LaTeX/TikZ `.tex`, Vega-Lite `.vl.json`, Plotly `.json`/`.html` |

Python API for trajectories:

```python
from pandappi import analyze_md_trajectory

res = analyze_md_trajectory(
    topology_file="system.gro",      # or complex.pdb
    traj_file="prod.xtc",
    output_dir="md_results",
    every="10ns",
    movie=True,
)
```

## Python API

```python
from pandappi import PandaPPI

analyzer = PandaPPI("1BJ1.pdb", chains=["H", "L", "W"])
analyzer.map_interactions()

# every figure and table in one call
files = analyzer.generate_full_report("results")

# or one piece at a time
table = analyzer.generate_report("results_report.csv")    # pandas DataFrame
analyzer.create_interface_reports("results")              # one PNG per chain pair
analyzer.create_contact_views("results")                  # atom-level 3D contacts
analyzer.create_interaction_maps("results")               # contact maps only
analyzer.create_dashboard("results_dashboard.png")
analyzer.create_interaction_network("results_network.png")
analyzer.visualize_3d("results_3d.html")
```

**Find the epitope.** The antigen residues (chain W) that touch the antibody (chains H and L):

```python
antibody, antigen = ["H", "L"], "W"
on_right = table[table.Chain1.isin(antibody) & (table.Chain2 == antigen)].Residue2
on_left = table[table.Chain2.isin(antibody) & (table.Chain1 == antigen)].Residue1
epitope = sorted(set(on_right) | set(on_left), key=lambda r: int(r.split()[1]))
print(epitope)
```

**Buried surface area.** How much surface each residue loses when two chains bind, in Å²:

```python
buried = analyzer.buried_surface("H", "W")      # {("H", "TYR 102"): 126.3, ...}
print(f"Interface buries {sum(buried.values()):.0f} Å²")
top = sorted(buried.items(), key=lambda kv: kv[1], reverse=True)[:5]
```

**Hotspot residues.** The residues that make the most contacts:

```python
from pandappi.reports.generator import create_residue_summary

hotspots = create_residue_summary(analyzer.interactions)
print(hotspots.head(10))
```

## Interaction types

PandaPPI detects 16 kinds of contact. With the default settings the cutoffs are:

| Interaction | Flag | Cutoff |
|-------------|------|--------|
| Hydrogen bond | `--hydrogen-bonds` | 3.5 Å donor-acceptor |
| Disulfide bridge | `--disulfide` | 2.2 Å S-S |
| Water-mediated | `--water-mediated` | 3.5 Å to the bridging water |
| Metal coordination | `--metal-coordination` | 3.0 Å to the metal |
| Van der Waals | `--van-der-waals` | from atomic radii |
| Salt bridge | `--salt-bridges` | `--distance-cutoff` |
| Ionic | `--ionic` | `--distance-cutoff` |
| Hydrophobic | `--hydrophobic` | `--distance-cutoff` |
| Pi-pi stacking | `--pi-stacking` | `--distance-cutoff` |
| Cation-pi | `--pi-cation`, `--cation-pi` | `--distance-cutoff` |
| CH-pi | `--ch-pi` | `--distance-cutoff` |
| Sulfur-aromatic | `--sulfur-aromatic` | `--distance-cutoff` |
| Amide-aromatic | `--amide-aromatic` | `--distance-cutoff` |
| Amide-amide | `--amide-amide` | `--distance-cutoff` |
| Halogen bond | `--halogen-bonds` | `--distance-cutoff` |

`--distance-cutoff` defaults to 4.5 Å and applies to every row that names it. With no interaction flags, all types are mapped; `--standard-only` keeps hydrogen bonds, ionic, hydrophobic, pi-pi stacking, cation-pi and salt bridges.

How the numbers are counted:

- Only contacts between different chains are reported, unless you pass `--include-intrachain`.
- In the report table, figures and HTML page, each contact is counted once. `<prefix>_stats.txt` reports the raw detector output, where a contact can appear twice.
- Van der Waals contacts are in the CSV but are left out of the maps and the HTML table, because there are thousands of them.
- Buried surface area is the solvent-accessible area of each chain on its own minus its area in the pair (Shrake-Rupley, 1.4 Å probe). Waters and ligands are ignored.

## Command-line reference

```
usage: pandappi [-h] [--chains CHAINS [CHAINS ...]] [--output OUTPUT] [--all-outputs] [--map]
               [--interface-report] [--contacts-3d] [--dashboard] [--html-report] [--report]
               [--residue-summary] [--statistics] [--network] [--3d-plot] [--export-vis]
               [--distance-cutoff DISTANCE_CUTOFF] [--include-intrachain] [--all-interactions]
               [--standard-only] [--hydrogen-bonds] [--ionic] [--hydrophobic] [--pi-stacking]
               [--pi-cation] [--salt-bridges] [--cation-pi] [--ch-pi] [--disulfide]
               [--sulfur-aromatic] [--water-mediated] [--metal-coordination] [--halogen-bonds]
               [--amide-aromatic] [--van-der-waals] [--amide-amide]
               pdb_file

PandaPPI: Comprehensive Protein Interaction Mapper

positional arguments:
  pdb_file              Path to PDB file

options:
  -h, --help            show this help message and exit
  --chains CHAINS [CHAINS ...]
                        Chains to analyze (e.g., A B)
  --output, -o OUTPUT   Output file prefix (default: pandappi)
  --all-outputs         Generate everything: reports, interface maps, dashboard, network, 3D view,
                        viewer scripts
  --distance-cutoff DISTANCE_CUTOFF
                        Distance cutoff for interaction detection (default: 4.5Å)
  --include-intrachain  Include intra-chain interactions

Outputs:
  --map                 2D interface map (PNG) for every chain pair
  --interface-report    Multi-panel report figure per chain pair: map, contact types, distances,
                        residue profile, buried surface area
  --contacts-3d         Atom-level 3D contacts figure per chain pair (side chains, contacting
                        atoms, distances)
  --dashboard           Summary dashboard figure (PNG)
  --html-report         Full report: HTML page, text report, CSVs, dashboard and interface reports
  --report              Interaction table (CSV)
  --residue-summary     Per-residue interaction counts (CSV)
  --statistics          Print interaction statistics and save them as text
  --network             Residue interaction network (PNG + GML)
  --3d-plot             Interactive 3D visualization (HTML)
  --export-vis          Export scripts for PyMOL (.pml), ChimeraX (.cxc), Chimera (.cmd), VMD
                        (.tcl) and Mol* (.molj)

Interaction Types (default: all):
  --all-interactions    Map all interaction types (default)
  --standard-only       Only standard interactions (H-bonds, ionic, hydrophobic, pi-stacking, pi-
                        cation, salt bridges)
  --hydrogen-bonds      Map hydrogen bonds
  --ionic               Map ionic interactions
  --hydrophobic         Map hydrophobic interactions
  --pi-stacking         Map pi-pi stacking interactions
  --pi-cation           Map pi-cation interactions
  --salt-bridges        Map salt bridges
  --cation-pi           Map cation-pi interactions
  --ch-pi               Map CH-pi interactions
  --disulfide           Map disulfide bridges
  --sulfur-aromatic     Map sulfur-aromatic interactions
  --water-mediated      Map water-mediated interactions
  --metal-coordination  Map metal-coordinated bonds
  --halogen-bonds       Map halogen bonds
  --amide-aromatic      Map amide-aromatic interactions
  --van-der-waals       Map van der Waals interactions
  --amide-amide         Map amide-amide hydrogen bonds
```

## Citation

If you use PandaPPI in your research, please cite:

```
Pritam Kumar Panda. PandaPPI: mapping and visualizing molecular interactions at
protein-protein, protein-nucleic acid and antigen-antibody interfaces.
GitHub repository, https://github.com/pritampanda15/PandaPPI
```

## License

MIT. See [LICENSE](https://github.com/pritampanda15/PandaPPI/blob/main/LICENSE).

## Contributing

Bug reports and pull requests are welcome on the [issue tracker](https://github.com/pritampanda15/PandaPPI/issues).
