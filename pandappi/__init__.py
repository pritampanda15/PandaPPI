"""
PandaPPI: A comprehensive tool for mapping protein-protein, protein-peptide,
antibody-antigen, and protein-nucleic acid interactions (static structures &
Rust-accelerated GROMACS XTC MD trajectories).
"""

__version__ = '2.2.0'

from .confidence import load_confidence
from .core import PandaPPI
from .rust_engine import find_rust_engine, parse_time_ps, run_rust_trajectory
from .trajectory import analyze_md_trajectory
from .visualization.chord_diagram import (
    create_chord_movie,
    draw_chord_diagram,
    draw_occupancy_chord,
)
from .visualization.colorschemes import COLOR_SCHEMES, load_color_scheme
from .visualization.contact_plots import (
    draw_contact_flow,
    draw_contact_matrix,
    draw_geometry_check,
    draw_sequence_track,
)
from .visualization.difference_diagram import (
    compare_interfaces,
    draw_difference_diagram,
)
from .visualization.energy_attribution import (
    attribute_interface_energies,
    draw_energy_attribution,
)
from .visualization.exporters import (
    export_interactive_network_html,
    export_plotly,
    export_tikz,
    export_vega_lite,
)
from .visualization.hydration_map import detect_interface_hydration, draw_hydration_map
from .visualization.interface_lattice import (
    compute_interface_lattice,
    draw_interface_lattice,
)
from .visualization.interface_section import (
    draw_interface_atlas,
    draw_interface_section,
)
from .visualization.interface_spectrum import (
    compute_interface_spectrum,
    draw_interface_spectrum,
)
from .visualization.movie import create_interface_movie
from .visualization.occupancy_map import draw_interface_occupancy_map
from .visualization.pub_figure import JOURNAL_PRESETS, draw_pub_figure

PandaProt = PandaPPI  # old name, kept so existing scripts keep working

__all__ = [
    "COLOR_SCHEMES",
    "JOURNAL_PRESETS",
    "PandaPPI",
    "PandaProt",
    "analyze_md_trajectory",
    "attribute_interface_energies",
    "compare_interfaces",
    "compute_interface_lattice",
    "compute_interface_spectrum",
    "create_chord_movie",
    "create_interface_movie",
    "detect_interface_hydration",
    "draw_chord_diagram",
    "draw_contact_flow",
    "draw_contact_matrix",
    "draw_difference_diagram",
    "draw_energy_attribution",
    "draw_geometry_check",
    "draw_hydration_map",
    "draw_interface_atlas",
    "draw_interface_lattice",
    "draw_interface_occupancy_map",
    "draw_interface_section",
    "draw_interface_spectrum",
    "draw_occupancy_chord",
    "draw_pub_figure",
    "draw_sequence_track",
    "export_interactive_network_html",
    "export_plotly",
    "export_tikz",
    "export_vega_lite",
    "find_rust_engine",
    "load_color_scheme",
    "load_confidence",
    "parse_time_ps",
    "run_rust_trajectory",
    "__version__",
]
