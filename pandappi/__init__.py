"""
PandaPPI: A comprehensive tool for mapping protein-protein, protein-peptide,
antibody-antigen, and protein-nucleic acid interactions (static structures &
Rust-accelerated GROMACS XTC MD trajectories).
"""

__version__ = '2.1.0'

from .core import PandaPPI
from .rust_engine import find_rust_engine, parse_time_ps, run_rust_trajectory
from .trajectory import analyze_md_trajectory
from .visualization.movie import create_interface_movie
from .visualization.occupancy_map import draw_interface_occupancy_map

PandaProt = PandaPPI  # old name, kept so existing scripts keep working

__all__ = [
    "PandaPPI",
    "PandaProt",
    "analyze_md_trajectory",
    "create_interface_movie",
    "draw_interface_occupancy_map",
    "find_rust_engine",
    "parse_time_ps",
    "run_rust_trajectory",
    "__version__",
]
