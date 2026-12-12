"""
Unified colour schemes and Nature Portfolio typography for PandaPPI figures.

Built-in themes: ``default``, ``colorblind`` (Okabe & Ito 2008), ``monochrome``,
``dark``, and ``publication`` (Nature Publishing Group palette). Custom JSON
files mapping theme keys are also supported.
"""
import json
import os
from typing import Any, Dict, Optional

import matplotlib

from .interaction_map import CLASS_COLOR, INK, NATURE_RC, TYPE_STYLE

# Nature Portfolio publication typography applied across all PandaPPI figures
NATURE_FONT_RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
}

_OKABE_ITO = {
    'orange': '#E69F00',
    'sky': '#56B4E9',
    'green': '#009E73',
    'yellow': '#F0E442',
    'blue': '#0072B2',
    'vermilion': '#D55E00',
    'purple': '#CC79A7',
    'grey': '#666666',
}

COLOR_SCHEMES: Dict[str, Dict[str, Any]] = {
    'default': {},
    'publication': {
        # Crisp Nature Portfolio / NPG palette
        'type_colours': {
            'Hydrogen bond': '#00A087',
            'Salt bridge / ionic': '#E64B35',
            'Disulfide': '#3D1B24',
            'Pi-pi stacking': '#3C5488',
            'Cation-pi': '#DC0000',
            'CH-pi': '#8491B4',
            'Hydrophobic': '#6E6E6E',
            'Water-mediated': '#4DBBD5',
            'Metal coordination': '#7E6148',
            'Halogen bond': '#F39B7F',
            'Sulfur-aromatic': '#8491B4',
            'Amide-aromatic': '#7E6148',
            'Amide-amide': '#00A087',
            'Van der Waals': '#B0B0B0',
        },
        'class_fills': {
            'Hydrophobic': '#F2F2F2',
            'Aromatic': '#E4E8F0',
            'Polar': '#E0F2EE',
            'Positive': '#E3F2F8',
            'Negative': '#FBEAE7',
            'Nucleotide': '#FDF0EA',
            'Other': '#FFFFFF',
        },
        'ink': '#222222',
        'paper': '#FFFFFF',
        'panel': '#FFFFFF',
        'muted': '#666666',
        'grid': '#EAEAEA',
        'edge': '#444444',
        'chains': ('#3C5488', '#E64B35', '#00A087', '#4DBBD5', '#F39B7F', '#8491B4', '#7E6148', '#B09C85'),
    },
    'colorblind': {
        # Okabe & Ito (2008) universal colour-vision-deficiency-safe palette
        'type_colours': {
            'Hydrogen bond': _OKABE_ITO['green'],
            'Salt bridge / ionic': _OKABE_ITO['vermilion'],
            'Disulfide': '#000000',
            'Pi-pi stacking': _OKABE_ITO['blue'],
            'Cation-pi': _OKABE_ITO['purple'],
            'CH-pi': _OKABE_ITO['blue'],
            'Hydrophobic': _OKABE_ITO['grey'],
            'Water-mediated': _OKABE_ITO['sky'],
            'Metal coordination': _OKABE_ITO['orange'],
            'Halogen bond': _OKABE_ITO['orange'],
            'Sulfur-aromatic': _OKABE_ITO['purple'],
            'Amide-aromatic': _OKABE_ITO['orange'],
            'Amide-amide': _OKABE_ITO['green'],
            'Van der Waals': '#999999',
        },
        'class_fills': {
            'Hydrophobic': '#FBF3C6',
            'Aromatic': '#ECE2F0',
            'Polar': '#DDEFFA',
            'Positive': '#D6E6F2',
            'Negative': '#FBE3D2',
            'Nucleotide': '#F7EAD9',
            'Other': '#F2F2F2',
        },
        'ink': '#1F2933',
        'paper': '#FFFFFF',
        'panel': '#FFFFFF',
        'muted': '#555555',
        'grid': '#EAEAEA',
        'edge': '#333333',
        'chains': ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#666666', '#000000'),
    },
    'monochrome': {
        'type_colours': {
            'Hydrogen bond': '#111111',
            'Salt bridge / ionic': '#222222',
            'Disulfide': '#000000',
            'Pi-pi stacking': '#333333',
            'Cation-pi': '#333333',
            'CH-pi': '#555555',
            'Hydrophobic': '#777777',
            'Water-mediated': '#444444',
            'Metal coordination': '#222222',
            'Halogen bond': '#444444',
            'Sulfur-aromatic': '#555555',
            'Amide-aromatic': '#555555',
            'Amide-amide': '#222222',
            'Van der Waals': '#999999',
        },
        'class_fills': {
            'Hydrophobic': '#EEEEEE',
            'Aromatic': '#E2E2E2',
            'Polar': '#FFFFFF',
            'Positive': '#DCDCDC',
            'Negative': '#CECECE',
            'Nucleotide': '#E8E8E8',
            'Other': '#F7F7F7',
        },
        'ink': '#000000',
        'paper': '#FFFFFF',
        'panel': '#FFFFFF',
        'muted': '#555555',
        'grid': '#E5E5E5',
        'edge': '#222222',
        'chains': ('#111111', '#555555', '#888888', '#333333', '#777777', '#AAAAAA', '#222222', '#666666'),
    },
    'dark': {
        'type_colours': {
            'Hydrogen bond': '#2DD4BF',
            'Salt bridge / ionic': '#FB7185',
            'Disulfide': '#FBBF24',
            'Pi-pi stacking': '#818CF8',
            'Cation-pi': '#F97316',
            'CH-pi': '#A78BFA',
            'Hydrophobic': '#94A3B8',
            'Water-mediated': '#38BDF8',
            'Metal coordination': '#FACC15',
            'Halogen bond': '#FB923C',
            'Sulfur-aromatic': '#C084FC',
            'Amide-aromatic': '#60A5FA',
            'Amide-amide': '#34D399',
            'Van der Waals': '#64748B',
        },
        'class_fills': {
            'Hydrophobic': '#1E293B',
            'Aromatic': '#272546',
            'Polar': '#12343B',
            'Positive': '#15324B',
            'Negative': '#3D1F2B',
            'Nucleotide': '#3B2820',
            'Other': '#1E293B',
        },
        'ink': '#F1F5F9',
        'paper': '#0F1B2D',
        'panel': '#152338',
        'muted': '#94A3B8',
        'grid': '#22344D',
        'edge': '#64748B',
        'chains': ('#38BDF8', '#FB7185', '#2DD4BF', '#A78BFA', '#FBBF24', '#34D399', '#FB923C', '#94A3B8'),
        'is_dark': True,
    },
}


def load_color_scheme(scheme: Optional[Any] = None) -> Dict[str, Any]:
    """
    Resolve a theme name (``default``, ``colorblind``, ``monochrome``, ``dark``,
    ``publication``), a dict, or a path to a JSON theme file into a complete
    theme dict.
    """
    if scheme is None or scheme == '' or scheme == 'default':
        raw: Dict[str, Any] = {}
        name = 'default'
    elif isinstance(scheme, dict):
        raw = dict(scheme)
        name = raw.get('name', 'custom')
    else:
        key = str(scheme).strip()
        if key.lower() in COLOR_SCHEMES:
            name = key.lower()
            raw = dict(COLOR_SCHEMES[name])
        elif os.path.isfile(key):
            with open(key, encoding='utf-8') as fh:
                raw = json.load(fh)
            name = os.path.splitext(os.path.basename(key))[0]
        else:
            valid = ', '.join(sorted(COLOR_SCHEMES))
            raise ValueError(f"Unknown color scheme {scheme!r}. Choose one of: {valid}, or a JSON file path.")

    # Resolve full defaults so callers can index every key directly
    default_types = {k: v[0] for k, v in TYPE_STYLE.items()}
    type_colours = {**default_types, **raw.get('type_colours', {}), **raw.get('colours', {})}
    class_fills = {**CLASS_COLOR, **raw.get('class_fills', {}), **raw.get('residue_fills', {})}
    paper = raw.get('paper', raw.get('background_color', '#FFFFFF'))
    is_dark = bool(raw.get('is_dark', False))
    if not is_dark and isinstance(paper, str) and paper.startswith('#') and len(paper) == 7:
        r = int(paper[1:3], 16)
        g = int(paper[3:5], 16)
        b = int(paper[5:7], 16)
        is_dark = (0.299 * r + 0.587 * g + 0.114 * b) < 90

    return {
        'name': name,
        'is_dark': is_dark,
        'ink': raw.get('ink', INK),
        'paper': paper,
        'panel': raw.get('panel', paper),
        'muted': raw.get('muted', '#666666'),
        'grid': raw.get('grid', '#EAEAEA'),
        'edge': raw.get('edge', INK),
        'type_colours': type_colours,
        'class_fills': class_fills,
        'chains': tuple(raw.get('chains', (
            '#4DBBD5', '#E64B35', '#00A087', '#3C5488', '#F39B7F', '#424242', '#3D1B24', '#8491B4'
        ))),
    }


def theme_rc(theme: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build a Matplotlib rcParams dict merging Nature Portfolio style with ``theme``."""
    t = load_color_scheme(theme)
    rc = dict(NATURE_RC)
    rc.update(NATURE_FONT_RC)
    rc.update({
        'figure.facecolor': t['paper'],
        'axes.facecolor': t['panel'],
        'text.color': t['ink'],
        'axes.labelcolor': t['ink'],
        'axes.edgecolor': t['edge'],
        'xtick.color': t['muted'] if t['is_dark'] else t['ink'],
        'ytick.color': t['muted'] if t['is_dark'] else t['ink'],
    })
    return rc


def type_style(label: str, theme: Optional[Dict[str, Any]] = None):
    """Return ``(color, linestyle, badge)`` for a PandaPPI interaction label under ``theme``."""
    t = load_color_scheme(theme)
    base_col, ls, badge = TYPE_STYLE.get(label, (t['ink'], '-', '?'))
    return t['type_colours'].get(label, base_col), ls, badge


def save_figure(fig, output_file: str, theme: Optional[Dict[str, Any]] = None, dpi: int = 300) -> str:
    """Save figure to ``output_file`` (and editable vector ``.pdf`` alongside ``.png``)."""
    import matplotlib.pyplot as plt

    t = load_color_scheme(theme)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    fig.savefig(output_file, dpi=dpi, facecolor=t['paper'])
    if output_file.lower().endswith('.png'):
        fig.savefig(os.path.splitext(output_file)[0] + '.pdf', facecolor=t['paper'])
    plt.close(fig)
    return output_file


matplotlib.rcParams.update(NATURE_FONT_RC)
