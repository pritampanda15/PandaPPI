# pandappi/core.py
"""
Enhanced core functionality for PandaPPI with additional interaction types.
"""

import os
from typing import List, Dict, Tuple, Optional, Any, Union
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from Bio.PDB.Atom import Atom  
from Bio.PDB.PDBIO import PDBIO
from Bio.PDB.vectors import Vector
import py3Dmol
import logging as logger
import networkx as nx
import matplotlib
# Use 'Agg' backend for non-GUI environments
matplotlib.use('Agg')  # Use 'Agg' backend for non-GUI environments
import matplotlib.pyplot as plt
import time


# Import all interaction modules
from .interactions import (
    hydrogen_bonds,
    ionic,
    hydrophobic,
    pi_interactions,
    salt_bridges,
    cation_pi,
    ch_pi,
    disulfide,
    sulfur_aromatic,
    water_mediated,
    metal_coordination,
    halogen_bonds,
    amide_aromatic,
    van_der_waals,
    amide_amide
)
from .visualization import plot3d, network, interaction_map, viewer_scripts
from .reports import generator


class PandaPPI:
    """
    PandaPPI: A comprehensive tool for mapping and visualizing 
    interactions at protein interfaces.
    """
    
    def __init__(self, pdb_file: str, chains: Optional[List[str]] = None):
        """
        Initialize PandaPPI with a PDB file and optional chain specifications.
        
        Args:
            pdb_file: Path to PDB file
            chains: Optional list of chains to analyze (e.g., ['A', 'B'])
        """
        self.pdb_file = pdb_file
        self.chains = chains
        self.structure = None
        self.interactions = {}
        self.parser = PDBParser(QUIET=True)
        self._load_structure()
        
    def _load_structure(self):
        """Load a PDB or GROMACS GRO structure into BioPython."""
        try:
            if str(self.pdb_file).lower().endswith('.gro'):
                self.structure = self._load_gro_structure(self.pdb_file)
            else:
                self.structure = self.parser.get_structure('complex', self.pdb_file)
            print(f"Successfully loaded structure from {self.pdb_file}")
            
            # If chains are specified, validate they exist
            if self.chains:
                available_chains = [chain.id for chain in self.structure[0]]
                for chain in self.chains:
                    if chain not in available_chains:
                        raise ValueError(f"Chain {chain} not found in structure. "
                                        f"Available chains: {', '.join(available_chains)}")
        except Exception as e:
            raise ValueError(f"Failed to load structure file: {e}")

    @staticmethod
    def _load_gro_structure(gro_file: str) -> Structure:
        """Parse a GROMACS .gro coordinate file (nm -> Å) with automatic multi-chain segmentation."""
        _protein = {
            'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
            'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
            'HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP', 'CYX', 'CYM', 'ASH', 'GLH', 'LYN', 'MSE',
        }
        _dna = {'DA', 'DT', 'DG', 'DC', 'DA5', 'DA3', 'DT5', 'DT3', 'DG5', 'DG3', 'DC5', 'DC3',
                'DAN', 'DTN', 'DGN', 'DCN', 'ADE', 'THY', 'GUA', 'CYT'}
        _rna = {'A', 'U', 'G', 'C', 'RA', 'RU', 'RG', 'RC', 'RA5', 'RA3', 'RU5', 'RU3',
                'RG5', 'RG3', 'RC5', 'RC3', 'URA'}
        _waters = {'HOH', 'WAT', 'SOL', 'TIP3', 'TIP4', 'SPC', 'H2O', 'DOD', 'TIP'}
        _canon = {
            'HID': 'HIS', 'HIE': 'HIS', 'HIP': 'HIS', 'HSD': 'HIS', 'HSE': 'HIS', 'HSP': 'HIS',
            'CYX': 'CYS', 'CYM': 'CYS', 'ASH': 'ASP', 'GLH': 'GLU', 'LYN': 'LYS', 'MSE': 'MET',
            'DA5': 'DA', 'DA3': 'DA', 'DAN': 'DA', 'ADE': 'DA',
            'DT5': 'DT', 'DT3': 'DT', 'DTN': 'DT', 'THY': 'DT',
            'DG5': 'DG', 'DG3': 'DG', 'DGN': 'DG', 'GUA': 'DG',
            'DC5': 'DC', 'DC3': 'DC', 'DCN': 'DC', 'CYT': 'DC',
            'RA': 'A', 'RA5': 'A', 'RA3': 'A', 'RU': 'U', 'RU5': 'U', 'RU3': 'U', 'URA': 'U',
            'RG': 'G', 'RG5': 'G', 'RG3': 'G', 'RC': 'C', 'RC5': 'C', 'RC3': 'C',
        }
        pool = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

        with open(gro_file, encoding='utf-8') as fh:
            lines = fh.readlines()
        if len(lines) < 3:
            raise ValueError(f"Empty or truncated GRO file: {gro_file}")
        natoms = int(lines[1].strip())
        blocks = []
        prev_sig = None
        for idx in range(natoms):
            line = lines[2 + idx]
            resnum = int(line[0:5].strip())
            resname = line[5:10].strip().upper()
            aname = line[10:15].strip()
            serial = int(line[15:20].strip()) if line[15:20].strip() else idx + 1
            coord = np.array([
                float(line[20:28]) * 10.0,
                float(line[28:36]) * 10.0,
                float(line[36:44]) * 10.0,
            ], dtype=np.float64)
            sig = (resnum, resname)
            if sig != prev_sig:
                kind = ('P' if resname in _protein else
                        'D' if resname in _dna else
                        'R' if resname in _rna else
                        'W' if resname in _waters else 'O')
                blocks.append({'resnum': resnum, 'resname': resname, 'kind': kind, 'atoms': [], 'bb': {}})
                prev_sig = sig
            blk = blocks[-1]
            blk['atoms'].append((aname, coord, serial))
            if aname in ('C', 'N', "O3'", 'O3*', 'P'):
                blk['bb'][aname] = coord

        struct = Structure('complex')
        model = Model(0)
        struct.add(model)
        chains_map: Dict[str, Chain] = {}
        next_ci = 0
        cur_cid = None
        prev_poly = None
        het_counters: Dict[str, int] = {}

        def _get_chain(cid: str) -> Chain:
            if cid not in chains_map:
                ch = Chain(cid)
                model.add(ch)
                chains_map[cid] = ch
            return chains_map[cid]

        for blk in blocks:
            kind = blk['kind']
            resname = blk['resname']
            canon_rn = _canon.get(resname, resname)
            if kind in ('P', 'D', 'R'):
                new_chain = prev_poly is None
                if not new_chain:
                    if prev_poly['kind'] != kind:
                        new_chain = True
                    elif prev_poly['resname'].endswith('3') or resname.endswith('5'):
                        new_chain = True
                    elif blk['resnum'] <= prev_poly['resnum'] and not (
                        prev_poly['resnum'] == 99999 and blk['resnum'] <= 1
                    ):
                        new_chain = True
                    elif kind == 'P' and 'C' in prev_poly['bb'] and 'N' in blk['bb']:
                        if float(np.linalg.norm(prev_poly['bb']['C'] - blk['bb']['N'])) > 2.5:
                            new_chain = True
                    elif kind in ('D', 'R') and ('O3\'' in prev_poly['bb'] or 'O3*' in prev_poly['bb']) and 'P' in blk['bb']:
                        o3 = prev_poly['bb'].get("O3'", prev_poly['bb'].get('O3*'))
                        if float(np.linalg.norm(o3 - blk['bb']['P'])) > 2.5:
                            new_chain = True
                if new_chain:
                    cur_cid = pool[next_ci % len(pool)]
                    next_ci += 1
                prev_poly = blk
                ch = _get_chain(cur_cid)
                res_id = (' ', blk['resnum'], ' ')
                if res_id in ch:
                    res_id = (' ', blk['resnum'], chr(65 + len(ch) % 26))
                res = Residue(res_id, canon_rn, ' ')
                ch.add(res)
            else:
                prev_poly = None
                cid = 'W' if kind == 'W' else 'Z'
                ch = _get_chain(cid)
                het_counters[cid] = het_counters.get(cid, 0) + 1
                rn_out = 'HOH' if kind == 'W' else canon_rn[:3]
                res = Residue((f'H_{rn_out}', het_counters[cid], ' '), rn_out, ' ')
                ch.add(res)

            for aname, coord, serial in blk['atoms']:
                up = aname.upper()
                if kind == 'W' and up in ('OW', 'OH2', 'O'):
                    el, name_out = 'O', 'O'
                else:
                    letters = ''.join(c for c in up.lstrip('0123456789') if c.isalpha())
                    if kind == 'O' and letters[:2] in ('CL', 'BR', 'ZN', 'MG', 'FE', 'CA', 'MN', 'CU', 'CO', 'NI', 'NA', 'CD', 'HG', 'PT'):
                        el = letters[:2]
                    elif resname == 'SOD':
                        el = 'NA'
                    elif resname == 'CLA':
                        el = 'CL'
                    elif resname == 'POT':
                        el = 'K'
                    else:
                        el = letters[:1] or 'C'
                    name_out = aname
                atom = Atom(name_out, coord, 0.0, 1.0, ' ', f' {name_out:<3}'[:4], serial, element=el)
                res.add(atom)

        return struct
    
    def map_interactions(self, distance_cutoff: float = 4.5, include_intrachain: bool = False):
        """
        Map all types of interactions between specified chains.
        
        Args:
            distance_cutoff: Maximum distance cutoff for interaction detection
            include_intrachain: Whether to include interactions within the same chain
            
        Returns:
            Dictionary containing all detected interactions
        """
        # Get atoms and residues by chain
        atoms_by_chain = self._get_atoms_by_chain()
        residues_by_chain = self._get_residues_by_chain()
        
        # Map standard interaction types
        self.interactions['hydrogen_bonds'] = hydrogen_bonds.find_hydrogen_bonds(
            atoms_by_chain, include_intrachain=include_intrachain
        )
        
        self.interactions['ionic_interactions'] = ionic.find_ionic_interactions(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        self.interactions['hydrophobic_interactions'] = hydrophobic.find_hydrophobic_interactions(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        self.interactions['pi_stacking'] = pi_interactions.find_pi_stacking(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        self.interactions['pi_cation'] = pi_interactions.find_pi_cation(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        self.interactions['salt_bridges'] = salt_bridges.find_salt_bridges(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        # Map enhanced interaction types
        self.interactions['cation_pi'] = cation_pi.find_cation_pi_interactions(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        self.interactions['ch_pi'] = ch_pi.find_ch_pi_interactions(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        self.interactions['disulfide_bridges'] = disulfide.find_disulfide_bridges(
            residues_by_chain, include_intrachain=include_intrachain
        )
        
        self.interactions['sulfur_aromatic'] = sulfur_aromatic.find_sulfur_aromatic_interactions(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        self.interactions['water_mediated'] = water_mediated.find_water_mediated_interactions(
            self.structure, chains=self.chains, include_intrachain=include_intrachain
        )
        
        self.interactions['metal_coordination'] = metal_coordination.find_metal_coordination(
            self.structure, chains=self.chains, include_intrachain=include_intrachain
        )
        
        self.interactions['halogen_bonds'] = halogen_bonds.find_halogen_bonds(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        self.interactions['amide_aromatic'] = amide_aromatic.find_amide_aromatic_interactions(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        self.interactions['van_der_waals'] = van_der_waals.find_van_der_waals_interactions(
            residues_by_chain, include_intrachain=include_intrachain
        )
        
        self.interactions['amide_amide'] = amide_amide.find_amide_amide_interactions(
            residues_by_chain, distance_cutoff=distance_cutoff, include_intrachain=include_intrachain
        )
        
        # Print summary
        total_interactions = sum(len(interactions) for interactions in self.interactions.values())
        print(f"Found {total_interactions} interactions:")
        for interaction_type, interactions in self.interactions.items():
            print(f"  - {interaction_type}: {len(interactions)}")
        
        return self.interactions
    
    def filter_interactions(self, interaction_types: Optional[List[str]] = None,
                          chains: Optional[List[str]] = None,
                          residues: Optional[List[str]] = None,
                          distance_range: Optional[Tuple[float, float]] = None):
        """
        Filter interactions based on specified criteria.
        
        Args:
            interaction_types: Types of interactions to include
            chains: Chains to include
            residues: Residues to include (format: 'A:ASP32', where A is chain ID)
            distance_range: Range of distances to include (min, max)
            
        Returns:
            Dictionary containing filtered interactions
        """
        if not self.interactions:
            print("No interactions to filter. Run map_interactions() first.")
            return {}
        
        filtered_interactions = {}
        
        # Filter by interaction type
        if interaction_types:
            for interaction_type in interaction_types:
                if interaction_type in self.interactions:
                    filtered_interactions[interaction_type] = self.interactions[interaction_type]
        else:
            filtered_interactions = self.interactions.copy()
        
        # Filter by chain
        if chains:
            for interaction_type, interactions in list(filtered_interactions.items()):
                filtered = []
                for interaction in interactions:
                    # Different interaction types have different field names
                    chain1 = interaction.get('chain1', 
                                          interaction.get('donor_chain',
                                                       interaction.get('positive_chain',
                                                                    interaction.get('aromatic_chain',
                                                                                 interaction.get('sulfur_chain', '')))))
                    
                    chain2 = interaction.get('chain2', 
                                          interaction.get('acceptor_chain',
                                                       interaction.get('negative_chain',
                                                                    interaction.get('pi_chain',
                                                                                 interaction.get('cationic_chain', '')))))
                    
                    if chain1 in chains or chain2 in chains:
                        filtered.append(interaction)
                
                filtered_interactions[interaction_type] = filtered
        
        # Filter by residue
        if residues:
            residue_specs = []
            for res_spec in residues:
                if ':' in res_spec:
                    chain, res = res_spec.split(':')
                    residue_specs.append((chain, res))
                else:
                    # If no chain specified, just use the residue
                    residue_specs.append((None, res_spec))
            
            for interaction_type, interactions in list(filtered_interactions.items()):
                filtered = []
                for interaction in interactions:
                    # Extract residue information from interaction
                    res1 = interaction.get('residue1', 
                                        interaction.get('donor_residue',
                                                     interaction.get('positive_residue',
                                                                  interaction.get('aromatic_residue',
                                                                               interaction.get('sulfur_residue', '')))))
                    
                    chain1 = interaction.get('chain1', 
                                          interaction.get('donor_chain',
                                                       interaction.get('positive_chain',
                                                                    interaction.get('aromatic_chain',
                                                                                 interaction.get('sulfur_chain', '')))))
                    
                    res2 = interaction.get('residue2', 
                                        interaction.get('acceptor_residue',
                                                     interaction.get('negative_residue',
                                                                  interaction.get('pi_residue',
                                                                               interaction.get('cationic_residue', '')))))
                    
                    chain2 = interaction.get('chain2', 
                                          interaction.get('acceptor_chain',
                                                       interaction.get('negative_chain',
                                                                    interaction.get('pi_chain',
                                                                                 interaction.get('cationic_chain', '')))))
                    
                    # Check if either residue matches the specifications
                    for chain_spec, res_spec in residue_specs:
                        if (chain_spec is None or chain_spec == chain1) and (res_spec in res1):
                            filtered.append(interaction)
                            break
                        elif (chain_spec is None or chain_spec == chain2) and (res_spec in res2):
                            filtered.append(interaction)
                            break
                
                filtered_interactions[interaction_type] = filtered
        
        # Filter by distance
        if distance_range:
            min_dist, max_dist = distance_range
            for interaction_type, interactions in list(filtered_interactions.items()):
                filtered = []
                for interaction in interactions:
                    dist = interaction.get('distance', 0)
                    if min_dist <= dist <= max_dist:
                        filtered.append(interaction)
                
                filtered_interactions[interaction_type] = filtered
        
        # Print summary of filtered interactions
        total_filtered = sum(len(interactions) for interactions in filtered_interactions.values())
        print(f"Filtered to {total_filtered} interactions:")
        for interaction_type, interactions in filtered_interactions.items():
            print(f"  - {interaction_type}: {len(interactions)}")
        
        return filtered_interactions
    
    def _get_atoms_by_chain(self) -> Dict[str, List[Atom]]:
        """Get all atoms organized by chain."""
        atoms_by_chain = {}
        
        for model in self.structure:
            for chain in model:
                # Skip if chains are specified and this chain is not in the list
                if self.chains and chain.id not in self.chains:
                    continue
                    
                atoms_by_chain[chain.id] = []
                for residue in chain:
                    # Skip hetero-atoms and water
                    if residue.id[0] != ' ':
                        continue
                        
                    for atom in residue:
                        atoms_by_chain[chain.id].append(atom)
        
        return atoms_by_chain
    
    def _get_residues_by_chain(self) -> Dict[str, List[Residue]]:
        """Get all residues organized by chain."""
        residues_by_chain = {}
        
        for model in self.structure:
            for chain in model:
                # Skip if chains are specified and this chain is not in the list
                if self.chains and chain.id not in self.chains:
                    continue
                    
                residues_by_chain[chain.id] = []
                for residue in chain:
                    # Skip hetero-atoms and water
                    if residue.id[0] != ' ':
                        continue
                        
                    residues_by_chain[chain.id].append(residue)
        
        return residues_by_chain
    
    def visualize_3d(self, output_file: Optional[str] = None, interaction_types: Optional[List[str]] = None):
        """
        Generate 3D visualization of the complex with interactions highlighted.
        
        Args:
            output_file: Optional output file to save the visualization
            interaction_types: Types of interactions to visualize (default: all)
            
        Returns:
            Path to the saved HTML file
        """
        # Set default output file if not provided
        if not output_file:
            output_file = "pandappi_visualization.html"
            
        # Filter interactions if specified
        interactions_to_visualize = self.interactions
        if interaction_types:
            interactions_to_visualize = {k: v for k, v in self.interactions.items() if k in interaction_types}
        
        # Call the updated visualization function
        html_file = plot3d.create_pandappi_3d_viz(
            self.pdb_file,  # This can be a file path
            interactions_to_visualize,  # This is the interactions dictionary
            output_file  # This is where to save the output
        )
        
        print(f"3D visualization saved to {html_file}")
        return html_file
    
    def generate_report(self, output_file: Optional[str] = None, interaction_types=None):
        """
        Generate a detailed report of all interactions.
        Args:
            output_file: Optional output file to save the report
            interaction_types: Optional list of interaction types to include in the report
        """
        filtered_interactions = self.interactions
        if interaction_types:
            filtered_interactions = {k: v for k, v in self.interactions.items() if k in interaction_types}

        report_df = generator.create_interaction_report(filtered_interactions)
        if output_file and report_df is not None:
            report_df.to_csv(output_file, index=False)
            print(f"Interaction report saved to {output_file}")
        return report_df
    
    def get_interaction_statistics(self):
        """
        Get statistics about interactions.
        
        Returns:
            Dictionary containing interaction statistics
        """
        if not self.interactions:
            print("No interactions to analyze. Run map_interactions() first.")
            return {}
        
        stats = {
            'total_interactions': sum(len(interactions) for interactions in self.interactions.values()),
            'by_type': {k: len(v) for k, v in self.interactions.items()},
            'avg_distances': {},
            'residue_frequencies': {}
        }
        
        # Calculate average distances for each interaction type
        for interaction_type, interactions in self.interactions.items():
            if interactions:
                distances = [interaction['distance'] for interaction in interactions 
                           if 'distance' in interaction]
                if distances:
                    stats['avg_distances'][interaction_type] = sum(distances) / len(distances)
        
        summary = generator.create_residue_summary(self.interactions)
        if summary is not None:
            stats['residue_frequencies'] = {
                f"{r.Chain}:{r.Residue}": int(r.Total) for r in summary.itertuples()
            }

        return stats
    
    def _short_chains(self) -> set:
        """Chains short enough to be drawn as a peptide."""
        return {c.id for c in self.structure[0]
                if 0 < sum(r.id[0] == ' ' for r in c) <= interaction_map.PEPTIDE_MAX}

    def _sasa(self, chain_ids: List[str]) -> Dict[Tuple[str, str], float]:
        """Per-residue solvent-accessible area (Å²) of the given chains taken on their own."""
        from Bio.PDB.SASA import ShrakeRupley
        model = Model(0)
        for cid in chain_ids:
            chain = Chain(cid)
            for residue in self.structure[0][cid]:
                if residue.id[0] == ' ':  # waters and ligands would hide the interface
                    chain.add(residue.copy())
            model.add(chain)
        ShrakeRupley().compute(model, level='R')
        return {(c.id, f"{r.resname} {r.id[1]}"): r.sasa for c in model for r in c}

    def buried_surface(self, chain_a: str, chain_b: str) -> Dict[Tuple[str, str], float]:
        """Area (Å²) each residue buries when chain_a and chain_b bind: {(chain, 'TYR 102'): area}."""
        if not hasattr(self, '_sasa_alone'):
            self._sasa_alone = {}
        for cid in (chain_a, chain_b):
            if cid not in self._sasa_alone:
                self._sasa_alone[cid] = self._sasa([cid])
        alone = {**self._sasa_alone[chain_a], **self._sasa_alone[chain_b]}
        if not hasattr(self, '_buried'):
            self._buried = {}
        if (chain_a, chain_b) not in self._buried:
            bound = self._sasa([chain_a, chain_b])
            self._buried[(chain_a, chain_b)] = {k: alone[k] - v for k, v in bound.items() if alone[k] - v > 1.0}
        return self._buried[(chain_a, chain_b)]

    def create_interface_reports(self, output_prefix: str = "pandappi", max_pairs: int = 12):
        """One multi-panel report figure per chain pair. Returns {'A-B': file}."""
        df = generator.create_interaction_report(self.interactions)
        files = {}
        if df is None:
            return files
        name = os.path.splitext(os.path.basename(self.pdb_file))[0]
        # shortcut: busiest 12 chain pairs only, raise max_pairs for large assemblies
        for a, b in interaction_map.chain_pairs(df)[:max_pairs]:
            if a == b:
                continue
            out = interaction_map.draw_interface_report(
                df, a, b, f"{output_prefix}_interface_{a}-{b}.png", self.buried_surface(a, b), name,
                short_chains=self._short_chains())
            if out:
                files[f"{a}-{b}"] = out
        return files

    def create_contact_views(self, output_prefix: str = "pandappi", max_pairs: int = 12):
        """One atom-level 3D contacts figure per chain pair. Returns {'A-B': file}."""
        df = generator.create_interaction_report(self.interactions)
        files = {}
        if df is None:
            return files
        name = os.path.splitext(os.path.basename(self.pdb_file))[0]
        for a, b in interaction_map.chain_pairs(df)[:max_pairs]:
            out = interaction_map.draw_contacts_3d(
                self.structure[0], df, a, b, f"{output_prefix}_contacts3d_{a}-{b}.png", name)
            if out:
                files[f"{a}-{b}"] = out
        return files

    def create_interaction_maps(self, output_prefix: str = "pandappi"):
        """Draw a 2D interface map (PNG) for every chain pair. Returns {'A-B': file}."""
        df = generator.create_interaction_report(self.interactions)
        if df is None:
            return {}
        return interaction_map.draw_all_interface_maps(df, output_prefix, short_chains=self._short_chains())

    def create_dashboard(self, output_file: str = "pandappi_dashboard.png"):
        """Draw the four-panel summary figure."""
        df = generator.create_interaction_report(self.interactions)
        if df is None:
            return None
        return interaction_map.draw_dashboard(
            df, output_file, f"PandaPPI interaction summary - {os.path.basename(self.pdb_file)}")

    def generate_full_report(self, output_prefix: str = "pandappi"):
        """Write every report: CSVs, text report, dashboard, interface reports and one HTML page."""
        df = generator.create_interaction_report(self.interactions)
        if df is None:
            return {}
        summary = generator.create_residue_summary(self.interactions)
        files = {
            'interactions_csv': f"{output_prefix}_report.csv",
            'residues_csv': f"{output_prefix}_residue_summary.csv",
            'text': f"{output_prefix}_report.txt",
            'dashboard': f"{output_prefix}_dashboard.png",
            'html': f"{output_prefix}_report.html",
        }
        df.to_csv(files['interactions_csv'], index=False)
        summary.to_csv(files['residues_csv'], index=False)
        buried = {f"{a}-{b}": sum(self.buried_surface(a, b).values())
                  for a, b in interaction_map.chain_pairs(df) if a != b}
        generator.write_text_report(df, summary, self.pdb_file, files['text'], buried)
        interaction_map.draw_dashboard(
            df, files['dashboard'], f"PandaPPI interaction summary - {os.path.basename(self.pdb_file)}")
        maps = self.create_interface_reports(output_prefix)
        images = {'Summary': files['dashboard']}
        views = self.create_contact_views(output_prefix)
        for pair, path in maps.items():
            images[f"Interface: chains {pair}"] = path
            if pair in views:
                images[f"3D contacts: chains {pair}"] = views[pair]
        files.update({f"contacts3d_{pair}": path for pair, path in views.items()})
        generator.write_html_report(df, summary, self.pdb_file, images, files['html'])
        files.update({f"interface_{pair}": path for pair, path in maps.items()})
        return files

    def create_diagrams(
        self,
        styles: Union[str, List[str]],
        output_prefix: str = "pandappi",
        color_scheme: Optional[Any] = None,
        confidence_file: Optional[str] = None,
        max_pairs: int = 6,
        dpi: int = 300,
    ) -> Dict[str, Any]:
        """
        Render one or more PandaPPI extended figure styles:
          ``chord``, ``matrix``, ``sequence``, ``flow``, ``geometry``,
          ``energy``, ``section``, ``atlas``, ``hydration``, ``spectrum``,
          ``lattice``, or ``all``.
        """
        from .confidence import load_confidence
        from .visualization import (
            chord_diagram,
            contact_plots,
            energy_attribution,
            hydration_map,
            interface_lattice,
            interface_section,
            interface_spectrum,
        )

        ALL_STYLES = (
            'chord', 'matrix', 'sequence', 'flow', 'geometry',
            'energy', 'section', 'atlas', 'hydration', 'spectrum', 'lattice',
        )
        if isinstance(styles, str):
            req = [s.strip().lower() for s in styles.split(',') if s.strip()]
        else:
            req = [str(s).strip().lower() for s in styles if str(s).strip()]
        if 'all' in req:
            req = list(ALL_STYLES)
        else:
            invalid = [s for s in req if s not in ALL_STYLES]
            if invalid:
                raise ValueError(f"Unknown diagram style(s): {', '.join(invalid)}. Valid: {', '.join(ALL_STYLES)}, all")

        df = generator.create_interaction_report(self.interactions)
        if df is None or df.empty:
            return {}

        name = os.path.splitext(os.path.basename(self.pdb_file))[0]
        pairs = [(a, b) for a, b in interaction_map.chain_pairs(df) if a != b][:max_pairs]
        conf = load_confidence(self.structure, confidence_file) if ('spectrum' in req or confidence_file) else None
        out: Dict[str, Any] = {}

        if 'chord' in req:
            p = chord_diagram.draw_chord_diagram(
                df, f"{output_prefix}_chord.png",
                title=f"Interface Circos chord — {name}",
                color_scheme=color_scheme, dpi=dpi,
            )
            if p:
                out['chord'] = p
        if 'sequence' in req:
            p = contact_plots.draw_sequence_track(
                self.structure, df, f"{output_prefix}_sequence.png",
                title=f"Interface sequence track — {name}",
                color_scheme=color_scheme, dpi=dpi,
            )
            if p:
                out['sequence'] = p
        if 'geometry' in req:
            p = contact_plots.draw_geometry_check(
                df, f"{output_prefix}_geometry.png",
                title=f"Contact geometry check — {name}",
                color_scheme=color_scheme, dpi=dpi,
            )
            if p:
                out['geometry'] = p

        for a, b in pairs:
            tag = f"{a}-{b}"
            if 'matrix' in req:
                p = contact_plots.draw_contact_matrix(
                    df, a, b, f"{output_prefix}_matrix_{tag}.png",
                    title=f"Contact distance matrix — {name} ({tag})",
                    color_scheme=color_scheme, dpi=dpi,
                )
                if p:
                    out[f"matrix_{tag}"] = p
            if 'flow' in req:
                p = contact_plots.draw_contact_flow(
                    df, a, b, f"{output_prefix}_flow_{tag}.png",
                    title=f"Interface contact flow — {name} ({tag})",
                    color_scheme=color_scheme, dpi=dpi,
                )
                if p:
                    out[f"flow_{tag}"] = p
            if 'energy' in req:
                p = energy_attribution.draw_energy_attribution(
                    self.structure, a, b, f"{output_prefix}_energy_{tag}.png",
                    title=f"Additive interface energy — {name} ({tag})",
                    color_scheme=color_scheme, dpi=dpi,
                )
                if p:
                    out[f"energy_{tag}"] = p
            if 'section' in req:
                p = interface_section.draw_interface_section(
                    self.structure, df, a, b, f"{output_prefix}_section_{tag}.png",
                    title=f"Interface tomographic section — {name} ({tag})",
                    color_scheme=color_scheme, dpi=dpi,
                )
                if p:
                    out[f"section_{tag}"] = p
            if 'atlas' in req:
                p = interface_section.draw_interface_atlas(
                    self.structure, df, a, b, f"{output_prefix}_atlas_{tag}.png",
                    title=f"Interface orthographic atlas — {name} ({tag})",
                    color_scheme=color_scheme, dpi=dpi,
                )
                if p:
                    out[f"atlas_{tag}"] = p
            if 'hydration' in req:
                p = hydration_map.draw_hydration_map(
                    self.structure, df, a, b, f"{output_prefix}_hydration_{tag}.png",
                    title=f"Interface hydration network — {name} ({tag})",
                    color_scheme=color_scheme, dpi=dpi,
                )
                if p:
                    out[f"hydration_{tag}"] = p
            if 'spectrum' in req:
                p = interface_spectrum.draw_interface_spectrum(
                    self.structure, df, a, b, f"{output_prefix}_spectrum_{tag}.png",
                    buried=self.buried_surface(a, b),
                    confidence=conf,
                    title=f"Interface biophysical spectrum — {name} ({tag})",
                    color_scheme=color_scheme, dpi=dpi,
                )
                if p:
                    out[f"spectrum_{tag}"] = p
            if 'lattice' in req:
                p = interface_lattice.draw_interface_lattice(
                    self.structure, df, a, b, f"{output_prefix}_lattice_{tag}.png",
                    title=f"Interface 1 Å cavity lattice — {name} ({tag})",
                    color_scheme=color_scheme, dpi=dpi,
                )
                if p:
                    out[f"lattice_{tag}"] = p

        return out

    def compare_with(
        self,
        other_pdb: str,
        output_prefix: str = "pandappi",
        chains: Optional[List[str]] = None,
        distance_cutoff: float = 4.5,
        include_intrachain: bool = False,
        color_scheme: Optional[Any] = None,
        max_pairs: int = 6,
        dpi: int = 300,
    ) -> Dict[str, str]:
        """
        Compare this structure's interfaces against ``other_pdb`` (e.g., WT vs mutant,
        apo vs holo, or two conformations) and render difference diagrams per chain pair.
        """
        from .visualization import difference_diagram

        other = PandaPPI(other_pdb, chains=chains if chains is not None else self.chains)
        other.map_interactions(distance_cutoff=distance_cutoff, include_intrachain=include_intrachain)

        df_a = generator.create_interaction_report(self.interactions)
        df_b = generator.create_interaction_report(other.interactions)
        if df_a is None:
            df_a = pd.DataFrame(columns=['Interaction_Type', 'Chain1', 'Residue1', 'Atom1', 'Chain2', 'Residue2', 'Atom2', 'Distance_Å'])
        if df_b is None:
            df_b = pd.DataFrame(columns=['Interaction_Type', 'Chain1', 'Residue1', 'Atom1', 'Chain2', 'Residue2', 'Atom2', 'Distance_Å'])

        pairs_a = [(a, b) for a, b in interaction_map.chain_pairs(df_a) if a != b] if not df_a.empty else []
        pairs_b = [(a, b) for a, b in interaction_map.chain_pairs(df_b) if a != b] if not df_b.empty else []
        all_pairs = list(dict.fromkeys(pairs_a + pairs_b))[:max_pairs]

        label_a = os.path.splitext(os.path.basename(self.pdb_file))[0]
        label_b = os.path.splitext(os.path.basename(other_pdb))[0]
        out: Dict[str, str] = {}
        for a, b in all_pairs:
            p = difference_diagram.draw_difference_diagram(
                df_a, df_b, a, b, f"{output_prefix}_diff_{a}-{b}.png",
                label_a=label_a, label_b=label_b,
                color_scheme=color_scheme, dpi=dpi,
            )
            if p:
                out[f"{a}-{b}"] = p
        return out

    def create_pub_figure(
        self,
        output_prefix: str = "pandappi",
        journal: str = "nature",
        confidence_file: Optional[str] = None,
        color_scheme: Optional[Any] = None,
        max_pairs: int = 4,
        dpi: int = 300,
    ) -> Dict[str, Dict[str, str]]:
        """
        Render journal-width 4-panel publication plates + ready-to-paste manuscript captions
        for the top chain-pair interfaces.
        """
        from .confidence import load_confidence
        from .visualization import pub_figure

        df = generator.create_interaction_report(self.interactions)
        if df is None or df.empty:
            return {}
        name = os.path.splitext(os.path.basename(self.pdb_file))[0]
        conf = load_confidence(self.structure, confidence_file)
        pairs = [(a, b) for a, b in interaction_map.chain_pairs(df) if a != b][:max_pairs]
        out: Dict[str, Dict[str, str]] = {}
        for a, b in pairs:
            res = pub_figure.draw_pub_figure(
                self.structure, df, a, b,
                f"{output_prefix}_pub_{journal.lower()}_{a}-{b}.png",
                buried=self.buried_surface(a, b),
                confidence=conf,
                journal=journal,
                structure_name=name,
                color_scheme=color_scheme,
                dpi=dpi,
            )
            if res:
                out[f"{a}-{b}"] = res
        return out

    def export_extra(
        self,
        formats: Union[str, List[str]],
        output_prefix: str = "pandappi",
        color_scheme: Optional[Any] = None,
        max_pairs: int = 4,
    ) -> Dict[str, Any]:
        """
        Export portable interactive & publication representations:
        ``network`` (offline draggable HTML), ``tikz`` (LaTeX/TikZ .tex),
        ``vega`` (Vega-Lite v5 .vl.json), ``plotly`` (.plotly.json + .html), or ``all``.
        """
        from .visualization import exporters

        ALL_FMTS = ('network', 'tikz', 'vega', 'plotly')
        if isinstance(formats, str):
            req = [f.strip().lower() for f in formats.split(',') if f.strip()]
        else:
            req = [str(f).strip().lower() for f in formats if str(f).strip()]
        if 'all' in req:
            req = list(ALL_FMTS)
        else:
            invalid = [f for f in req if f not in ALL_FMTS]
            if invalid:
                raise ValueError(f"Unknown export format(s): {', '.join(invalid)}. Valid: {', '.join(ALL_FMTS)}, all")

        df = generator.create_interaction_report(self.interactions)
        if df is None or df.empty:
            return {}
        name = os.path.splitext(os.path.basename(self.pdb_file))[0]
        out: Dict[str, Any] = {}

        if 'network' in req:
            out['network'] = exporters.export_interactive_network_html(
                df, f"{output_prefix}_network_interactive.html",
                title=f"PandaPPI Interactive Network — {name}",
                color_scheme=color_scheme,
            )
        if 'vega' in req:
            out['vega'] = exporters.export_vega_lite(
                df, f"{output_prefix}_contacts.vl.json",
                title=f"PandaPPI Interface Contacts — {name}",
                color_scheme=color_scheme,
            )
        if 'plotly' in req:
            out['plotly'] = exporters.export_plotly(
                df, f"{output_prefix}_contacts.plotly.json",
                title=f"PandaPPI Interface Contacts — {name}",
                color_scheme=color_scheme,
            )
        if 'tikz' in req:
            pairs = [(a, b) for a, b in interaction_map.chain_pairs(df) if a != b][:max_pairs]
            for a, b in pairs:
                out[f"tikz_{a}-{b}"] = exporters.export_tikz(
                    df, a, b, f"{output_prefix}_tikz_{a}-{b}.tex",
                    color_scheme=color_scheme,
                )
        return out

    def sanitize_gml_attributes(self, graph):
        for node, attrs in graph.nodes(data=True):
            for key, value in attrs.items():
                if isinstance(value, (np.generic,)):
                    graph.nodes[node][key] = value.item()
        for u, v, attrs in graph.edges(data=True):
            for key, value in attrs.items():
                if isinstance(value, (np.generic,)):
                    graph[u][v][key] = value.item()

    def create_interaction_network(self, output_file: Optional[str] = None,
                              interaction_types: Optional[List[str]] = None):
        """
        Create a network visualization of interactions.
        Args:
            output_file: Optional output file to save the network visualization
            interaction_types: Types of interactions to include in the network
        """
        if not self.interactions:
            print("No interactions to visualize. Run map_interactions() first.")
            return
            
        if interaction_types:
            filtered_interactions = {
                k: v for k, v in self.interactions.items() if k in interaction_types
            }
        else:
            filtered_interactions = self.interactions
            
        # Get the graph and figure objects
        network_graph, fig = network.create_interaction_network(self.structure, filtered_interactions)
        
        # Handle PNG output with proper extension handling
        if output_file:
            # Create standardized output filename for PNG
            if output_file.endswith('.png'):
                output_png = output_file
            elif output_file.endswith('.html'):
                output_png = output_file.replace('.html', '.png')
            else:
                output_png = f"{output_file}.png"
                
            # Save the figure and immediately close it
            with plt.rc_context(interaction_map.NATURE_RC):  # fonts resolve at render time
                fig.savefig(output_png, dpi=300, facecolor='white')
                fig.savefig(os.path.splitext(output_png)[0] + '.pdf', facecolor='white')
            plt.close(fig)  # CRITICAL: Clean up matplotlib's state
            logger.info(f"Network visualization saved to {output_png}")
        
        # Handle GML output with proper extension handling
        if output_file:
            self.sanitize_gml_attributes(network_graph)
            
            # Create standardized output filename for GML
            if output_file.endswith('.gml'):
                output_gml = output_file
            elif output_file.endswith(('.html', '.png')):
                output_gml = output_file.replace('.html', '.gml').replace('.png', '.gml')
            else:
                output_gml = f"{output_file}.gml"
                
            nx.write_gml(network_graph, output_gml)
            logger.info(f"Network graph saved to {output_gml}")
            
        # Return the network graph object
        return network_graph

    # In your analyzer class in core.py
    def export_visualization_scripts(self, output_prefix: str,
                                     interaction_types: Optional[List[str]] = None):
        """
        Export scripts that show the interactions in PyMOL, ChimeraX, Chimera, VMD and Mol*.

        Returns:
            Dictionary mapping program names to generated filenames
        """
        if not self.structure or not self.interactions:
            print("No structure or interactions to visualize. Run map_interactions() first.")
            return {}
        filtered = self.interactions
        if interaction_types:
            filtered = {k: v for k, v in self.interactions.items() if k in interaction_types}
        df = generator.create_interaction_report(filtered)
        if df is None:
            return {}

        # the scripts load this copy of the structure, which sits next to them
        pdb_file = f"{output_prefix}.pdb"
        if not os.path.exists(pdb_file):
            io = PDBIO()
            io.set_structure(self.structure)
            io.save(pdb_file)
        output_files = viewer_scripts.write_all(df, pdb_file, output_prefix)
        molstar_file = f"{output_prefix}.molj"
        self._export_molstar_state(molstar_file, pdb_file, filtered)
        output_files["Molstar"] = molstar_file
        return output_files

    def _export_molstar_state(self, output_file: str, pdb_file: str, 
                         interactions: Dict[str, List[Dict]]):
        """
        Generate Molstar state file (.molj) to visualize interactions.
        
        This creates a file that can be directly loaded into the Molstar web viewer
        at https://molstar.org/viewer/
        """
        import json
        import os
        
        # Define colors for different interaction types (hexadecimal integers)
        interaction_colors = {
            'hydrogen_bonds': 0x0000FF,  # blue
            'ionic_interactions': 0xFF0000,  # red
            'salt_bridges': 0xFFFF00,  # yellow
            'hydrophobic_interactions': 0xFFA500,  # orange
            'pi_stacking': 0x800080,  # purple
            'pi_cation': 0x008000,  # green
            'disulfide': 0xDAA520,  # gold
            'water_mediated': 0x00BFFF,  # deep sky blue
            'ch_pi': 0x20B2AA,  # light sea green
            'halogen_bond': 0x00CED1,  # dark turquoise
            'van_der_waals': 0x708090,  # slate gray
            'amide_aromatic': 0x9370DB,  # medium purple
            'amide_amide': 0xFF69B4   # hot pink
        }
        
        # Get the PDB file basename for reference in the state
        pdb_basename = os.path.basename(pdb_file)
        
        # Create the base Molstar state structure
        state = {
            "timestamp": int(time.time() * 1000),  # Current time in milliseconds
            "format": {
                "name": "molstar-state",
                "version": "3"
            },
            "state": {
                "viewport": {
                    "width": 800,
                    "height": 600
                },
                "camera": {
                    "mode": "perspective",
                    "fov": 45,
                    "position": {"x": 0, "y": 0, "z": 100}
                },
                "theme": {
                    "name": "light"
                },
                "settings": {
                    "rendering": {
                        "quality": "auto",
                        "background": {
                            "color": 0xFFFFFF  # White background
                        }
                    }
                },
                "snapshots": [],
                "components": {
                    "root": {
                        "type": "root",
                        "transforms": [],
                        "cell": {"state": {}, "params": {}, "reprList": [], "current": -1},
                        "assignments": [],
                        "children": [
                            {
                                "type": "data-component",
                                "dataId": "0",
                                "label": "Main Structure",
                                "params": {},
                                "cell": {
                                    "state": {},
                                    "params": {},
                                    "reprList": [
                                        {
                                            "id": "cartoon-representation",
                                            "type": "representation",
                                            "params": {
                                                "type": "cartoon",
                                                "params": {
                                                    "quality": "auto",
                                                    "alpha": 0.7
                                                }
                                            }
                                        }
                                    ],
                                    "current": 0
                                },
                                "transforms": []
                            }
                        ]
                    }
                },
                "behaviors": {},
                "plugin": {}
            },
            "data": [
                {
                    "id": "0",
                    "kind": "model",
                    "format": "pdb",
                    "source": {
                        "name": pdb_basename,
                        "type": "file"
                    }
                }
            ],
            "annotations": {
                "groups": [],
                "annotations": []
            }
        }
        
        # Create a group for each interaction type
        group_index = 0
        annotation_index = 0
        
        for interaction_type, interactions_list in interactions.items():
            if not interactions_list:
                continue
                
            # Get color for this interaction type
            color = interaction_colors.get(interaction_type, 0x808080)  # Default gray
            nice_name = interaction_type.replace('_', ' ').title()
            
            # Add a group for this interaction type
            group = {
                "id": f"group-{group_index}",
                "color": color,
                "label": nice_name,
                "type": "group"
            }
            state["annotations"]["groups"].append(group)
            
            # Add each interaction as an annotation
            for interaction in interactions_list:
                try:
                    # Extract residue info based on interaction type
                    if interaction_type == 'hydrogen_bonds':
                        chain1 = interaction.get('donor_chain')
                        res1 = interaction.get('donor_residue', '').split()[-1] if ' ' in interaction.get('donor_residue', '') else interaction.get('donor_residue', '')
                        atom1 = interaction.get('donor_atom')
                        
                        chain2 = interaction.get('acceptor_chain')
                        res2 = interaction.get('acceptor_residue', '').split()[-1] if ' ' in interaction.get('acceptor_residue', '') else interaction.get('acceptor_residue', '')
                        atom2 = interaction.get('acceptor_atom')
                        
                        # Skip if missing data
                        if not all([chain1, res1, atom1, chain2, res2, atom2]):
                            continue
                        
                        target1 = {
                            "labelAsId": False, 
                            "entityId": "0", 
                            "chainId": chain1,
                            "residueNumber": int(res1) if res1.isdigit() else res1, 
                            "atomName": atom1
                        }
                        
                        target2 = {
                            "labelAsId": False, 
                            "entityId": "0", 
                            "chainId": chain2,
                            "residueNumber": int(res2) if res2.isdigit() else res2, 
                            "atomName": atom2
                        }
                        
                    elif interaction_type in ['ionic_interactions', 'salt_bridges']:
                        # Similar extraction as in other functions
                        if all(k in interaction for k in ['positive_residue', 'positive_chain']):
                            chain1 = interaction.get('positive_chain')
                            res1 = interaction.get('positive_residue', '').split()[-1] if ' ' in interaction.get('positive_residue', '') else interaction.get('positive_residue', '')
                            atom1 = interaction.get('positive_atom')
                            
                            chain2 = interaction.get('negative_chain')
                            res2 = interaction.get('negative_residue', '').split()[-1] if ' ' in interaction.get('negative_residue', '') else interaction.get('negative_residue', '')
                            atom2 = interaction.get('negative_atom')
                        else:
                            # Fallback to generic naming
                            chain1 = interaction.get('chain1')
                            res1 = interaction.get('residue1', '').split()[-1] if ' ' in interaction.get('residue1', '') else interaction.get('residue1', '')
                            atom1 = interaction.get('atom1')
                            
                            chain2 = interaction.get('chain2')
                            res2 = interaction.get('residue2', '').split()[-1] if ' ' in interaction.get('residue2', '') else interaction.get('residue2', '')
                            atom2 = interaction.get('atom2')
                        
                        # Skip if missing essential data
                        if not all([chain1, res1, chain2, res2]):
                            continue
                        
                        # Use CA atoms if specific atoms not provided
                        if not atom1:
                            atom1 = "CA"
                        if not atom2:
                            atom2 = "CA"
                        
                        target1 = {
                            "labelAsId": False, 
                            "entityId": "0", 
                            "chainId": chain1,
                            "residueNumber": int(res1) if res1.isdigit() else res1, 
                            "atomName": atom1
                        }
                        
                        target2 = {
                            "labelAsId": False, 
                            "entityId": "0", 
                            "chainId": chain2,
                            "residueNumber": int(res2) if res2.isdigit() else res2, 
                            "atomName": atom2
                        }
                    
                    else:
                        # Generic handling for other interaction types
                        chain1 = interaction.get('chain1', interaction.get('residue1_chain'))
                        res1 = interaction.get('residue1', '').split()[-1] if ' ' in interaction.get('residue1', '') else interaction.get('residue1', '')
                        atom1 = interaction.get('atom1')
                        
                        chain2 = interaction.get('chain2', interaction.get('residue2_chain'))
                        res2 = interaction.get('residue2', '').split()[-1] if ' ' in interaction.get('residue2', '') else interaction.get('residue2', '')
                        atom2 = interaction.get('atom2')
                        
                        # Skip if missing essential data
                        if not all([chain1, res1, chain2, res2]):
                            continue
                        
                        # Use CA atoms if specific atoms not provided
                        if not atom1:
                            atom1 = "CA"
                        if not atom2:
                            atom2 = "CA"
                        
                        target1 = {
                            "labelAsId": False, 
                            "entityId": "0", 
                            "chainId": chain1,
                            "residueNumber": int(res1) if res1.isdigit() else res1, 
                            "atomName": atom1
                        }
                        
                        target2 = {
                            "labelAsId": False, 
                            "entityId": "0", 
                            "chainId": chain2,
                            "residueNumber": int(res2) if res2.isdigit() else res2, 
                            "atomName": atom2
                        }
                    
                    # Create the distance annotation
                    annotation = {
                        "id": f"annotation-{annotation_index}",
                        "type": "distance",
                        "targets": [target1, target2],
                        "color": color,
                        "label": f"{nice_name} {chain1}:{res1}-{chain2}:{res2}",
                        "groupId": f"group-{group_index}"
                    }
                    
                    state["annotations"]["annotations"].append(annotation)
                    annotation_index += 1
                    
                except Exception as e:
                    logger.warning(f"Error processing interaction for Molstar: {e}")
                    continue
            
            # Increment group index for the next type
            group_index += 1
        
        # Also add a representation to highlight all interacting residues
        all_interacting_residues = set()
        
        # Collect all residues involved in interactions
        for interaction_type, interactions_list in interactions.items():
            for interaction in interactions_list:
                try:
                    # Extract residue info by interaction type (simplified for clarity)
                    if interaction_type == 'hydrogen_bonds':
                        chain1, res1 = interaction.get('donor_chain'), interaction.get('donor_residue', '').split()[-1] if ' ' in interaction.get('donor_residue', '') else interaction.get('donor_residue', '')
                        chain2, res2 = interaction.get('acceptor_chain'), interaction.get('acceptor_residue', '').split()[-1] if ' ' in interaction.get('acceptor_residue', '') else interaction.get('acceptor_residue', '')
                    elif interaction_type in ['ionic_interactions', 'salt_bridges']:
                        if all(k in interaction for k in ['positive_residue', 'positive_chain']):
                            chain1, res1 = interaction.get('positive_chain'), interaction.get('positive_residue', '').split()[-1] if ' ' in interaction.get('positive_residue', '') else interaction.get('positive_residue', '')
                            chain2, res2 = interaction.get('negative_chain'), interaction.get('negative_residue', '').split()[-1] if ' ' in interaction.get('negative_residue', '') else interaction.get('negative_residue', '')
                        else:
                            chain1, res1 = interaction.get('chain1'), interaction.get('residue1', '').split()[-1] if ' ' in interaction.get('residue1', '') else interaction.get('residue1', '')
                            chain2, res2 = interaction.get('chain2'), interaction.get('residue2', '').split()[-1] if ' ' in interaction.get('residue2', '') else interaction.get('residue2', '')
                    else:
                        chain1, res1 = interaction.get('chain1', interaction.get('residue1_chain')), interaction.get('residue1', '').split()[-1] if ' ' in interaction.get('residue1', '') else interaction.get('residue1', '')
                        chain2, res2 = interaction.get('chain2', interaction.get('residue2_chain')), interaction.get('residue2', '').split()[-1] if ' ' in interaction.get('residue2', '') else interaction.get('residue2', '')
                    
                    # Add to set if we have valid data
                    if chain1 and res1:
                        all_interacting_residues.add((chain1, res1))
                    if chain2 and res2:
                        all_interacting_residues.add((chain2, res2))
                        
                except Exception:
                    continue
        
        # Add a ball-and-stick representation for interacting residues
        if all_interacting_residues:
            # Create a Molstar selection expression for all interacting residues
            selection_parts = []
            for chain, res in all_interacting_residues:
                res_num = res if res.isdigit() else f"'{res}'"  # Handle non-numeric residue IDs
                selection_parts.append(f"(chain {chain} and residue {res_num})")
            
            selection_expression = " or ".join(selection_parts)
            
            # Add a new representation for these residues
            state["state"]["components"]["root"]["children"][0]["cell"]["reprList"].append({
                "id": "interacting-residues",
                "type": "representation",
                "params": {
                    "type": "ball-and-stick",
                    "params": {
                        "quality": "auto",
                        "alpha": 1.0,
                        "aspectRatio": 2.0,
                        "bondSpacing": 1.0,
                        "bondOrder": True
                    }
                }
            })
        
        # Write the state file
        try:
            with open(output_file, 'w') as f:
                json.dump(state, f, indent=2)
            logger.info(f"Saved Molstar state file to {output_file}")
        except Exception as e:
            logger.error(f"Error saving Molstar state file: {e}")
        
        return output_file