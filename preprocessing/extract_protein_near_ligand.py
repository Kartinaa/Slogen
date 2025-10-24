#!/usr/bin/env python3
"""
Extract protein residues within 6Å of a ligand molecule from SDF file.

This script takes a protein PDB file and a ligand SDF file as input,
and outputs a new PDB file containing only the protein residues that have
at least one atom within 6Å of any ligand atom.

Usage:
    python extract_protein_near_ligand.py --protein protein.pdb --ligand ligand.sdf --output output.pdb [--cutoff 6.0]
"""

import os
import argparse
from rdkit import Chem
from Bio.PDB import PDBParser, PDBIO, Select, NeighborSearch


def extract_protein_near_ligand(protein_file, ligand_file, output_file, cutoff=6.0):
    """
    Extract protein residues that have at least one atom within cutoff distance
    of any ligand atom.
    
    Parameters
    ----------
    protein_file : str
        Path to the protein PDB file
    ligand_file : str
        Path to the ligand SDF file
    output_file : str
        Path for the output PDB file
    cutoff : float, optional
        Distance cutoff in Angstroms (default: 6.0)
    
    Returns
    -------
    str
        Path to the output file
    """
    print(f"Processing protein: {protein_file}")
    print(f"Processing ligand: {ligand_file}")
    print(f"Distance cutoff: {cutoff} Å")
    
    # Load ligand from SDF file
    suppl = Chem.SDMolSupplier(ligand_file)
    ligand_mol = next(iter(suppl))
    if ligand_mol is None:
        raise ValueError(f"Could not load ligand from SDF: {ligand_file}")
    
    # Convert SDF to PDB block for BioPython
    ligand_pdb_block = Chem.MolToPDBBlock(ligand_mol)
    ligand_temp_file = ligand_file.replace('.sdf', '_temp.pdb')
    with open(ligand_temp_file, 'w') as f:
        f.write(ligand_pdb_block)
    
    try:
        # Parse protein and ligand structures
        parser = PDBParser(QUIET=True)
        protein_structure = parser.get_structure("protein", protein_file)
        ligand_structure = parser.get_structure("ligand", ligand_temp_file)
        
        # Get all ligand atoms
        ligand_atoms = [atom for atom in ligand_structure.get_atoms()]
        
        # Create NeighborSearch object
        ns = NeighborSearch(ligand_atoms)
        
        # Find residues within cutoff distance
        selected_residues = set()
        for model in protein_structure:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        if ns.search(atom.get_coord(), cutoff):
                            selected_residues.add((chain.get_id(), residue.get_id()))
                            break
        
        print(f"Found {len(selected_residues)} residues within {cutoff} Å of ligand")
        
        # Define custom Select class for filtering
        class ResidueSelect(Select):
            def accept_residue(self, residue):
                chain_id = residue.get_parent().get_id()
                res_id = residue.get_id()
                return (chain_id, res_id) in selected_residues
        
        # Write filtered structure
        io = PDBIO()
        io.set_structure(protein_structure)
        io.save(output_file, ResidueSelect())
        
        print(f"Filtered protein saved to: {output_file}")
        
    finally:
        # Clean up temporary file
        if os.path.exists(ligand_temp_file):
            os.remove(ligand_temp_file)
    
    return output_file


def main():
    parser = argparse.ArgumentParser(
        description="Extract protein residues within cutoff distance of ligand",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python extract_protein_near_ligand.py --protein protein.pdb --ligand ligand.sdf --output filtered.pdb
    python extract_protein_near_ligand.py --protein protein.pdb --ligand ligand.sdf --output filtered.pdb --cutoff 8.0
        """
    )
    
    parser.add_argument(
        '--protein', '-p',
        required=True,
        help='Path to input protein PDB file'
    )
    
    parser.add_argument(
        '--ligand', '-l',
        required=True,
        help='Path to input ligand SDF file'
    )
    
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Path to output PDB file'
    )
    
    parser.add_argument(
        '--cutoff', '-c',
        type=float,
        default=6.0,
        help='Distance cutoff in Angstroms (default: 6.0)'
    )
    
    args = parser.parse_args()
    
    # Validate input files
    if not os.path.isfile(args.protein):
        raise FileNotFoundError(f"Protein file not found: {args.protein}")
    
    if not os.path.isfile(args.ligand):
        raise FileNotFoundError(f"Ligand file not found: {args.ligand}")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Extract protein residues near ligand
    try:
        result = extract_protein_near_ligand(
            protein_file=args.protein,
            ligand_file=args.ligand,
            output_file=args.output,
            cutoff=args.cutoff
        )
        print(f"✅ Successfully extracted protein residues to: {result}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
