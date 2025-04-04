import os
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdchem import BondType
import concurrent.futures
from concurrent.futures import ProcessPoolExecutor, as_completed
from Bio.PDB import PDBParser, PDBIO, Select, NeighborSearch
from scipy.spatial.distance import cdist
import pickle


def extract_protein_near_ligand_biopython(protein_file, ligand_file, output_path, cutoff= 6.00):
    """
    Extracts protein residues (not individual atoms) that have at least one atom 
    within a specified cutoff (in Å) of any ligand atom. If the ligand file is in 
    SDF format, it is converted to a temporary PDB file.
    
    Parameters
    ----------
    protein_file : str
        Path to the protein PDB file.
    ligand_file : str
        Path to the ligand file (PDB or SDF).
    output_path : str
        Where to save the filtered protein PDB file.
    cutoff : float, optional
        Distance cutoff in Å (default 6.0 Å).
        
    Returns
    -------
    output_path : str
        The path to the saved filtered protein PDB file.
    """
    # If ligand is SDF, convert it to PDB using RDKit.
    ligand_ext = os.path.splitext(ligand_file)[1].lower()
    if ligand_ext == '.sdf':
        ligand_mol = next(iter(Chem.SDMolSupplier(ligand_file)))
        if ligand_mol is None:
            raise ValueError(f"Could not load ligand from SDF: {ligand_file}")
        ligand_pdb_block = Chem.MolToPDBBlock(ligand_mol)
        ligand_temp_file = ligand_file.replace('.sdf', '_temp.pdb')
        with open(ligand_temp_file, 'w') as f:
            f.write(ligand_pdb_block)
        ligand_to_use = ligand_temp_file
    else:
        ligand_to_use = ligand_file

    # Parse the protein and ligand structures.
    parser = PDBParser(QUIET=True)
    protein_structure = parser.get_structure("protein", protein_file)
    ligand_structure  = parser.get_structure("ligand", ligand_to_use)
    
    # Gather all ligand atoms.
    ligand_atoms = [atom for atom in ligand_structure.get_atoms()]
    
    # Create a NeighborSearch object.
    from Bio.PDB.NeighborSearch import NeighborSearch
    ns = NeighborSearch(ligand_atoms)
    
    # Determine which residues in the protein have at least one atom within cutoff Å.
    selected_residues = set()
    for model in protein_structure:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    if ns.search(atom.get_coord(), cutoff):
                        selected_residues.add((chain.get_id(), residue.get_id()))
                        break

    # Define a custom Select class that accepts only the selected residues.
    class ResidueSelect(Select):
        def accept_residue(self, residue):
            chain_id = residue.get_parent().get_id()
            res_id = residue.get_id()  # A tuple: (hetfield, resseq, icode)
            return (chain_id, res_id) in selected_residues

    # # Before saving, renumber atoms so that serial numbers start at 1.
    # renumber_atoms(protein_structure)
    
    # Write out the filtered structure.
    io = PDBIO()
    io.set_structure(protein_structure)
    io.save(output_path, ResidueSelect())
    print(f"Extracted protein residues (within {cutoff} Å) saved to: {output_path}")
    return output_path



def cut_molecule(sdf_file, protein_file, protein_name, ligand_name, output_folder):
    """
    This function:
      1. Takes an SDF file as input.
      2. Extract residues that are within 10 Å of the ligand.
      3. Iterates through all *cuttable* single bonds.
      4. Splits the molecule, inserts dummy atoms, and creates two fragments.
      5. The small fragment must be smaller than 150 Da.
      6. The breaking point should be 4 Å or less from the protein.
      7. Saves the big/small fragments into the output_folder.
      8. Returns a list of tuples for each valid fragment cut:
         (protein_10A_pdb_path, whole_ligand_path, big_fragment_path, small_fragment_path, ratio_or_index)
    """
    print(f"Processing the file: {sdf_file}")

    if not os.path.isfile(sdf_file):
        print(f"Error - the file path doesn't exist: {sdf_file}")
        return []

    # Attempt to load the molecule
    suppl = Chem.SDMolSupplier(sdf_file)
    mol = suppl[0] if suppl and len(suppl) > 0 else None
    if mol is None:
        print(f"Failed to load sdf file as an RDKit molecule: {sdf_file}")
        return []

    # Extract the protein residues within 10 Å of the ligand.
    # Create an output filename by appending '_10A' before the .pdb extension.
    protein_file_10A = protein_file.replace(".pdb", "_6A.pdb")
    try:
        protein_file_10A = extract_protein_near_ligand_biopython(protein_file, sdf_file, protein_file_10A, cutoff=6.0)
    except Exception as e:
        print(f"Error extracting protein near ligand: {e}")
        protein_file_10A = None
        
    parser = PDBParser(QUIET=True)
    protein_structure = parser.get_structure("prot", protein_file_10A)
    protein_coords = [atom.get_coord() for atom in protein_structure.get_atoms()]
    ligand_coords = mol.GetConformer().GetPositions()
    

    # Identify cuttable bonds
    cuttable_bonds = [
        bond for bond in mol.GetBonds()
        if (bond.GetBondType() == Chem.rdchem.BondType.SINGLE 
            and not bond.IsInRing()
            and not bond.GetIsAromatic())
    ] # and not bond.GetIsConjugated()]

    results_for_index = []
    cut_count = 0

    for bond in cuttable_bonds:
        # Create a copy of the molecule for modification
        mol_copy = Chem.RWMol(mol)

        # Get bond indices
        atom1 = bond.GetBeginAtomIdx()
        atom2 = bond.GetEndAtomIdx()
        
        # Check the distance cutoff
        if len(protein_coords) == 0:
            print(f"No protein atoms found in {protein_file_10A} — skipping.")
            continue  # Skip this bond
        if len(ligand_coords) <= max(atom1, atom2):
            print(f"Invalid atom indices for ligand — skipping.")
            continue
        dist_matrix = cdist([ligand_coords[atom1], ligand_coords[atom2]], protein_coords)
        min_dist = dist_matrix.min()
        if min_dist > 4.0:
            continue
        
        # Break the bond and add dummy atoms
        mol_copy.RemoveBond(atom1, atom2)
        dummy1 = mol_copy.AddAtom(Chem.Atom(0))  # Dummy atom (*)
        dummy2 = mol_copy.AddAtom(Chem.Atom(0))

        # Connect dummy atoms to the original atoms
        mol_copy.AddBond(atom1, dummy1, BondType.SINGLE)
        mol_copy.AddBond(atom2, dummy2, BondType.SINGLE)

        # Convert to a regular molecule and fragment
        fragmented_mol = mol_copy.GetMol()
        frags = Chem.GetMolFrags(fragmented_mol, asMols=True)

        if len(frags) == 2:
            frag1, frag2 = frags
            num_heavy_atoms_1 = frag1.GetNumHeavyAtoms()
            num_heavy_atoms_2 = frag2.GetNumHeavyAtoms()

            # Only keep fragments with >= 1 heavy atom
            if num_heavy_atoms_1 >= 1 and num_heavy_atoms_2 >= 1:
                mw1 =  Descriptors.MolWt(frag1)
                mw2 =  Descriptors.MolWt(frag2)
                
                if mw1 < 150 or mw2 < 150:
                    # Determine which fragment is "small" and which is "big"
                    if num_heavy_atoms_1 <= num_heavy_atoms_2:
                        small_frag, big_frag = frag1, frag2
                        small_num, big_num = num_heavy_atoms_1, num_heavy_atoms_2
                    else:
                        small_frag, big_frag = frag2, frag1
                        small_num, big_num = num_heavy_atoms_2, num_heavy_atoms_1

                    # Generate file paths
                    small_frag_path = os.path.join(
                        output_folder, f"{protein_name}_{ligand_name}_{cut_count}_small.sdf"
                    )
                    big_frag_path = os.path.join(
                        output_folder, f"{protein_name}_{ligand_name}_{cut_count}_big.sdf"
                    )

                    # Write fragments to disk
                    with Chem.SDWriter(small_frag_path) as w_small:
                        w_small.write(small_frag)
                    with Chem.SDWriter(big_frag_path) as w_big:
                        w_big.write(big_frag)

                    print(f"Fragments saved: '{small_frag_path}' and '{big_frag_path}'")

                    # Example numeric value: ratio of heavy atoms in the smaller piece
                    ratio = float(small_num) / (small_num + big_num)

                    # Add a record (pdb_path, big_sdf_path, small_sdf_path, ratio)
                    # Save two records for each pair to simplify downstream processing
                    results_for_index.append((protein_file_10A, sdf_file, big_frag_path, small_frag_path, ratio))
                
                else:
                    print(f"Fragments discarded (small fragment > 150 Da).")

            else:
                print("Fragments discarded (one piece < 1 heavy atom).")
        else:
            print("Fragments discarded (did not split into exactly 2).")

        cut_count += 1

    print(f"Total {cut_count} bond checks, valid fragment pairs: {len(results_for_index)}")
    return results_for_index


def process_ligand_folder(ligand_folder, protein_name, ligand_name):
    """
    Given a folder containing 'ligand.sdf' and 'protein.pdb',
    run the cut_molecule function and return the index records.
    """
    sdf_file_path = os.path.join(ligand_folder, "ligand.sdf")
    protein_file_path = os.path.join(ligand_folder, "protein.pdb")

    # Safety checks
    if not os.path.isfile(sdf_file_path):
        print(f"ligand.sdf not found in {ligand_folder}")
        return []
    if not os.path.isfile(protein_file_path):
        print(f"protein.pdb not found in {ligand_folder}")
        return []

    # Perform the cut and return results
    return cut_molecule(
        sdf_file=sdf_file_path,
        protein_file=protein_file_path,
        protein_name=protein_name,
        ligand_name=ligand_name,
        output_folder=ligand_folder
    )
    
    
def process_main_folder(data_path, index_file="index_file.pl", max_workers=4):
    """
    1. Recursively traverse the data_path for subfolders named like 'target_CHEMBLxxx'
       and within them, subfolders named 'CHEMBLxxx'.
    2. For each ligand folder, call process_ligand_folder in parallel.
    3. Gather all index records into a single list and write them to an output file.
    """
    all_index_entries = []

    # Collect tasks for parallel processing
    tasks = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for root, dirs, files in os.walk(data_path):
            # Check if the folder name matches "target_CHEMBLxxx"
            if "target_CHEMBL" in root:
                protein_name = os.path.basename(root)  # e.g., "target_CHEMBL202"

                # Search for subfolders containing "CHEMBLxxx"
                for subfolder in dirs:
                    if "CHEMBL" in subfolder:
                        ligand_folder = os.path.join(root, subfolder)
                        ligand_name = subfolder  # e.g., "CHEMBL22"
                        # Submit parallel task
                        future = executor.submit(
                            process_ligand_folder,
                            ligand_folder,
                            protein_name,
                            ligand_name
                        )
                        tasks.append(future)

        # Collect results from parallel tasks
        for future in as_completed(tasks):
            results = future.result()
            if results:
                all_index_entries.extend(results)

    # Write all index entries to a text file
    index_path = os.path.join(data_path, index_file)
    with open(index_path, "wb") as f:
        pickle.dump(all_index_entries, f)

    print(f"Index file written to: {index_path}")
    
    
if __name__ == "__main__":
    # Usage example
    data_path = "/home/yang2531/Documents/Project/GNN_VAE_draft/data/small_frag/high"
    process_main_folder(data_path, index_file="index.pkl", max_workers=20)