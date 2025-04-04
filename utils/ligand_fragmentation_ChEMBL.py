### This file is used to break molecules downloaded from ChEMBL, which are in separate .sdf files, into fragments.
import os
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import BondType
import molvs
from molvs.standardize import Standardizer
from concurrent.futures import ProcessPoolExecutor
from math import ceil

# Recursive function to collect .sdf files in a main folder
def process_data_path(data_path):
    '''
    Collect all .sdf file paths in the main ChEMBL data folder.
    '''
    sdf_list = [os.path.join(data_path, file) for file in os.listdir(data_path) if file.endswith(".sdf")]
    return sdf_list

def molecule_standardization(sdf_list):
    '''
    Standardize the molecules in the SDF files and return the SMILES strings.
    '''
    s = Standardizer()
    std_mol_list = []
    for sdf_file in sdf_list:
        supplier = Chem.SDMolSupplier(sdf_file)
        for mol in supplier:
            if mol is not None:
                mol = s.standardize(mol)
                mol = s.fragment_parent(mol)
                std_mol_list.append(mol)
    return std_mol_list
    

def cut_molecule_smi_parallel(mol_chunk, smi_path):
    '''
    This function takes an SDF file as input and iteratively cut the molecule to generates fragments in SMILES format by certain criteria:
    1. Only cut single bonds that are not in rings, not aromatic, and not conjugated.
    2. The cut split the ligand into two disconnected pieces.
    3. The two pieces contained at least one heavy atom.
    
    They will be saved in canonical smi format with dummy atoms (*) to represent the cut bond for the training of the VAE.
    Redundant fragments will be discarded.
    '''
    fragments_set = set()

    
    for mol in mol_chunk:
        if mol is None:
            continue
        
        cut_count = 0
        
        cuttable_bonds = [
            bond for bond in mol.GetBonds()
            if bond.GetBondType() == Chem.rdchem.BondType.SINGLE 
            and not bond.IsInRing() 
            and not bond.GetIsAromatic()
        ]# and not bond.GetIsConjugated()]
        
        for bond in cuttable_bonds:
            # Create a copy of the molecule for modification
            mol_copy = Chem.RWMol(mol)
                
            # Get bond indices
            atom1 = bond.GetBeginAtomIdx()
            atom2 = bond.GetEndAtomIdx()
                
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
                # Calculate heavy atoms count for size comparison
                frag1, frag2 = frags
                num_heavy_atoms_1 = frag1.GetNumHeavyAtoms()
                num_heavy_atoms_2 = frag2.GetNumHeavyAtoms()
                    
                # Only keep fragments with more than one heavy atom
                if num_heavy_atoms_1 >= 1 and num_heavy_atoms_2 >= 1:
                    # Generate canonical SMILES with dummy atoms
                    frag1_smi = Chem.MolToSmiles(frag1)
                    frag2_smi = Chem.MolToSmiles(frag2)
                            
                    fragments_set.add(frag1_smi)
                    fragments_set.add(frag2_smi)
                else:
                    print(f"Fragments discarded due to size constraints (less than 2 heavy atoms).")
            else:
                print(f"Fragments discarded due to size constraints (one cut create not 2 fragments).")
                
            
            cut_count += 1
        
        print(f"Total {cut_count} fragments pairs generated.")
    
    with open(smi_path, "w") as f:
        for smi in fragments_set:
            f.write(f"{smi}\n")
    return len(fragments_set)
    

def process_in_parallel(std_mol_list, smi_path, num_workers=4):
    """
    Distributes the molecule fragmentation across multiple CPU cores.
    """
    # Split the molecules into chunks for each worker
    chunk_size = ceil(len(std_mol_list) / num_workers)
    mol_chunks = [std_mol_list[i:i + chunk_size] for i in range(0, len(std_mol_list), chunk_size)]

    # Ensure the output file is empty before writing
    if os.path.exists(smi_path):
        os.remove(smi_path)

    # Use ProcessPoolExecutor to parallelize the work
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(cut_molecule_smi_parallel, chunk, smi_path) for chunk in mol_chunks]
        results = [future.result() for future in futures]

    print(f"Total unique fragments saved: {sum(results)}")

# Main function
smi_path = "/home/yang2531/Documents/Project/GNN_VAE/data/ChEMBL_fragments.smi" # Path to save fragments.
data_path = "/home/yang2531/Documents/Project/GNN_VAE/data/ChEMBL_sm_molecules" # Path to the main ChEMBL data folder.
    
# sdf_list = process_data_path(data_path)
# std_mol_list = molecule_standardization(sdf_list)
std_mol_list = []
with open("/home/yang2531/Documents/Project/GNN_VAE/data/ChEMBL_molecules.smi", "r") as f:
    for line in f:
        std_mol_list.append(Chem.MolFromSmiles(line.strip()))
process_in_parallel(std_mol_list, smi_path, num_workers=20)