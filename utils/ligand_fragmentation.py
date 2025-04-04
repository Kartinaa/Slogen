import os
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import BondType

smi_path = "/home/yang2531/Documents/Project/GNN_VAE/data/high_subset_fragments.smi"

def cut_molecule(sdf_file, protein_name, ligand_name, data_path):
    '''
    This function takes an SDF file as input and iteratively cut the molecule to generates 3D fragments by certain criteria:
    1. Only cut single bonds that are not in rings, not aromatic, and not conjugated.
    2. The cut split the ligand into two disconnected pieces.
    3. The two pieces contained at least one heavy atom.
    '''
    # Load the molecule
    suppl = Chem.SDMolSupplier(sdf_file)
    mol = suppl[0]  # Assuming a single molecule in the file
    
    cuttable_bonds = [bond for bond in mol.GetBonds() if bond.GetBondType() == Chem.rdchem.BondType.SINGLE and not bond.IsInRing() and not bond.GetIsAromatic()]# and not bond.GetIsConjugated()]
    cut_count = 0 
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
                # Determine which fragment is "small" and "big"
                if num_heavy_atoms_1 <= num_heavy_atoms_2:
                    small_frag, big_frag = frag1, frag2
                else:
                    small_frag, big_frag = frag2, frag1
                        
                # Save the fragments as separate SDF files with appropriate names
                small_frag_path = os.path.join(data_path, f"{protein_name}_{ligand_name}_{cut_count}_small.sdf")
                big_frag_path = os.path.join(data_path, f"{protein_name}_{ligand_name}_{cut_count}_big.sdf")
                
                Chem.SDWriter(small_frag_path).write(small_frag)
                Chem.SDWriter(big_frag_path).write(big_frag)
                print(f"Fragments successfully saved as '{small_frag_path}' and '{big_frag_path}'")
            else:
                print(f"Fragments discarded due to size constraints (less than 2 heavy atoms).")
        else:
            print(f"Fragments discarded due to size constraints (not equal 2 fragments).")
            
        
        cut_count += 1
    
    print(f"Total {cut_count} fragments pairs generated.")


# Recursive function to collect .sdf files in a main folder
def process_data_path(data_path):
    '''
    Collect all .sdf file paths in the main folder and its subfolders.
    '''
    sdf_list = []
    for root, dirs, files in os.walk(data_path):
        # Check if the folder name matches "target_CHEMBLxxx"
        if "target_CHEMBL" in root:
            protein_name = os.path.basename(root)
            
            # Search for subfolders containing "CHEMBLxxx"
            for subfolder in dirs:
                if "CHEMBL" in subfolder:
                    ligand_folder = os.path.join(root, subfolder)
                    
                    # Search for .sdf files in the ligand folder
                    for file in os.listdir(ligand_folder):
                        if file.endswith(".sdf"):
                            ligand_name = subfolder
                            sdf_file_path = os.path.join(ligand_folder, file)
                            sdf_list.append(sdf_file_path)
    return sdf_list


def cut_molecule_smi(sdf_list, smi_path):
    '''
    This function takes an SDF file as input and iteratively cut the molecule to generates fragments in SMILES format by certain criteria:
    1. Only cut single bonds that are not in rings, not aromatic, and not conjugated.
    2. The cut split the ligand into two disconnected pieces.
    3. The two pieces contained at least one heavy atom.
    
    They will be saved in canonical smi format with dummy atoms (*) to represent the cut bond for the training of the VAE.
    Redundant fragments will be discarded.
    '''
    fragments_set = set()
    
    for sdf_file in sdf_list:
        # Load the molecule
        suppl = Chem.SDMolSupplier(sdf_file)
        mol = suppl[0]  # Assuming a single molecule in the file
        
        cuttable_bonds = [
            bond for bond in mol.GetBonds()
            if bond.GetBondType() == Chem.rdchem.BondType.SINGLE 
            and not bond.IsInRing() 
            and not bond.GetIsAromatic()
            ]# and not bond.GetIsConjugated()]
        
        cut_count = 0
        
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
    
    for smi in fragments_set:
        with open(smi_path, "a") as f:
            f.write(f"{smi}\n")
            
    print(f"Total {len(fragments_set)} unique fragments saved in '{smi_path}'.")



# Usage Example: Set your main folder path here
data_path = "/home/yang2531/Documents/Project/GNN_VAE/data/BindingNetv2_High_subset/high"
sdf_list = process_data_path(data_path)
cut_molecule_smi(sdf_list, smi_path)
