import os
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdchem import BondType
from rdkit.Chem import ChemicalFeatures
from rdkit import RDConfig

ATOM_FAMILIES = ['Acceptor', 'Donor', 'Aromatic', 'Hydrophobe', 'LumpedHydrophobe', 'NegIonizable', 'PosIonizable', 'ZnBinder']
ATOM_FAMILIES_ID = {s: i for i, s in enumerate(ATOM_FAMILIES)}
BOND_TYPES = {t: i for i, t in enumerate(BondType.names.values())}
BOND_NAMES = {i: t for i, t in enumerate(BondType.names.keys())}


class PDBProtein(object):

    AA_NAME_SYM = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F', 'GLY': 'G', 'HIS': 'H',
        'ILE': 'I', 'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q',
        'ARG': 'R', 'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
    }

    AA_NAME_NUMBER = {
        k: i for i, (k, _) in enumerate(AA_NAME_SYM.items())
    }

    BACKBONE_NAMES = ["CA", "C", "N", "O"]

    def __init__(self, data, mode='auto'):
        super().__init__()
        if (data[-4:].lower() == '.pdb' and mode == 'auto') or mode == 'path':
            with open(data, 'r') as f:
                self.block = f.read()
        else:
            self.block = data

        self.ptable = Chem.GetPeriodicTable()

        # Molecule properties
        self.title = 'pocket' # For the use of this code only.
        # Atom properties
        self.atoms = []
        self.element = []
        self.atomic_weight = []
        self.pos = []
        self.atom_name = []
        self.is_backbone = []
        self.atom_to_aa_type = []
        # Residue properties
        self.residues = []
        self.amino_acid = []
        self.center_of_mass = []
        self.pos_CA = []
        self.pos_C = []
        self.pos_N = []
        self.pos_O = []

        self._parse()

    def _enum_formatted_atom_lines(self):
        '''
        Iterate each line of a .pdb file to extract atom information.
        '''
        for line in self.block.splitlines():
            if line[0:6].strip() == 'ATOM':
                element_symb = line[76:78].strip().capitalize()
                if len(element_symb) == 0:
                    element_symb = line[13:14]
                ### the `yield` will turns a function into a generator, each time the generator's `__next()__` is called,
                ### the function resumes right after the last `yield` and continues until it hits the next `yield`.
                yield {
                    'line': line,
                    'type': 'ATOM',
                    'atom_id': int(line[6:11]),
                    'atom_name': line[12:16].strip(),
                    'res_name': line[17:20].strip(),
                    'chain': line[21:22].strip(),
                    'res_id': int(line[22:26]),
                    'res_insert_id': line[26:27].strip(),
                    'x': float(line[30:38]),
                    'y': float(line[38:46]),
                    'z': float(line[46:54]),
                    'occupancy': float(line[54:60]),
                    'segment': line[72:76].strip(),
                    'element_symb': element_symb,
                    'charge': line[78:80].strip(),
                }
            elif line[0:6].strip() == 'HEADER':
                yield {
                    'type': 'HEADER',
                    'value': line[10:].strip()
                }
            elif line[0:6].strip() == 'ENDMDL':
                break   # Some PDBs have more than 1 model.

    def _parse(self):
        # Process atoms
        '''
        This function create lists of:
        `self.atoms`: a list of atom information.
        `self.element`: a list of atomic numbers.
        `self.atomic_weight`: a list of atomic weights.
        `self.pos`: a list of atom positions.
        `self.atom_name`: a list of atom names.
        `self.is_backbone`: a list of boolean values indicating if the atom is a backbone atom.
        `self.atom_to_aa_type`: a list of amino acid types in number format.
        `self.residues`: a list of residues (in dictionary form).
        '''
        residues_tmp = {}
        for atom in self._enum_formatted_atom_lines():
            if atom['type'] == 'HEADER':
                self.title = atom['value'].lower()
                continue
            self.atoms.append(atom)
            atomic_number = self.ptable.GetAtomicNumber(atom['element_symb'])
            ### `next_ptr` keeps track of the index of this atom in the lists.
            next_ptr = len(self.element)
            self.element.append(atomic_number)
            self.atomic_weight.append(self.ptable.GetAtomicWeight(atomic_number))
            self.pos.append(np.array([atom['x'], atom['y'], atom['z']], dtype=np.float32))
            self.atom_name.append(atom['atom_name'])
            ### Check if the atom is a backbone atom.
            self.is_backbone.append(atom['atom_name'] in self.BACKBONE_NAMES)
            ### Convert the amino acid name to a number.
            self.atom_to_aa_type.append(self.AA_NAME_NUMBER[atom['res_name']])

            ### Create a unique identifier for each residue, and append the atom index to the list of atoms in the residue.
            chain_res_id = '%s_%s_%d_%s' % (atom['chain'], atom['segment'], atom['res_id'], atom['res_insert_id'])
            if chain_res_id not in residues_tmp:
                residues_tmp[chain_res_id] = {
                    'name': atom['res_name'],
                    'atoms': [next_ptr],
                    'chain': atom['chain'],
                    'segment': atom['segment'],
                }
            else:
                assert residues_tmp[chain_res_id]['name'] == atom['res_name']
                assert residues_tmp[chain_res_id]['chain'] == atom['chain']
                residues_tmp[chain_res_id]['atoms'].append(next_ptr)

        # Process residues
        ### Calculate the center of mass for each residue.
        ### save the backbone atom positions for each residue.
        self.residues = [r for _, r in residues_tmp.items()]
        for residue in self.residues:
            sum_pos = np.zeros([3], dtype=np.float32)
            sum_mass = 0.0
            for atom_idx in residue['atoms']:
                sum_pos += self.pos[atom_idx] * self.atomic_weight[atom_idx]
                sum_mass += self.atomic_weight[atom_idx]
                if self.atom_name[atom_idx] in self.BACKBONE_NAMES:
                    residue['pos_%s' % self.atom_name[atom_idx]] = self.pos[atom_idx]
            residue['center_of_mass'] = sum_pos / sum_mass
        
        # Process backbone atoms of residues
        for residue in self.residues:
            ### save the coordinates of the backbone atoms for each residue. 
            ### If no backbone atom is found, use the center of mass.
            self.amino_acid.append(self.AA_NAME_NUMBER[residue['name']])
            self.center_of_mass.append(residue['center_of_mass'])
            for name in self.BACKBONE_NAMES:
                pos_key = 'pos_%s' % name   # pos_CA, pos_C, pos_N, pos_O
                if pos_key in residue:
                    getattr(self, pos_key).append(residue[pos_key])
                else:
                    getattr(self, pos_key).append(residue['center_of_mass'])

    def to_dict_atom(self):
        '''
        Return a dictionary of atom information, which is used in the `ProteinLigandData` class for proprocessing the data.
        '''
        return {
            'element': np.array(self.element, dtype=int),
            'molecule_name': self.title,
            'pos': np.array(self.pos, dtype=np.float32),
            'is_backbone': np.array(self.is_backbone, dtype=bool),
            # 'atom_name': self.atom_name,
            'atom_to_aa_type': np.array(self.atom_to_aa_type, dtype=int)
        }

    def to_dict_residue(self):
        return {
            'amino_acid': np.array(self.amino_acid, dtype=int),
            'center_of_mass': np.array(self.center_of_mass, dtype=np.float32),
            'pos_CA': np.array(self.pos_CA, dtype=np.float32),
            'pos_C': np.array(self.pos_C, dtype=np.float32),
            'pos_N': np.array(self.pos_N, dtype=np.float32),
            'pos_O': np.array(self.pos_O, dtype=np.float32),
        }

    def query_residues_radius(self, center, radius, criterion='center_of_mass'):
        center = np.array(center).reshape(3)
        selected = []
        for residue in self.residues:
            distance = np.linalg.norm(residue[criterion] - center, ord=2)
            print(residue[criterion], distance)
            if distance < radius:
                selected.append(residue)
        return selected

    def query_residues_ligand(self, ligand, radius, criterion='center_of_mass'):
        selected = []
        sel_idx = set()
        # The time-complexity is O(mn).
        for center in ligand['pos']:
            for i, residue in enumerate(self.residues):
                distance = np.linalg.norm(residue[criterion] - center, ord=2)
                if distance < radius and i not in sel_idx:
                    selected.append(residue)
                    sel_idx.add(i)
        return selected

    def residues_to_pdb_block(self, residues, name='POCKET'):
        block =  "HEADER    %s\n" % name
        block += "COMPND    %s\n" % name
        for residue in residues:
            for atom_idx in residue['atoms']:
                block += self.atoms[atom_idx]['line'] + "\n"
        block += "END\n"
        return block


def parse_pdbbind_index_file(path):
    pdb_id = []
    with open(path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith('#'): continue
        pdb_id.append(line.split()[0])
    return pdb_id


def parse_sdf_file(path, dummy_symbol="R"):
    '''
    Reads a molecular structure from an SDF file and creates a structured dictionary.
    
    Dummy atoms (with symbol equal to dummy_symbol R) and bonds connecting to them
    are removed. Instead, a boolean flag is assigned to each real atom indicating if it 
    was attached to a dummy.
    
    Parameters
    ----------
    path : str
        Path to the SDF file.
    dummy_symbol : str, optional
        The element symbol of the dummy atom. Default is "R".
    
    Returns
    -------
    data : dict
        A dictionary containing the processed molecular data:
         - 'element': numpy array of atomic numbers for real atoms.
         - 'pos': numpy array of 3D coordinates for real atoms.
         - 'bond_index': numpy array (2 x N) of bond connectivity (for real atoms).
         - 'bond_type': numpy array of bond types.
         - 'center_of_mass': numpy array for the center of mass computed from real atoms.
         - 'atom_feature': numpy array of atom features for real atoms.
         - 'dummy_label': boolean numpy array marking real atoms that were connected to a dummy.
    '''
    # Build the chemical feature factory
    fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdefName)
    
    # Load molecule with RDKit
    rdmol = next(iter(Chem.SDMolSupplier(path, removeHs=False)))
    if rdmol is None:
        raise ValueError('Invalid SDF file: %s' % path)
    
    rd_num_atoms = rdmol.GetNumAtoms()
    # Compute full feature matrix (for all atoms)
    feat_mat_full = np.zeros([rd_num_atoms, len(ATOM_FAMILIES)], dtype=int)
    for feat in factory.GetFeaturesForMol(rdmol):
        feat_mat_full[feat.GetAtomIds(), ATOM_FAMILIES_ID[feat.GetFamily()]] = 1

    # Read the SDF file as text to get coordinate and bond information.
    with open(path, 'r') as f:
        sdf_lines = f.read().splitlines()
    
    # The counts are on line 4 (index 3)
    num_atoms, num_bonds = map(int, [sdf_lines[3][0:3], sdf_lines[3][3:6]])
    assert num_atoms == rd_num_atoms

    ptable = Chem.GetPeriodicTable()

    # Containers for real atoms (i.e. not dummy atoms)
    element = []         # atomic numbers
    pos = []             # 3D coordinates
    old_to_new = {}      # mapping from original atom index to new index
    dummy_indices = []   # list to record indices of dummy atoms
    
    # For center-of-mass calculation
    accum_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    accum_mass = 0.0

    # Process atom lines: atoms are on lines 5 to 5+num_atoms (index 4 to 4+num_atoms)
    atom_lines = list(map(lambda x: x.split(), sdf_lines[4:4+num_atoms]))
    for i, tokens in enumerate(atom_lines):
        x, y, z = map(float, tokens[:3])
        symb = tokens[3]
        # Check if the atom is a dummy (using the provided dummy_symbol)
        if symb == dummy_symbol:
            dummy_indices.append(i)
            continue  # Skip dummy atoms
        # Process real atom
        new_index = len(element)
        old_to_new[i] = new_index
        atomic_number = ptable.GetAtomicNumber(symb.capitalize())
        element.append(atomic_number)
        pos.append([x, y, z])
        atomic_weight = ptable.GetAtomicWeight(atomic_number)
        accum_pos += np.array([x, y, z]) * atomic_weight
        accum_mass += atomic_weight

    # Filter the feature matrix for real atoms
    real_indices = np.array(list(old_to_new.keys()))
    feat_mat = feat_mat_full[real_indices]

    # Create a dummy label array for real atoms; initially False.
    dummy_label = [False] * len(element)

    # Process bonds (lines after atoms, from 4+num_atoms to 4+num_atoms+num_bonds)
    row = []
    col = []
    edge_type = []
    # Define bond type mapping (example using BondType names)
    BOND_TYPES = {t: i for i, t in enumerate(BondType.names.values())}
    bond_type_map = {
        1: BOND_TYPES[BondType.SINGLE],
        2: BOND_TYPES[BondType.DOUBLE],
        3: BOND_TYPES[BondType.TRIPLE],
        # 4: BOND_TYPES[BondType.AROMATIC], ### sdf from rdkit typically does not have this because of how it read .sdf.
    }
    
    bond_lines = sdf_lines[4+num_atoms:4+num_atoms+num_bonds]
    for bond_line in bond_lines:
        # SDF files are 1-indexed; convert to 0-index.
        start_old = int(bond_line[0:3]) - 1
        end_old   = int(bond_line[3:6]) - 1
        bond_code = int(bond_line[6:9])
        # Case 1: Both atoms are real, so include the bond (update indices)
        if start_old in old_to_new and end_old in old_to_new:
            start_new = old_to_new[start_old]
            end_new = old_to_new[end_old]
            row += [start_new, end_new]
            col += [end_new, start_new]
            edge_type += 2 * [bond_type_map[bond_code]]
        # Case 2: Bond connects a dummy atom to a real atom
        elif start_old in dummy_indices and end_old in old_to_new:
            dummy_label[old_to_new[end_old]] = True
        elif end_old in dummy_indices and start_old in old_to_new:
            dummy_label[old_to_new[start_old]] = True
        # Bonds connecting two dummy atoms are ignored.
    
    new_num_atoms = len(element)
    if row:  # Check that there is at least one valid bond
        edge_index = np.array([row, col], dtype=int)
        edge_type = np.array(edge_type, dtype=int)
        perm = (edge_index[0] * new_num_atoms + edge_index[1]).argsort()
        edge_index = edge_index[:, perm]
        edge_type = edge_type[perm]
    else:
        edge_index = np.empty((2, 0), dtype=int)
        edge_type = np.empty((0,), dtype=int)
    
    # Compute center of mass using only the real atoms
    center_of_mass = np.array(accum_pos / accum_mass, dtype=np.float32)

    # Convert lists to numpy arrays
    element = np.array(element, dtype=int)
    pos = np.array(pos, dtype=np.float32)
    dummy_label = np.array(dummy_label, dtype=bool)
    
    data = {
        'element': element,
        'pos': pos,
        'bond_index': edge_index,
        'bond_type': edge_type,
        # 'center_of_mass': center_of_mass,
        # 'atom_feature': feat_mat,
        'dummy_label': dummy_label  # True if the atom was attached to a dummy
    }
    return data
