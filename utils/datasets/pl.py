import os
import pickle
import lmdb
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
from rdkit import DataStructs

from ..protein_ligand import PDBProtein, parse_sdf_file
from ..data import ProteinLigandData, torchify_dict
from TransformerVAE.encode_smiles import SMILESEncoder
from TransformerVAE.sdf_to_tokens import sdf_to_tokens


class PocketLigandPairDataset(Dataset):

    def __init__(self, raw_path, transform=None, vocab_path='TransformerVAE/data/smiles_vocs.txt'):
        super().__init__()
        self.raw_path = raw_path.rstrip('/')
        self.index_path = os.path.join(self.raw_path, 'index.pkl')
        self.processed_path = os.path.join(os.path.dirname(self.raw_path), os.path.basename(self.raw_path) + '_processed.lmdb')
        self.name2id_path = os.path.join(os.path.dirname(self.raw_path), os.path.basename(self.raw_path) + '_name2id.pt')
        self.transform = transform
        self.db = None
        self.keys = None
        self.vocab_path = vocab_path
        
        # Initialize the SMILES encoder once
        self.smiles_encoder = SMILESEncoder()

        if not (os.path.exists(self.processed_path) and os.path.exists(self.name2id_path)):
            self._process()
            self._precompute_name2id()

        self.name2id = torch.load(self.name2id_path)

    def _connect_db(self):
        """
            Establish read-only database connection
        """
        assert self.db is None, 'A connection has already been opened.'
        self.db = lmdb.open(
            self.processed_path,
            map_size=1000*(1024*1024*1024),   # 1TB
            create=False,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with self.db.begin() as txn:
            ### Get the keys from the database.
            ### This is used to get the dataset without scan the entire database.
            self.keys = list(txn.cursor().iternext(values=False))

    def _close_db(self):
        if self.db is not None:
            self.db.close()
            self.db = None
            self.keys = None
        
    def _process(self):
        '''
        Load all the data from the raw path, process them, save them as instance of `ProteinLigandData` class,
        and store them in the LMDB database.
        '''
        db = lmdb.open(
            self.processed_path,
            map_size=1000*(1024*1024*1024),   # 1TB
            create=True, # If not exists, create.
            subdir=False,
            readonly=False, # Writable
        )
        with open(self.index_path, 'rb') as f:
            index = pickle.load(f)

        ### Keep track of how many entries are skipped.
        num_skipped = 0
        with db.begin(write=True, buffers=True) as txn:
            ### Begin a write transaction, optimizaes using memory buffers.
            for i, (pocket_fn, sdf_file, training_frag_fn, generate_frag_fn, ratio) in enumerate(tqdm(index)):
                '''
                pocket_fn: Binding pocket file name.
                sdf_file: Whole ligand file name.
                training_frag_fn: File name of fragment that will be used as conditon.
                generate_frag_fn: File name of fragment that will be generated.
                ratio: not useful.
                '''
                if pocket_fn is None: continue
                try:
                    ### Loads the protein file from the raw path, returns a dictionary of atom features for all atoms in pocket.
                    pocket_dict = PDBProtein(os.path.join(self.raw_path, pocket_fn)).to_dict_atom()
                    ### Read ligand file and convert to dict.
                    ligand_dict = parse_sdf_file(os.path.join(self.raw_path, training_frag_fn))
                    ### Convert the dictionaries into PyTorch tensors and create an instance of ProteinLigandData.
                    data = ProteinLigandData.from_protein_ligand_dicts(
                        protein_dict=torchify_dict(pocket_dict),
                        ligand_dict=torchify_dict(ligand_dict),
                    )
                    ### Set the protein and ligand filenames.
                    data.protein_filename = os.path.join(self.raw_path, pocket_fn)
                    data.training_frag_filename = os.path.join(self.raw_path, training_frag_fn)
                    data.generate_frag_filename = os.path.join(self.raw_path, generate_frag_fn)
                    ### Store data and paired it with the index.
                    txn.put(
                        key = str(i).encode(),
                        value = pickle.dumps(data)
                    )
                except Exception as e:
                    num_skipped += 1
                    print('Skipping (%d) %s for: %s' % (num_skipped, training_frag_fn, e))
                    continue
        db.close()

    def _precompute_name2id(self):
        '''
        Create a lookup table for samples and their indices. For each sample, a unique name is created
        by concatenating the protein and ligand filenames. This name is used as the key in the lookup table.
        '''
        name2id = {}
        for i in tqdm(range(self.__len__()), 'Indexing'):
            try:
                data, _, _ = self.__getitem__(i)  # We don't need the (mu, var) here
            except AssertionError as e:
                print(i, e)
                continue
            ### Use dictionary to store the pair of filenames as tuple and the index.
            name = (data.protein_filename, data.training_frag_filename)
            name2id[name] = i
        ### Save the lookup table to a file.
        torch.save(name2id, self.name2id_path)
    
    def __len__(self):
        if self.db is None:
            self._connect_db()
        return len(self.keys)

    def __getitem__(self, idx):
        if self.db is None:
            self._connect_db()
        key = self.keys[idx]
        data = pickle.loads(self.db.begin().get(key))
        data.id = idx
        output_sdf = data.generate_frag_filename
        
        try:
            # Convert SDF to tokens and then encode using SMILESEncoder
            tokens = sdf_to_tokens(output_sdf, self.vocab_path)
            mu, var = self.smiles_encoder.encode_smiles(tokens)
            
            # Ensure mu and var are numpy arrays
            if not isinstance(mu, np.ndarray):
                mu = np.array(mu)
            if not isinstance(var, np.ndarray):
                var = np.array(var)
                
            # Convert numpy arrays to PyTorch tensors
            mu = torch.from_numpy(mu).float()
            var = torch.from_numpy(var).float()
        except Exception as e:
            print(f"Error processing file {output_sdf}: {str(e)}")
            # Return zero tensors of appropriate shape if encoding fails
            # Use encoder's latent dimension if available, otherwise default to 512
            latent_dim = getattr(self.smiles_encoder, 'latent_dim', 512)
            mu = torch.zeros(latent_dim, dtype=torch.float)
            var = torch.ones(latent_dim, dtype=torch.float)
        
        assert data.protein_pos.size(0) > 0
        if self.transform is not None:
            data = self.transform(data)
        ### Create a index indicating the dummy atom index in combined graph.
        dummy_indices = torch.nonzero(data.ligand_dummy_label).view(-1)
        if len(dummy_indices) == 0:
            raise ValueError(
                f"No dummy atom found in ligand. The ligand SDF file must contain a dummy atom (*) "
                f"marking the connection/growth point. File: {data.training_frag_filename}"
            )
        dummy_idx = dummy_indices[0].item()
        data.idx_dummy_in_compose = torch.tensor(dummy_idx, dtype=torch.long)
        
        # Remove unnecessary attributes for memory efficiency
        unnecessary_attrs = [
            'protein_element', 
            'protein_pos',
            'protein_is_backbone', 
            'protein_atom_to_aa_type', 
            'ligand_element',
            'ligand_pos',
            'ligand_bond_index',
            'ligand_bond_type',
            'ligand_dummy_label',
            'ligand_nbh_list',
            'ligand_num_neighbors',
            'ligand_atom_valence',
            'ligand_atom_num_bonds',
            'protein_atom_feature',
            'ligand_atom_feature_full'
        ]

        for attr in unnecessary_attrs:
            if hasattr(data, attr):
                delattr(data, attr)
                
        return data, mu, var

    def __del__(self):
        """Cleanup resources"""
        self._close_db()
        if hasattr(self, 'smiles_encoder'):
            del self.smiles_encoder

def sdf_to_morgan_fingerprint(sdf_file, radius=2, nBits=256):
    # Load molecules from the SDF file
    suppl = Chem.SDMolSupplier(sdf_file)
    # Use the first molecule in the file (adjust as needed)
    mol = next(iter(suppl))
    if mol is None:
        raise ValueError(f"Could not read a molecule from {sdf_file}")
    
    # Generate the Morgan fingerprint with specified radius and bit size
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
    arr = np.zeros((nBits,), dtype=int)
    DataStructs.ConvertToNumpyArray(fp, arr)

    # Now convert to a torch tensor.
    tensor_fp = torch.tensor(arr, dtype=torch.float)
    return tensor_fp    

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=str)
    args = parser.parse_args()

    PocketLigandPairDataset(args.path)
