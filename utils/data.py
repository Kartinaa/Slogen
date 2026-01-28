import copy
import logging
import torch
import numpy as np
# from torch_geometric.data import Data, DataLoader, Batch
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader

from .protein_ligand import PDBProtein, parse_sdf_file

FOLLOW_BATCH = [] #['protein_element', 'ligand_context_element', 'pos_real', 'pos_fake']


class ProteinLigandData(Data):

    def __init__(self, *args, **kwargs):
        '''
        Inherit from torch_geometric.data.Data, which is a standard class for storing graph data.
        It is dictionary-like access. This means you can set attributes using the syntax instance['key'] = value.
        '''
        super().__init__(*args, **kwargs)

    @staticmethod
    def from_protein_ligand_dicts(protein_dict=None, ligand_dict=None, **kwargs):
        instance = ProteinLigandData(**kwargs)

        if protein_dict is not None:
            for key, item in protein_dict.items():
                instance['protein_' + key] = item

        if ligand_dict is not None:
            for key, item in ligand_dict.items():
                instance['ligand_' + key] = item

        ### Create a special dictionary of dictionary attribute `ligand_nbh_list` to store the neighbor list of each ligand atom.
        instance['ligand_nbh_list'] = {
            i.item(): [j.item() for k, j in enumerate(instance.ligand_bond_index[1]) 
                      if instance.ligand_bond_index[0, k].item() == i] 
            for i in instance.ligand_bond_index[0]
        }
        
        return instance

    def __inc__(self, key, value, *args, **kwargs):
        '''
        when you batch several graph data objects together, index attributes 
        (like edge indices) need to be incremented (shifted) so that node indices in different graphs do not overlap.
        
        the `__inc__` method checks the key and returns the number by which the indices for that key should be incremented when batching.
        '''
        if key == 'ligand_bond_index':
            return self['ligand_element'].size(0)
        elif key == 'ligand_context_bond_index':
            return self['ligand_context_element'].size(0)
        elif key == 'idx_dummy_in_compose':
            return self['compose_pos'].size(0)

        elif key == 'mask_ctx_edge_index_0':
            return self['ligand_masked_element'].size(0)
        elif key == 'mask_ctx_edge_index_1':
            return self['ligand_context_element'].size(0)
        elif key == 'mask_compose_edge_index_0':
            return self['ligand_masked_element'].size(0)
        elif key == 'mask_compose_edge_index_1':
            return self['compose_pos'].size(0)

        elif key == 'compose_knn_edge_index':  # edges for message passing of encoder 
            return self['compose_pos'].size(0)

        elif key == 'real_ctx_edge_index_0':
            return self['pos_real'].size(0)
        elif key == 'real_ctx_edge_index_1':
            return self['ligand_context_element'].size(0)
        elif key == 'real_compose_edge_index_0':  # edges for edge type prediction
            return self['pos_real'].size(0)
        elif key == 'real_compose_edge_index_1':
            return self['compose_pos'].size(0)

        elif key == 'real_compose_knn_edge_index_0':  # edges for message passing of  field
            return self['pos_real'].size(0)
        elif key == 'fake_compose_knn_edge_index_0':
            return self['pos_fake'].size(0)
        elif (key == 'real_compose_knn_edge_index_1') or (key == 'fake_compose_knn_edge_index_1'):
            return self['compose_pos'].size(0)

        elif (key == 'idx_protein_in_compose') or (key == 'idx_ligand_ctx_in_compose'):
            return self['compose_pos'].size(0)
            
        elif key == 'index_real_cps_edge_for_atten':
            return self['real_compose_edge_index_0'].size(0)
        elif key == 'tri_edge_index':
            return self['compose_pos'].size(0)

        elif key == 'idx_generated_in_ligand_masked':
            return self['ligand_masked_element'].size(0)
        elif key == 'idx_focal_in_compose':
            return self['compose_pos'].size(0)
        elif key == 'idx_protein_all_mask':
            return self['compose_pos'].size(0)
        else:
            return super().__inc__(key, value)
        


class ProteinLigandDataLoader(DataLoader):

    def __init__(
        self, 
        dataset, 
        batch_size = 1, 
        shuffle = False, 
        follow_batch = ['ligand_element', 'protein_element'], 
        **kwargs
    ):
        '''
        follow_batch: list of attributes to follow when batching, which are used to keep track of which node 
        belongs to which original graph when batching multiple graphs together.
        '''
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle, follow_batch=follow_batch, **kwargs)


def batch_from_data_list(data_list):
    '''
    A helper function to create a `Batch`object from a list of `ProteinLigandData` objects.
    '''
    return Batch.from_data_list(data_list, follow_batch=['ligand_element', 'protein_element'])


def torchify_dict(data):
    '''
    Convert numpy array value from data dictionray to torch tensor.
    '''
    output = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            output[k] = torch.from_numpy(v)
        else:
            output[k] = v
    return output


def load_data(pocket_path: str, ligand_path: str) -> ProteinLigandData:
    '''
    Loads the protein and ligand data (parent fragment) from the given paths
    and returns a ProteinLigandData object.

    Args:
        pocket_path: Path to the protein PDB file (pocket residues within 6A of ligand)
        ligand_path: Path to the ligand SDF file (parent fragment with dummy atom)

    Returns:
        ProteinLigandData object containing protein and ligand information
    '''
    logger = logging.getLogger('sample')
    logger.info(f'Loading protein from: {pocket_path}')
    pocket_dict = PDBProtein(pocket_path).to_dict_atom()
    logger.info(f'Loading ligand from: {ligand_path}')
    ligand_dict = parse_sdf_file(ligand_path)
    logger.info(f'Creating ProteinLigandData object...')
    data = ProteinLigandData.from_protein_ligand_dicts(
        protein_dict=torchify_dict(pocket_dict),
        ligand_dict=torchify_dict(ligand_dict),
    )
    logger.info(f'Data loaded successfully. Protein atoms: {len(pocket_dict["element"])}, Ligand atoms: {len(ligand_dict["element"])}')
    return data
