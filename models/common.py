import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import _WeightedLoss
from torch_scatter import scatter_mean, scatter_add
from torch_geometric.nn import knn, knn_graph
# from torch_geometric.nn.pool import knn_graph
import numpy as np

def concat_tensors_to_batch(x_split):
    x = torch.cat(x_split, dim=0)
    batch = torch.repeat_interleave(
        torch.arange(len(x_split)), 
        repeats=torch.LongTensor([s.size(0) for s in x_split])
    ).to(device=x.device)
    return x, batch


def split_tensor_to_segments(x, segsize):
    num_segs = math.ceil(x.size(0) / segsize)
    segs = []
    for i in range(num_segs):
        segs.append(x[i*segsize : (i+1)*segsize])
    return segs


def split_tensor_by_lengths(x, lengths):
    segs = []
    for l in lengths:
        segs.append(x[:l])
        x = x[l:]
    return segs


def batch_intersection_mask(batch, batch_filter):
    batch_filter = batch_filter.unique()
    mask = (batch.view(-1, 1) == batch_filter.view(1, -1)).any(dim=1)
    return mask


def get_batch_edge(ligand_context_bond_index, ligand_context_bond_type):
    return ligand_context_bond_index, ligand_context_bond_type


class EdgeExpansion(nn.Module):
    def __init__(self, edge_channels):
        '''
        edge_channels: The number of features that will be used to represent the edges.
        '''
        super().__init__()
        ### This creates a linear layer that maps a single input value (a scalar) to a vector of size `edge_channels`.
        ### No bias is allowed.
        self.nn = nn.Linear(in_features=1, out_features=edge_channels, bias=False)
    
    def forward(self, edge_vector):
        '''
        Takes an edge_vector as input. The size of the input tensor is (E, num_edge_features), where E is the number of edges.
        '''
        ### Normalizes the edge_vector by dividing it by its L2 norm, the 1e-7 make sure it is not divided by 0.
        ### what is alone dimension 1?
        edge_vector = edge_vector / (torch.norm(edge_vector, p=2, dim=1, keepdim=True)+1e-7)
        
        ### First it reshapes the edge_vector to a shape of (E, num_edge_features, 1) and then applies the linear layer to it.
        ### The output is a tensor of shape (E, num_edge_features, edge_channels).
        ### Then it is transposed to a shape of (E, edge_channels, num_edge_features).
        expansion = self.nn(edge_vector.unsqueeze(-1)).transpose(1, -1)
        ### The expansion is now a transformed representation of edge_vector with a higher dimensionality.
        ### For each of the E edges, you have a matrix of size (edge_channels, num_edge_features) that represents the edge.
        return expansion


class GaussianSmearing(nn.Module):
    '''
    This module is used to transform the scalar distance values into a higher-dimensional space using Gaussian Functions.
    This is helpful when relationships based on distance need to be modeled in a smooth and flexible way.
    '''
    def __init__(self, start=0.0, stop=10.0, num_gaussians=50):
        super().__init__()
        self.stop = stop
        ### Create 1D tensor of num_gaussians values between `start` and `stop`, which will be used as the centers of Gaussian Functions.
        offset = torch.linspace(start, stop, num_gaussians)
        ### Calculate the coefficient for the Gaussian Function, which determines the "width (or variance)" of the Gaussians.
        self.coeff = -0.5 / (offset[1] - offset[0]).item()**2
        ### Buffers are tensors that are not parameters (i.e., they aren’t updated by gradient descent) but are part of the module’s state (and will be moved to the appropriate device when you call .to(device)).
        ### Here, offset is needed during the forward pass to compute the Gaussian expansions, so it is saved with the module.
        self.register_buffer('offset', offset)

    def forward(self, dist):
        '''
        Defines the computation applied to an input `dist` to produce the output. The `dist` represents distance values with
        typically a shape of (N,) where N is the number of distance values.
        '''
        ### Clips or clamps the distance values to ensure that no value is greater than `self.stop`.
        dist = dist.clamp_max(self.stop)
        ### reshapes the distance values to a shape of (N, 1) and subtracts the offset tensor from it to get the 
        ### distance of each value from each center.
        ### This sets up the input for the Gaussian Function for each distance-center pair.
        ### dist: (N, 1) - offset: (1, num_gaussians) -> (N, num_gaussians)
        dist = dist.view(-1, 1) - self.offset.view(1, -1)

        return torch.exp(self.coeff * torch.pow(dist, 2)) ### A tensor of shape (N, num_gaussians), each element 
                                                          ### representing the value of the Gaussian Function for a distance-center pair.


def embed_compose(compose_feature, compose_pos, idx_ligand, idx_protein,
                                      ligand_atom_emb, protein_atom_emb,
                                      emb_dim):

    ### Scalar input is composed_feature, vector input is composed_pos
    ### size of compose_feature[idx_ligand]: (N_ligand, 27), size of compose_pos[idx_ligand]: (N_ligand, 3)
    ### h_ligand = ((N_ligand, 256), (N_ligand, 64, 3)) (scalar_embedding, vector_embedding)
    h_ligand = ligand_atom_emb(compose_feature[idx_ligand], compose_pos[idx_ligand])
    ### size of compose_feature[idx_protein]: (N_pro, 27), size of compose_pos[idx_protein]: (N_pro, 3)
    ### h_protein = ((N_pro, 256), (N_pro, 64, 3)) (scalar_embedding, vector_embedding)
    h_protein = protein_atom_emb(compose_feature[idx_protein], compose_pos[idx_protein])
    
    ### Initialize the embeddings for the compose graph using the size of compose_pos, which contains atoms from both ligand
    ### and protein.
    h_sca = torch.zeros([len(compose_pos), emb_dim[0]],).to(h_ligand[0]) ### Move to the same device as h_ligand[0]
    h_vec = torch.zeros([len(compose_pos), emb_dim[1], 3],).to(h_ligand[1]) ### Move to the same device as h_ligand[1]
    h_sca[idx_ligand], h_sca[idx_protein] = h_ligand[0], h_protein[0]
    h_vec[idx_ligand], h_vec[idx_protein] = h_ligand[1], h_protein[1]
    return [h_sca, h_vec]



    