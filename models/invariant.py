import torch
import torch.nn.functional as F
from torch.nn import Module, Linear, LeakyReLU
import numpy as np
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from math import pi as PI
EPS = 1e-6
# from utils.profile import lineprofile


class MessageModule(Module):
    def __init__(self, node_sca, node_vec, edge_sca, edge_vec, out_sca, out_vec, cutoff=10.):
        '''
        node_sca: Dimensionality of the scalar node features (256).
        node_vec: Dimensionality of the vector node features (64).
        edge_sca: Dimensionality of the scalar edge features (64).
        edge_vec: Dimensionality of the vector edge features (64).
        out_sca: Dimensionality of the scalar node features (256).
        out_vec: Dimensionality of the vector node features (64).
        Above comments are based on the input of the MessageModule.
        The output are scalar and vector messages that combined all scalar and vector features of the nodes and edges.
        '''
        super().__init__()
        ### Using same dimension for hidden layer as edge features (64).
        hid_sca, hid_vec = edge_sca, edge_vec
        self.cutoff = cutoff
        
        ### The difference of GVL and GVP is GVL do not have non-linear activation function.
        ### GVL takes **nodes'** scalar and vector features as input. The scalar features will combined with the vector features, 
        ### transforming the demensions, and outputed again. For vector features, it will also combined with the scalar features in a
        ### gated form, and outputed again with changed dimension.
        self.node_gvlinear = GVLinear(node_sca, node_vec, out_sca, out_vec)
        
        ### Same with GVL, but it operates on **edge** with ReLU activation function on both scalar and vector features.
        self.edge_gvp = GVPerceptronVN(edge_sca, edge_vec, hid_sca, hid_vec)

        self.sca_linear = Linear(hid_sca, out_sca)  # edge_sca for y_sca
        self.e2n_linear = Linear(hid_sca, out_vec)
        self.n2e_linear = Linear(out_sca, out_vec)
        
        ### (N_samples, hid_vec (64), 3) -> (N_samples, out_vec (64), 3)
        self.edge_vnlinear = VNLinear(hid_vec, out_vec)

        self.out_gvlienar = GVLinear(out_sca, out_vec, out_sca, out_vec)

    def forward(self, node_features, edge_features, edge_index_node, dist_ij=None, annealing=False):
        ### (N, node_sca (256)), (N, node_vec (64), 3) -> (N, out_sca (256)), (N, out_vec (64), 3)
        ### Combine the scalar and vector features for nodes.
        node_scalar, node_vector = self.node_gvlinear(node_features)
        
        ### Indexing the node features using `edge_index_node` to get the features of each source node that we will
        ### calculate the message from. A node can appear multiple times here since it may have multiple edges.
        ### (N, out_sca (256)), (N, out_vec (64), 3) -> (E, out_sca (256)), (E, out_vec (64), 3)
        node_scalar, node_vector = node_scalar[edge_index_node], node_vector[edge_index_node]
        
        ### (E, edge_sca (64)), (E, edge_vec (64), 3) -> (E, hid_sca (64)), (E, hid_vec (64), 3)
        ### Combine the scalar and vector features for edges.
        edge_scalar, edge_vector = self.edge_gvp(edge_features)

        ### (E, hid_sca (64)) -> (E, out_sca (256)) for edge scalar features.
        ### The scalar features of output nodes are simply the element-wise product of the scalar features of input nodes and edges.
        y_scalar = node_scalar * self.sca_linear(edge_scalar)
        ### (E, hid_sca (64)) -> (E, out_vec (64), 1) for edge scalar features.
        ### The vector features of output nodes contains two part:
        ### 1. The element-wise product of the edge scalar features and node vector feature.
        y_node_vector = self.e2n_linear(edge_scalar).unsqueeze(-1) * node_vector
        ### (E, out_sca (256)) -> (E, out_vec (64), 1) for node scalar features.
        ### (E, hid_vec (64), 3) -> (E, out_vec (64), 3) for edge vector features.
        ### 2. The element-wise product of the edge vector features and node scalar feature.
        y_edge_vector = self.n2e_linear(node_scalar).unsqueeze(-1) * self.edge_vnlinear(edge_vector)
        ### Combine the vector features of output nodes.
        y_vector = y_node_vector + y_edge_vector

        ### Combine the scalar and vector features again.
        ### output: (E, out_sca (256)), (E, out_vec (64), 3)
        output = self.out_gvlienar((y_scalar, y_vector))

        if annealing:
            ### Gradually modulating or reducing the strength of the messages (or contributions) based on the distance between nodes.
            C = 0.5 * (torch.cos(dist_ij * PI / self.cutoff) + 1.0)  # (A, 1)
            C = C * (dist_ij <= self.cutoff) * (dist_ij >= 0.0)
            output = [output[0] * C.view(-1, 1), output[1] * C.view(-1, 1, 1)]   # (A, 1)
        return output


class GVPerceptronVN(Module):
    def __init__(self, in_scalar, in_vector, out_scalar, out_vector):
        super().__init__()
        self.gv_linear = GVLinear(in_scalar, in_vector, out_scalar, out_vector)
        self.act_sca = LeakyReLU()
        self.act_vec = VNLeakyReLU(out_vector)

    def forward(self, x):
        sca, vec = self.gv_linear(x)
        vec = self.act_vec(vec)
        sca = self.act_sca(sca)
        return sca, vec


class GVLinear(Module):
    def __init__(self, in_scalar, in_vector, out_scalar, out_vector):
        '''
        in_scalar: Dimensionality of the input scalar features.
        in_vector: Dimensionality of the input vector features.
        out_scalar: Dimensionality of the output scalar features.
        out_vector: Dimensionality of the output vector features.
        '''
        super().__init__()
        ### Choose the maximum dimension for hidden layer.
        dim_hid = max(in_vector, out_vector)
        
        ### Creates a linear layer for **vector** features, which may ensure the equivalence under rotation.
        
        ### The output of this layer is of shape [N_samples, dim_hid, 3].
        self.lin_vector = VNLinear(in_vector, dim_hid, bias=False)
        
        ### The output of this layer is of shape [N_samples, out_vector, 3].
        self.lin_vector2 = VNLinear(dim_hid, out_vector, bias=False)
        # self.group_lin_vector = VNGroupLinear(dim_hid, out_vector, bias=False)
        # self.group_lin_scalar = Conv1d(in_scalar + dim_hid, out_scalar, 1, bias=False)
        
        ### Transform the scalar features into the same shape as the vector features.
        ###  (N_samples, out_scalar) -> (N_samples, out_vector) 
        self.scalar_to_vector_gates = Linear(out_scalar, out_vector)
        
        ### Map concatenated scalar and vector features into the output scalar space.
        ### (N_samples, in_scalar + dim_hid) -> (N_samples, out_scalar)
        self.lin_scalar = Linear(in_scalar + dim_hid, out_scalar, bias=False)

    def forward(self, features):
        '''
        features: A tuple of two tensors, (scalar, vector), where scalar is of shape
        [N_samples, in_scalar], and vector is of shape [N_samples, in_vector, 3].
        '''
        feat_scalar, feat_vector = features
        
        ### This is a learned transformation from the input vector space to the hidden space.
        feat_vector_inter = self.lin_vector(feat_vector)  # (N_samples, dim_hid, 3)
        
        ### This operation extracts magnitude information from the input vector features.
        feat_vector_norm = torch.norm(feat_vector_inter, p=2, dim=-1)  # (N_samples, dim_hid)
        
        ### This creates a richer scalar representation that includes information derived from the vector features.
        feat_scalar_cat = torch.cat([feat_vector_norm, feat_scalar], dim=-1)  # (N_samples, dim_hid+in_scalar)
        
        ### Outputs the transformed scalar features `out_scalar` of shape (N, out_scalar).
        ### Combined scalar and vector features are used to predict the scalar features.
        out_scalar = self.lin_scalar(feat_scalar_cat)
        ### Outputs the transformed vector features `out_vector` of shape (N, out_vector, 3).
        out_vector = self.lin_vector2(feat_vector_inter)

        ### To control how much of the vector output is retained.
        gating = torch.sigmoid(self.scalar_to_vector_gates(out_scalar)).unsqueeze(dim = -1) # (N_samples, out_vector, 1)
        ### Gated operation.
        out_vector = gating * out_vector
        return out_scalar, out_vector


class VNLinear(nn.Module):
    def __init__(self, in_channels, out_channels, *args, **kwargs):
        '''
        in_channels: Dimensionality of the input features.
        out_channels: Dimensionality of the output features.
        '''
        super(VNLinear, self).__init__()
        self.map_to_feat = nn.Linear(in_channels, out_channels, *args, **kwargs)
        '''
        NN.Linear: Applies a linear transformation to the incoming data: y = xA^T + b, which only transforms the last dimension(in_channels).
        '''
    
    def forward(self, x):
        '''
        x: point features of shape [B, N_samples, N_feat, 3]
        N_feat: number of features per point
        3: The spatial dimension of each feature.
        '''
        ### Resulting shape: [B, N_samples, out_channels, 3].
        x_out = self.map_to_feat(x.transpose(-2,-1)).transpose(-2,-1)
        return x_out


class VNLeakyReLU(nn.Module):
    def __init__(self, in_channels, share_nonlinearity=False, negative_slope=0.01):
        '''
        Designed to respect the geometry of vector data by applying a learned, direction-dependent nonlinearity.
        '''
        super(VNLeakyReLU, self).__init__()
        if share_nonlinearity == True:
            self.map_to_dir = nn.Linear(in_channels, 1, bias=False)
        else:
            self.map_to_dir = nn.Linear(in_channels, in_channels, bias=False)
        self.negative_slope = negative_slope

    def forward(self, x):
        '''
        x: point features of shape [B, N_samples, N_feat, 3]
        '''
        d = self.map_to_dir(x.transpose(-2,-1)).transpose(-2,-1)  # (N_samples, N_feat, 3)
        dotprod = (x*d).sum(-1, keepdim=True)  # sum over 3-value dimension
        mask = (dotprod >= 0).to(x.dtype)
        d_norm_sq = (d*d).sum(-1, keepdim=True)  # sum over 3-value dimension
        x_out = (self.negative_slope * x +
                (1-self.negative_slope) * (mask*x + (1-mask)*(x-(dotprod/(d_norm_sq+EPS))*d)))
        return x_out


# class VNAvgPool(nn.Module):
#     def __init__(self, *args, **kwargs):
#         super().__init__()
#         self.pool = global_mean_pool

#     def forward(self, x, batch_idx):
#         '''
#         x: point features of shape [N_samples, N_feat, 3,]
#         '''
#         return self.pool(x, batch=batch_idx)  # (1, N_feat, 3)


def mean_pool(x, dim=-1, keepdim=False):
    return x.mean(dim=dim, keepdim=keepdim)
