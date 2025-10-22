import torch
from torch.nn import Module, Sequential
from torch.nn import functional as F
from torch.nn import ReLU
from .invariant import GVPerceptronVN, GVLinear


class FrontierLayerVN(Module):
    def __init__(self, in_sca, in_vec, hidden_dim_sca, hidden_dim_vec):
        super().__init__()
        self.net = Sequential(
            GVPerceptronVN(in_sca, in_vec, hidden_dim_sca, hidden_dim_vec),
            GVLinear(hidden_dim_sca, hidden_dim_vec, 1, 1)
        )

    def forward(self, h_att, idx_ligans):
        h_att_ligand = [h_att[0][idx_ligans], h_att[1][idx_ligans]]
        pred = self.net(h_att_ligand)
        pred = pred[0]
        return pred


class MuPredictor_VN(Module):
    """Base class for predicting 512-dimensional latent vectors"""
    def __init__(self, in_sca, in_vec, hidden_dim_sca, hidden_dim_vec):
        super().__init__()
        self.net = Sequential(
            GVPerceptronVN(in_sca, in_vec, hidden_dim_sca, hidden_dim_vec),
            GVLinear(hidden_dim_sca, hidden_dim_vec, 512, 512)
        )

    def forward(self, h_att, idx_ligans):
        h_att_ligand = [h_att[0][idx_ligans], h_att[1][idx_ligans]]
        pred = self.net(h_att_ligand)
        pred = pred[0]  # Shape: [batch_size, 512]
        return pred

class VarPredictor_VN(Module):
    """Base class for predicting 512-dimensional latent vectors"""
    def __init__(self, in_sca, in_vec, hidden_dim_sca, hidden_dim_vec):
        super().__init__()
        self.net = Sequential(
            GVPerceptronVN(in_sca, in_vec, hidden_dim_sca, hidden_dim_vec),
            GVLinear(hidden_dim_sca, hidden_dim_vec, 512, 512)
        )
        self.relu = ReLU()
        self.eps = 1e-8

    def forward(self, h_att, idx_ligans):
        h_att_ligand = [h_att[0][idx_ligans], h_att[1][idx_ligans]]
        pred = self.net(h_att_ligand)
        pred = pred[0]  # Shape: [batch_size, 512]
        pred = self.relu(pred) + self.eps
        return pred




# Keep the original class for backward compatibility
# class Fingerprint_256_VN(Module):
#     def __init__(self, in_sca, in_vec, hidden_dim_sca, hidden_dim_vec):
#         super().__init__()
#         self.net = Sequential(
#             GVPerceptronVN(in_sca, in_vec, hidden_dim_sca, hidden_dim_vec),
#             GVLinear(hidden_dim_sca, hidden_dim_vec, 256, 256)
#         )

#     def forward(self, h_att, idx_ligans):
#         h_att_ligand = [h_att[0][idx_ligans], h_att[1][idx_ligans]]
#         pred = self.net(h_att_ligand)
#         pred = pred[0]
#         return pred