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

    def forward(self, h_att, idx_ligand):
        h_att_ligand = [h_att[0][idx_ligand], h_att[1][idx_ligand]]
        pred = self.net(h_att_ligand)
        pred = pred[0]
        return pred


class MuPredictor_VN(Module):
    """Predictor for latent mean vectors."""
    def __init__(self, in_sca, in_vec, hidden_dim_sca, hidden_dim_vec, latent_dim=512):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = Sequential(
            GVPerceptronVN(in_sca, in_vec, hidden_dim_sca, hidden_dim_vec),
            GVLinear(hidden_dim_sca, hidden_dim_vec, latent_dim, latent_dim)
        )

    def forward(self, h_att, idx_ligand):
        h_att_ligand = [h_att[0][idx_ligand], h_att[1][idx_ligand]]
        pred = self.net(h_att_ligand)
        pred = pred[0]  # Shape: [batch_size, latent_dim]
        return pred


class VarPredictor_VN(Module):
    """Predictor for latent variance vectors."""
    def __init__(self, in_sca, in_vec, hidden_dim_sca, hidden_dim_vec, latent_dim=512):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = Sequential(
            GVPerceptronVN(in_sca, in_vec, hidden_dim_sca, hidden_dim_vec),
            GVLinear(hidden_dim_sca, hidden_dim_vec, latent_dim, latent_dim)
        )
        self.relu = ReLU()
        self.eps = 1e-8

    def forward(self, h_att, idx_ligand):
        h_att_ligand = [h_att[0][idx_ligand], h_att[1][idx_ligand]]
        pred = self.net(h_att_ligand)
        pred = pred[0]  # Shape: [batch_size, latent_dim]
        pred = self.relu(pred) + self.eps
        return pred
