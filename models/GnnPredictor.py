import torch
from torch.nn import Module
from torch.nn import functional as F

from .encoders import get_encoder_vn
from .fields import get_field_vn
from .common import *
from .embedding import AtomEmbedding
from .frontier import Fingerprint_2048_VN
# from .debug import check_true_bonds_len, check_pred_bonds_len
from utils.misc import unique
from rdkit import DataStructs

class GNNPredictor(Module):
    
    def __init__(self, config, protein_atom_feature_dim, ligand_atom_feature_dim):
        super().__init__()
        self.config = config
        
        self.emb_dim = [config.hidden_channels, config.hidden_channels_vec]
        self.protein_atom_emb = AtomEmbedding(protein_atom_feature_dim, 1, *self.emb_dim)
        self.ligand_atom_emb = AtomEmbedding(ligand_atom_feature_dim, 1, *self.emb_dim)
        self.encoder = get_encoder_vn(config.encoder)
        in_sca, in_vec = self.encoder.out_sca, self.encoder.out_vec
        self.fp_predictor = Fingerprint_2048_VN(in_sca=in_sca, in_vec=in_vec,
                                                                            hidden_dim_sca=256, hidden_dim_vec=64)
        self.bceloss = torch.nn.BCEWithLogitsLoss(reduction='sum')
        self.cosine_loss = cosine_loss
    def get_loss(self, compose_feature, compose_pos, idx_ligand, idx_protein,  # compose (protein and context ligand) atoms
                 idx_dummy_atom, # The index of atom that link to dummy atom
                 real_fp,  # frontier labels
                 compose_knn_edge_index, compose_knn_edge_feature, # edges in compose
        ):
        
        # # Embedding original structures
        h_compose = embed_compose(compose_feature, compose_pos, idx_ligand, idx_protein,
                                      self.ligand_atom_emb, self.protein_atom_emb, self.emb_dim)
        
        # # Message passing and updating
        h_compose = self.encoder(
            node_attr = h_compose,
            pos = compose_pos,
            edge_index = compose_knn_edge_index,
            edge_feature = compose_knn_edge_feature, 
        )
        
        # # Predict corresponding fingerprints
        pred_fp = self.fp_predictor(
            h_compose,
            idx_dummy_atom
        )
        
        # # Calculate loss
        loss = self.cosine_loss(pred_fp, real_fp)
        
        return loss

def cosine_loss(pred, target):
    # Normalize vectors
    pred_norm = F.normalize(pred, p=2, dim=1)
    target_norm = F.normalize(target, p=2, dim=1)

    cosine_sim = (pred_norm * target_norm).sum(dim=1)  # [B]
    loss = 1 - cosine_sim.mean()
    return loss