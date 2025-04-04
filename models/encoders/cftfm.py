import torch
from torch.nn import Module, ModuleList, LeakyReLU, LayerNorm
from torch_scatter import scatter_sum
from math import pi as PI

from models.common import GaussianSmearing, EdgeExpansion
from models.invariant import GVLinear, VNLeakyReLU, MessageModule

class CFTransformerEncoderVN(Module):
    
    def __init__(self, hidden_channels=[256, 64], edge_channels=64, num_edge_types=4, key_channels=128, num_heads=4, num_interactions=6, k=32, cutoff=10.0):
        super().__init__()

        self.hidden_channels = hidden_channels
        self.edge_channels = edge_channels
        self.key_channels = key_channels  # not use
        self.num_heads = num_heads  # not use
        self.num_interactions = num_interactions
        self.k = k
        self.cutoff = cutoff

        self.interactions = ModuleList()
        for _ in range(num_interactions):
            block = AttentionInteractionBlockVN(
                hidden_channels=hidden_channels,
                edge_channels=edge_channels,
                num_edge_types=num_edge_types,
                key_channels=key_channels,
                num_heads=num_heads,
                cutoff = cutoff
            )
            self.interactions.append(block)

    @property
    def out_sca(self):
        return self.hidden_channels[0]
    
    @property
    def out_vec(self):
        return self.hidden_channels[1]

    def forward(self, node_attr, pos, edge_index, edge_feature):
        '''
        We can select to replace the hidden info after updating module or add 
        the delta_h to the hidden info. This model choose the latter one.
        h: ((N, 256), (N, 64, 3)).
        edge_index: (2, E (20448)) for the test ligand.
        edge_feature: (E (20448), 4), for the test ligand.
        edge_vector: (E (20448), 3), for the test ligand.
        '''

        edge_vector = pos[edge_index[0]] - pos[edge_index[1]]

        h = list(node_attr)
        for interaction in self.interactions:
            delta_h = interaction(h, edge_index, edge_feature, edge_vector)
            h[0] = h[0] + delta_h[0]
            h[1] = h[1] + delta_h[1]
        return h


class AttentionInteractionBlockVN(Module):

    def __init__(self, hidden_channels, edge_channels, num_edge_types, key_channels, num_heads=1, cutoff=10.):
        '''
        hidden_channels: A list/tuple of length 2, [scalar, vector], where hidden_channels[0] is the hidden dimension for scalar features(256), 
        and hidden_channels[1] is the hidden dimension for vector features (64).
        edge_channels: The number of channels that will be used to represent the edges (64).
        num_edge_types: The number of categorical edge (bond) types (4), it may also contain boolean variable indicating the valence.
        num_heads: The number of attention heads.
        cufoff: A distance cutoff; interactions beyond this distance are likely ignored or down-weighted.
        '''
        super().__init__()
        self.num_heads = num_heads
        # edge features
        ### scalar edge features include distances encoded with Gaussian RBF kernels, the bond types and boolean flags for
        ### valence. Vector edge features include the unit directional vectors between atoms.
        
        ### distance is encoded with Gaussian RBF kernels in this step. (E) -> (E, edge_channels (64) - num_edge_types (4))
        self.distance_expansion = GaussianSmearing(stop=cutoff, num_gaussians=edge_channels - num_edge_types)
        
        ### Convert the vector edge features (E, 3) to higher dimensional space (E, edge_channels (64), 3)
        self.vector_expansion = EdgeExpansion(edge_channels)  # Linear(in_features=1, out_features=edge_channels, bias=False)
        ## compare encoder and classifier message passing

        # edge weigths and linear for values
        ### This module calculates the messages passed between nodes.
        self.message_module = MessageModule(hidden_channels[0], hidden_channels[1], edge_channels, edge_channels,
                                                                                hidden_channels[0], hidden_channels[1], cutoff)

        # centroid nodes and finall linear
        ### This could be the node information before message passing.
        self.centroid_lin = GVLinear(hidden_channels[0], hidden_channels[1], hidden_channels[0], hidden_channels[1])
        self.act_sca = LeakyReLU()
        self.act_vec = VNLeakyReLU(hidden_channels[1])
        ### This could be transformation after message passing.
        self.out_transform = GVLinear(hidden_channels[0], hidden_channels[1], hidden_channels[0], hidden_channels[1])

        ### Layer normalization
        self.layernorm_sca = LayerNorm([hidden_channels[0]])
        self.layernorm_vec = LayerNorm([hidden_channels[1], 3])

    def forward(self, x, edge_index, edge_feature, edge_vector):
        """
        Args:
            x:  Node features: scalar features (N, 256), vector features(N, 64, 3)
            edge_index: (2, E), the first row is the destination nodes index, the second row is the source nodes index.
            edge_feature: (E, 4), edge features
            edge_vector: (E, 3), represent the geometric different between target and source node (the direction info
            . When it take L2 norm, it is the distance info).
        """
        scalar, vector = x
        ### number of nodes
        N = scalar.size(0)
        ### row for destination nodes, col for source nodes.
        row, col = edge_index   # (E,) , (E,)

        # Compute edge features
        ### edge_dist: (E, ), contains the distance between source and target nodes for each edge.
        edge_dist = torch.norm(edge_vector, dim=-1, p=2)
        ### edge_sca_feat: (E, edge_channels (64)), Combine distance and edge scalar features as final edge scalar features.
        edge_sca_feat = torch.cat([self.distance_expansion(edge_dist), edge_feature], dim=-1)
        ### edge_vec_feat: (E, edge_channels (64), 3), Expand edge vector features to higher dimension.
        edge_vec_feat = self.vector_expansion(edge_vector) 

        ### Compute messages and weighted using distances.
        ### msg_j_sca: (E, 256), msg_j_vec: (E, 64, 3)
        msg_j_sca, msg_j_vec = self.message_module(x, (edge_sca_feat, edge_vec_feat), col, edge_dist, annealing=True)

        # Aggregate messages
        ### Summing up all messages that have the same destination node index.
        ### Convert back to (N, 256) and (N, 64, 3) from (E, 256) and (E, 64, 3)
        aggr_msg_sca = scatter_sum(msg_j_sca, row, dim=0, dim_size=N)  #.view(N, -1) # (N, heads*H_per_head)
        aggr_msg_vec = scatter_sum(msg_j_vec, row, dim=0, dim_size=N)  #.view(N, -1, 3) # (N, heads*H_per_head, 3)
        ### Compute the centroid node information before message passing.
        x_out_sca, x_out_vec = self.centroid_lin(x)
        out_sca = x_out_sca + aggr_msg_sca
        out_vec = x_out_vec + aggr_msg_vec

        ### Layer normalization
        out_sca = self.layernorm_sca(out_sca)
        out_vec = self.layernorm_vec(out_vec)
        ### Compute the final nodel information after message passing with activation function
        out = self.out_transform((self.act_sca(out_sca), self.act_vec(out_vec)))
        ### out: (N, 256), (N, 64, 3)
        return out


