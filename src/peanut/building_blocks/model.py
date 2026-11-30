"""
PEANUT hybrid equivariant-scalar message passing model.

Short-range interactions (r < cutoff_short) are modelled with equivariant
message passing (e3nn tensor products on scalar + vector features). The
equivariant features are then mapped to scalars, and longer-range interactions
(r < cutoff_long) are modelled with scalar, distance-based message passing.
The total energy is the sum of atom-wise contributions; forces are obtained
as the negative gradient of the energy w.r.t. the positions (autograd).
"""

import torch

torch.serialization.add_safe_globals([slice])
from torch_scatter import scatter_add
from e3nn.o3 import Irreps, spherical_harmonics, FullyConnectedTensorProduct
from e3nn.nn import FullyConnectedNet

from peanut.building_blocks.neighbor import Neighbors


class RBFLayer(torch.nn.Module):
    """Gaussian radial basis functions exp(-gamma * (r - mu_k)^2) with equidistant centers."""

    def __init__(self, num_rbf, r_min=0.0, r_max=6.0, gamma=10.0):
        super().__init__()
        self.num_rbf = num_rbf
        self.rbf_centers = torch.linspace(r_min, r_max, num_rbf)
        self.gamma = gamma

    def forward(self, r):
        # r: (num_edges, 1) -> (num_edges, num_rbf)
        diff = r - self.rbf_centers.to(r.device)
        return torch.exp(-self.gamma * diff**2)


class PeanutModel_E3NN_MultEquivariant_TP_MultSchnet(torch.nn.Module):
    """
    PEANUT hybrid model.

    - short range (r <= cutoff_short): n_eq_updates equivariant updates (0e + 1o features)
    - tensor-product projection of the equivariant features to scalars
    - long range (r <= cutoff_long): n_long_layers scalar updates
    - C2-smooth cutoff functions for both ranges
    - setting n_long_layers = 0 gives the equivariant-only baseline,
      setting cutoff_short = 0 gives the scalar-only baseline
    """

    def __init__(self, config_data):
        super().__init__()

        specs = config_data["specs"]
        hp = config_data["peanut_model"]

        self.num_elements = specs["num_elements"]
        self.transition_start_inner = specs["transition_start_inner"]
        self.transition_start_outer = specs["transition_start_outer"]
        self.r1 = specs["cutoff_short"]
        self.r2 = specs["cutoff_long"]

        self.lmax = hp["spherical_harmonic_l"]
        self.hidden_scalar = hp["hidden_scalar"]
        self.hidden_vector = hp["hidden_vector"]
        self.num_eq_updates = hp.get("n_eq_updates", 2)
        self.num_scalar_layers = hp.get("n_long_layers", 2)
        self.num_rbf = hp["symmetry_functions_b"]
        self.radial_mlp_hidden = hp["radial_mlp_hidden"]
        self.rbf_gamma = hp["rbf_gamma"]

        # irreps of the equivariant block
        self.node_irreps = Irreps(f"{self.hidden_scalar}x0e + {self.hidden_vector}x1o")
        self.sh_irreps = Irreps.spherical_harmonics(self.lmax)

        # scalar embedding of the element type
        self.embedding = torch.nn.Embedding(self.num_elements, self.hidden_scalar)

        # equivariant message: TP(h_j, Y_ij; w_ij), weights from a radial MLP
        self.tp = FullyConnectedTensorProduct(
            self.node_irreps,
            self.sh_irreps,
            self.node_irreps,
            internal_weights=False,
            shared_weights=False,
        )
        self.radial_mlp = FullyConnectedNet(
            [self.num_rbf, self.radial_mlp_hidden, self.radial_mlp_hidden, self.tp.weight_numel],
            torch.nn.SiLU(),
        )

        # projection of equivariant features to scalars
        self.tp_to_scalar = FullyConnectedTensorProduct(
            self.node_irreps,
            self.node_irreps,
            Irreps(f"{self.hidden_scalar}x0e"),
        )

        # scalar (long-range) updates
        self.scalar_layers = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(self.hidden_scalar + self.num_rbf, 64),
                torch.nn.SiLU(),
                torch.nn.Linear(64, self.hidden_scalar),
            )
            for _ in range(self.num_scalar_layers)
        ])

        # atom-wise energy readout
        self.energy_head = torch.nn.Sequential(
            torch.nn.Linear(self.hidden_scalar, 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, 1),
        )

        self.rbf = RBFLayer(num_rbf=self.num_rbf, r_min=0.0, r_max=self.r2, gamma=self.rbf_gamma)

    # ------------------------------------------------------------------
    # smooth cutoff functions: linear decay times a quintic switch near the cutoff
    # ------------------------------------------------------------------
    def linear_scaling(self, x, r_cut, factor=2.0):
        return torch.clamp(1.0 - x / (factor * r_cut), 0.0, 1.0)

    def quintic(self, r_start, r_end, x):
        y = (x - r_start) / (r_end - r_start + 1e-8)
        y = torch.clip(y, 0.0, 1.0)
        return y**3 * (10 - 15 * y + 6 * y**2)

    def cutoff_short(self, r):
        r_1 = self.r1 * self.transition_start_inner
        r_2 = self.r1
        y = torch.ones_like(r)
        mask = r >= r_1
        y[mask] = 1 - self.quintic(r_1, r_2, r[mask])
        y[r > r_2] = 0.0
        y = y * self.linear_scaling(r, self.r2)
        return torch.clip(y, 0.0, 1.0)

    def cutoff_long(self, r):
        r_1 = self.r2 * self.transition_start_outer
        r_2 = self.r2
        y = torch.ones_like(r)
        mask = r >= r_1
        y[mask] = 1 - self.quintic(r_1, r_2, r[mask])
        y[r > r_2] = 0.0
        y = y * self.linear_scaling(r, self.r2)
        return torch.clip(y, 0.0, 1.0)

    # ------------------------------------------------------------------
    def get_neighbors(self, data):
        neighbors = Neighbors(
            coordinates=data["pos"],
            batch_indices=data["batch"],
            cutoff=self.r2,
            box_vectors=None,
        )
        edgeIndex, deltas, distances, num_pairs, _ = neighbors.get_neighbors()
        if num_pairs == 0:
            raise RuntimeError("No neighbors")
        return edgeIndex, deltas, distances

    def forward(self, data):
        pos = data["pos"]
        z = data["z"]
        batch = data["batch"]
        num_nodes = z.shape[0]

        # equivariant node features; only the scalar part is initialised
        h = torch.zeros(num_nodes, self.node_irreps.dim, device=pos.device)
        h[:, :self.hidden_scalar] = self.embedding(z)

        edgeIndex, edge_vec, distances = self.get_neighbors(data)
        idx, idy = edgeIndex
        r = edge_vec.norm(dim=1, keepdim=True)

        # short range: equivariant message passing
        mask_short = (r <= self.r1).squeeze(-1)
        if mask_short.any():
            edge_vec_s = edge_vec[mask_short]
            idx_s = idx[mask_short]
            idy_s = idy[mask_short]
            r_s = edge_vec_s.norm(dim=1, keepdim=True)

            Y = spherical_harmonics(
                list(range(self.lmax + 1)),
                edge_vec_s,
                normalize=True,
                normalization="component",
            )
            rbf_s = self.rbf(r_s)

            for _ in range(self.num_eq_updates):
                h_j = h[idy_s]
                weights = self.radial_mlp(rbf_s) * self.cutoff_short(r_s)
                message = self.tp(h_j, Y, weights)
                agg = torch.zeros_like(h)
                agg.index_add_(0, idx_s, message)
                h = h + agg  # residual

        # map equivariant features to scalars
        h_scalar = self.tp_to_scalar(h, h)

        # long range: scalar message passing
        rbf = self.rbf(r)
        cutoff_l = self.cutoff_long(r)
        for layer in self.scalar_layers:
            h_j = h_scalar[idy]
            message = layer(torch.cat([h_j, rbf], dim=1)) * cutoff_l
            agg = torch.zeros_like(h_scalar)
            agg.index_add_(0, idx, message)
            h_scalar = h_scalar + agg  # residual

        atomic_E = self.energy_head(h_scalar).squeeze(-1)
        return scatter_add(atomic_E, batch, dim=0)
