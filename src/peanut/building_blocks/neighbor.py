"""
This module provides a Neighbors class to handle neighbor searching using NNPOps.
The NNPOps library is used to efficiently find neighboring atom pairs within a specified cutoff distance.
The here implemented class ensures compatibility with GPU tensors and handles periodic boundary conditions if box vectors are provided.
"""

from typing import Iterable, Optional
import torch


class Neighbors:
    """
    Class to handle neighbor searching using NNPOps.
    """

    def __init__(
        self,
        coordinates: Iterable,
        batch_indices: Optional[torch.Tensor],
        cutoff: float,
        box_vectors: Optional[Iterable] = None,
    ):
        self.coordinates = coordinates
        self.batch_indices = batch_indices
        self.cutoff = cutoff
        self.box_vectors = box_vectors

    def get_neighbors(self):
        try:
            from NNPOps.neighbors import getNeighborPairs
        except ImportError as e:
            raise ImportError(
                f"Failed to import NNPOps with error: {e}. "
                "Install NNPOps with 'conda install -c conda-forge nnpops'."
            )
        # print("coordinates are on ", self.coordinates.device)

        device = self.coordinates.device
        dtype = self.coordinates.dtype

        # ensure box vectors are on correct device & dtype
        if self.box_vectors is not None:
            box_vectors = self.box_vectors.to(device=device, dtype=dtype)
        else:
            box_vectors = None

        #################################################################################
        # NNPOps runs on CPU
        # NNPOps only returns neighbors for one direction, we will symmetrize later
        # NNPOps returns -1 for invalid neighbors, we will filter them later
        #################################################################################
        neighbors, deltas, distances, number_found_pairs = getNeighborPairs(
            self.coordinates.cpu(),
            cutoff=self.cutoff,
            max_num_pairs=-1,
            box_vectors=box_vectors.cpu() if box_vectors is not None else None,
        )

        # move everything back to correct device
        neighbors = neighbors.to(
            device=device, non_blocking=True
        )  # shape (2, num_all_pairs)

        # deltas contains the wrapped deltas,
        deltas = deltas.to(
            device=device, dtype=dtype, non_blocking=True
        )  # shape (num_all_pairs, 3)

        # distances already computed from deltas, so no need to recompute
        distances = distances.to(
            device=device, dtype=dtype, non_blocking=True
        )  # shape (num_all_pairs,)

        ################ filtering and symmetrization ################
        # --- from here: all ops strictly on GPU ---
        mask = (
            neighbors >= 0
        )  # filter invalid neighbors, -1 indicates no neighbor found
        neighbors = neighbors[mask].view(
            2, -1
        )  # shape (2, num_valid_pairs), filtering and reshaping
        wrapped_deltas = deltas[mask[0], :]  # shape (num_valid_pairs, 3), filtering

        ###### symmetrization ######
        edgeIndex = torch.hstack((neighbors, neighbors.flip(0))).to(
            dtype=torch.int64, device=device
        )  # shape (2, 2*num_valid_pairs)

        ### the deltas actually already were wrapped
        # FIXME: could get rid of this part if NNPOps always returns wrapped deltas
        deltas = (
            self.coordinates[edgeIndex[0]] - self.coordinates[edgeIndex[1]]
        )  # shape (2*num_valid_pairs, 3)

        ### distances will contain each distance twice, once for each direction ###
        distances = torch.cat(
            [distances, distances], dim=0
        )  # shape (2*num_valid_pairs,)
        mask_dist = ~torch.isnan(
            distances
        )  # filter out any NaN distances (should not happen, but just in case)
        distances = distances[mask_dist]  # shape (num_final_pairs,)

        ###### what the following code does: ##########################
        # wrappedDelta = delta − n · box_vectors
        # delta − wrappedDelta = n · box_vectors
        # n = (delta − wrappedDelta) · box_vectors^-1
        # so this corresponds to
        # shiftsIdx = torch.mm(deltas - wrappedDeltas, torch.linalg.inv(box_vectors))
        #########################
        ############ handling periodic boundary conditions ############
        # FIXME: could get rid of this part if NNPOps always returns wrapped deltas
        ###############################################################

        if box_vectors is not None:
            wrappedDeltas = torch.vstack((wrapped_deltas, -wrapped_deltas))
            # now deltas are not wrapped anymore, but wrappedDeltas are
            # so the difference gives the box shifts
            shiftsIdx = torch.mm(deltas - wrappedDeltas, torch.linalg.inv(box_vectors))
            box_shifts = torch.mm(shiftsIdx, box_vectors)
        else:
            box_shifts = torch.zeros(
                (edgeIndex.shape[1], 3), dtype=dtype, device=device
            )

        # batch indicies are used in training to avoid message passing between different samples in the batch
        if self.batch_indices is not None:
            # there should only be neighbors within the same batch
            same_batch_mask = (
                self.batch_indices[edgeIndex[0]] == self.batch_indices[edgeIndex[1]]
            )

            # get rid of pairs that are not in the same batch
            edgeIndex = edgeIndex[:, same_batch_mask]
            deltas = deltas[same_batch_mask]
            distances = distances[same_batch_mask]

            if box_vectors is not None:
                box_shifts = box_shifts[same_batch_mask]

        self.edgeIndex = edgeIndex
        self.deltas = deltas
        self.distances = distances
        self.number_found_pairs = number_found_pairs
        self.box_shifts = box_shifts

        return edgeIndex, deltas, distances, number_found_pairs, box_shifts
