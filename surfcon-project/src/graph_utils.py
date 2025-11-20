import numpy as np
import torch


def build_cooccurrence_graph(
    patients,
    num_diagnoses: int,
    min_cooccurrence: int = 1,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Build symmetric disease–disease co-occurrence matrix, add self-loops,
    and return normalized adjacency (D^{-1/2} A D^{-1/2}).

    patients: list[list[list[int]]] -> [patient][visit][code_idx]
    num_diagnoses: total number of unique diagnosis codes
    """
    cooc = np.zeros((num_diagnoses, num_diagnoses), dtype=np.float32)

    for patient in patients:
        for visit in patient:
            if not visit:
                continue
            codes = list(set(visit))
            L = len(codes)
            for i in range(L):
                c_i = codes[i]
                if c_i < 0 or c_i >= num_diagnoses:
                    continue
                for j in range(i, L):
                    c_j = codes[j]
                    if c_j < 0 or c_j >= num_diagnoses:
                        continue
                    cooc[c_i, c_j] += 1.0
                    if c_i != c_j:
                        cooc[c_j, c_i] += 1.0

    if min_cooccurrence > 1:
        cooc[cooc < float(min_cooccurrence)] = 0.0

    # add self-loops
    adj = cooc + np.eye(num_diagnoses, dtype=np.float32)

    # degree normalization: D^{-1/2} A D^{-1/2}
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    deg_inv_sqrt[~np.isfinite(deg_inv_sqrt)] = 0.0
    D_inv_sqrt = np.diag(deg_inv_sqrt.astype(np.float32))
    adj_norm = D_inv_sqrt @ adj @ D_inv_sqrt

    adj_norm = torch.tensor(adj_norm, dtype=torch.float32, device=device)
    return adj_norm
