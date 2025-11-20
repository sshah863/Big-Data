from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset


# ============================================================
# Original simple dataset / collate for raw patient lists
# ============================================================

class EHRSimpleDataset(Dataset):
    """
    Dataset wrapping patient visit sequences.
    Each item is a list of visits; each visit is a list of diagnosis indices.
    """

    def __init__(
        self,
        patients: List[List[List[int]]],
        num_diagnoses: int,
        max_visits: int | None = None,
    ):
        self.patients = patients
        self.num_diagnoses = num_diagnoses
        self.max_visits = max_visits

    def __len__(self) -> int:
        return len(self.patients)

    def __getitem__(self, idx: int):
        visits = self.patients[idx]
        if self.max_visits is not None:
            visits = visits[: self.max_visits]
        return visits


def collate_fn(batch, num_diagnoses: int):
    """
    Collate a list of patients into padded multi-hot tensors.

    batch: list of patients, each patient is list[visit], visit is list[int]
    Returns:
        batch_visits: [B, T_max, C] float32 multi-hot (0/1)
        batch_labels: [B, T_max-1, C] next-visit labels
        mask: [B, T_max] 1 for real visits, 0 for padded
    """
    B = len(batch)
    T_max = max(len(p) for p in batch)
    C = num_diagnoses

    batch_visits = torch.zeros((B, T_max, C), dtype=torch.float32)
    mask = torch.zeros((B, T_max), dtype=torch.float32)

    for i, patient in enumerate(batch):
        for t, visit in enumerate(patient):
            if t >= T_max:
                break
            for code in visit:
                if 0 <= code < C:
                    batch_visits[i, t, code] = 1.0
            mask[i, t] = 1.0

    # labels: next visit diagnoses
    batch_labels = batch_visits[:, 1:, :]  # [B, T-1, C]

    return batch_visits, batch_labels, mask


# ============================================================
# Datasets / helpers for prepared *.npz sequence files
# ============================================================

class EHRSequenceDataset(Dataset):
    """
    Simple PyTorch dataset for (sequence, label) pairs.

    sequences: array/list of shape (seq_len, input_size)
    labels:    array/list of shape (num_labels,) multi-hot
    """

    def __init__(self, sequences, labels):
        assert len(sequences) == len(labels), "X and Y must have same length"
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        x = torch.tensor(self.sequences[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


def _extract_X_y(npz_obj, split_name: str):
    """
    Helper to pull (X, y) out of a .npz file, being flexible about key names.

    For your prepared files, keys are:
        'X', 'X_mask', 'Y'
    so we map:
        X  -> sequences
        Y  -> labels
    """
    files = list(npz_obj.files)

    # Your actual case: X, X_mask, Y
    if "X" in files and "Y" in files:
        X = npz_obj["X"]
        y = npz_obj["Y"]

    # Extra fallbacks (just in case)
    elif "X" in files and "y" in files:
        X = npz_obj["X"]
        y = npz_obj["y"]
    elif "sequences" in files and "labels" in files:
        X = npz_obj["sequences"]
        y = npz_obj["labels"]
    elif "inputs" in files and "targets" in files:
        X = npz_obj["inputs"]
        y = npz_obj["targets"]
    else:
        raise ValueError(
            f"Don't know how to read {split_name}_sequences.npz; "
            f"found keys {files}. Update _extract_X_y() to match your file."
        )

    return X, y


def get_train_val_test():
    """
    Load train / val / test data from:

        data/prepared/prepared_data/train_sequences.npz
        data/prepared/prepared_data/val_sequences.npz
        data/prepared/prepared_data/test_sequences.npz

    Returns:
        train_ds, val_ds, test_ds, num_labels

    where each *_ds is a Dataset that yields:
        x: Tensor (seq_len, input_size)
        y: Tensor (num_labels,) multi-hot
    """
    base = "data/prepared/prepared_data"

    # Load the three splits
    train_npz = np.load(f"{base}/train_sequences.npz", allow_pickle=True)
    val_npz   = np.load(f"{base}/val_sequences.npz",   allow_pickle=True)
    test_npz  = np.load(f"{base}/test_sequences.npz",  allow_pickle=True)

    # Extract X, Y from each file
    X_train, y_train = _extract_X_y(train_npz, "train")
    X_val,   y_val   = _extract_X_y(val_npz,   "val")
    X_test,  y_test  = _extract_X_y(test_npz,  "test")

    # Number of diagnosis codes (labels)
    num_labels = y_train.shape[1]

    # Wrap into PyTorch datasets
    train_ds = EHRSequenceDataset(X_train, y_train)
    val_ds   = EHRSequenceDataset(X_val,   y_val)
    test_ds  = EHRSequenceDataset(X_test,  y_test)

    return train_ds, val_ds, test_ds, num_labels
