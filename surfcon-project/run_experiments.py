"""
run_experiments.py

Train and evaluate:
- GRU baseline
- RETAIN baseline
- GCN-GRU baseline
- SurfCon (our implementation)

Metrics:
- AUC (micro)
- PR-AUC (micro)
- F1 (micro)
- Recall@5, @10, @20

Assumes:
- src/dataset_utils.py defines get_train_val_test()
- src/surfcon_model.py defines:
    GRUModel, RetainModel, GCNGRUModel, SurfConModel
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
)

# ===== IMPORTS FROM YOUR PROJECT =====
from src.dataset_utils import get_train_val_test
from src.surfcon_model import (
    GRUModel,
    RetainModel,
    GCNGRUModel,
    SurfConModel,
)
# ====================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------
# Load adjacency matrix for GCN models
# ------------------------------------------------------------
def load_adj_norm():
    """
    Load the normalized adjacency matrix for the diagnosis graph
    from data/prepared/prepared_data/diag_cooccurrence_adj.npz.

    Your file is stored as a SciPy CSR sparse matrix with keys:
        ['indices', 'indptr', 'format', 'shape', 'data']

    We reconstruct it and convert to a dense numpy array, then torch tensor.
    """
    base = "data/prepared/prepared_data"
    npz = np.load(f"{base}/diag_cooccurrence_adj.npz", allow_pickle=True)
    files = list(npz.files)

    if all(k in files for k in ["indices", "indptr", "shape", "data"]):
        from scipy.sparse import csr_matrix

        data = npz["data"]
        indices = npz["indices"]
        indptr = npz["indptr"]
        shape = tuple(npz["shape"])

        A_csr = csr_matrix((data, indices, indptr), shape=shape)
        A = A_csr.toarray()

    elif "adj_norm" in files:
        A = npz["adj_norm"]
    elif "adj" in files:
        A = npz["adj"]
    elif "A" in files:
        A = npz["A"]
    else:
        raise ValueError(
            f"Could not find adjacency in diag_cooccurrence_adj.npz; "
            f"found keys {files}."
        )

    adj = torch.tensor(A, dtype=torch.float32, device=DEVICE)
    return adj


# ------------------------------------------------------------
# Shape helper: flatten logits to [B, C]
# ------------------------------------------------------------
def _extract_logits(logits):
    """Handle models that return tuple (logits, seq_repr)."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits


def _flatten_logits_to_match_y(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Flatten [B, T-1, C] to [B, C] for sequence models."""
    logits = _extract_logits(logits)

    if logits.dim() == 3:
        logits = logits[:, -1, :]
    if logits.shape != y.shape:
        raise ValueError(
            f"logits shape {logits.shape} does not match target shape {y.shape}"
        )
    return logits


# ------------------------------------------------------------
# Training / evaluation loops
# ------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, adj_norm=None):
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE).float()

        optimizer.zero_grad()

        if adj_norm is not None and isinstance(model, (GCNGRUModel, SurfConModel)):
            logits = model(x, adj_norm)
        else:
            logits = model(x)

        logits = _flatten_logits_to_match_y(logits, y)

        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, threshold: float = 0.5, adj_norm=None):
    model.eval()
    all_y_true = []
    all_y_prob = []

    for x, y in loader:
        x = x.to(DEVICE)
        y_np = y.cpu().numpy()

        if adj_norm is not None and isinstance(model, (GCNGRUModel, SurfConModel)):
            logits = model(x, adj_norm)
        else:
            logits = model(x)

        logits = _extract_logits(logits)
        if logits.dim() == 3:
            logits = logits[:, -1, :]  # (B, C)

        probs = torch.sigmoid(logits).cpu().numpy()

        all_y_true.append(y_np)
        all_y_prob.append(probs)

    y_true = np.concatenate(all_y_true, axis=0)
    y_prob = np.concatenate(all_y_prob, axis=0)

    auc = roc_auc_score(y_true, y_prob, average="micro")
    pr_auc = average_precision_score(y_true, y_prob, average="micro")

    y_pred = (y_prob >= threshold).astype(int)
    f1 = f1_score(y_true, y_pred, average="micro")

    def recall_at_k(k):
        topk = np.argsort(-y_prob, axis=1)[:, :k]
        recalls = []
        for i in range(y_true.shape[0]):
            true_idx = set(np.where(y_true[i] == 1)[0])
            if not true_idx:
                continue
            pred_idx = set(topk[i])
            recalls.append(len(true_idx & pred_idx) / len(true_idx))
        return np.mean(recalls) if recalls else 0.0

    return {
        "AUC": auc,
        "PR_AUC": pr_auc,
        "F1": f1,
        "R@5": recall_at_k(5),
        "R@10": recall_at_k(10),
        "R@20": recall_at_k(20),
    }


# ------------------------------------------------------------
# Run one model
# ------------------------------------------------------------
def run_single_model(model_name, model_cls, train_ds, val_ds, test_ds,
                     adj_norm=None, **model_kwargs):

    print(f"\n===== Running experiment: {model_name} =====")

    model = model_cls(**model_kwargs).to(DEVICE)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0
    best_state = None
    patience = 7
    waited = 0

    for epoch in range(1, 51):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, adj_norm)
        val_metrics = evaluate(model, val_loader, adj_norm=adj_norm)
        val_auc = val_metrics["AUC"]

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_AUC={val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = model.state_dict()
            waited = 0
        else:
            waited += 1

        if waited >= patience:
            print("Early stopping.")
            break

    model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, adj_norm=adj_norm)
    print(f"\n>>> Test metrics for {model_name}:")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    return test_metrics


# ------------------------------------------------------------
# Run ALL models
# ------------------------------------------------------------
def run_all_models():
    print("Loading datasets...")
    train_ds, val_ds, test_ds, num_labels = get_train_val_test()

    print("Loading diagnosis graph adjacency...")
    adj_norm = load_adj_norm()

    results = {}

    # GRU (no graph)
    results["GRU"] = run_single_model(
        "GRU", GRUModel,
        train_ds, val_ds, test_ds,
        adj_norm=None,
        input_size=num_labels,
        hidden_size=128,
    )

    # RETAIN (no graph)
    results["RETAIN"] = run_single_model(
        "RETAIN", RetainModel,
        train_ds, val_ds, test_ds,
        adj_norm=None,
        input_size=num_labels,
        hidden_size=128,
    )

    # GCN-GRU (with graph)
    results["GCN-GRU"] = run_single_model(
        "GCN-GRU", GCNGRUModel,
        train_ds, val_ds, test_ds,
        adj_norm=adj_norm,
        input_size=num_labels,
        hidden_size=128,
    )

    # SurfCon (with graph)
    results["SurfCon"] = run_single_model(
        "SurfCon", SurfConModel,
        train_ds, val_ds, test_ds,
        adj_norm=adj_norm,
        num_diagnoses=num_labels,
    )

    print("\n===== Summary Table =====")
    print("Model\tAUC\tPR_AUC\tF1\tR@5\tR@10\tR@20")
    for name, m in results.items():
        print(f"{name}\t{m['AUC']:.3f}\t{m['PR_AUC']:.3f}\t{m['F1']:.3f}\t"
              f"{m['R@5']:.3f}\t{m['R@10']:.3f}\t{m['R@20']:.3f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    run_all_models()
