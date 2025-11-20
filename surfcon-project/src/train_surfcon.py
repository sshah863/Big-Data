import os
from typing import Tuple, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from surfcon_model import SurfConModel, contrastive_loss_adjacent
from graph_utils import build_cooccurrence_graph
from dataset_utils import EHRSimpleDataset, collate_fn


def load_processed_data() -> Tuple[
    List[List[List[int]]],
    List[List[List[int]]],
    List[List[List[int]]],
    int,
]:
    """
    Load preprocessed EHR sequences from Part 2.

    EXPECTED FORMAT (you can change this to match your own Part 2):

    In Part 2, after preprocessing, save a dict like:

        data = {
            "patients_train": patients_train,  # list[list[list[int]]]
            "patients_val": patients_val,
            "patients_test": patients_test,
            "num_diagnoses": num_diagnoses,
        }
        torch.save(data, "data/processed/ehr_processed.pt")

    Here we load that file. If you used a different path/format,
    just modify THIS function only.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc_path = os.path.join(base_dir, "data", "processed", "ehr_processed.pt")

    if not os.path.exists(proc_path):
        raise FileNotFoundError(
            f"Processed file not found at {proc_path}.\n"
            "Please either:\n"
            "  1) Save your Part 2 output there using torch.save(...), OR\n"
            "  2) Edit load_processed_data() to load from your actual files."
        )

    data = torch.load(proc_path, map_location="cpu")
    patients_train = data["patients_train"]
    patients_val = data["patients_val"]
    patients_test = data["patients_test"]
    num_diagnoses = int(data["num_diagnoses"])

    return patients_train, patients_val, patients_test, num_diagnoses


def train_epoch(
    model: SurfConModel,
    data_loader: DataLoader,
    adj_norm: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    lambda_contrastive: float = 0.1,
    device: str = "cpu",
):
    model.train()
    adj_norm = adj_norm.to(device)

    total_loss = 0.0
    total_pred_loss = 0.0
    total_con_loss = 0.0
    n_batches = 0

    for batch_visits, batch_labels, mask in data_loader:
        batch_visits = batch_visits.to(device)   # [B,T,C]
        batch_labels = batch_labels.to(device)   # [B,T-1,C]
        mask = mask.to(device)                   # [B,T]

        optimizer.zero_grad()

        logits, seq_repr = model(batch_visits, adj_norm)  # logits:[B,T-1,C]

        # prediction loss
        time_mask = mask[:, :-1]  # [B,T-1]
        time_mask_expanded = time_mask.unsqueeze(-1)      # [B,T-1,1]

        bce = F.binary_cross_entropy_with_logits(
            logits, batch_labels, reduction="none"
        )  # [B,T-1,C]
        bce = bce * time_mask_expanded

        num = bce.sum()
        den = (time_mask_expanded.sum() * logits.size(-1)).clamp(min=1.0)
        pred_loss = num / den

        # contrastive loss (can be turned off by setting lambda_contrastive = 0.0)
        if lambda_contrastive > 0.0:
            con_loss = contrastive_loss_adjacent(seq_repr)
        else:
            # keep a tensor on the correct device so logging doesn't break
            con_loss = torch.tensor(0.0, device=device)

        loss = pred_loss + lambda_contrastive * con_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += float(loss.item())
        total_pred_loss += float(pred_loss.item())
        total_con_loss += float(con_loss.item())
        n_batches += 1

    if n_batches == 0:
        return {"loss": 0.0, "pred_loss": 0.0, "con_loss": 0.0}

    return {
        "loss": total_loss / n_batches,
        "pred_loss": total_pred_loss / n_batches,
        "con_loss": total_con_loss / n_batches,
    }


@torch.no_grad()
def evaluate(
    model: SurfConModel,
    data_loader: DataLoader,
    adj_norm: torch.Tensor,
    device: str = "cpu",
    topk=(5, 10),
):
    model.eval()
    adj_norm = adj_norm.to(device)

    all_targets = []
    all_probs = []

    for batch_visits, batch_labels, mask in data_loader:
        batch_visits = batch_visits.to(device)
        batch_labels = batch_labels.to(device)
        mask = mask.to(device)

        logits, _ = model(batch_visits, adj_norm)
        probs = torch.sigmoid(logits)  # [B,T-1,C]

        B, Tm1, C = probs.shape
        probs_flat = probs.reshape(-1, C)
        labels_flat = batch_labels.reshape(-1, C)
        mask_flat = mask[:, :-1].reshape(-1)  # [B*(T-1)]

        keep = mask_flat > 0.5
        if keep.sum() == 0:
            continue

        all_probs.append(probs_flat[keep])
        all_targets.append(labels_flat[keep])

    if not all_probs:
        metrics = {}
        for k in topk:
            metrics[f"Hit@{k}"] = 0.0
            metrics[f"Recall@{k}"] = 0.0
        return metrics

    y_prob = torch.cat(all_probs, dim=0)   # [N,C]
    y_true = torch.cat(all_targets, dim=0) # [N,C]

    metrics: dict[str, float] = {}

    for k in topk:
        topk_idx = torch.topk(y_prob, k=k, dim=-1).indices  # [N,k]

        hits = 0
        total_recall = 0.0
        total_samples = 0

        for i in range(y_true.size(0)):
            true_mask = y_true[i] > 0.5
            if true_mask.sum() == 0:
                continue

            true_idx = true_mask.nonzero(as_tuple=True)[0]    # [T_true]
            pred_idx = topk_idx[i]                            # [k]

            # Hit@k
            if torch.isin(pred_idx, true_idx).any():
                hits += 1

            # Recall@k
            intersect_count = torch.isin(pred_idx, true_idx).sum().item()
            recall_i = intersect_count / float(true_idx.numel())
            total_recall += recall_i
            total_samples += 1

        if total_samples == 0:
            metrics[f"Hit@{k}"] = 0.0
            metrics[f"Recall@{k}"] = 0.0
        else:
            metrics[f"Hit@{k}"] = hits / total_samples
            metrics[f"Recall@{k}"] = total_recall / total_samples

    return metrics


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    print("[INFO] Loading processed EHR data (Part 2 output)...")
    patients_train, patients_val, patients_test, num_diagnoses = load_processed_data()
    print(f"[INFO] Train patients: {len(patients_train)}")
    print(f"[INFO] Val patients:   {len(patients_val)}")
    print(f"[INFO] Test patients:  {len(patients_test)}")
    print(f"[INFO] Num diagnoses:  {num_diagnoses}")

    print("[INFO] Building disease co-occurrence graph from training data...")
    adj_norm = build_cooccurrence_graph(
        patients_train,
        num_diagnoses=num_diagnoses,
        min_cooccurrence=1,
        device=device,
    )

    # datasets and loaders
    train_ds = EHRSimpleDataset(patients_train, num_diagnoses)
    val_ds = EHRSimpleDataset(patients_val, num_diagnoses)
    test_ds = EHRSimpleDataset(patients_test, num_diagnoses)

    batch_size = 32

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, num_diagnoses),
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, num_diagnoses),
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, num_diagnoses),
    )

    # model & optimizer
    model = SurfConModel(num_diagnoses=num_diagnoses).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    num_epochs = 20

    # 🔁 Toggle this flag for the ablation:
    # True  -> SurfCon_full (with contrastive loss)
    # False -> SurfCon_noContrast (no contrastive loss)
    use_contrastive = False

    lambda_contrastive = 0.1 if use_contrastive else 0.0

    mode_name = "SurfCon_full (with contrastive)" if use_contrastive else "SurfCon_noContrast (no contrastive)"
    print(f"[INFO] Training mode: {mode_name}")
    print(f"[INFO] lambda_contrastive = {lambda_contrastive}")

    print("[INFO] Starting training...")
    best_val_hit5 = 0.0

    for epoch in range(1, num_epochs + 1):
        train_stats = train_epoch(
            model,
            train_dl,
            adj_norm,
            optimizer,
            lambda_contrastive=lambda_contrastive,
            device=device,
        )
        val_metrics = evaluate(model, val_dl, adj_norm, device=device)

        print(f"Epoch {epoch:03d}")
        print(f"  Train loss      : {train_stats['loss']:.4f}")
        print(f"  Train pred loss : {train_stats['pred_loss']:.4f}")
        print(f"  Train con loss  : {train_stats['con_loss']:.4f}")
        for k, v in val_metrics.items():
            print(f"  Val {k:<10}: {v:.4f}")

        hit5 = val_metrics.get("Hit@5", 0.0)
        if hit5 > best_val_hit5:
            best_val_hit5 = hit5
            # simple checkpoint
            ckpt_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "surfcon_best.pt",
            )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_diagnoses": num_diagnoses,
                },
                ckpt_path,
            )
            print(f"  [INFO] New best Hit@5={hit5:.4f}. Saved checkpoint to {ckpt_path}")

    print("[INFO] Training finished. Evaluating on test set using best model...")

    # reload best model
    ckpt_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "surfcon_best.pt",
    )
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = evaluate(model, test_dl, adj_norm, device=device)
    print("[RESULT] Test metrics:")
    for k, v in test_metrics.items():
        print(f"  {k:<10}: {v:.4f}")


if __name__ == "__main__":
    main()
