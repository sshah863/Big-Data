import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import coo_matrix, save_npz


# -----------------------------
# Config
# -----------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_EVENTS_CSV = BASE_DIR / "data" / "raw" / "ehr_events.csv"
OUTPUT_ROOT = BASE_DIR / "data" / "prepared" / "prepared_data"

PATIENT_COL = "patient_id"
TIME_COL = "timestamp"
CODE_COL = "code"
TYPE_COL = "code_type"  # 'DX' for diagnoses, 'PROC' for procedures, etc.

USE_PROCEDURES = False   # set True if you want to include procedures as well
RANDOM_SEED = 42
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1   # test will be 1 - TRAIN_RATIO - VAL_RATIO


def load_events():
    if not RAW_EVENTS_CSV.exists():
        raise FileNotFoundError(
            f"Raw events file not found at {RAW_EVENTS_CSV}. "
            "Please put your EHR-like events CSV there."
        )

    print(f"[INFO] Loading raw events from {RAW_EVENTS_CSV} ...")
    events = pd.read_csv(RAW_EVENTS_CSV)
    if TIME_COL not in events.columns:
        raise ValueError(f"Column '{TIME_COL}' not found in events file.")

    events[TIME_COL] = pd.to_datetime(events[TIME_COL])
    print(f"[INFO] Loaded {len(events)} rows.")
    return events


def filter_events(events: pd.DataFrame) -> pd.DataFrame:
    if TYPE_COL not in events.columns:
        raise ValueError(
            f"Column '{TYPE_COL}' not found in events. "
            "Make sure your CSV has a 'code_type' column."
        )

    if USE_PROCEDURES:
        mask = events[TYPE_COL].isin(["DX", "PROC"])
    else:
        mask = events[TYPE_COL] == "DX"

    filtered = events.loc[mask].copy()
    print(f"[INFO] Filtered to {len(filtered)} diagnosis events.")
    return filtered


def build_visits(filtered: pd.DataFrame) -> pd.DataFrame:
    """
    Define visits by (patient_id, calendar day) and assign a visit_id.
    """
    print("[INFO] Building visits (patient_id + calendar day)...")
    filtered["visit_date"] = filtered[TIME_COL].dt.date

    if PATIENT_COL not in filtered.columns:
        raise ValueError(f"Column '{PATIENT_COL}' not found in events.")

    filtered["visit_id"] = (
        filtered[PATIENT_COL].astype(str) + "_" + filtered["visit_date"].astype(str)
    )
    print(f"[INFO] Unique visits: {filtered['visit_id'].nunique()}")
    return filtered


def build_vocab(filtered: pd.DataFrame):
    """
    Build diagnosis vocabulary from unique codes.
    """
    print("[INFO] Building diagnosis vocabulary...")
    all_codes = sorted(filtered[CODE_COL].dropna().unique().tolist())
    code2idx = {c: i for i, c in enumerate(all_codes)}
    num_codes = len(all_codes)
    print(f"[INFO] Num unique diagnosis codes: {num_codes}")
    return all_codes, code2idx, num_codes


def save_vocab(all_codes, output_dir: Path):
    vocab_path = output_dir / "diagnosis_vocab.txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    with vocab_path.open("w", encoding="utf-8") as f:
        for c in all_codes:
            f.write(f"{c}\n")
    print(f"[INFO] Saved diagnosis vocabulary to {vocab_path}")


def aggregate_visits_to_multihot(
    filtered: pd.DataFrame, code2idx: dict, num_codes: int
):
    """
    Aggregate events into visit-level multi-hot vectors.
    """
    print("[INFO] Aggregating events into visit-level multi-hot vectors...")

    visit_patient_ids = []
    visit_times = []
    visit_vectors = []

    grouped = filtered.groupby([PATIENT_COL, "visit_id"], sort=False)

    for (pid, vid), group in grouped:
        codes = group[CODE_COL].dropna().unique()
        idxs = [code2idx[c] for c in codes if c in code2idx]

        vec = np.zeros(num_codes, dtype=np.int8)
        if idxs:
            vec[idxs] = 1

        visit_patient_ids.append(pid)
        visit_times.append(group[TIME_COL].min())
        visit_vectors.append(vec)

    visit_vectors = np.stack(visit_vectors)
    visit_patient_ids = np.array(visit_patient_ids)
    visit_times = np.array(visit_times, dtype="datetime64[ns]")

    print(f"[INFO] Total visits: {len(visit_vectors)}")
    return visit_vectors, visit_patient_ids, visit_times


def build_cooccurrence_adj(visit_vectors: np.ndarray, num_codes: int, output_dir: Path):
    """
    Build symmetric co-occurrence adjacency matrix from visit-level vectors.
    """
    print("[INFO] Building diagnosis co-occurrence adjacency matrix...")

    rows, cols, data = [], [], []

    for v in visit_vectors:
        active = np.where(v == 1)[0]
        # All unordered pairs of active codes in this visit
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                a = active[i]
                b = active[j]
                rows.append(a)
                cols.append(b)
                data.append(1)
                rows.append(b)
                cols.append(a)
                data.append(1)

    if data:
        adj = coo_matrix((data, (rows, cols)), shape=(num_codes, num_codes)).tocsr()
    else:
        adj = coo_matrix((num_codes, num_codes)).tocsr()
        print("[WARN] No co-occurrences found; adjacency matrix is empty.")

    adj_path = output_dir / "diag_cooccurrence_adj.npz"
    save_npz(adj_path, adj)
    print(f"[INFO] Saved adjacency matrix to {adj_path}")


def build_patient_sequences(
    visit_vectors: np.ndarray,
    visit_patient_ids: np.ndarray,
    visit_times: np.ndarray,
    num_codes: int,
):
    """
    Build GRU4Rec-style patient sequences:
      For each patient with >=2 visits:
        [v1, ..., v_{T-1}] -> v_T
    Returns:
      X      : (N, max_seq_len, num_codes)
      X_mask : (N, max_seq_len) (1 for valid positions)
      Y      : (N, num_codes)
      seq_patient_ids : (N,)
    """
    print("[INFO] Building patient-level sequences...")

    visit_df = pd.DataFrame(
        {
            "visit_index": np.arange(len(visit_vectors)),
            PATIENT_COL: visit_patient_ids,
            "visit_time": visit_times,
        }
    )

    visit_df.sort_values([PATIENT_COL, "visit_time"], inplace=True)

    sequences = []
    labels = []
    seq_patient_ids = []

    for pid, g in visit_df.groupby(PATIENT_COL):
        idxs = g["visit_index"].to_list()
        if len(idxs) < 2:
            continue

        seq = visit_vectors[idxs[:-1]]
        target = visit_vectors[idxs[-1]]

        sequences.append(seq)
        labels.append(target)
        seq_patient_ids.append(pid)

    if not sequences:
        raise ValueError("No patients with >=2 visits; cannot build sequences.")

    max_seq_len = max(seq.shape[0] for seq in sequences)
    N = len(sequences)

    X = np.zeros((N, max_seq_len, num_codes), dtype=np.int8)
    X_mask = np.zeros((N, max_seq_len), dtype=np.int8)
    Y = np.zeros((N, num_codes), dtype=np.int8)

    for i, seq in enumerate(sequences):
        L = seq.shape[0]
        X[i, :L, :] = seq
        X_mask[i, :L] = 1
        Y[i] = labels[i]

    seq_patient_ids = np.array(seq_patient_ids)

    print(f"[INFO] Built {N} sequences. Max sequence length: {max_seq_len}")
    return X, X_mask, Y, seq_patient_ids


def split_by_patient(
    X, X_mask, Y, seq_patient_ids, train_ratio=0.7, val_ratio=0.1, seed=42
):
    """
    Split sequences by patient ID into train/val/test.
    """
    print("[INFO] Splitting sequences into train/val/test by patient...")

    rng = np.random.RandomState(seed)
    unique_pids = np.unique(seq_patient_ids)
    rng.shuffle(unique_pids)

    n_patients = len(unique_pids)
    n_train = int(train_ratio * n_patients)
    n_val = int(val_ratio * n_patients)

    train_pids = set(unique_pids[:n_train])
    val_pids = set(unique_pids[n_train : n_train + n_val])
    test_pids = set(unique_pids[n_train + n_val :])

    def mask_from_pid_set(pid_set):
        return np.array([pid in pid_set for pid in seq_patient_ids])

    train_mask = mask_from_pid_set(train_pids)
    val_mask = mask_from_pid_set(val_pids)
    test_mask = mask_from_pid_set(test_pids)

    def subset(arr, mask):
        return arr[mask]

    X_train, X_val, X_test = subset(X, train_mask), subset(X, val_mask), subset(
        X, test_mask
    )
    Xmask_train, Xmask_val, Xmask_test = (
        subset(X_mask, train_mask),
        subset(X_mask, val_mask),
        subset(X_mask, test_mask),
    )
    Y_train, Y_val, Y_test = subset(Y, train_mask), subset(Y, val_mask), subset(
        Y, test_mask
    )

    print(f"[INFO] Train sequences: {len(X_train)}")
    print(f"[INFO] Val sequences:   {len(X_val)}")
    print(f"[INFO] Test sequences:  {len(X_test)}")

    return (
        (X_train, Xmask_train, Y_train),
        (X_val, Xmask_val, Y_val),
        (X_test, Xmask_test, Y_test),
    )


def save_splits(
    output_dir: Path,
    train,
    val,
    test,
    seq_patient_ids: np.ndarray,
):
    X_train, Xmask_train, Y_train = train
    X_val, Xmask_val, Y_val = val
    X_test, Xmask_test, Y_test = test

    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "sequences_train.npz",
        X=X_train,
        X_mask=Xmask_train,
        Y=Y_train,
    )
    np.savez_compressed(
        output_dir / "sequences_val.npz",
        X=X_val,
        X_mask=Xmask_val,
        Y=Y_val,
    )
    np.savez_compressed(
        output_dir / "sequences_test.npz",
        X=X_test,
        X_mask=Xmask_test,
        Y=Y_test,
    )

    np.save(output_dir / "seq_patient_ids.npy", seq_patient_ids)
    print(f"[INFO] Saved train/val/test splits to {output_dir}")


def main():
    print("====================================================")
    print(" SurfCon-style EHR Preprocessing (Part 2 Pipeline) ")
    print("====================================================")

    events = load_events()
    filtered = filter_events(events)
    filtered = build_visits(filtered)
    all_codes, code2idx, num_codes = build_vocab(filtered)
    save_vocab(all_codes, OUTPUT_ROOT)

    visit_vectors, visit_patient_ids, visit_times = aggregate_visits_to_multihot(
        filtered, code2idx, num_codes
    )

    build_cooccurrence_adj(visit_vectors, num_codes, OUTPUT_ROOT)

    X, X_mask, Y, seq_patient_ids = build_patient_sequences(
        visit_vectors, visit_patient_ids, visit_times, num_codes
    )

    train, val, test = split_by_patient(
        X,
        X_mask,
        Y,
        seq_patient_ids,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        seed=RANDOM_SEED,
    )

    save_splits(OUTPUT_ROOT, train, val, test, seq_patient_ids)

    print("[INFO] All done. Preprocessed data written to:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
