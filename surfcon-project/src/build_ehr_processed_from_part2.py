import os
import numpy as np
import torch


def load_sequences(path: str):
    """
    Load a sequence array from an .npz or .npy file and return a numpy array.

    For your files, we know from the error that keys are: ['X', 'X_mask', 'Y'].
    We will use 'X' as the sequence tensor: shape (N, T, C).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    print(f"[INFO] Loading sequences from: {path}")

    if path.endswith(".npz"):
        data = np.load(path, allow_pickle=True)
        print(f"[INFO] Available keys in this npz: {data.files}")

        # YOUR case: use 'X' as the sequences
        if "X" in data.files:
            arr = data["X"]
        else:
            # fallback for other possible structures
            if "sequences" in data.files:
                arr = data["sequences"]
            elif "arr_0" in data.files:
                arr = data["arr_0"]
            else:
                raise ValueError(
                    f"Could not find a sequence array key in {path}. "
                    f"Available keys: {data.files}"
                )
    else:
        # .npy or other
        arr = np.load(path, allow_pickle=True)

    arr = np.array(arr)
    print(f"[INFO] Loaded array shape: {arr.shape}")
    return arr


def array_to_patient_list(seq_array: np.ndarray):
    """
    Convert (N, T, C) multi-hot array into:
        patients = [
          [ [code_idx1, code_idx2, ...],   # visit 1
            [code_idx3, ...],             # visit 2
            ...
          ],
          ...
        ]
    Drops all-zero (padding) visits.
    """
    if seq_array.ndim != 3:
        raise ValueError(f"Expected 3D array (N,T,C), got shape {seq_array.shape}")

    N, T, C = seq_array.shape
    patients = []

    for n in range(N):
        visits = []
        for t in range(T):
            visit_vec = seq_array[n, t]          # shape (C,)
            codes = np.where(visit_vec > 0)[0].tolist()
            if len(codes) > 0:
                visits.append(codes)
        if len(visits) > 0:
            patients.append(visits)

    print(f"[INFO] Converted array with N={N} to {len(patients)} patient sequences.")
    return patients, C  # C = num_diagnoses


def main():
    # project root = one level up from src/
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prepared_dir = os.path.join(base_dir, "data", "prepared", "prepared_data")

    # Your actual filenames:
    train_path = os.path.join(prepared_dir, "train_sequences.npz")
    val_path   = os.path.join(prepared_dir, "val_sequences.npz")
    test_path  = os.path.join(prepared_dir, "test_sequences.npz")

    print("[INFO] Using prepared_dir:", prepared_dir)

    train_arr = load_sequences(train_path)
    val_arr   = load_sequences(val_path)
    test_arr  = load_sequences(test_path)

    patients_train, C_train = array_to_patient_list(train_arr)
    patients_val,   C_val  = array_to_patient_list(val_arr)
    patients_test,  C_test = array_to_patient_list(test_arr)

    if not (C_train == C_val == C_test):
        raise ValueError(
            f"num_diagnoses mismatch: train={C_train}, val={C_val}, test={C_test}"
        )

    num_diagnoses = int(C_train)
    print("[INFO] num_diagnoses:", num_diagnoses)

    # Save to where train_surfcon.py expects it
    proc_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(proc_dir, exist_ok=True)
    out_path = os.path.join(proc_dir, "ehr_processed.pt")

    data = {
        "patients_train": patients_train,
        "patients_val": patients_val,
        "patients_test": patients_test,
        "num_diagnoses": num_diagnoses,
    }

    torch.save(data, out_path)
    print("[INFO] Saved processed data to:", out_path)
    print("[INFO] Done. Now you can run train_surfcon.py.")


if __name__ == "__main__":
    main()
