import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """
    Simple GCN layer using a pre-normalized adjacency matrix.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        x: [num_diagnoses, in_dim]
        adj_norm: [num_diagnoses, num_diagnoses]
        """
        x = self.linear(x)
        x = adj_norm @ x
        return F.relu(x)


class SurfConModel(nn.Module):
    """
    SurfCon-style model:
    - GCN over disease co-occurrence graph to get diagnosis embeddings
    - GRU over visit sequences
    - Linear head for next-visit multi-label prediction
    """

    def __init__(
        self,
        num_diagnoses: int,
        diag_emb_dim: int = 64,
        gcn_hidden_dim: int = 64,
        rnn_hidden_dim: int = 128,
        num_gcn_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_diagnoses = num_diagnoses
        self.diag_emb_dim = diag_emb_dim

        # base diagnosis embeddings
        self.diag_emb = nn.Embedding(num_diagnoses, diag_emb_dim)

        # GCN layers
        gcn_layers = []
        in_dim = diag_emb_dim
        for _ in range(num_gcn_layers):
            gcn_layers.append(GCNLayer(in_dim, gcn_hidden_dim))
            in_dim = gcn_hidden_dim
        self.gcn_layers = nn.ModuleList(gcn_layers)

        self.visit_emb_dim = gcn_hidden_dim
        self.rnn_hidden_dim = rnn_hidden_dim

        # GRU for visit sequences
        self.rnn = nn.GRU(
            input_size=self.visit_emb_dim,
            hidden_size=self.rnn_hidden_dim,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        # prediction head
        self.pred_head = nn.Linear(self.rnn_hidden_dim, num_diagnoses)

    def compute_diag_embeddings(self, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        Run GCN over diagnosis graph once per forward.
        adj_norm: [num_diagnoses, num_diagnoses]
        Returns: [num_diagnoses, gcn_hidden_dim]
        """
        x = self.diag_emb.weight  # [num_diagnoses, diag_emb_dim]
        for layer in self.gcn_layers:
            x = layer(x, adj_norm)
        return x

    def encode_visits(
        self,
        batch_visits: torch.Tensor,
        diag_emb_matrix: torch.Tensor,
    ) -> torch.Tensor:
        """
        batch_visits: [B, T, C] multi-hot (0/1) diagnosis indicators
        diag_emb_matrix: [C, D] diagnosis embeddings
        Returns: [B, T, D] visit embeddings
        """
        visit_emb = batch_visits @ diag_emb_matrix  # [B,T,D]
        code_counts = batch_visits.sum(dim=-1, keepdim=True).clamp(min=1.0)
        visit_emb = visit_emb / code_counts
        return visit_emb

    def forward(
        self,
        batch_visits: torch.Tensor,
        adj_norm: torch.Tensor,
    ):
        """
        batch_visits: [B, T, C] full visit sequence for each patient
        adj_norm: [C, C] normalized adjacency
        Returns:
            logits: [B, T-1, C] predicting visit t+1 from h_t
            seq_repr: [B, T, H] hidden state for each visit
        """
        B, T, C = batch_visits.shape
        assert C == self.num_diagnoses, "Last dim of batch_visits must equal num_diagnoses"

        # Graph encoder
        diag_emb_matrix = self.compute_diag_embeddings(adj_norm)  # [C,D]

        # Visit encoder
        visit_emb = self.encode_visits(batch_visits, diag_emb_matrix)  # [B,T,D]
        visit_emb = self.dropout(visit_emb)

        # Sequence encoder
        seq_repr, _ = self.rnn(visit_emb)  # [B,T,H]
        seq_repr = self.dropout(seq_repr)

        # Next-visit prediction
        h_t = seq_repr[:, :-1, :]  # [B,T-1,H]
        logits = self.pred_head(h_t)  # [B,T-1,C]

        return logits, seq_repr


def contrastive_loss_adjacent(
    seq_repr: torch.Tensor,
    temperature: float = 0.5,
) -> torch.Tensor:
    """
    InfoNCE-style contrastive loss using adjacent visits (t, t+1) as positives.
    seq_repr: [B, T, H]
    """
    B, T, H = seq_repr.shape
    if T < 2:
        return seq_repr.new_tensor(0.0)

    anchor = seq_repr[:, :-1, :].reshape(-1, H)  # [N,H]
    pos = seq_repr[:, 1:, :].reshape(-1, H)      # [N,H]

    anchor = F.normalize(anchor, dim=-1)
    pos = F.normalize(pos, dim=-1)

    logits = anchor @ pos.T  # [N,N]
    logits = logits / temperature

    N = anchor.size(0)
    labels = torch.arange(N, device=seq_repr.device)

    loss = F.cross_entropy(logits, labels)
    return loss
# ============================================================
# =============== BASELINE MODELS FOR EXPERIMENTS ============
# ============================================================

class GRUModel(nn.Module):
    """
    Simple GRU baseline for next-visit diagnosis prediction.
    Input: [B, T, C] multi-hot
    Output: logits [B, T-1, C]
    """

    def __init__(self, input_size, hidden_size=128, dropout=0.3):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Learn an embedding for each diagnosis code
        self.code_emb = nn.Linear(input_size, hidden_size)

        # GRU
        self.rnn = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        # Predict next visit
        self.pred_head = nn.Linear(hidden_size, input_size)

    def forward(self, batch_visits):
        # embed diagnoses: (B,T,C) -> (B,T,H)
        emb = self.code_emb(batch_visits)

        seq_repr, _ = self.rnn(emb)
        seq_repr = self.dropout(seq_repr)

        h_t = seq_repr[:, :-1, :]
        logits = self.pred_head(h_t)

        return logits


# ------------------------------------------------------------
# Minimal RETAIN-like model (reverse-time attention)
# ------------------------------------------------------------

class RetainModel(nn.Module):
    """
    Lightweight RETAIN baseline: reverse-time attention + GRU.
    NOT full official RETAIN, but enough to benchmark.
    """

    def __init__(self, input_size, hidden_size=128, dropout=0.3):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Embedding for each diagnosis code
        self.code_emb = nn.Linear(input_size, hidden_size)

        # Generate attention weights
        self.alpha_rnn = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True
        )
        self.beta_rnn = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.alpha_out = nn.Linear(hidden_size, 1)
        self.beta_out = nn.Linear(hidden_size, hidden_size)

        self.dropout = nn.Dropout(dropout)
        self.final = nn.Linear(hidden_size, input_size)

    def forward(self, batch_visits):
        # Reverse time
        x = torch.flip(batch_visits, dims=[1])  # [B,T,C]
        emb = self.code_emb(x)                  # [B,T,H]

        alpha_seq, _ = self.alpha_rnn(emb)
        beta_seq, _ = self.beta_rnn(emb)

        alpha = torch.softmax(self.alpha_out(alpha_seq).squeeze(-1), dim=-1)  # [B,T]
        beta = torch.tanh(self.beta_out(beta_seq))                            # [B,T,H]

        # Weighted sum
        context = (alpha.unsqueeze(-1) * beta).sum(dim=1)  # [B,H]

        context = self.dropout(context)

        logits = self.final(context)                       # [B,C]

        # Expand to sequence-like output to match evaluation logic
        logits = logits.unsqueeze(1).repeat(1, batch_visits.size(1) - 1, 1)
        return logits


# ------------------------------------------------------------
# GCN-GRU baseline: Graph encoder + GRU (no contrastive)
# ------------------------------------------------------------

class GCNGRUModel(nn.Module):
    """
    Baseline: GCN for diagnosis embeddings + GRU for sequence modeling.
    """

    def __init__(
        self,
        input_size,
        hidden_size=128,
        gcn_hidden_dim=64,
        diag_emb_dim=64,
        num_gcn_layers=2,
        dropout=0.3,
    ):
        super().__init__()
        self.num_diagnoses = input_size
        self.diag_emb = nn.Embedding(input_size, diag_emb_dim)

        # Build GCN layers
        gcn_layers = []
        in_dim = diag_emb_dim
        for _ in range(num_gcn_layers):
            gcn_layers.append(GCNLayer(in_dim, gcn_hidden_dim))
            in_dim = gcn_hidden_dim
        self.gcn_layers = nn.ModuleList(gcn_layers)

        # Visit encoder: GRU
        self.rnn = nn.GRU(
            input_size=gcn_hidden_dim,
            hidden_size=hidden_size,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Output head
        self.pred_head = nn.Linear(hidden_size, input_size)

    def compute_diag_embeddings(self, adj_norm):
        x = self.diag_emb.weight
        for layer in self.gcn_layers:
            x = layer(x, adj_norm)
        return x

    def forward(self, batch_visits, adj_norm):
        diag_emb_matrix = self.compute_diag_embeddings(adj_norm)

        # visits: (B,T,C), emb_matrix: (C,D) → (B,T,D)
        visit_emb = batch_visits @ diag_emb_matrix
        visit_emb = self.dropout(visit_emb)

        seq_repr, _ = self.rnn(visit_emb)
        seq_repr = self.dropout(seq_repr)

        h_t = seq_repr[:, :-1, :]

        logits = self.pred_head(h_t)
        return logits
