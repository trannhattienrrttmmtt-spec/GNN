import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv

class FocalLoss(nn.Module):
    """Class-weighted focal loss with the standard, unweighted p_t definition."""
    def __init__(self, alpha=None, gamma=1.5):
        super().__init__()
        if alpha is None:
            self.register_buffer("alpha", None)
        else:
            self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32))
        self.gamma = float(gamma)

    def forward(self, logits, targets):
        targets = targets.long()
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        focal_loss = -((1.0 - pt).clamp(min=0.0) ** self.gamma) * log_pt
        if self.alpha is not None:
            alpha_t = self.alpha.to(device=logits.device, dtype=logits.dtype)[targets]
            focal_loss = focal_loss * alpha_t
        return focal_loss.mean()

class GNNModel(nn.Module):
    """
    Kiến trúc GNN 2 tầng có Skip-Connection (theo Weber et al., 2019).
    Sử dụng L2-Normalization thay vì BatchNorm1d để triệt tiêu lệch phân phối ở tập Test.
    """
    def __init__(self, in_channels, hidden_channels=96, out_channels=2,
                 model_type='sage', dropout=0.25, heads=4):
        super().__init__()
        self.model_type = model_type.lower()
        self.dropout = dropout

        if self.model_type == 'gcn':
            self.conv1 = GCNConv(in_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, hidden_channels)
        elif self.model_type == 'sage':
            self.conv1 = SAGEConv(in_channels, hidden_channels)
            self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        elif self.model_type == 'gat':
            self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads, dropout=dropout)
            self.conv2 = GATConv(hidden_channels, hidden_channels, heads=1, concat=False, dropout=dropout)
        else:
            raise ValueError(f"Không hỗ trợ model_type: {model_type}")

        # Nhánh Skip-Connection giữ lại đặc trưng gốc của nút
        self.skip_proj = nn.Linear(in_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def get_embeddings(self, x, edge_index):
        """Trích xuất vector nhúng đồ thị đã chuẩn hóa L2."""
        h1 = F.relu(self.conv1(x, edge_index))
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h2 = self.conv2(h1, edge_index)

        # Skip-connection + L2 Normalization
        h = F.relu(h2 + self.skip_proj(x))
        h = F.normalize(h, p=2, dim=-1)
        return h

    def forward(self, x, edge_index):
        h = self.get_embeddings(x, edge_index)
        return self.classifier(h)
