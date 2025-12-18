import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEncoder(nn.Module):
    """Temporal encoding using learnable Fourier features"""
    def __init__(self, time_dim=100):
        super(TimeEncoder, self).__init__()
        self.time_dim = time_dim
        self.w = nn.Linear(1, time_dim)

    def forward(self, time_deltas):
        """
        Args:
            time_deltas: [batch_size, num_neighbors]
        Returns:
            time_encoding: [batch_size, num_neighbors, time_dim]
        """
        time_deltas = time_deltas.unsqueeze(-1)
        time_encoding = torch.cos(self.w(time_deltas))
        return time_encoding


class TemporalAttention(nn.Module):
    """Single-head temporal attention"""
    def __init__(self, node_dim, time_dim, out_dim, dropout=0.1):
        super(TemporalAttention, self).__init__()

        self.W_q = nn.Linear(node_dim, out_dim)
        self.W_k = nn.Linear(node_dim, out_dim)
        self.W_v = nn.Linear(node_dim, out_dim)
        self.W_t = nn.Linear(time_dim, out_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = np.sqrt(out_dim)

    def forward(self, query, neighbors, time_encoding):
        Q = self.W_q(query).unsqueeze(1)
        K = self.W_k(neighbors)
        V = self.W_v(neighbors)
        T = self.W_t(time_encoding)

        attn_input = K + T
        scores = torch.bmm(Q, attn_input.transpose(1, 2)) / self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attended = torch.bmm(attn_weights, V).squeeze(1)
        return attended


class MultiHeadTemporalAttention(nn.Module):
    """Multi-head temporal attention"""
    def __init__(self, node_dim, time_dim, out_dim, num_heads=4, dropout=0.1):
        super(MultiHeadTemporalAttention, self).__init__()

        assert out_dim % num_heads == 0, "out_dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads

        self.heads = nn.ModuleList([
            TemporalAttention(node_dim, time_dim, self.head_dim, dropout)
            for _ in range(num_heads)
        ])

        self.fc = nn.Linear(out_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, neighbors, time_encoding):
        head_outputs = [
            head(query, neighbors, time_encoding)
            for head in self.heads
        ]

        output = torch.cat(head_outputs, dim=-1)
        output = self.fc(output)
        output = self.dropout(output)

        return output


class TGAT(nn.Module):
    """
    Temporal Graph Attention Network for link prediction
    Pure GNN approach without hand-crafted features
    """
    def __init__(
        self,
        num_nodes,
        embedding_dim=128,
        time_dim=100,
        num_layers=2,
        num_heads=4,
        dropout=0.1
    ):
        super(TGAT, self).__init__()

        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers

        self.node_embedding = nn.Embedding(num_nodes, embedding_dim)
        self.time_encoder = TimeEncoder(time_dim=time_dim)

        self.tgat_layers = nn.ModuleList([
            MultiHeadTemporalAttention(
                node_dim=embedding_dim,
                time_dim=time_dim,
                out_dim=embedding_dim,
                num_heads=num_heads,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(embedding_dim)
            for _ in range(num_layers)
        ])

        self.link_predictor = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, 1)
        )

        nn.init.xavier_uniform_(self.node_embedding.weight)

    def get_node_embedding(self, node_ids, neighbor_ids, time_deltas):
        node_emb = self.node_embedding(node_ids)
        neighbor_emb = self.node_embedding(neighbor_ids)
        time_enc = self.time_encoder(time_deltas)

        h = node_emb
        for i in range(self.num_layers):
            h_agg = self.tgat_layers[i](h, neighbor_emb, time_enc)
            h = self.layer_norms[i](h + h_agg)

        return h

    def forward(self, batch):
        src_emb = self.get_node_embedding(
            batch['src'],
            batch['src_neighbors'],
            batch['src_time_deltas']
        )

        dst_emb = self.get_node_embedding(
            batch['dst'],
            batch['dst_neighbors'],
            batch['dst_time_deltas']
        )

        pair_emb = torch.cat([src_emb, dst_emb], dim=-1)
        predictions = self.link_predictor(pair_emb)

        return predictions.squeeze(-1)
