import os
import pickle
import random
from collections import defaultdict
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def read_pickle(path):
    """Load pickle file"""
    with open(path, 'rb') as file:
        return pickle.load(file=file)


class TemporalGraph:
    """Memory-efficient temporal graph structure"""
    def __init__(self, edge_list: np.ndarray, num_nodes: int):
        self.num_nodes = num_nodes
        self.edge_list = edge_list

        print("Building temporal adjacency lists...")
        self.temporal_neighbors = defaultdict(list)

        for src, dst, timestamp in tqdm(edge_list, desc="Processing edges"):
            src, dst, timestamp = int(src), int(dst), float(timestamp)
            self.temporal_neighbors[src].append((dst, timestamp))
            self.temporal_neighbors[dst].append((src, timestamp))

        print("Sorting neighbors by timestamp...")
        for node in tqdm(self.temporal_neighbors.keys(), desc="Sorting"):
            self.temporal_neighbors[node].sort(key=lambda x: x[1], reverse=True)

        print(f"Temporal graph built with {len(self.temporal_neighbors)} nodes")

    def get_temporal_neighbors(self, node: int, before_time: float, k: int = 20) -> Tuple[List[int], List[float]]:
        if node not in self.temporal_neighbors:
            return [], []

        valid_neighbors = [
            (neighbor, timestamp)
            for neighbor, timestamp in self.temporal_neighbors[node]
            if timestamp < before_time
        ]

        valid_neighbors = valid_neighbors[:k]

        if len(valid_neighbors) == 0:
            return [], []

        neighbors, timestamps = zip(*valid_neighbors)
        return list(neighbors), list(timestamps)

    def sample_negative_edges(self, num_samples: int, existing_edges: set, seed: int = 42) -> np.ndarray:
        random.seed(seed)
        np.random.seed(seed)

        negative_pairs = []
        all_nodes = list(range(self.num_nodes))

        print(f"Sampling {num_samples:,} negative edges...")
        with tqdm(total=num_samples, desc="Negative sampling") as pbar:
            while len(negative_pairs) < num_samples:
                u, v = random.sample(all_nodes, k=2)
                if (u, v) not in existing_edges and (v, u) not in existing_edges:
                    negative_pairs.append([u, v])
                    pbar.update(1)

        return np.array(negative_pairs, dtype=np.int64)


class TemporalLinkDataset(Dataset):
    """Dataset for temporal link prediction"""
    def __init__(
        self,
        pairs: np.ndarray,
        labels: np.ndarray,
        temporal_graph: TemporalGraph,
        current_time: float,
        num_neighbors: int = 20
    ):
        self.pairs = pairs
        self.labels = labels
        self.temporal_graph = temporal_graph
        self.current_time = current_time
        self.num_neighbors = num_neighbors

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, dst = self.pairs[idx]
        label = self.labels[idx]

        src_neighbors, src_timestamps = self.temporal_graph.get_temporal_neighbors(
            int(src), self.current_time, self.num_neighbors
        )
        dst_neighbors, dst_timestamps = self.temporal_graph.get_temporal_neighbors(
            int(dst), self.current_time, self.num_neighbors
        )

        # Pad if needed
        src_neighbors = src_neighbors + [src] * (self.num_neighbors - len(src_neighbors))
        src_timestamps = src_timestamps + [0.0] * (self.num_neighbors - len(src_timestamps))
        dst_neighbors = dst_neighbors + [dst] * (self.num_neighbors - len(dst_neighbors))
        dst_timestamps = dst_timestamps + [0.0] * (self.num_neighbors - len(dst_timestamps))

        # Compute time deltas
        src_time_deltas = [self.current_time - t for t in src_timestamps]
        dst_time_deltas = [self.current_time - t for t in dst_timestamps]

        return {
            'src': src,
            'dst': dst,
            'src_neighbors': torch.LongTensor(src_neighbors[:self.num_neighbors]),
            'dst_neighbors': torch.LongTensor(dst_neighbors[:self.num_neighbors]),
            'src_time_deltas': torch.FloatTensor(src_time_deltas[:self.num_neighbors]),
            'dst_time_deltas': torch.FloatTensor(dst_time_deltas[:self.num_neighbors]),
            'label': torch.FloatTensor([label])
        }


def load_data(delta, cutoff, minedge, data_dir='./data'):
    """Load dataset from pickle file"""
    data_file = f'{data_dir}/SemanticGraph_delta_{delta}_cutoff_{cutoff}_minedge_{minedge}.pkl'

    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Data file not found: {data_file}")

    print(f"Loading dataset: delta={delta}, cutoff={cutoff}, minedge={minedge}")
    (
        full_dynamic_graph_sparse,
        valid_unconnected_vertex_pairs,
        valid_targets,
        year,
        delta,
        cutoff,
        minedge
    ) = read_pickle(data_file)

    print(f"Dataset loaded: year={year}, edges={len(full_dynamic_graph_sparse):,}")

    return (
        full_dynamic_graph_sparse,
        valid_unconnected_vertex_pairs,
        valid_targets,
        year
    )


def generate_training_pairs(
    train_graph: TemporalGraph,
    valid_graph: TemporalGraph,
    train_end_days: int,
    valid_end_days: int,
    max_positive_samples: int = 50000,
    seed: int = 42
):
    """Generate positive and negative training pairs"""
    print("\nGenerating training pairs...")

    # Build edge sets
    train_edge_set = set()
    for src, dst, _ in train_graph.edge_list:
        train_edge_set.add((int(src), int(dst)))
        train_edge_set.add((int(dst), int(src)))

    valid_edge_set = set()
    for src, dst, timestamp in valid_graph.edge_list:
        if timestamp >= train_end_days:
            valid_edge_set.add((int(src), int(dst)))
            valid_edge_set.add((int(dst), int(src)))

    # Find new edges
    new_edges = [edge for edge in valid_edge_set if edge not in train_edge_set]
    print(f"Total new edges: {len(new_edges):,}")

    # Sample if needed
    if len(new_edges) > max_positive_samples:
        print(f"Sampling {max_positive_samples:,} positive examples...")
        random.seed(seed)
        positive_pairs = random.sample(new_edges, max_positive_samples)
    else:
        positive_pairs = new_edges

    positive_pairs = np.array(positive_pairs, dtype=np.int64)

    # Generate negative samples
    negative_pairs = train_graph.sample_negative_edges(
        num_samples=len(positive_pairs),
        existing_edges=train_edge_set,
        seed=seed
    )

    # Combine and shuffle
    train_pairs = np.vstack([positive_pairs, negative_pairs])
    train_labels = np.array([1] * len(positive_pairs) + [0] * len(negative_pairs), dtype=np.float32)

    indices = np.random.permutation(len(train_pairs))
    train_pairs = train_pairs[indices]
    train_labels = train_labels[indices]

    print(f"Training pairs generated: {len(train_pairs):,} total")
    print(f"  Positive: {len(positive_pairs):,}, Negative: {len(negative_pairs):,}")

    return train_pairs, train_labels
