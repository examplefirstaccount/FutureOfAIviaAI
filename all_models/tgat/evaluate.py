import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import *
from model import TGAT
from data_loader import (
    load_data,
    TemporalGraph,
    TemporalLinkDataset
)
from utils import (
    evaluate_model,
    get_time_info,
    save_results
)


def main():
    print("TGAT Evaluation Script")

    # Load data
    (
        full_dynamic_graph_sparse,
        valid_unconnected_vertex_pairs,
        valid_targets,
        year
    ) = load_data(
        DATASET_CONFIG['delta'],
        DATASET_CONFIG['cutoff'],
        DATASET_CONFIG['minedge'],
        DATA_DIR
    )

    # Time splits
    _, valid_end_days = get_time_info(year)

    # Build temporal graph
    print("\nBuilding temporal graph...")
    valid_edges = full_dynamic_graph_sparse[full_dynamic_graph_sparse[:, 2] < valid_end_days]
    valid_graph = TemporalGraph(valid_edges, NUM_VERTICES)

    # Prepare validation data
    valid_pairs = valid_unconnected_vertex_pairs.astype(np.int64)
    valid_labels = valid_targets.astype(np.float32)

    eval_type = "full" if MODE['eval_full'] else "sampled"

    if not MODE['eval_full'] and len(valid_pairs) > DATA_CONFIG['max_valid_samples']:
        print(f"\nUsing sampled validation ({DATA_CONFIG['max_valid_samples']:,} pairs)")
        positive_indices = np.where(valid_labels == 1)[0]
        negative_indices = np.where(valid_labels == 0)[0]

        num_pos = len(positive_indices)
        num_neg = min(DATA_CONFIG['max_valid_samples'] - num_pos, len(negative_indices))

        np.random.seed(DATA_CONFIG['random_seed'])
        sampled_pos_idx = positive_indices
        sampled_neg_idx = np.random.choice(negative_indices, size=num_neg, replace=False)

        sampled_indices = np.concatenate([sampled_pos_idx, sampled_neg_idx])
        np.random.shuffle(sampled_indices)

        valid_pairs = valid_pairs[sampled_indices]
        valid_labels = valid_labels[sampled_indices]
    else:
        print(f"\nUsing FULL validation ({len(valid_pairs):,} pairs)")
        print("⚠️  This will take 1-2 hours...")

    # Create dataset
    valid_dataset = TemporalLinkDataset(
        pairs=valid_pairs,
        labels=valid_labels,
        temporal_graph=valid_graph,
        current_time=float(valid_end_days),
        num_neighbors=DATA_CONFIG['num_neighbors']
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # Load model
    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"best_model_delta{DATASET_CONFIG['delta']}_cutoff{DATASET_CONFIG['cutoff']}.pt"
    )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"\nLoading model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    model = TGAT(
        num_nodes=NUM_VERTICES,
        **checkpoint['config']
    ).to(DEVICE)

    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"Training AUC: {checkpoint['valid_auc']:.4f}")

    # Evaluate
    print(f"Running {eval_type.upper()} Evaluation")

    valid_auc, valid_ap, predictions = evaluate_model(model, valid_loader, DEVICE)

    print("EVALUATION RESULTS")
    print(f"Dataset: delta={DATASET_CONFIG['delta']}, cutoff={DATASET_CONFIG['cutoff']}, minedge={DATASET_CONFIG['minedge']}")
    print(f"Evaluation type: {eval_type}")
    print(f"Number of pairs: {len(valid_pairs):,}")
    print(f"AUC: {valid_auc:.4f}")
    print(f"AP: {valid_ap:.4f}")

    # Save predictions
    if MODE['save_predictions']:
        pred_filename = f"tgat_predictions_{eval_type}_delta{DATASET_CONFIG['delta']}_cutoff{DATASET_CONFIG['cutoff']}.npy"
        pred_path = os.path.join(PREDICTION_DIR, pred_filename)
        np.save(pred_path, predictions)
        print(f"\nPredictions saved to {pred_path}")

    # Save results
    results = {
        'eval_type': eval_type,
        'num_pairs': len(valid_pairs),
        'auc': float(valid_auc),
        'ap': float(valid_ap),
        'dataset_config': DATASET_CONFIG,
        'model_epoch': checkpoint['epoch']
    }

    results_filename = f"evaluation_results_{eval_type}.json"
    results_path = os.path.join(RESULTS_DIR, results_filename)
    save_results(results, results_path)


if __name__ == '__main__':
    main()
