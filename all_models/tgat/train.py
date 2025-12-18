import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import *
from model import TGAT
from data_loader import (
    load_data,
    TemporalGraph,
    TemporalLinkDataset,
    generate_training_pairs
)
from utils import (
    setup_directories,
    count_parameters,
    evaluate_model,
    get_time_info,
    save_results
)


def train_epoch(model, dataloader, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0

    progress_bar = tqdm(dataloader, desc="Training")

    for batch in progress_bar:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

        predictions = model(batch)
        labels = batch['label'].squeeze(-1)

        loss = F.binary_cross_entropy_with_logits(predictions, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / num_batches


def main():
    # Setup
    setup_directories([CACHE_DIR, CHECKPOINT_DIR, PREDICTION_DIR, RESULTS_DIR])

    print("TGAT Training Script")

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
    train_end_days, valid_end_days = get_time_info(year)

    # Build temporal graphs
    print("\nBuilding temporal graphs...")
    train_edges = full_dynamic_graph_sparse[full_dynamic_graph_sparse[:, 2] < train_end_days]
    train_graph = TemporalGraph(train_edges, NUM_VERTICES)

    valid_edges = full_dynamic_graph_sparse[full_dynamic_graph_sparse[:, 2] < valid_end_days]
    valid_graph = TemporalGraph(valid_edges, NUM_VERTICES)

    # Generate training data
    train_pairs, train_labels = generate_training_pairs(
        train_graph,
        valid_graph,
        train_end_days,
        valid_end_days,
        max_positive_samples=DATA_CONFIG['max_train_pairs'],
        seed=DATA_CONFIG['random_seed']
    )

    # Prepare validation data (sampled for speed)
    valid_pairs = valid_unconnected_vertex_pairs.astype(np.int64)
    valid_labels = valid_targets.astype(np.float32)

    if len(valid_pairs) > DATA_CONFIG['max_valid_samples']:
        print(f"\nSampling validation set to {DATA_CONFIG['max_valid_samples']:,} pairs...")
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

    print(f"Validation pairs: {len(valid_pairs):,}")

    # Create datasets
    train_dataset = TemporalLinkDataset(
        pairs=train_pairs,
        labels=train_labels,
        temporal_graph=train_graph,
        current_time=float(train_end_days),
        num_neighbors=DATA_CONFIG['num_neighbors']
    )

    valid_dataset = TemporalLinkDataset(
        pairs=valid_pairs,
        labels=valid_labels,
        temporal_graph=valid_graph,
        current_time=float(valid_end_days),
        num_neighbors=DATA_CONFIG['num_neighbors']
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # Initialize model
    print("Initializing TGAT Model")

    model = TGAT(
        num_nodes=NUM_VERTICES,
        embedding_dim=MODEL_CONFIG['embedding_dim'],
        time_dim=MODEL_CONFIG['time_dim'],
        num_layers=MODEL_CONFIG['num_layers'],
        num_heads=MODEL_CONFIG['num_heads'],
        dropout=MODEL_CONFIG['dropout']
    ).to(DEVICE)

    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=TRAIN_CONFIG['learning_rate'],
        weight_decay=TRAIN_CONFIG['weight_decay']
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=TRAIN_CONFIG['lr_factor'],
        patience=TRAIN_CONFIG['lr_patience']
    )

    # Training loop
    print("Starting Training")

    best_valid_auc = 0
    best_epoch = 0

    for epoch in range(1, TRAIN_CONFIG['num_epochs'] + 1):
        print(f"\nEpoch {epoch}/{TRAIN_CONFIG['num_epochs']}")

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, DEVICE)
        print(f"Train Loss: {train_loss:.4f}")

        # Evaluate
        valid_auc, valid_ap, _ = evaluate_model(model, valid_loader, DEVICE)
        print(f"Valid AUC: {valid_auc:.4f}")
        print(f"Valid AP: {valid_ap:.4f}")

        # Update learning rate
        scheduler.step(valid_auc)

        # Save best model
        if valid_auc > best_valid_auc:
            best_valid_auc = valid_auc
            best_epoch = epoch

            checkpoint_path = os.path.join(
                CHECKPOINT_DIR,
                f"best_model_delta{DATASET_CONFIG['delta']}_cutoff{DATASET_CONFIG['cutoff']}.pt"
            )

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'valid_auc': valid_auc,
                'valid_ap': valid_ap,
                'config': MODEL_CONFIG
            }, checkpoint_path)

            print(f"Saved best model (AUC: {valid_auc:.4f})")

    print("Training Complete!")
    print(f"Best Validation AUC: {best_valid_auc:.4f} (Epoch {best_epoch})")

    # Save training results
    results = {
        'best_epoch': best_epoch,
        'best_valid_auc': best_valid_auc,
        'model_config': MODEL_CONFIG,
        'train_config': TRAIN_CONFIG,
        'data_config': DATA_CONFIG,
        'dataset_config': DATASET_CONFIG
    }

    results_path = os.path.join(RESULTS_DIR, 'training_results.json')
    save_results(results, results_path)


if __name__ == '__main__':
    main()
