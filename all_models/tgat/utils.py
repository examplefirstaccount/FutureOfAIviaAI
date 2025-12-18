import json
import os
import datetime

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm


def setup_directories(dirs):
    """Create necessary directories"""
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)


def save_results(results, filepath):
    """Save results to JSON file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {filepath}")


def count_parameters(model):
    """Count model parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def evaluate_model(model, dataloader, device):
    """Evaluate model and return metrics"""
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

            predictions = model(batch)
            predictions = torch.sigmoid(predictions)

            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(batch['label'].cpu().numpy())

    predictions = np.concatenate(all_predictions)
    labels = np.concatenate(all_labels).squeeze()

    auc = roc_auc_score(labels, predictions)
    ap = average_precision_score(labels, predictions)

    return auc, ap, predictions


def get_time_info(year):
    """Get training and validation time cutoffs"""
    start_date = datetime.date(year=1990, month=1, day=1)
    train_end_date = datetime.date(year=year - 1, month=12, day=31)
    valid_end_date = datetime.date(year=year, month=12, day=31)

    train_end_days = (train_end_date - start_date).days
    valid_end_days = (valid_end_date - start_date).days

    return train_end_days, valid_end_days
