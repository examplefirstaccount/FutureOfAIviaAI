import torch

# Data configuration
NUM_VERTICES = 64719
DATA_DIR = './data'
CACHE_DIR = './cache'
CHECKPOINT_DIR = './checkpoints'
PREDICTION_DIR = './predictions'
RESULTS_DIR = './results'

# Model hyperparameters
MODEL_CONFIG = {
    'embedding_dim': 64,
    'time_dim': 50,
    'num_layers': 2,
    'num_heads': 2,
    'dropout': 0.3
}

# Training hyperparameters
TRAIN_CONFIG = {
    'batch_size': 512,
    'num_epochs': 15,
    'learning_rate': 1e-4,
    'weight_decay': 1e-3,
    'lr_patience': 3,
    'lr_factor': 0.5
}

# Data sampling configuration
DATA_CONFIG = {
    'max_train_pairs': 200_000,      # Number of positive training samples
    'max_valid_samples': 400_000,    # For quick validation during training
    'num_neighbors': 20,             # Temporal neighbors to sample
    'random_seed': 42
}

# Dataset parameters
DATASET_CONFIG = {
    'delta': 1,
    'cutoff': 0,
    'minedge': 1
}

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Modes
MODE = {
    'train': False,              # Set to False to skip training
    'use_pretrained': True,      # Set to True to load pretrained model
    'eval_full': False,          # Set to True for full 10M validation (slow!)
    'save_predictions': True
}
