# TGAT: Temporal Graph Attention Network

Implementation of Temporal Graph Attention Network (TGAT) for temporal link prediction in the FutureOfAIviaAI semantic network.

## Model Description

TGAT is a pure Graph Neural Network approach that learns temporal patterns without hand-crafted features. The model uses:

- **Temporal Attention Mechanism**: Multi-head attention over temporal neighbors
- **Time Encoding**: Learnable Fourier features for time deltas
- **Node Embeddings**: Fully learned representations (no feature engineering)

### Architecture

```
Node Embeddings (64,719 × 64)
    ↓
Time Encoder (learnable Fourier features)
    ↓
TGAT Layers (2 layers, 2 heads each)
    - Temporal Attention
    - Residual Connections
    - Layer Normalization
    ↓
Link Predictor MLP (3 layers)
    ↓
Binary Classification
```

## Results

**Dataset**: delta=1, cutoff=0, minedge=1

| Metric | Sampled Val (100K) | Full Val (10M) |
|--------|-------------------|----------------|
| **AUC** | 0.8695 | 0.8694 |
| **AP** | 0.4179 | 0.0439 |

**Model Size**: 4.2M parameters
**Training Time**: ~2 hours (15 epochs)
**Best Epoch**: 2

### Comparison with M1 Baseline

| Model | AUC | Parameters | Architecture |
|-------|-----|-----------|--------------|
| M1 (GraphSAGE + features) | 0.93 | ~8M | GraphSAGE + hand-crafted features |
| **TGAT (ours)** | **0.87** | **4.2M** | Pure temporal attention |

TGAT achieves **93.5% of M1's performance** with a simpler, more elegant architecture.

## Installation

```
pip install -r requirements.txt
```

## Usage

### Training

```
python train.py
```

Configuration can be modified in `config.py`:
- Model hyperparameters: embedding_dim, num_layers, dropout, etc.
- Training settings: batch_size, learning_rate, num_epochs
- Data sampling: max_train_pairs, num_neighbors

### Evaluation

**Quick evaluation (sampled, ~3 min):**
```
python evaluate.py
```

**Full evaluation (10M pairs, ~1-2 hours):**
```
# In config.py, set:
MODE['eval_full'] = True
```
Then run:
```
python evaluate.py
```

### Using Pretrained Model

Pretrained checkpoint is available in `checkpoints/best_model_delta1_cutoff0.pt`

To use it:
```
# In config.py, set:
MODE['train'] = False
MODE['use_pretrained'] = True
```

Then run evaluation:
```
python evaluate.py
```

## File Structure

```
tgat/
├── README.md              # This file
├── requirements.txt       # Dependencies
├── config.py              # Configuration
├── model.py               # TGAT architecture
├── data_loader.py         # Data loading & preprocessing
├── train.py               # Training script
├── evaluate.py            # Evaluation script
├── utils.py               # Helper functions
├── checkpoints/           # Trained models
│   └── best_model_delta1_cutoff0.pt
├── predictions/           # Saved predictions
│   └── tgat_predictions_sampled_delta1_cutoff0.npy
└── results/               # Evaluation results
    ├── training_results.json
    └── evaluation_results_sampled.json
```

## Implementation Challenges

1. **Overfitting**: Model peaked at epoch 2, then degraded. Addressed with (not really helped, to be fair):
   - Increased dropout (0.3)
   - Weight decay (1e-3)
   - More training data (400K samples)
   - Smaller model (4.2M params)

2. **Class Imbalance**: Validation set is 99.79% negative. Solution:
   - Train on balanced data (50/50)
   - Use AUC metric (robust to imbalance)
   - AP drops on full set (expected behavior)

3. **Scalability**: Full validation takes 1-2 hours. Solution:
   - Sampled validation for development (100K pairs)
   - Full validation only for final results

## Technical Details

- **Framework**: Pure PyTorch (no DGL/PyG dependencies)
- **Device**: CUDA-enabled GPU recommended
- **Memory**: ~2-3 GB RAM, ~500 MB VRAM
- **Training Time**: ~2 hours on Tesla T4

## Author

Implementation by Adagamov Nurmukhammet for the FutureOfAIviaAI project.

## References

1. Xu et al. "Inductive Representation Learning on Temporal Graphs" (TGAT paper, 2020)
2. FutureOfAIviaAI Repository: https://github.com/artificial-scientist-lab/FutureOfAIviaAI

## To Deploy

1. **Create the directory structure:**
```bash
cd FutureOfAIviaAI/all_models/
mkdir -p tgat/{checkpoints,predictions,results}
```

2. **Copy all files** into `tgat/` directory

3. **Copy your trained checkpoint:**
```bash
# From your Colab/Kaggle
cp best_model_delta1_cutoff0.pt tgat/checkpoints/
```

4. **Test it:**
```bash
cd tgat
python evaluate.py
```

5. **Commit and push:**
```bash
git add tgat/
git commit -m "Add TGAT model for temporal link prediction"
git push
