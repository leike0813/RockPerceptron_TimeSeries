# RockPerceptron: Transformer-based TBM Surrounding Rock Perception

![Architecture](docs/Architecture.png)

RockPerceptron is a Transformer-based time-series model for seamless surrounding rock perception during TBM tunneling. It ingests raw 1 Hz boring parameters (total thrust, cutterhead torque, cutterhead rotational speed, penetration rate) and jointly predicts rock grade, uniaxial compressive strength (UCS), and rock integrity coefficient (KV). The approach combines TS2Vec feature mapping, a learnable data-filtering mask, and a multi-task Transformer “rock perceptron”.

## Key Ideas
- **End-to-end from raw signals**: Avoids hand-crafted indices; learns from full temporal feature maps.
- **Self-supervised feature mapping**: TS2Vec encoder builds high-dimensional embeddings for each timestep.
- **Data filtering module**: Transformer/Statistical mask generator suppresses noisy or abnormal segments before perception.
- **Multi-task Transformer head**: Predicts ordinal labels (rock grade, UCS, KV) with ordered cross-entropy losses.

## Repository Layout
- `train.py`, `train_ts2vec.py`, `train_mask_generator.py`, `train_mlp.py`, `train_mlp.py`: training entrypoints for different stages.
- `inference.py`, `inference_ts2vec.py`, `evaluate_model.py`: inference/eval scripts.
- `models/`: tokenizers (TS2Vec/MLP), mask generators (Transformer/statistical), perceptron heads (Transformer/LSTM/TCN/MLP).
- `lightning_module/`: PyTorch Lightning modules wrapping tokenizers, mask generators, and perceptron.
- `modules/`: lightweight module versions of TS2Vec/mask/perceptron.
- `configs/`: YAML configs for model variants, tokenizers, mask generators, optimizers, schedulers.
- `contrasive_analysis/`: traditional ML baselines (logistic regression, random forest) and plots.

## Requirements
- Python 3.9
- PyTorch 2.7.0 w/ CUDA 12.8 (torchvision 0.18.0, torchaudio 2.7.0)
- See `requirements.txt` for full list.

Install (CUDA 12.8 wheels from PyTorch index):
```bash
python -m venv .venv && source .venv/bin/activate  # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data
- Project expects 1 Hz TBM boring parameters and labels (rock grade, UCS, KV). Dataset is not bundled. Contact zlzhou1@bjtu.edu.cn for access (per manuscript).
- Place your processed data under `data/` and adjust config paths accordingly.

## Quick Start
1) **Pretrain TS2Vec tokenizer** (optional if checkpoint available):
```bash
python train_ts2vec.py --cfg configs/ts2vec/TS2Vec_D256_H64_L10.yaml
```
2) **Train mask generator** (to learn abnormal-segment masks):
```bash
python train_mask_generator.py --cfg configs/mask_generator/Transformer_MaskGen_D256_H8_L4.yaml
```
3) **Train RockPerceptron**:
```bash
python train.py --cfg configs/Transformer_RockPerceptron_D256_L6.yaml \
  TRAIN.TOKENIZER_CKPT_PATH path/to/ts2vec.ckpt \
  MODEL.MASK_GENERATOR.CKPT_PATH path/to/maskgen.ckpt
```
4) **Evaluate / inference**:
```bash
python evaluate_model.py --cfg configs/Transformer_RockPerceptron_D256_L6.yaml --checkpoint-path path/to/rockperceptron.ckpt
python inference.py --cfg configs/Transformer_RockPerceptron_D256_L6.yaml --checkpoint-path path/to/rockperceptron.ckpt
```

## Configuration Notes
- All hyperparameters live in YAML under `configs/`. Key entries: tokenizer depth/hidden size, mask generator heads/layers, perceptron layers/heads, optimizer/scheduler, loss weights.
- Loss uses ordered cross-entropy with class values matching engineering scales (see `config.py`).
- Adjust batch size, monitor metric, checkpointing, and early stopping via `TRAIN.*` keys.
