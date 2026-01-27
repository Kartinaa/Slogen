# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**SLOGEN** (Structure-based Lead Optimization model unifying fragment Generation and screENing) — a GNN-VAE hybrid for structure-based molecular fragment growing/elaboration. Given a protein pocket and parent fragment, the model predicts latent vectors that decode into novel SMILES molecules.

## Environment Setup

```bash
conda env create -f environment.yaml
conda activate slogen
```

Key dependencies: PyTorch 1.10.1, PyTorch Geometric 2.0.4, RDKit, BioPython, LMDB (all CUDA 11.3).

## Common Commands

```bash
# Training
python train.py --config ./configs/train.yml --device cuda --logdir ./logs

# End-to-end inference (sample latent + decode to SMILES)
python sample_and_decode.py \
  --pocket_path protein_6A.pdb \
  --ligand_path fragment.sdf \
  --checkpoint ckpt/train_1000_2025_06_29__20_16_35/2340000.pt \
  --num_smiles 50

# Individual steps (alternative to sample_and_decode.py)
python sample_latent.py --pocket_path ... --ligand_path ... --checkpoint ...
python decode_smiles.py --latent_mu .../sampled_latent_mu.npy --latent_var .../sampled_latent_var.npy

# Screening by latent similarity
python screen_by_latent_similarity.py ...

# Preprocessing
python preprocessing/extract_protein_near_ligand.py --protein protein.pdb --ligand ligand.sdf --output protein_6A.pdb
python preprocessing/extract_fragment_with_dummy.py --ligand_sdf ligand.sdf --smiles 'OC1=CC=C(...)C=C1' --out_sdf output.sdf
```

No test suite or linter is configured in this project.

## Architecture

### Pipeline Flow

```
Protein PDB + Fragment SDF
  → FeaturizeProteinAtom + FeaturizeLigandAtom + AtomComposer (utils/transforms.py)
  → GNNPredictor (models/GnnPredictor.py)
      → AtomEmbedding (models/embedding.py)
      → CFTransformerEncoderVN encoder (models/encoders/cftfm.py) — 6 equivariant message-passing layers
      → MuPredictor_VN + VarPredictor_VN (models/frontier.py) — predict 512-dim latent μ and σ
  → SMILESDecoder (decode_smiles.py) using TransformerVAE/ submodule
      → Reparameterization: z = μ + σ * ε * temperature
      → Decode z → SMILES strings
  → Post-processing: neutralize_smiles(), fix_radicals()
```

### Training

The GNN encoder is trained to match latent vectors from a pre-trained TransformerVAE. The loss is KL divergence between the GNN-predicted (μ, σ) and the TransformerVAE-encoded ground truth latents. The dataset (`utils/datasets/pl.py`) uses LMDB for storage and computes ground-truth latents on-the-fly by encoding fragment SMILES through TransformerVAE.

### Key Model Components

- **`models/GnnPredictor.py`** — Main model. Embeds protein/ligand atoms separately, runs through encoder, predicts latent distribution.
- **`models/encoders/cftfm.py`** — CF-Transformer with vector neurons. Uses attention-based message passing on k-NN graphs (k=32, cutoff=10Å). Equivariant to 3D rotations.
- **`models/frontier.py`** — Output heads using GVPerceptronVN layers (from `models/invariant.py`) to produce scalar latent vectors from geometric features.
- **`models/common.py`** — `embed_compose()` merges protein+ligand embeddings; `GaussianSmearing` for RBF distance encoding.
- **`TransformerVAE/`** — External submodule providing the SMILES VAE decoder and ground-truth encoder.

### Config System

YAML configs in `configs/` are loaded via `utils/misc.py:load_config()` into EasyDict objects. Key config: `configs/train.yml` (model architecture, optimizer, dataset paths, training hyperparameters).

### Data Format

- **Input protein:** PDB file of pocket residues within 6Å of ligand (use `preprocessing/extract_protein_near_ligand.py`)
- **Input ligand:** SDF file of parent fragment with a dummy atom (`*`) marking the connection/growth point (use `preprocessing/extract_fragment_with_dummy.py`)
- **Training data:** LMDB database at path specified in config, with train/val split defined in a `.pt` file
- **Outputs:** Timestamped directories containing `.npy` latent vectors and `.smi` SMILES files
