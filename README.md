[![Documentation](https://readthedocs.org/projects/ic-wd-mpnn/badge/?version=latest)](https://ic-wd-mpnn.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.txt)

# IC-wD-MPNN: Interface Conditioned Message Passing for Polymer Property Prediction

IC-wD-MPNN is a motif-aware extension of the weighted directed message-passing neural network (wD-MPNN) for polymer property prediction. It builds on the polymer graph representation introduced by Aldeghi and Coley and adds explicit chemical motif information to the message-passing process.

The model keeps an atom-level graph and adds a motif representation layer that captures recurring chemical substructures. Motif information is injected at polymerization interfaces during message passing, giving the network additional chemical context when learning polymer representations.

![IC-wD-MPNN workflow](docs/source/_static/images/IC-wD-MPNN_workflow.png)

## Contents

- [Model overview](#model-overview)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Polymer input format](#polymer-input-format)
- [Usage](#usage)
- [Repository structure](#repository-structure)
- [Documentation](#documentation)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [License](#license)

## Model overview

The main components of IC-wD-MPNN are:

- **Polymer-aware graph representation:** represents polymer inputs as atom-level graphs with fragment and transition weighting information.
- **Motif assignment and pooling:** assigns each atom to one motif from a fixed vocabulary of 112 ring scaffolds (Murcko scaffolds, matched largest first), then SMARTS-defined functional groups (esters, amides, ethers, nitriles, sulfones, etc.) and halogens, with remaining atoms grouped into backbone fragments. Learned atom representations are pooled per motif.
- **Interface enrichment:** conditions the representations of polymerization-interface atoms on the pooled motif information.
- **Motif-aware message passing:** enriched interface representations initialise a second message-passing stage, so motif context propagates through the atomic graph before property prediction.

Motifs are auxiliary representations, not nodes in a separate hierarchical graph. All computation stays on the original atom-level graph.

## Installation

The repository provides a Conda environment targeting Python 3.10:

```bash
git clone https://github.com/varunajith/IC-wD-MPNN.git
cd IC-wD-MPNN
conda env create -f environment.yml
conda activate ic-wd-mpnn
```

The environment is a baseline CPU-compatible setup. For GPU training, install a PyTorch build that matches your CUDA driver (see [pytorch.org](https://pytorch.org/get-started/locally/)).

## Quick start

All scripts are run from the repository root.

```bash
# 1. Train on a CSV of polymer strings and target values
python train.py \
    --data_path data/train.csv \
    --dataset_type regression \
    --smiles_columns poly_chemprop_input \
    --target_columns "EA vs SHE (eV)" \
    --polymer \
    --save_dir checkpoints/ea

# 2. Predict on new polymers with the trained model
python predict.py \
    --test_path data/test.csv \
    --smiles_columns poly_chemprop_input \
    --checkpoint_dir checkpoints/ea \
    --preds_path predictions/ea_preds.csv
```

## Polymer input format

IC-wD-MPNN uses the polymer string representation from the original wD-MPNN. Each entry encodes the monomers, their relative abundances, and the possible polymerization connections with their transition weights:

```
[*:1]c1cc(F)c([*:2])cc1F.[*:3]c1c(O)cc(O)c([*:4])c1O|0.5|0.5|<1-3:0.5:0.5<1-4:0.5:0.5<2-3:0.5:0.5<2-4:0.5:0.5
└──────────── monomer A ──────────┘ └────── monomer B ───────┘ └ fractions ┘ └──────── connection rules ────────┘
```

- **Monomers** are SMILES separated by `.`; attachment points are written as numbered wildcards (`[*:1]`, `[*:2]`, …).
- **Fractions** (`|0.5|0.5|`) give the stoichiometric weight of each monomer, in order.
- **Connection rules** (`<i-j:w_ij:w_ji`) state that attachment point `i` can bond to `j`, with the given edge weights in each direction.

A training CSV has a header row, one column of polymer strings and one or more target columns, for example:

```csv
poly_chemprop_input,EA vs SHE (eV),IP vs SHE (eV)
[*:1]c1cc(F)c([*:2])cc1F.[*:3]c1c(O)cc(O)c([*:4])c1O|0.5|0.5|<1-3:0.5:0.5<1-4:0.5:0.5<2-3:0.5:0.5<2-4:0.5:0.5,-3.406,1.808
```

For a full description of the syntax, including how to encode alternating, random and block copolymers, see the [wD-MPNN repository](https://github.com/coleygroup/polymer-chemprop) and the paper by Aldeghi and Coley.

## Usage

### Training

```bash
python train.py \
    --data_path /path/to/train.csv \
    --dataset_type regression \
    --target_columns "target_column" \
    --polymer \
    --save_dir /path/to/checkpoints
```

The `--polymer` flag enables polymer-aware featurisation and is required for polymer strings. To supply your own validation and test sets instead of a random split, add `--separate_val_path` and `--separate_test_path`.

### Cross-validation splits

To reproduce fixed cross-validation folds from a precomputed k-fold pickle file:

```bash
python prepare-cv-splits.py -f /path/to/dataset.csv -k /path/to/kfolds.pkl
```

This writes `input_train_{k}.csv`, `input_val_{k}.csv` and `input_test_{k}.csv` for each fold `k` into the current directory. Each fold can then be trained with `--data_path input_train_{k}.csv --separate_val_path input_val_{k}.csv --separate_test_path input_test_{k}.csv`.

### Prediction

```bash
python predict.py \
    --test_path /path/to/test.csv \
    --checkpoint_path /path/to/model.pt \
    --preds_path /path/to/predictions.csv
```

Use `--checkpoint_dir` instead of `--checkpoint_path` to ensemble all models found in a directory.

### Fingerprint extraction

Extract learned polymer representations for downstream analysis:

```bash
python fingerprint.py \
    --test_path /path/to/data.csv \
    --checkpoint_path /path/to/model.pt \
    --preds_path /path/to/fingerprints.csv \
    --fingerprint_type MPN
```

Supported fingerprint types are `MPN` (encoder output) and `last_FFN` (last hidden layer of the feed-forward network).

### Hyperparameter optimization

Run a Hyperopt-based search over model hyperparameters:

```bash
python hyperparameter_optimization.py \
    --data_path /path/to/train.csv \
    --dataset_type regression \
    --polymer \
    --num_iters 20 \
    --config_save_path /path/to/best_config.json
```

The saved configuration can be passed to training with `--config_path`.

### Interpretation

`interpret.py` identifies substructures responsible for a prediction using Monte Carlo Tree Search, inherited from Chemprop:

```bash
python interpret.py --data_path /path/to/data.csv --checkpoint_dir /path/to/checkpoints
```

### All options

Every script documents its full argument list:

```bash
python train.py --help
python predict.py --help
python fingerprint.py --help
python hyperparameter_optimization.py --help
python interpret.py --help
```

## Repository structure

```
.
├── train.py                        # Train a model
├── predict.py                      # Predict with a trained model
├── fingerprint.py                  # Extract learned representations
├── hyperparameter_optimization.py  # Hyperopt search
├── interpret.py                    # MCTS-based interpretation
├── prepare-cv-splits.py            # Build CV fold CSVs from a k-fold pickle
├── environment.yml                 # Conda environment
├── chemprop/
│   ├── args.py                     # Command-line arguments
│   ├── rdkit.py                    # Polymer-aware molecule construction
│   ├── features/
│   │   ├── featurization.py        # Graph featurisation
│   │   └── motif_vocabulary.py     # Scaffold and functional-group motif vocabulary
│   ├── models/
│   │   ├── mpn.py                  # Motif-aware message-passing encoder
│   │   ├── motif_representation.py # Motif pooling and interface enrichment
│   │   └── model.py                # Full model (encoder + FFN)
│   ├── data/                       # Datasets, scaling, splitting
│   └── train/                      # Training, evaluation and prediction loops
└── docs/                           # Sphinx documentation (Read the Docs)
```

## Documentation

Full documentation is available on **[Read the Docs](https://ic-wd-mpnn.readthedocs.io/en/latest/)**. It covers installation, model architecture, motif representation, the polymer input format, training, prediction, fingerprints, hyperparameter optimization and the command-line reference. For a visual overview of the model architecture and information flow, see the [IC-wD-MPNN architecture schematic](https://ic-wd-mpnn.readthedocs.io/en/latest/architecture.html).

The sources are reStructuredText files in [`docs/source/`](docs/source/). To build locally:

```bash
pip install sphinx
cd docs
make html   # output in docs/build/html
```

## Acknowledgements

IC-wD-MPNN builds on the weighted directed message-passing neural network (wD-MPNN) implementation and polymer representation by Aldeghi and Coley, which in turn builds on [Chemprop](https://github.com/chemprop/chemprop).

## Citation

If you use IC-wD-MPNN, please cite:

```bibtex
@article{icwdmpnn,
    title={IC-wD-MPNN: Interface Conditioned Message Passing for Polymer Property Prediction},
    author={},
    journal={},
    year={},
    volume={},
    pages={},
    doi={}
}
```

Full citation details will be added on publication.

## License

This project is released under the [MIT License](LICENSE.txt).
