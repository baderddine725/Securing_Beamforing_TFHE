# Secure Beamforming and Beam Selection with TFHE

This repository implements a two-experiment proof of concept for privacy-preserving 5G/6G beamforming using TFHE.

## Experiments

### 1. `synthetic_mrt`
A direct TFHE baseline using `concrete.fhe`.

```text
Synthetic Rayleigh channel H
    -> quantization
    -> plaintext MRT
    -> direct TFHE MRT circuit: (h_real, h_imag) -> (h_real, -h_imag)
    -> comparison and metrics
```

### 2. `deepmimo_tree`
A realistic beam-selection extension using DeepMIMO channels, a DFT codebook, a Random Forest classifier, and Concrete ML.

```text
DeepMIMO scenario or fallback mmWave channel
    -> CSI / beam-gain features
    -> DFT codebook
    -> best beam labels
    -> Random Forest classifier
    -> Concrete ML simulation / FHE execution when available
    -> accuracy and spectral efficiency evaluation
```

## Install

Base install:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements-base.txt
```

FHE install:

```bash
pip install -r requirements-fhe.txt
```

DeepMIMO install:

```bash
pip install -r requirements-deepmimo.txt
```

Concrete and DeepMIMO are recommended on Linux/WSL, not native Windows.

## Run

Synthetic MRT:

```bash
python run.py --experiment synthetic_mrt --mode full
```

DeepMIMO/tree with fallback channel:

```bash
python run.py --experiment deepmimo_tree --mode full --skip-fhe
```

Both experiments:

```bash
python run.py --experiment all --mode full
```

Skip real FHE:

```bash
python run.py --experiment all --mode full --skip-fhe
```

## Real DeepMIMO mode

By default, `deepmimo_tree` uses a robust DeepMIMO-like fallback channel so the project runs even without the DeepMIMO package.

To use real DeepMIMO automatically, install DeepMIMO and edit `configs/deepmimo_tree.yaml`:

```yaml
deepmimo:
  scenario: O1_28
  use_real_deepmimo: true
  auto_download: true
  fallback_if_unavailable: false
```

Then run:

```bash
python run.py --experiment deepmimo_tree --mode full --skip-fhe
```

The loader will call `deepmimo.download(scenario)` when needed, load the scenario, compute channels, extract a project-format channel matrix:

```text
H.shape = (n_users, n_antennas)
H.dtype = complex
```

and cache it under `data/deepmimo/raw/`.

If you already extracted DeepMIMO channels yourself, provide:

```yaml
deepmimo:
  raw_h_path: data/deepmimo/raw/H_O1_28.npy
```

The expected format is a complex NumPy array with shape `(n_users, n_antennas)`.

## Output

Results are saved in:

```text
results/synthetic_mrt/
results/deepmimo_tree/
results/summary/
```

## Notes

- The MRT experiment uses direct `concrete.fhe`.
- The DeepMIMO/tree experiment uses Concrete ML if installed.
- If Concrete or Concrete ML is unavailable, the code can run with `--skip-fhe` and records the fallback mode in metadata.
- If real DeepMIMO extraction fails and `fallback_if_unavailable: true`, the project falls back to a sparse mmWave-like channel and records the failure reason in `data/deepmimo/metadata/dataset_metadata.json`.
