# Secure Beamforming with TFHE (Fully Homomorphic Encryption)

## Overview

This project implements **secure beamforming** for wireless communications using **TFHE (Fully Homomorphic Encryption)**. It demonstrates how neural networks can perform inference on encrypted data without decryption, enabling privacy-preserving machine learning for wireless channel estimation and beamforming.

The system trains a neural network on wireless channel data from the DeepMIMO dataset to generate optimal beamforming weights (Zero-Forcing weights) and compiles it to run directly on encrypted data using TFHE.

## Key Features

- **Privacy-Preserving ML**: Neural network inference on encrypted wireless data
- **DeepMIMO Integration**: Uses realistic wireless channel scenarios
- **TFHE Compilation**: Converts trained models to execute on encrypted inputs
- **Performance Evaluation**: Compares plain vs. encrypted network accuracy and latency
- **Hybrid Feature Processing**: Supports multiple channel feature representations

## Project Structure

```
.
├── main.py                      # Main pipeline orchestration
├── config.py                    # Configuration parameters
├── download_deepmimo.py         # DeepMIMO dataset downloader
├── data/
│   └── deepmimo_loader.py       # DeepMIMO data loading and preprocessing
├── models/
│   └── model_fhe.py             # Neural network training and FHE compilation
├── utils/
│   └── evaluation.py            # Evaluation metrics for plain and FHE models
├── deepmimo_scenarios/          # DeepMIMO scenario data (not included in repo)
├── results/
│   └── results.csv              # Model evaluation results
└── tfhe/                        # TFHE library (virtual environment)
```

## Requirements

- Python 3.8+
- Dependencies:
  - numpy
  - scipy
  - scikit-learn
  - pandas
  - matplotlib
  - concrete-ml (for TFHE compilation)
  - tensorflow/keras (for neural network)

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/baderddine725/Securing_Beamforing_TFHE.git
   cd Securing_Beamforing_TFHE
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python3 -m venv tfhe
   source tfhe/bin/activate  # On Windows: tfhe\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install numpy scipy scikit-learn pandas matplotlib concrete-ml tensorflow
   ```

4. **Download DeepMIMO dataset** (optional, if not already present):
   ```bash
   python download_deepmimo.py
   ```

## Usage

### Run the Complete Pipeline

```bash
python main.py
```

This will:
1. Load and preprocess DeepMIMO wireless channel data
2. Generate Zero-Forcing beamforming targets
3. Train a neural network on the data
4. Compile the model to TFHE (enable encrypted inference)
5. Evaluate both plain and encrypted models
6. Save results to `results/results.csv`

### Expected Output

```
Loading DeepMIMO dataset and generating Zero-Forcing targets...
X shape (Inputs): (500, 4)
y shape (Targets): (500, 4)

Training Neural Network...
Model trained.

Compiling Neural Network to FHE (this may take a minute)...
FHE model compiled.

=== RESULTS (Lower MSE is better) ===
Plain Neural Network Error (MSE): 0.001234
FHE Encrypted Network Error (MSE): 0.001245

=== LATENCY ===
FHE latency per prediction: 2.3456 seconds

Saved to results/results.csv
```

## Configuration

Edit `config.py` to customize parameters:

```python
Nt = 4                    # Number of antennas (reduces DeepMIMO dimension)
FEATURE_TYPE = "hybrid"   # Feature representation: "magnitude", "real_imag", or "hybrid"
DATASET_SIZE = 500        # Number of training samples
TREE_DEPTH = 3            # Neural network tree depth (decision tree in FHE)
TEST_SAMPLES = 10         # Number of samples for latency measurement
```

## Dataset

This project uses the **[DeepMIMO](https://deepmimo.net/)** dataset:
- Realistic 3D channel simulations
- Multiple scenarios and configurations
- Ray-tracing based channel models
- Used for wireless ML research

The dataset is not included in the repository due to size constraints. Download instructions are in `download_deepmimo.py`.

## How It Works

### 1. **Data Preparation**
- Load wireless channel matrices from DeepMIMO
- Compute Zero-Forcing beamforming weights as targets
- Prepare input features (magnitude, phase, or hybrid)

### 2. **Model Training**
- Train a neural network on plain channel data
- Network learns to predict beamforming weights
- Standard supervised learning approach

### 3. **FHE Compilation**
- Convert trained model to TFHE-compatible format
- Compile to decision tree for encrypted execution
- Model becomes deterministic for encrypted inference

### 4. **Encrypted Inference**
- Encrypt channel matrix using TFHE
- Run neural network on encrypted data
- Decrypt results without intermediate decryption

## Performance Characteristics

- **Accuracy**: FHE model maintains similar or near-identical accuracy to plain model
- **Latency**: FHE inference is slower (typically 1-5 seconds per sample)
- **Security**: No intermediate data exposure during encrypted inference

## Results

Results are saved to `results/results.csv` with columns:
- `dataset_size`: Training set size
- `plain_mse`: Mean Squared Error of plain model
- `fhe_mse`: Mean Squared Error of FHE model
- `latency`: Average FHE inference latency (seconds)

## Applications

- Privacy-preserving wireless network optimization
- Secure beam steering in 5G/6G systems
- Encrypted machine learning for sensitive channel data
- Standards-compliant secure beamforming

## Author

**Baderddine** - [guesmibader971@gmail.com](mailto:guesmibader971@gmail.com)

## References

- [DeepMIMO: A Generic Deep Learning Dataset for Millimeter Wave and Terahertz Applications](https://deepmimo.net/)
- [Concrete ML: ML on Encrypted Data](https://github.com/zama-ai/concrete-ml)
- [Fully Homomorphic Encryption (TFHE)](https://github.com/zama-ai/tfhe-rs)

## Troubleshooting

### DeepMIMO data not found
- Run `python download_deepmimo.py` to download the dataset

### FHE compilation takes too long
- Reduce `TREE_DEPTH` in `config.py`
- Reduce `DATASET_SIZE` for faster compilation

### Import errors
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Activate the virtual environment: `source tfhe/bin/activate`

## Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

---

**Last Updated**: April 2026
