import numpy as np
from concrete.ml.sklearn import NeuralNetRegressor

def train_model(X, y):
    # We must train the FHE-compatible Neural Network directly!
    # This automatically applies Quantization Aware Training (QAT) to 
    # keep the FHE math fast and accurate.
    model = NeuralNetRegressor(
        module__n_layers=2,    # A 2-layer network
        max_epochs=300,        # Give it time to learn the Zero-Forcing math
        n_w_bits=5,            # 5-bit weights (balances FHE speed and accuracy)
        n_a_bits=5             # 5-bit activations
    )
    
    # Neural Networks prefer 32-bit floats
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    
    model.fit(X, y)
    return model

def convert_to_fhe(model, X):
    # Because we used NeuralNetRegressor, it is already an FHE model!
    # We just need to compile the cryptographic circuit.
    model.compile(X.astype(np.float32))
    return model