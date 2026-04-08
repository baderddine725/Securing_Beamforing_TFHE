import pandas as pd
import matplotlib.pyplot as plt
import os

from config import *
from data.deepmimo_loader import load_deepmimo, generate_dataset
from models.model_fhe import train_model, convert_to_fhe
from utils.evaluation import evaluate_plain, evaluate_fhe

# 1. Load Data
print("Loading DeepMIMO dataset and generating Zero-Forcing targets...")
dataset = load_deepmimo()
X, y = generate_dataset(dataset, DATASET_SIZE)
print("X shape (Inputs):", X.shape)
print("y shape (Targets):", y.shape)

# 2. Train Plain Neural Network
print("Training Neural Network...")
model = train_model(X, y)
print("Model trained.")

# 3. Convert to FHE
print("Compiling Neural Network to FHE (this may take a minute)...")
fhe_model = convert_to_fhe(model, X)
print("FHE model compiled.")

# 4. Evaluate
plain_mse = evaluate_plain(model, X, y)
print("Testing FHE Evaluation latency...")
fhe_mse, fhe_latency = evaluate_fhe(fhe_model, model, X, y, TEST_SAMPLES)

# 5. Results
print("\n=== RESULTS (Lower MSE is better) ===")
print(f"Plain Neural Network Error (MSE): {plain_mse:.6f}")
print(f"FHE Encrypted Network Error (MSE): {fhe_mse:.6f}")

print("\n=== LATENCY ===")
print(f"FHE latency per prediction: {fhe_latency:.4f} seconds")

# 6. Save Results
os.makedirs("results", exist_ok=True) # Automatically creates the folder if missing!
df = pd.DataFrame([{
    "dataset_size": DATASET_SIZE,
    "plain_mse": plain_mse,
    "fhe_mse": fhe_mse,
    "latency": fhe_latency
}])
df.to_csv("results/results.csv", index=False)
print("Saved to results/results.csv")

# 7. Plot Error Comparison
plt.figure()
plt.bar(["Plain NN", "Encrypted FHE NN"], [plain_mse, fhe_mse], color=['blue', 'orange'])
plt.title("Zero-Forcing Weight Prediction Error (MSE)")
plt.ylabel("Mean Squared Error (Lower is Better)")
plt.savefig("results/mse_comparison.png")
plt.show()