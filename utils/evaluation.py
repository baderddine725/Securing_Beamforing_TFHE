import time
import numpy as np
from sklearn.metrics import mean_squared_error

def evaluate_plain(model, X, y):
    y_pred = model.predict(X)
    mse = mean_squared_error(y, y_pred)
    return mse

def evaluate_fhe(fhe_model, model, X, y, n_samples):
    idx = np.random.choice(len(X), n_samples)
    
    total_time = 0
    y_true_list = []
    y_fhe_list = []

    for i in idx:
        sample = X[i].reshape(1, -1)
        y_true = y[i].reshape(1, -1)  # The perfect mathematical weights

        t0 = time.time()
        # Execute the Neural Network inside FHE
        y_fhe = fhe_model.predict(sample, fhe="execute")
        t1 = time.time()

        total_time += (t1 - t0)
        
        y_true_list.append(y_true[0])
        y_fhe_list.append(y_fhe[0])

    # Calculate error between perfect weights and FHE AI weights
    fhe_mse = mean_squared_error(y_true_list, y_fhe_list)
    latency = total_time / n_samples

    return fhe_mse, latency