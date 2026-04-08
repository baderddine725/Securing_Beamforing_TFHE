import deepmimo as dm
import numpy as np
from config import Nt

def load_deepmimo():
    scenario_name = 'O1_28'
    try:
        dataset = dm.load(scenario_name)
    except Exception:
        print(f"Downloading {scenario_name}...")
        dm.download(scenario_name)
        dataset = dm.load(scenario_name)

    params = dm.ChannelParameters()
    params.bs_antenna.shape = [Nt, 1] 
    params.ue_antenna.shape = [1, 1]
    params.freq_domain = True
    params.ofdm.subcarriers = 1
    
    dataset.compute_channels(params)
    return dataset

def generate_dataset(dataset, feature_type, n_samples):
    X, y = [], []
    channels = dataset.channel
    limit = min(n_samples, channels.shape[0])

    for i in range(limit):
        # Extract flat complex array for UE i, Rx ant 0, all Tx ants, Subcarrier 0
        H = channels[i, 0, :, 0]  

        if feature_type == "magnitude":
            features = np.abs(H)
        elif feature_type == "real_imag":
            features = np.concatenate([H.real, H.imag])
        elif feature_type == "hybrid":
            features = np.concatenate([np.abs(H), H.real, H.imag])
        else:
            raise ValueError("Unknown feature type")

        features = np.round(features * 10).astype(np.float32)
        label = np.argmax(np.abs(H))

        X.append(features)
        y.append(label)

    return np.array(X), np.array(y)