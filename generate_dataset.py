import numpy as np
import pandas as pd
from simulation.tes_simulator import TES_Simulator
import random

def random_parameters():
    """Generate one random parameter set."""

    params = {
        "inlet_temperature": random.uniform(40, 80),
        "mass_flow_rate": random.uniform(0.005, 0.02),
        "initial_pcm_temperature": random.uniform(20, 35),
        "pcm_density": random.uniform(700, 1200),
        "pcm_specific_heat_cp": random.uniform(1500, 3000),  # ← FIXED NAME
        "pcm_thermal_conductivity_k": random.uniform(0.1, 0.5),
        "pcm_latent_heat": random.uniform(80000, 200000),
        "pcm_melting_temperature": random.uniform(40, 50),
        "tank_height": random.uniform(0.15, 0.30),
        "tank_diameter": random.uniform(0.05, 0.20),
        "fin_length": random.uniform(0.005, 0.02),
        "number_of_fins": random.randint(2, 8),
        "simulation_time": 2000,
        "dt": 1.0
    }
    return params

def generate_dataset(n_samples = 100):
    results = []
    for _ in range(n_samples):
        params = random_parameters()
        sim = TES_Simulator(params)
        out = sim.run()

        sample = {
            "inputs" : params,
            "temperature_curve" : out["temperature_curve"],
            "melt_fraction_curve" : out["melt_fraction_curve"],
            "stored_energy_curve" : out["stored_energy_curve"]
        }

        results.append(sample)

    return results

if __name__ == "__main__":
    data = generate_dataset(50)
    import pickle
    with open("D:/OneDrive/Venkat.My_projects/tes-surrogate-ml-project/data/dataset_v1_small.pkl", 'wb') as f:
        pickle.dump(data, f)

    print("Saved dataset_v1_small.pkl")