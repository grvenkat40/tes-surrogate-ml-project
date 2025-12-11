import numpy as np
import pandas as pd
import sys
import os
import time
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from simulation.tes_simulator import TES_Simulator # Adjust import path as needed

def generate_random_params():
    return {
        # Operating Conditions (Inputs)
        "inlet_temperature": np.random.uniform(55, 85),     # deg C
        "mass_flow_rate": np.random.uniform(0.01, 0.05),    # kg/s
        "initial_pcm_temperature": np.random.uniform(20, 30), # deg C
        
        # Design Parameters (Inputs)
        "tank_height": np.random.uniform(0.3, 0.8),         # meters
        "tank_diameter": np.random.uniform(0.1, 0.3),       # meters
        
        # PCM Properties (Constants usually, but good to vary slightly for robustness)
        "pcm_density": 800,
        "pcm_specific_heat_cp": 2000,
        "pcm_thermal_conductivity_k": 0.2,
        "pcm_latent_heat": 180000,
        "pcm_melting_temperature": 45,
        "melt_range": 3.0,
        
        # Sim Settings
        "simulation_time": 5000, # seconds
        "nx": 30, # Number of spatial nodes
        "dt": 0.5 # Initial guess, simulator will reduce it automatically
    }

def main():
    NUM_SAMPLES = 500  # Start small, increase to 2000+ later
    data_records = []
    
    print(f"Starting generation of {NUM_SAMPLES} samples...")
    start_time = time.time()

    for i in range(NUM_SAMPLES):
        params = generate_random_params()
        
        sim = TES_Simulator(params)
        res = sim.run()
        
        if not res["failed"]:
            # Feature Vector (Inputs)
            record = params.copy()
            
            # Target Variables (Outputs)
            # 1. Scalar Output: Charging Time
            record["target_charging_time"] = res["charging_time"]
            
            # 2. Scalar Output: Final Stored Energy
            record["target_final_energy"] = res["stored_energy"][-1]
            
            # 3. Time-Series Output: We can save this as a separate file 
            # or flatten it if it's small. For now, let's keep scalar targets 
            # plus a 'profile_mean' to keep the CSV clean.
            record["target_avg_final_temp"] = np.mean(res["temperature_profile"][-1])

            data_records.append(record)
        else:
            print(f"Sample {i} failed: {res.get('error')}")

        if i % 50 == 0:
            print(f"Generated {i}/{NUM_SAMPLES}...")

    # Save to CSV
    curr_file_Path = os.path.abspath(__file__)
    project_path = os.path.dirname(os.path.dirname(curr_file_Path))
    data_dir = os.path.join(project_path, "data")
    output_path = os.path.join(data_dir, "tes_datasett.csv")

    df = pd.DataFrame(data_records)    
    df.to_csv(output_path, index=False)
    print(f"✅ Dataset saved to {output_path}")
    print(f"Total time: {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    main()