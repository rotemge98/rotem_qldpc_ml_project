import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from generator import HGPCodeWrapper
from simulator import QLDPCSimulator

# --- CONFIGURATION ---
CONFIG = {
    "num_codes_to_generate": 500,   
    "physical_error_rate": 0.02,    
    "seed_size_range": (30, 80),    
    "simulation_max_trials": 2000,  
    "simulation_min_fails": 20,     
    "output_file": "/Users/rotem.gefen/Documents/uni studies/מחשוב קוונטי/qldpc_final_project/data/qldpc_dataset_HGP02try.csv",
    "save_interval": 10  # <--- SAFETY: Save every 10 codes
}

def main():
    print(f"--- Starting Experiment ---")
    
    # 1. ROBUST PATH SETUP (Fixes the "Read-only" error)
    # This finds the folder where this script lives and saves the CSV there.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, CONFIG['output_file'])
    print(f"Saving data to safe path: {output_path}")
    
    sim = QLDPCSimulator(
        error_rate=CONFIG['physical_error_rate'],
        max_iter=CONFIG['simulation_max_trials'],
        min_fails=CONFIG['simulation_min_fails']
    )

    data_registry = []

    for i in tqdm(range(CONFIG['num_codes_to_generate'])):
        try:
            # A. Generate Code
            n = np.random.randint(CONFIG['seed_size_range'][0], CONFIG['seed_size_range'][1])
            m = int(n * 0.8)
            
            code = HGPCodeWrapper(seed_n=n, seed_m=m)
            
            # B. Run Simulation
            result = sim.run(code)
            
            if result is None:
                continue 
            
            # C. Register Data
            full_record = {**code.features, **result}
            data_registry.append(full_record)

            # D. INCREMENTAL SAVE (The Safety Net)
            if (i + 1) % CONFIG['save_interval'] == 0:
                df = pd.DataFrame(data_registry)
                df.to_csv(output_path, index=False)

        except Exception as e:
            print(f"\nCRITICAL ERROR on code {i}: {e}")
            continue

    # Final Save
    if len(data_registry) > 0:
        df = pd.DataFrame(data_registry)
        df.to_csv(output_path, index=False)
        print(f"\nSUCCESS! Saved {len(df)} codes to {output_path}")
        print(df[["n_qubits", "k_logical", "logical_error_rate"]].head())
    else:
        print("\nFAILURE: No codes were successfully simulated.")

if __name__ == "__main__":
    main()