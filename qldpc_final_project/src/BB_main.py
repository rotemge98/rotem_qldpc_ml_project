import pandas as pd
import numpy as np
import time
import os
from tqdm import tqdm
from simulator import QLDPCSimulator

# Import the class from your new file
from BB_generator import BBCodeWrapper

def main():
    # Configuration
    # Improved Config with Primes and Odd numbers
    CONFIG = [
        # Small sizes (mixed parity)
        {'L': 6, 'w': 3},   # Even (Base)
        {'L': 7, 'w': 3},   # Prime (High potential)
        {'L': 8, 'w': 3},
        {'L': 9, 'w': 3},   # Odd composite
        
        # Medium sizes (Prime heavy)
        {'L': 10, 'w': 3},
        {'L': 11, 'w': 3},  # Prime (High potential)
        {'L': 12, 'w': 3},
        {'L': 13, 'w': 3},  # Prime (High potential)
        
        # Heavier weights (Optional, for variety)
        {'L': 8, 'w': 4},
        {'L': 10, 'w': 4}, 
    ]
    
    
    SAMPLES_PER_CONFIG = 500
    
    SIM_PARAMS = {"physical_error_rate": 0.02, "max_trials": 1000, "min_fails": 10}
    OUTPUT_FILENAME = "/Users/rotem.gefen/Documents/uni studies/מחשוב קוונטי/qldpc_final_project/data/qldpc_dataset_bb02_try2.csv"

    print(f"--- Starting Unified BB Code Experiment ---")
    
    # Use the absolute path provided in OUTPUT_FILENAME
    output_path = OUTPUT_FILENAME
    print(f"Saving data to: {output_path}")

    # Create the folder if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    sim = QLDPCSimulator(
        error_rate=SIM_PARAMS['physical_error_rate'],
        max_iter=SIM_PARAMS['max_trials'],
        min_fails=SIM_PARAMS['min_fails']
    )

    data_registry = []
    total_codes = len(CONFIG) * SAMPLES_PER_CONFIG
    pbar = tqdm(total=total_codes)

    for conf in CONFIG:
        L = conf['L']
        w = conf['w']
        
        for i in range(SAMPLES_PER_CONFIG):
            try:
                # 1. Generate
                bb_wrapper = BBCodeWrapper(L, weight_a=w, weight_b=w)
                
                if bb_wrapper.qcode.K == 0:
                    pbar.update(1)
                    continue

                # 2. Simulate
                result = sim.run(bb_wrapper)
                
                if result is None:
                    pbar.update(1)
                    continue
                
                # 3. Save
                full_record = {**bb_wrapper.extract_features(), **result}
                data_registry.append(full_record)

                if len(data_registry) % 10 == 0:
                    df = pd.DataFrame(data_registry)
                    df.to_csv(output_path, index=False)
                    
            except Exception as e:
                # print(f"\nERROR at L={L} w={w}: {e}")
                pass
            
            pbar.update(1)

    pbar.close()

    if len(data_registry) > 0:
        df = pd.DataFrame(data_registry)
        df.to_csv(output_path, index=False)
        print(f"\nSUCCESS! Saved {len(df)} codes.")
    else:
        print("\nFAILURE: No codes were successful.")

if __name__ == "__main__":
    main()