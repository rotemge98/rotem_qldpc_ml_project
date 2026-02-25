import pandas as pd
import numpy as np
import scipy.sparse as sp
import time
import os
from tqdm import tqdm
from bposd.css import css_code
from simulator import QLDPCSimulator

# --- PART 1: The Fixed Generator Class ---
class BBCodeWrapper:
    def __init__(self, L, weight_a=3, weight_b=3):
        self.L = L
        self.weight_a = weight_a
        self.weight_b = weight_b
        
        # 1. Generate Polynomials
        self.poly_A = self._generate_random_poly(weight_a)
        self.poly_B = self._generate_random_poly(weight_b)
        
        # 2. Build Matrices
        self.hx, self.hz = self._build_matrices()
        
        # --- SAFETY CHECK ---
        # Ensure matrices are CSR before creating the code
        if not sp.isspmatrix_csr(self.hx):
            self.hx = self.hx.tocsr()
        if not sp.isspmatrix_csr(self.hz):
            self.hz = self.hz.tocsr()
            
        # 3. Create CSS Code Object
        self.qcode = css_code(self.hx, self.hz)
        
    def _generate_random_poly(self, weight):
        powers = set()
        while len(powers) < weight:
            x_pow = np.random.randint(0, self.L)
            y_pow = np.random.randint(0, self.L)
            powers.add((x_pow, y_pow))
        return list(powers)

    def _cyclic_shift_matrix(self, shift_x, shift_y):
        data_x = np.ones(self.L); row_x = np.arange(self.L); col_x = (row_x + shift_x) % self.L
        S_x = sp.coo_matrix((data_x, (row_x, col_x)), shape=(self.L, self.L))
        
        data_y = np.ones(self.L); row_y = np.arange(self.L); col_y = (row_y + shift_y) % self.L
        S_y = sp.coo_matrix((data_y, (row_y, col_y)), shape=(self.L, self.L))
        
        return sp.kron(S_x, S_y)

    def _poly_to_matrix(self, poly):
        size = self.L * self.L
        M = sp.csc_matrix((size, size), dtype=int)
        for (px, py) in poly:
            M = M + self._cyclic_shift_matrix(px, py)
        
        M = M.tocsr() 
        M.data %= 2 
        return M

    def _build_matrices(self):
        A = self._poly_to_matrix(self.poly_A)
        B = self._poly_to_matrix(self.poly_B)
        
        hx = sp.hstack([A, B]).tocsr()
        hz = sp.hstack([B.transpose(), A.transpose()]).tocsr()
        
        return hx, hz

    def extract_features(self):
        # Feature extraction on the "Seed" matrix A
        adj_A = self._poly_to_matrix(self.poly_A).toarray().astype(float)
        
        # --- SPECTRAL METRICS (Both Radius & Gap) ---
        spectral_radius = 0.0
        spectral_gap = 0.0
        
        try:
            eigenvalues = np.abs(np.linalg.eigvals(adj_A))
            sorted_eigs = np.sort(eigenvalues)[::-1] # Sort descending
            
            if len(sorted_eigs) > 0:
                spectral_radius = sorted_eigs[0] # Largest eigenvalue
            
            if len(sorted_eigs) >= 2:
                spectral_gap = sorted_eigs[0] - sorted_eigs[1] # Difference
        except:
            pass

        # --- GEOMETRIC METRICS ---
        # 4-Cycles
        mat_sq = np.dot(adj_A, adj_A)
        mat_4 = np.dot(mat_sq, mat_sq)
        num_4cycles = np.trace(mat_4) / (self.L * self.L)

        # Density (Weight / L^2)
        density = self.weight_a / (self.L * self.L)

        return {
            "n_qubits": self.qcode.N,
            "k_logical": self.qcode.K,
            "seed_density": density,        
            "seed_4cycles": num_4cycles,    
            "seed_spectral": spectral_radius,  # The Magnitude
            "seed_spectral_gap": spectral_gap, # The Expansion (Professor's Request)
            "L_lattice": self.L             
        }

# --- PART 2: The Main Loop ---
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
    
    # 500 samples per config = 3000 codes total
    SAMPLES_PER_CONFIG = 500
    
    SIM_PARAMS = {"physical_error_rate": 0.02, "max_trials": 1000, "min_fails": 10}
    OUTPUT_FILENAME = "/Users/rotem.gefen/Documents/uni studies/מחשוב קוונטי/qldpc_final_project/data/qldpc_dataset_bb02_try3.csv"

    print(f"--- Starting Unified BB Code Experiment ---")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, OUTPUT_FILENAME)
    print(f"Saving data to: {output_path}")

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