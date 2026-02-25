import numpy as np
import networkx as nx
import scipy.sparse as sp
from bposd.hgp import hgp

class HGPCodeWrapper:
    def __init__(self, seed_n, seed_m, weight=3):
        self.seed_n = seed_n
        self.seed_m = seed_m
        self.weight = weight
        self.H_seed = self._generate_classical_seed()
        self.qcode = hgp(self.H_seed, self.H_seed)
        self.features = self._extract_features()

    def _generate_classical_seed(self):
        H = np.zeros((self.seed_m, self.seed_n), dtype=int)
        # Ensure at least weight=3 per column (Random Regular-ish)
        for i in range(self.seed_n):
            rows = np.random.choice(self.seed_m, self.weight, replace=False)
            H[rows, i] = 1
        return H

    def _extract_features(self):
        # 1. 4-Cycles
        overlap = self.H_seed @ self.H_seed.T
        np.fill_diagonal(overlap, 0)
        num_4_cycles = np.sum(overlap > 1) // 2 
        
        # 2. Density
        density = np.sum(self.H_seed) / (self.H_seed.shape[0] * self.H_seed.shape[1])
        
        # 3. Spectral Features (Fixed for Bipartite Graphs)
        spectral_radius = 0.0
        spectral_gap = 0.0
        
        try:
            # Create graph representation
            G = nx.algorithms.bipartite.from_biadjacency_matrix(sp.csr_matrix(self.H_seed))
            adj = nx.adjacency_matrix(G).astype(float)
            
            # We need k=3 because k=2 will just give us [Lambda, -Lambda]
            k_eigs = 3
            if adj.shape[0] < 4: k_eigs = adj.shape[0] - 1 # Safety for tiny graphs
                
            eigenvalues = sp.linalg.eigs(adj, k=k_eigs, which='LM', return_eigenvectors=False)
            
            # Sort by magnitude
            sorted_eigs = np.sort(np.abs(eigenvalues))[::-1] 
            
            # --- THE FIX ---
            spectral_radius = sorted_eigs[0]
            
            # Look for the first eigenvalue that is NOT essentially equal to the radius
            # We use a small epsilon because floating point math is never perfect
            for eig in sorted_eigs[1:]:
                if np.abs(spectral_radius - eig) > 1e-5:
                    spectral_gap = spectral_radius - eig
                    break
            
            # If we looped through everything and didn't find a gap (all same), gap is 0
            if spectral_gap == 0.0 and len(sorted_eigs) > 1:
                # Fallback: Just take the diff between 0 and 1 if logic failed (rare)
                pass

        except Exception as e:
            spectral_radius = 0.0
            spectral_gap = 0.0

        return {
            "n_qubits": self.qcode.N,
            "k_logical": self.qcode.K,
            "seed_density": density,
            "seed_4cycles": num_4_cycles,
            "seed_spectral": spectral_radius,
            "seed_spectral_gap": spectral_gap 
        }

