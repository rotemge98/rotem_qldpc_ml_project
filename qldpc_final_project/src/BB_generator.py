import numpy as np
import scipy.sparse as sp
from bposd.css import css_code

class BBCodeWrapper:
    def __init__(self, L, weight_a=3, weight_b=3):
        """
        Bivariate Bicycle (BB) Code Generator.
        """
        self.L = L
        self.weight_a = weight_a
        self.weight_b = weight_b
        
        # 1. Generate Polynomials
        self.poly_A = self._generate_random_poly(weight_a)
        self.poly_B = self._generate_random_poly(weight_b)
        
        # 2. Build Matrices
        self.hx, self.hz = self._build_matrices()
        
        # --- CRITICAL SAFETY FIX ---
        # We explicitly force the matrices to CSR format HERE, 
        # before the bposd library ever touches them.
        # This prevents the 'coo_matrix not subscriptable' error.
        self.hx = self.hx.tocsr()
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
        
        # Fix for modulo error: convert to CSR and operate on data
        M = M.tocsr()
        M.data %= 2 
        return M

    def _build_matrices(self):
        A = self._poly_to_matrix(self.poly_A)
        B = self._poly_to_matrix(self.poly_B)
        
        # hstack returns COO by default. We return it as is, 
        # relying on the __init__ safety fix to convert it.
        hx = sp.hstack([A, B])
        hz = sp.hstack([B.transpose(), A.transpose()])
        
        return hx, hz

    def extract_features(self):
        # Calculate features on the "Seed" matrix A
        adj_A = self._poly_to_matrix(self.poly_A).toarray().astype(float)
        
        # Spectral Gap (Small Set Expansion Proxy)
        spectral_gap = 0.0
        try:
            eigenvalues = np.abs(np.linalg.eigvals(adj_A))
            sorted_eigs = np.sort(eigenvalues)[::-1]
            if len(sorted_eigs) >= 2:
                spectral_gap = sorted_eigs[0] - sorted_eigs[1]
        except:
            pass

        # 4-Cycles
        mat_sq = np.dot(adj_A, adj_A)
        mat_4 = np.dot(mat_sq, mat_sq)
        num_4cycles = np.trace(mat_4) / (self.L * self.L)

        return {
            "n_qubits": self.qcode.N,
            "k_logical": self.qcode.K,
            "seed_spectral_gap": spectral_gap,
            "seed_4cycles": num_4cycles,
            "weight_a": self.weight_a,
            "L_lattice": self.L
        }

# --- Factory Function ---
def generate_bb_code(L, w):
    return BBCodeWrapper(L, weight_a=w, weight_b=w)