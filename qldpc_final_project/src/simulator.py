import numpy as np
from ldpc import BpOsdDecoder

class QLDPCSimulator:
    def __init__(self, error_rate, max_iter=1000, min_fails=10):
        self.p = error_rate
        self.max_iter = max_iter
        self.min_fails = min_fails

    def run(self, code_wrapper):
        qcode = code_wrapper.qcode
        
        if qcode.K == 0: return None

        # --- SETUP DECODER (Robuster Version) ---
        # We decode X-errors (bit flips) using Z-checks (hz)
        try:
            decoder = BpOsdDecoder(
                qcode.hz, # Use Z-matrix to detect X-errors
                error_rate=self.p,
                bp_method="ms", # Min-sum
                osd_method="osd0",
                max_iter=50
            )
        except Exception as e:
            print(f"Decoder Setup Failed: {e}")
            return None

        fails = 0
        trials = 0

        while fails < self.min_fails and trials < self.max_iter:
            trials += 1
            
            # 1. Generate X-Error (Bit Flip)
            # 1 at index i means an X error on qubit i
            error = np.random.choice([0, 1], size=qcode.N, p=[1 - self.p, self.p])
            
            # 2. Get Syndrome (Z-checks detect X-errors)
            # Syndrome s = Hz * e
            syndrome = qcode.hz @ error % 2
            
            # 3. Decode
            correction = decoder.decode(syndrome)
            
            # 4. Check Logical Failure
            # Residual error = Original + Correction
            residual = (correction + error) % 2
            
            # LOGIC CHECK:
            # Logical X operators anti-commute with Logical Z operators.
            # If our residual X-error anti-commutes with the code's Logical Z,
            # it means we have performed a Logical X operation (Failure).
            if np.any((qcode.lz @ residual) % 2):
                fails += 1
        
        return {
            "logical_error_rate": fails / trials if trials > 0 else 0,
            "sim_trials": trials,
            "sim_fails": fails
        }

