import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.interpolate import interp1d

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from physics.amplifier_chain import AmplifierChain, RodAmplifier, SlabAmplifier, Attenuator, PulseSlicer, Regen


def generate_target_pulse(shape_type, t, E_target):
    """Generates various 1ns pulse shapes with exactly E_target energy."""
    dt = t[1] - t[0]
    
    if shape_type == 'square':
        P = np.ones_like(t)
    elif shape_type == 'gaussian':
        t0 = t[-1] / 2
        sigma = (t[-1] / 4) / 2.355
        P = np.exp(-0.5 * ((t - t0) / sigma)**2)
    elif shape_type == '2-step':
        P = np.ones_like(t)
        mid = len(t) // 2
        P[mid:] = 2.0
    elif shape_type == 'incline':
        P = np.linspace(0.1, 1.0, len(t))
    elif shape_type == 'decline':
        P = np.linspace(1.0, 0.1, len(t))
    else:
        raise ValueError("Unknown shape type")
        
    # Normalize to desired energy
    P = P * (E_target / (np.sum(P) * dt))
    return P


class LaserPulseDataset(Dataset):
    """
    Generates synthetic target pulses, propagates them backward to find the 
    required AWG seed, and standardizes everything to 8192 bins.
    """
    def __init__(self, num_samples=1000, seq_len=8192):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.shapes = ['square', 'gaussian', '2-step', 'incline', 'decline']
        
        # Build the physical laser chain
        self.chain = AmplifierChain([
            Regen(passes=40, G0_single=1.5, E_sat_fluence=5.0, beam_area=0.01),
            PulseSlicer(regen_target_energy=8e-3),
            Attenuator(transmission=2.5e-3), # ~20uJ from 8mJ
            RodAmplifier(G0=3.0, E_sat_fluence=5.0, beam_area=1.0),
            SlabAmplifier(G0=2.0, E_sat_fluence=5.0, beam_area=5.0)
        ])

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 1. Randomize parameters
        shape_type = np.random.choice(self.shapes)
        target_energy = np.random.uniform(1.0, 10.0) # 1J to 10J
        pulse_duration = np.random.uniform(0.5e-9, 5.0e-9) # 0.5ns to 5ns
        
        # 2. Setup initial target temporal grid
        # We need enough resolution for the fast transients
        N_pts = 2000 
        t_target = np.linspace(0, pulse_duration, N_pts)
        
        # 3. Generate target macro pulse
        P_target = generate_target_pulse(shape_type, t_target, target_energy)
        
        # 4. Backward propagate to find the required AWG seed
        # Slabs -> Rods -> Attenuator -> PulseSlicer -> Regen
        t_seed, P_seed = self.chain.backward_propagate(t_target, P_target)
        
        # 5. Standardize onto 8192-bin normalized grid
        t_norm = np.linspace(t_seed[0], t_seed[-1], self.seq_len)
        
        # Interpolate Target (padding with zeros where the PulseSlicer added time)
        # Slicer adds time strictly *after* the main pulse in target timeframe, 
        # or *before* in reverse. We map target to the same global timeframe.
        # Actually, it's easier to just interpolate both to the new T grid
        interp_seed = interp1d(t_seed, P_seed, bounds_error=False, fill_value=0.0)
        seed_8192 = interp_seed(t_norm)
        
        interp_target = interp1d(t_target, P_target, bounds_error=False, fill_value=0.0)
        target_8192 = interp_target(t_norm)
        
        # Normalize shapes for neural network
        max_target = np.max(target_8192) if np.max(target_8192) > 0 else 1.0
        max_seed = np.max(seed_8192) if np.max(seed_8192) > 0 else 1.0
        
        target_norm = target_8192 / max_target
        seed_norm = seed_8192 / max_seed
        
        # Total time span
        total_dt = t_seed[-1] - t_seed[0]
        
        # Convert to PyTorch tensors
        # Network expects [Channels, Length]
        x = torch.tensor(target_norm, dtype=torch.float32).unsqueeze(0)
        y = torch.tensor(seed_norm, dtype=torch.float32).unsqueeze(0)
        E = torch.tensor([target_energy], dtype=torch.float32)
        dt = torch.tensor([total_dt], dtype=torch.float32)
        
        return x, E, dt, y

# Example usage/test
if __name__ == "__main__":
    ds = LaserPulseDataset(num_samples=10)
    x, E, dt, y = ds[0]
    print("X shape:", x.shape)
    print("Y shape:", y.shape)
    print("Energy:", E.item(), "J")
    print("Duration:", dt.item(), "s")
