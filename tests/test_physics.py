import numpy as np
import pytest
import sys
import os

# Add parent directory to path to import physics
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from physics.amplifier_chain import RodAmplifier, Attenuator, PulseSlicer

def create_gaussian_pulse(t, t0, fwhm, E_total):
    """Creates a Gaussian temporal profile."""
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    I_t = np.exp(-0.5 * ((t - t0) / sigma)**2)
    dt = t[1] - t[0]
    I_t = I_t * (E_total / (np.sum(I_t) * dt))
    return I_t

def test_forward_backward_symmetry():
    # 1. Setup temporal grid
    t = np.linspace(0, 5e-9, 1000)
    
    # 2. Setup standard Rod Amplifier
    amp = RodAmplifier(G0=3.0, E_sat_fluence=5.0, beam_area=1.0)
    
    # 3. Create a target output pulse (e.g., 2mJ Gaussian)
    target_P_out = create_gaussian_pulse(t, t0=2.5e-9, fwhm=1e-9, E_total=2e-3)
    
    # 4. Propagate backward to find the required seed
    t_seed, P_seed = amp.backward_propagate(t, target_P_out)
    
    # 5. Propagate that seed forward again
    t_out, recovered_P_out = amp.forward_propagate(t_seed, P_seed)
    
    # 6. Verify they match identically
    np.testing.assert_allclose(recovered_P_out, target_P_out, rtol=1e-2, atol=1e-8,
                               err_msg="Forward propagation did not recover the original target pulse!")

def test_pulse_slicer_backward():
    t = np.linspace(0, 1e-9, 200) # 1ns pulse
    target_P_out = create_gaussian_pulse(t, t0=0.5e-9, fwhm=0.3e-9, E_total=1e-3) # 1mJ
    
    slicer = PulseSlicer(regen_target_energy=8e-3) # target 8mJ
    
    t_new, P_new = slicer.backward_propagate(t, target_P_out)
    
    # Check that new energy is exactly 8mJ
    dt_new = t_new[1] - t_new[0]
    E_total = np.sum(P_new) * dt_new
    
    np.testing.assert_allclose(E_total, 8e-3, rtol=1e-3,
                               err_msg=f"Total energy is {E_total*1e3}mJ, expected 8mJ")
    
    # Check that t_new is longer than t
    assert len(t_new) > len(t), "Time array should have been extended with gap and post-pulse"

if __name__ == '__main__':
    pytest.main(["-v", __file__])
