import numpy as np
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from physics.amplifier_chain import RodAmplifier
from tests.test_physics import create_gaussian_pulse

t = np.linspace(0, 5e-9, 1000)
target_P_out = create_gaussian_pulse(t, t0=2.5e-9, fwhm=1e-9, E_total=2e-3)

amp = RodAmplifier(G0=3.0, E_sat_fluence=5.0, beam_area=1.0)
t_seed, P_seed = amp.backward_propagate(t, target_P_out)
t_out, recovered_P_out = amp.forward_propagate(t_seed, P_seed)

print("Peak target:", np.max(target_P_out))
print("Peak recovered:", np.max(recovered_P_out))
print("Max abs diff:", np.max(np.abs(target_P_out - recovered_P_out)))
print("Index of max abs diff:", np.argmax(np.abs(target_P_out - recovered_P_out)))
