import numpy as np
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from physics.amplifier_chain import RodAmplifier

t = np.linspace(0, 5e-9, 10)
dt = t[1] - t[0]
P_out = np.ones_like(t) * 1e6 # 1MW

amp = RodAmplifier(G0=3.0, E_sat_fluence=5.0, beam_area=1.0)
_, P_seed = amp.backward_propagate(t, P_out)
_, P_recov = amp.forward_propagate(t, P_seed)

print("P_out:", P_out)
print("P_seed:", P_seed)
print("P_recov:", P_recov)
print("Diff:", np.abs(P_out - P_recov))
