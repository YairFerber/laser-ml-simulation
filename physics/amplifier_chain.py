import numpy as np
from numba import njit

# =============================================================================
# NUMBA ACCELERATED FRANTZ-NODVIK KERNELS
# =============================================================================

@njit(cache=True, fastmath=True)
def fn_forward_kernel(I_in, dt, G0, E_sat):
    """
    Frantz-Nodvik forward propagation (space).
    Processes time steps forward to compute output intensity.
    
    Args:
        I_in: Array of input intensities [W/cm^2] or Power [W] (if E_sat is Saturation Energy)
        dt: Time step [s]
        G0: Small signal gain
        E_sat: Saturation fluence [J/cm^2] or Saturation Energy [J]
        
    Returns:
        I_out: Output intensity array
        G_end: Final gain after depletion
    """
    N = len(I_in)
    I_out = np.zeros(N)
    G = G0
    
    for i in range(N):
        Fin_i = I_in[i] * dt
        # F_out = E_sat * ln(1 + G * (exp(Fin / Esat) - 1))
        # Protect against overflow using math properties if needed, but 
        # fastmath usually handles standard ranges well.
        exp_term = np.exp(Fin_i / E_sat) - 1.0
        Fout_i = E_sat * np.log(1.0 + G * exp_term)
        
        I_out[i] = Fout_i / dt
        
        # Gain depletion: G_next = G * exp((Fin - Fout) / Esat)
        G = G * np.exp((Fin_i - Fout_i) / E_sat)
        
    return I_out, G

@njit(cache=True, fastmath=True)
def fn_backward_kernel(I_out, dt, G0, E_sat):
    """
    Frantz-Nodvik backward propagation (space).
    We know the desired output pulse shape, and we calculate the required input seed.
    Processed forward in time because gain depletes from the front of the pulse.
    
    Args:
        I_out: Array of output intensities [W/cm^2] or Power [W]
        dt: Time step [s]
        G0: Small signal gain (initial, at t=0)
        E_sat: Saturation fluence [J/cm^2] or Saturation Energy [J]
        
    Returns:
        I_in: Computed input intensity array
        G_end: Final gain after depletion
    """
    N = len(I_out)
    I_in = np.zeros(N)
    G = G0
    
    for i in range(N):
        Fout_i = I_out[i] * dt
        # Fin = E_sat * ln(1 + (exp(Fout / Esat) - 1) / G)
        exp_term = np.exp(Fout_i / E_sat) - 1.0
        Fin_i = E_sat * np.log(1.0 + exp_term / G)
        
        I_in[i] = Fin_i / dt
        
        # Gain depletion (same physics: energy extracted reduces gain)
        G = G * np.exp((Fin_i - Fout_i) / E_sat)
        
    return I_in, G

# =============================================================================
# OBJECT-ORIENTED SIMULATION PIPELINE
# =============================================================================

class Amplifier:
    """Base class for all elements in the laser chain."""
    def forward_propagate(self, t, P_in):
        raise NotImplementedError
        
    def backward_propagate(self, t, P_out):
        raise NotImplementedError


class RodAmplifier(Amplifier):
    """Single-pass flashlamp-pumped rod amplifier."""
    def __init__(self, G0, E_sat_fluence, beam_area):
        self.G0 = G0
        self.E_sat_fluence = E_sat_fluence  # J/cm^2
        self.beam_area = beam_area          # cm^2
        self.E_sat = self.E_sat_fluence * self.beam_area

    def forward_propagate(self, t, P_in):
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        P_out, self.final_gain = fn_forward_kernel(P_in, dt, self.G0, self.E_sat)
        return t, P_out
        
    def backward_propagate(self, t, P_out):
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        P_in, self.final_gain = fn_backward_kernel(P_out, dt, self.G0, self.E_sat)
        return t, P_in


class SlabAmplifier(Amplifier):
    """Single-pass flashlamp-pumped slab amplifier."""
    def __init__(self, G0, E_sat_fluence, beam_area):
        self.G0 = G0
        self.E_sat_fluence = E_sat_fluence  # J/cm^2
        self.beam_area = beam_area          # cm^2
        self.E_sat = self.E_sat_fluence * self.beam_area

    def forward_propagate(self, t, P_in):
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        P_out, self.final_gain = fn_forward_kernel(P_in, dt, self.G0, self.E_sat)
        return t, P_out
        
    def backward_propagate(self, t, P_out):
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        P_in, self.final_gain = fn_backward_kernel(P_out, dt, self.G0, self.E_sat)
        return t, P_in


class Attenuator(Amplifier):
    """Half-Wave Plate + Polarizer (linear attenuation)."""
    def __init__(self, transmission):
        self.transmission = transmission

    def forward_propagate(self, t, P_in):
        return t, P_in * self.transmission
        
    def backward_propagate(self, t, P_out):
        return t, P_out / self.transmission


class PulseSlicer(Amplifier):
    """
    Pockels Cell slicer.
    Backward: gates out signal > 10ns, appends post-pulse if target is small.
    """
    def __init__(self, regen_target_energy=8e-3):
        self.regen_target_energy = regen_target_energy  # ~8mJ

    def forward_propagate(self, t, P_in):
        # Simply gate out everything after the main pulse + 10ns window
        # For simplicity, assuming the 'main pulse' is at the start of the array
        t_max = np.max(t)
        mask = t <= 10e-9  # 10ns gate
        return t[mask], P_in[mask]

    def backward_propagate(self, t, P_out):
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        E_main = np.sum(P_out) * dt
        
        if E_main < self.regen_target_energy:  # < 8mJ
            if E_main > self.regen_target_energy:
                raise ValueError(f"Main pulse energy ({E_main*1e3:.2f} mJ) exceeds {self.regen_target_energy*1e3:.2f} mJ Regen limit.")
            
            E_post = self.regen_target_energy - E_main
            
            # Construct a 10ns gap (zeros)
            t_gap = np.arange(dt, 10e-9 + dt, dt)
            P_gap = np.zeros_like(t_gap)
            
            # Construct a 1ns post-pulse (square for simplicity, area = E_post)
            t_post = np.arange(dt, 1e-9 + dt, dt)
            P_post = np.ones_like(t_post) * (E_post / 1e-9)
            
            # Append to original time array
            t_gap_shifted = t_gap + t[-1]
            t_post_shifted = t_post + t_gap_shifted[-1]
            
            t_new = np.concatenate([t, t_gap_shifted, t_post_shifted])
            P_new = np.concatenate([P_out, P_gap, P_post])
            
            return t_new, P_new
        else:
            return t, P_out


class Regen(Amplifier):
    """
    Regenerative Amplifier.
    Approximated as a lumped multipass amplifier targeting a total output energy.
    """
    def __init__(self, passes=40, G0_single=1.5, E_sat_fluence=5.0, beam_area=0.01):
        self.passes = passes
        self.G0_single = G0_single
        self.E_sat = E_sat_fluence * beam_area
        
    def forward_propagate(self, t, P_in):
        # Apply sequential passes
        P_curr = P_in.copy()
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        for _ in range(self.passes):
            P_curr, _ = fn_forward_kernel(P_curr, dt, self.G0_single, self.E_sat)
        return t, P_curr
        
    def backward_propagate(self, t, P_out):
        # Reverse sequential passes
        P_curr = P_out.copy()
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        for _ in range(self.passes):
            P_curr, _ = fn_backward_kernel(P_curr, dt, self.G0_single, self.E_sat)
        return t, P_curr


class AmplifierChain:
    """Manages sequential propagation through multiple amplifiers."""
    def __init__(self, elements):
        self.elements = elements
        
    def forward_propagate(self, t, P_in):
        curr_t = t
        curr_P = P_in
        for el in self.elements:
            curr_t, curr_P = el.forward_propagate(curr_t, curr_P)
        return curr_t, curr_P
        
    def backward_propagate(self, t, P_target):
        curr_t = t
        curr_P = P_target
        # Process from target back to seed (reverse list order)
        for el in reversed(self.elements):
            curr_t, curr_P = el.backward_propagate(curr_t, curr_P)
        return curr_t, curr_P
