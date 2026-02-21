# Import NumPy, the core mathematical library used for handling arrays (the temporal grid and intensity values). Algorithmic: provides fast vectorized operations.
import numpy as np
# Import njit from Numba. Algorithmic: njit (No-Python Just-In-Time) compiles python functions into machine code at runtime, drastically speeding up the execution of our 'for' loops (from C++ to Python speed).
from numba import njit

# =============================================================================
# NUMBA ACCELERATED FRANTZ-NODVIK KERNELS
# =============================================================================

# Decorate the function with njit. cache=True saves the compiled code to disk so it loads faster next time. fastmath=True relaxes strict IEEE 754 float rules globally for speed (e.g. assumes no NaNs).
@njit(cache=True, fastmath=True)
def fn_forward_kernel(I_in, dt, G0, E_sat):
    """
    Frantz-Nodvik forward propagation (space).
    Processes time steps forward to compute output intensity.
    """
    # Algorithmic: Get the length of the input intensity array to determine how many time slices we need to process.
    N = len(I_in)
    # Algorithmic: Pre-allocate an array of zeros of the same length to hold our calculated output intensities. This is faster than appending to a list.
    I_out = np.zeros(N)
    # Physics/Algorithmic: Initialize the current gain 'G' to the starting small-signal gain 'G0' before any light has extracted energy.
    G = G0
    
    # Algorithmic: Loop sequentially through time. This must be a sequential loop (not vectorized) because the gain 'G' depends on the depletion caused by the *previous* time steps.
    for i in range(N):
        # Physics: Calculate the input fluence (Energy per unit area) for this specific time slice 'dt'. Fluence = Intensity [W/cm^2] * time [s] = [J/cm^2]. Algorithmic: Scale the intensity value at index i.
        Fin_i = I_in[i] * dt
        
        # Physics: The Frantz-Nodvik output fluence equation is F_out = E_sat * ln(1 + G * (exp(Fin / Esat) - 1)). 
        # Algorithmic: Break the math into steps to ensure stability. Calculate the exponential term first.
        exp_term = np.exp(Fin_i / E_sat) - 1.0
        # Algorithmic/Physics: Calculate the final output fluence for this time slice using the standard F-N equation.
        Fout_i = E_sat * np.log(1.0 + G * exp_term)
        
        # Physics: Convert the output fluence [J/cm^2] back to Intensity [W/cm^2] by dividing by the time step 'dt'. Algorithmic: Store this value in the pre-allocated output array.
        I_out[i] = Fout_i / dt
        
        # Physics: Gain depletion equation. The gain exponentially decreases based on the net energy extracted from the medium during this slice (Fin - Fout). This acts as the starting gain for slice i+1.
        G = G * np.exp((Fin_i - Fout_i) / E_sat)
        
    # Algorithmic: Return the computed output array and the final depleted gain state.
    return I_out, G

# Decorate with njit for JIT compilation, ensuring maximum performance for the reverse integration.
@njit(cache=True, fastmath=True)
def fn_backward_kernel(I_out, dt, G0, E_sat):
    """
    Frantz-Nodvik backward propagation (space).
    We know the desired output pulse shape, and we calculate the required input seed.
    Processed forward in time because gain depletes from the front of the pulse.
    """
    # Algorithmic: Get the length of the target output intensity array.
    N = len(I_out)
    # Algorithmic: Pre-allocate the input seed array of zeros.
    I_in = np.zeros(N)
    # Physics: Initialize the current gain 'G' to the starting small-signal gain 'G0'. Even though we are mathematically travelling backward in "space" (from output to input), we still iterate forward in *time* (from t=0 to t=end) because the leading edge of the pulse always extract energy first, depleting the gain for the trailing edge.
    G = G0
    
    # Algorithmic: Iterate forward sequentially through time slices.
    for i in range(N):
        # Physics: Calculate the target output fluence for this time slice. [W/cm^2] * [s] = [J/cm^2].
        Fout_i = I_out[i] * dt
        
        # Physics: Inverse Frantz-Nodvik equation. We algebraically solve the forward equation for Fin.
        # Fin = E_sat * ln(1 + (exp(Fout / Esat) - 1) / G). 
        # Algorithmic: Calculate the exponential term of the output fluence.
        exp_term = np.exp(Fout_i / E_sat) - 1.0
        # Algorithmic/Physics: Calculate the required input fluence to achieve the desired output fluence, given the current gain state 'G'.
        Fin_i = E_sat * np.log(1.0 + exp_term / G)
        
        # Physics/Algorithmic: Convert required input fluence back to intensity (Power) and store in array.
        I_in[i] = Fin_i / dt
        
        # Physics: Calculate how much the gain medium *would* be depleted by this required input and output. This exact same physics applies because the medium still lost (Fin_i - Fout_i) energy.
        G = G * np.exp((Fin_i - Fout_i) / E_sat)
        
    # Algorithmic: Return the computed required seed array and final depleted gain.
    return I_in, G

# =============================================================================
# OBJECT-ORIENTED SIMULATION PIPELINE
# =============================================================================

# Algorithmic: Define a base Python class. All physical components will inherit from this to ensure a common interface.
class Amplifier:
    """Base class for all elements in the laser chain."""
    # Algorithmic: Define the forward interface.
    def forward_propagate(self, t, P_in):
        # Algorithmic: Raise an error if a subclass forgets to implement this method.
        raise NotImplementedError
        
    # Algorithmic: Define the backward interface.
    def backward_propagate(self, t, P_out):
        # Algorithmic: Raise an error if a subclass forgets to implement this method.
        raise NotImplementedError

# Algorithmic: RodAmplifier inherits from the base Amplifier interface.
class RodAmplifier(Amplifier):
    """Single-pass flashlamp-pumped rod amplifier."""
    # Algorithmic: The constructor initializes the physical constants for this specific amplifier.
    def __init__(self, G0, E_sat_fluence, beam_area):
        # Physics: Store the small signal gain.
        self.G0 = G0
        # Physics: Store the intrinsic saturation fluence of the laser material (e.g. Nd:glass is ~5 J/cm^2).
        self.E_sat_fluence = E_sat_fluence  # J/cm^2
        # Physics: Store the physical area of the laser beam passing through the rod.
        self.beam_area = beam_area          # cm^2
        # Physics: Calculate the Saturation Energy [J] = Saturation Fluence [J/cm^2] * Area [cm^2]. We work in raw Power/Energy instead of Intensity/Fluence to easily cascade amplifiers with changing beam sizes.
        self.E_sat = self.E_sat_fluence * self.beam_area

    # Algorithmic: Implements forward propagation.
    def forward_propagate(self, t, P_in):
        # Algorithmic: Calculate the uniform time step 'dt' assuming an evenly spaced time array 't'. Fallback to 1ps if length is 1 (prevents index error).
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        # Algorithmic: Call the fast Numba C-kernel with the raw power and energy limit. Physics: Simulates the pulse passing through the rod.
        P_out, self.final_gain = fn_forward_kernel(P_in, dt, self.G0, self.E_sat)
        # Algorithmic: Returns the unmodified time array and multiplied power.
        return t, P_out
        
    # Algorithmic: Implements backward propagation to find the seed.
    def backward_propagate(self, t, P_out):
        # Algorithmic: Extract time step dt.
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        # Physics/Algorithmic: Call the exact inverse Numba kernel.
        P_in, self.final_gain = fn_backward_kernel(P_out, dt, self.G0, self.E_sat)
        # Algorithmic: Return the time array and the required seed power prior to this rod.
        return t, P_in

# Algorithmic: SlabAmplifier essentially duplicates RodAmplifier conceptually but allows differentiation in the chain.
class SlabAmplifier(Amplifier):
    """Single-pass flashlamp-pumped slab amplifier."""
    # Algorithmic: Constructor takes standard gain, material sat fluence, and beam area.
    def __init__(self, G0, E_sat_fluence, beam_area):
        # Physics: Store gain.
        self.G0 = G0
        # Physics: Store material property [J/cm^2].
        self.E_sat_fluence = E_sat_fluence  # J/cm^2
        # Physics: Store beam area (likely much larger for a slab than a rod) [cm^2].
        self.beam_area = beam_area          # cm^2
        # Physics: Calculate absolute saturation energy to abstract out Intensity.
        self.E_sat = self.E_sat_fluence * self.beam_area

    # Algorithmic/Physics: Slabs follow the exact same Frantz-Nodvik integral as rods in this temporal 1D limit.
    def forward_propagate(self, t, P_in):
        # Calculate time-step size.
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        # Pass to accelerated C-function.
        P_out, self.final_gain = fn_forward_kernel(P_in, dt, self.G0, self.E_sat)
        # Return time and amplified power array.
        return t, P_out
        
    # Algorithmic/Physics: Inverse F-N for slabs.
    def backward_propagate(self, t, P_out):
        # Calculate time-step size.
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        # Find required input using accelerated C-function.
        P_in, self.final_gain = fn_backward_kernel(P_out, dt, self.G0, self.E_sat)
        # Return time and requested seed.
        return t, P_in

# Algorithmic: Attenuator models completely passive loss elements.
class Attenuator(Amplifier):
    """Half-Wave Plate + Polarizer (linear attenuation)."""
    # Algorithmic: Constructor accepts a passive transmission factor [0.0 to 1.0].
    def __init__(self, transmission):
        # Physics: Store transmission factor (e.g. 0.5 means 50% loss).
        self.transmission = transmission

    # Algorithmic: Forward propagation scales the whole array.
    def forward_propagate(self, t, P_in):
        # Physics: Simply multiply the power by the transmission. No temporal distortion occurs in passive linear attenuation.
        return t, P_in * self.transmission
        
    # Algorithmic: Backward propagation inverses the attenuation perfectly.
    def backward_propagate(self, t, P_out):
        # Physics: To get P_out after losing energy, the input must have been P_out / transmission.
        return t, P_out / self.transmission

# Algorithmic: PulseSlicer models an electro-optic Pockels cell gating the beam.
class PulseSlicer(Amplifier):
    """
    Pockels Cell slicer.
    Backward: gates out signal > 10ns, appends post-pulse if target is small.
    """
    # Algorithmic: Accept physical constraint parameter (The fixed output energy of the upstream Regen).
    def __init__(self, regen_target_energy=8e-3):
        # Physics: Store total energy required from the regen (~8mJ typically).
        self.regen_target_energy = regen_target_energy  # ~8mJ

    # Algorithmic: Model the forward gating action.
    def forward_propagate(self, t, P_in):
        # Physics: The slicer is programmed to only let light through for 10ns around the main pulse.
        # Algorithmic: Create a boolean mask identifying indices where time <= 10ns.
        mask = t <= 10e-9  
        # Algorithmic: Truncate both the time and power arrays, discarding everything delayed > 10ns (the post-pulse).
        return t[mask], P_in[mask]

    # Algorithmic: Model the backward generation of the complex pulse structure.
    def backward_propagate(self, t, P_out):
        # Algorithmic: Calculate dt.
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        # Physics/Algorithmic: Integrate the main target pulse to find its total required energy: E = sum(Power) * dt.
        E_main = np.sum(P_out) * dt
        
        # Physics: We only append post-pulses to short, low-energy target scenarios.
        # Algorithmic: Check if the required main pulse energy is LESS than the Regen's locked output total.
        if E_main < self.regen_target_energy:  # < 8mJ
            # Physics: If we need MORE than 8mJ just for the main pulse, and the regen only outputs 8mJ, that's physically impossible.
            if E_main > self.regen_target_energy:
                # Algorithmic: Raise exception to stop invalid physics bounds.
                raise ValueError(f"Main pulse energy ({E_main*1e3:.2f} mJ) exceeds {self.regen_target_energy*1e3:.2f} mJ Regen limit.")
            
            # Physics: Calculate how much "leftover" energy the regen must dump into the post-pulse.
            E_post = self.regen_target_energy - E_main
            
            # Algorithmic: Construct a 10ns empty time gap array. It ranges from dt to 10ns.
            t_gap = np.arange(dt, 10e-9 + dt, dt)
            # Physics/Algorithmic: The power in the gap is zero.
            P_gap = np.zeros_like(t_gap)
            
            # Algorithmic: Construct a 1ns time array for the post-pulse.
            t_post = np.arange(dt, 1e-9 + dt, dt)
            # Physics/Algorithmic: We model the post pulse as a simple square pulse carrying the leftover energy. P = E/t.
            P_post = np.ones_like(t_post) * (E_post / 1e-9)
            
            # Algorithmic: Shift the gap's timing so it starts exactly after the main pulse 't' array ends.
            t_gap_shifted = t_gap + t[-1]
            # Algorithmic: Shift the post-pulse timing so it starts exactly after the gap ends.
            t_post_shifted = t_post + t_gap_shifted[-1]
            
            # Algorithmic: Concatenate the three individual time arrays into a single contiguous time series.
            t_new = np.concatenate([t, t_gap_shifted, t_post_shifted])
            # Algorithmic: Concatenate the three power arrays into a single contiguous power series (Main -> 0 -> Post).
            P_new = np.concatenate([P_out, P_gap, P_post])
            
            # Algorithmic: Return the newly extended arrays tracking backwards to the regen.
            return t_new, P_new
        else:
            # Algorithmic/Physics: If it's a huge pulse, no post-pulse is required. Just return the unmodified trace.
            return t, P_out

# Algorithmic: Regen models a multipass amplifier using an unrolled loop.
class Regen(Amplifier):
    """
    Regenerative Amplifier.
    Approximated as a lumped multipass amplifier targeting a total output energy.
    """
    # Algorithmic: Constructor accepts parameters specific to a multipass cavity.
    def __init__(self, passes=40, G0_single=1.5, E_sat_fluence=5.0, beam_area=0.01):
        # Physics: The number of times the light bounces back and forth through the small rod.
        self.passes = passes
        # Physics: The small-signal gain obtained on a single pass.
        self.G0_single = G0_single
        # Physics: The absolute saturation energy inside the cavity, derived from fluence and tiny beam area.
        self.E_sat = E_sat_fluence * beam_area
        
    # Algorithmic: Forward propagation models sequential bounces.
    def forward_propagate(self, t, P_in):
        # Algorithmic: Create a copy of the input array to modify in-place over the loops.
        P_curr = P_in.copy()
        # Algorithmic: Extract time step.
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        # Algorithmic/Physics: Loop 'passes' number of times. Each pass updates 'P_curr' via Frantz-Nodvik. We don't track gain depletion pass-to-pass here (as it would be repumped or we'd need a multi-pass integrated equation), but each individual pass applies saturation correctly.
        for _ in range(self.passes):
            # Applying the single-pass physics.
            P_curr, _ = fn_forward_kernel(P_curr, dt, self.G0_single, self.E_sat)
        # Algorithmic: Return final amplified array.
        return t, P_curr
        
    # Algorithmic: Backward propagation simulates reversing light through the bounces.
    def backward_propagate(self, t, P_out):
        # Algorithmic: Create copy for in-place modifications.
        P_curr = P_out.copy()
        # Algorithmic: Extract dt.
        dt = t[1] - t[0] if len(t) > 1 else 1e-12
        # Algorithmic/Physics: Symmetrically undo 'passes' number of amplifications using the inverse kernel.
        for _ in range(self.passes):
            # Undo a single pass physics.
            P_curr, _ = fn_backward_kernel(P_curr, dt, self.G0_single, self.E_sat)
        # Algorithmic: Return the original required nano-Joule seed shape.
        return t, P_curr

# Algorithmic: AmplifierChain coordinates a list of Amplifier objects seamlessly.
class AmplifierChain:
    """Manages sequential propagation through multiple amplifiers."""
    # Algorithmic: Constructor accepts a Python list of instantiated Amplifier objects.
    def __init__(self, elements):
        # Algorithmic: Store the list (the physical order downstream).
        self.elements = elements
        
    # Algorithmic: Runs forward prediction through the full facility.
    def forward_propagate(self, t, P_in):
        # State tracking.
        curr_t = t
        curr_P = P_in
        # Algorithmic: Loop through the components in order (Regen -> Rod -> Slab).
        for el in self.elements:
            # Algorithmic/Physics: Pass the previous component's output directly as the input to the next component. This cascades the distortions and gain saturation continuously.
            curr_t, curr_P = el.forward_propagate(curr_t, curr_P)
        # Algorithmic: Return the final output of the facility.
        return curr_t, curr_P
        
    # Algorithmic: Runs backward calculation to solve for the AWG seed requirement.
    def backward_propagate(self, t, P_target):
        # State tracking.
        curr_t = t
        curr_P = P_target
        # Algorithmic: Reverse the physical order of components (Slab -> Rod -> Regen).
        for el in reversed(self.elements):
            # Algorithmic/Physics: Use the upstream element's input requirement as the target output for the element in front of it.
            curr_t, curr_P = el.backward_propagate(curr_t, curr_P)
        # Algorithmic: Return the derived time and power arrays mandated at the AWG seed.
        return curr_t, curr_P
