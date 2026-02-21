import numpy as np
from scipy.interpolate import interp1d

class AWGInterface:
    """
    Converts the standard 8192-bin neural network output into the specific
    discrete Time-Voltage format required by an Arbitrary Waveform Generator (AWG).
    """
    def __init__(self, sample_rate_hz=10e9, max_voltage=1.0):
        """
        Args:
            sample_rate_hz: The AWG clock speed (default 10 GS/s -> 100ps resolution)
            max_voltage: The voltage corresponding to max normalized intensity (e.g. 1.0V)
        """
        self.sample_rate = sample_rate_hz
        self.max_voltage = max_voltage
        self.dt_awg = 1.0 / self.sample_rate

    def create_awg_waveform(self, nn_pulse_8192, total_duration, filename=None):
        """
        Takes the 1D U-Net's 8192-bin output and translates it to AWG specs.
        
        Args:
            nn_pulse_8192: 1D numpy array of length 8192 (normalized intensity [0, 1])
            total_duration: The absolute physical time duration (s) that the 8192 bins span.
            filename: Optional CSV filename to save the waveform to.
            
        Returns:
            t_awg: Array of discrete time steps for the AWG
            v_awg: Array of corresponding voltage values for the AWG
        """
        assert len(nn_pulse_8192) == 8192, "Input must strictly be the 8192-bin ML format."

        # 1. Physical time grid for the 8192 bins
        t_nn = np.linspace(0, total_duration, 8192)
        
        # 2. Discrete time grid for the AWG
        num_awg_samples = int(np.ceil(total_duration / self.dt_awg))
        t_awg = np.arange(0, num_awg_samples) * self.dt_awg
        
        # 3. Interpolate
        interp_func = interp1d(t_nn, nn_pulse_8192, bounds_error=False, fill_value=0.0)
        v_awg_normalized = interp_func(t_awg)
        
        # 4. Scale to specified AWG Voltage
        # Assuming intensity is linear with voltage (or applying E-field V ~ sqrt(I) conversion if required)
        # Here we assume standard square-law conversion for modulators: V ~ sqrt(I) * V_pi
        # If the input was normalized intensity, we take the squareroot for E-field/Voltage.
        v_awg_normalized = np.clip(v_awg_normalized, 0, None) # Remove any negative artifacts
        v_awg = np.sqrt(v_awg_normalized) * self.max_voltage
        
        # 5. Save to disk if requested
        if filename:
            # Usually AWGs expect CSVs like: Time, Voltage
            np.savetxt(filename, np.column_stack((t_awg, v_awg)), 
                       delimiter=',', header='Time(s),Voltage(V)', comments='')
            print(f"Saved AWG waveform to {filename}")
            
        return t_awg, v_awg

# Example Usage
if __name__ == "__main__":
    # Simulate a dummy 8192 pulse from the neural network
    dummy_nn_output = np.zeros(8192)
    dummy_nn_output[2000:6000] = 0.5 # A block pulse
    
    awg = AWGInterface(sample_rate_hz=10e9, max_voltage=0.8) # 10 GS/s AWG, 0.8V max
    t, v = awg.create_awg_waveform(dummy_nn_output, total_duration=20e-9, filename="test_awg_pulse.csv")
    print(f"Generated {len(t)} discrete AWG samples with {awg.dt_awg*1e12:.1f}ps resolution.")
