import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from physics.amplifier_chain import AmplifierChain, RodAmplifier, SlabAmplifier, Attenuator, PulseSlicer, Regen
from ml.dataset import generate_target_pulse

def main():
    print("Setting up Laser Facility Simulation...")
    
    # Define our chain, mirroring the architecture from the dataset script
    regen = Regen(passes=40, G0_single=1.5, E_sat_fluence=5.0, beam_area=0.01)
    slicer = PulseSlicer(regen_target_energy=8e-3)
    attenuator = Attenuator(transmission=2.5e-3)
    rod = RodAmplifier(G0=3.0, E_sat_fluence=5.0, beam_area=1.0)
    slab = SlabAmplifier(G0=2.0, E_sat_fluence=5.0, beam_area=5.0)
    
    chain = AmplifierChain([regen, slicer, attenuator, rod, slab])

    # 1. Create a beautiful complex target pulse
    t_target = np.linspace(0, 3e-9, 1000) # 3ns duration
    # Create an incline shape with 5J total energy
    P_target = generate_target_pulse('incline', t_target, E_target=5.0) 

    # 2. Array to store states for the plot
    stages = []
    names = ['6. Target Output (5J)', 
             '5. Before Slab', 
             '4. Before Rod', 
             '3. Before Attenuator',
             '2. After Regen (Before Slicer)', 
             '1. AWG Seed (Before Regen)']

    print("Running Backward Propagation (Solving for AWG Seed)...")
    curr_t, curr_P = t_target.copy(), P_target.copy()
    stages.append((curr_t, curr_P))
    
    for element in reversed(chain.elements):
        curr_t, curr_P = element.backward_propagate(curr_t, curr_P)
        stages.append((curr_t, curr_P))
        
    print("Plotting the Cogs and Wheels of the simulation...")
    
    # We will plot the sequence from left (Start) to right (Target)
    stages = stages[::-1]
    names = names[::-1]

    num_plots = len(stages)
    fig, axes = plt.subplots(1, num_plots, figsize=(24, 4), tight_layout=True)
    fig.suptitle('Laser Facility Simulation: Pulse Evolution Stage-by-Stage', fontsize=16, fontweight='bold', y=1.05)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

    for i in range(num_plots):
        t_stage, P_stage = stages[i]
        dt = t_stage[1] - t_stage[0] if len(t_stage) > 1 else 1e-12
        E_stage = np.sum(P_stage) * dt
        
        ax = axes[i]
        
        # Plot time in nanoseconds, Power in MegaWatts for visual scaling
        ax.plot(t_stage * 1e9, P_stage / 1e6, color=colors[i], linewidth=2)
        ax.fill_between(t_stage * 1e9, P_stage / 1e6, alpha=0.3, color=colors[i])
        
        ax.set_title(names[i])
        ax.set_xlabel('Time (ns)')
        if i == 0:
            ax.set_ylabel('Power (MW)')
        
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Add a text box highlighting the energy
        textstr = f'Total Energy:\n{E_stage*1e3:.2f} mJ' if E_stage < 1.0 else f'Total Energy:\n{E_stage:.2f} J'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)

    plt.savefig('laser_evolution_visualization.png', dpi=150, bbox_inches='tight')
    print("Simulation visualized successfully! Saved as 'laser_evolution_visualization.png'.")

if __name__ == "__main__":
    main()
