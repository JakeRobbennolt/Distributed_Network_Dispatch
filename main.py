from simulator import SAEVSimulator
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
import networkx as nx
from typing import Dict, List, Tuple, Set

# Define the problem parameters
#roadway_network
num_vehicles = 4
Gamma_ch = 2 # Charging rate
Gamma_dch = 10 # Discharging rate
e_min = 20 # Minimum energy level
e_max = 100 # Maximum energy capacity 
T = 10 # Time horizon

mu_w=15.0
mu_Y=1.0
mu_ch=1.0
mu_dch=2.0
mu_T=10.0



#nodes, C_qr, B_qr = get_network(roadway_network)


nodes = [1, 2, 3]  # Node IDs
# Number of chargers at each node
N_q = [0, 0, 2]



vehicles = list(range(1, num_vehicles + 1)) # Vehicle IDs


# Travel times between nodes (timesteps)
C_qr = [
    [0, 5, 5],
    [5, 0, 5],
    [5, 5, 0]
]

# Energy consumption between nodes
B_qr = [
    [0, 0.5, 0.2],
    [0.5, 0, 0.3],
    [0.2, 0.3, 0]
]




# Create the simulator
simulator = SAEVSimulator(
    N=nodes,
    V=vehicles,
    N_q=N_q,
    C_qr=C_qr,
    B_qr=B_qr,
    Gamma_ch=Gamma_ch,
    Gamma_dch=Gamma_dch,
    e_min=e_min,
    e_max=e_max,
    T=T,
    mu_w=mu_w,
    mu_Y=mu_Y,
    mu_ch=mu_ch,
    mu_dch=mu_dch,
    mu_T=mu_T,
    time_limit=300,
    mip_gap=0.01,
    threads = 4,
    verbose = False,
    seed = 123
)

# Initial state
w_qr = [
    [0, 1, 1],
    [0, 0, 0],
    [0, 0, 0]
]  # Initial queue lengths

d_qr = [
    [0, 0, 0.2],
    [0, 0, 0],
    [0, 0, 0]
]  # Predicted future demand

x_v = [1, 1, 1, 1]  # Initial vehicle locations
t_v = [0, 0, 1, 1]  # Initial time until vehicle is available
e_v = [80, 80, 80, 80]  # Initial energy levels

# Initialize the simulation
simulator.initialize_simulation(w_qr, d_qr, x_v, t_v, e_v)

# Run the simulation for 10 time steps
history = simulator.simulate(25)

# Get summary statistics
stats = simulator.get_summary_statistics()
print("\nSimulation Summary:")
print(f"Total time steps: {stats['total_time_steps']}")
print(f"Total passengers served: {stats['total_passengers_served']}")
print(f"Total charging events: {stats['total_charging_events']}")
print(f"Total discharging events: {stats['total_discharging_events']}")
print(f"Total vehicle movements: {stats['total_movements']}")
print(f"Average passengers served per time step: {stats['avg_passengers_per_step']:.2f}")
