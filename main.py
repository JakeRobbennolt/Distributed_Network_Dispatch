import math
from simulator_parallel import SAEVSimulator
from read_network import get_network
from time_plots import plot_time_series
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Set
import os
import pickle
from datetime import datetime

# Python Interpreter microsoft store on CVEN, Distributed_env on Jake
if __name__ == "__main__":
    seed = 827
    np.random.seed(seed)

    T = 18 # Time horizon (Time-steps) (50)
    timestep = 300 # Length of each time step in seconds

    num_vehicles = 100 # Number of vehicles

    Gamma_ch = 50/3600*timestep # Charging rate (kw/3600 seconds*timestep)
    Gamma_dch = 50/3600*timestep # Discharging rate (kw/3600 seconds*timestep)
    e_min = 20 # Minimum energy level (kWh)
    e_max = 100 # Maximum energy capacity (kWh)

    mu_w=25.0
    mu_Y=5.0
    mu_ch=2.0
    mu_dch=-1.0 #Set negative so no discharging incentive
    mu_T=10.0

    nodes, N_q, C_qr, B_qr, d_qr = get_network()
    C_qr = np.array(C_qr, dtype=np.int16)  # Travel times are small integers
    B_qr = np.array(B_qr, dtype=np.float32)  # Energy consumption

    vehicles = list(range(num_vehicles)) # Vehicle IDs
    vehicle_groups = [[v] for v in vehicles] # Each vehicle is its own group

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
        timestep=timestep,
        mu_w=mu_w,
        mu_Y=mu_Y,
        mu_ch=mu_ch,
        mu_dch=mu_dch,
        mu_T=mu_T,
        time_limit=3600,
        mip_gap=10e-4,
        NumFocus = 3,
        intTol = 1e-4,
        feasTol = 1e-4, 
        threads = 23,
        verbose = False,
        seed = seed,
        is_centralized = False,          # Centralized or decentralized dispatch
        vehicle_groups = vehicle_groups, # Vehicle groups for decentralized dispatch
        rho = 500.0,                       # ADMM penalty parameter
        max_iterations = 5,            # Maximum ADMM iterations
        convergence_tol = 1e-3,          # ADMM convergence tolerance
        parallel_groups = True,            # Enable parallel group updates
        max_workers = 23,                   # Max parallel workers (default: num_groups)
        store_full_history=True
    )

    # Create initial state by multiplying demand by 100
    w_qr = [[math.floor(val * 10000) for val in row] for row in d_qr]
    #w_qr = np.ceil(np.array(d_qr, dtype=np.float32) * 10000).astype(np.uint16)
    w_qr = np.array(w_qr, dtype=np.int16) ##################################################################################might need to increase to int32 depending on demand values 

    x_v = np.random.choice(range(len(nodes)), size=len(vehicles)).tolist()  # Random initial node indices
    t_v = [0] * len(vehicles)  # All vehicles start available
    e_v = np.random.uniform(25, 30, size=len(vehicles)).tolist()  # Random energy levels (probably between 20 and 100)

    # Initialize the simulation
    simulator.initialize_simulation(w_qr, d_qr, x_v, t_v, e_v)

    # Run the simulation for 10 time steps

    start_time = time.time()
    history = simulator.simulate(120)
    end_time = time.time()
    computation_time = end_time - start_time
    simulator.close()
    print("\nSimulator closed successfully")
    
    # Get summary statistics
    stats = simulator.get_summary_statistics()
    print("\n=== Simulation Summary ===")
    print(f"Time Horizon: {T} steps")
    print(f"Computation Time: {computation_time:.2f} seconds")
    print(f"THIS IS ADMM-SHORTEST PATH - 100 VEHICLES AND 18 TIMESTEPS")
    print("\nAggregate Statistics:")
    print(f"▶ Simulation Duration: {stats['total_time_steps']} steps")
    print(f"▶ Total Passengers:    {stats['total_passengers_served']}")
    print(f"▶ Empty Movements:     {stats['total_empty_movements']}")
    print(f"▶ Charging Events:     {stats['total_charging_events']}")
    print(f"▶ Discharging Events:  {stats['total_discharging_events']}")
    print(f"\nKey Metrics:")
    print(f"▶ Avg. Passengers/Step: {stats['avg_passengers_per_step']:.2f}")
    print("=" * 25)

    # Save results to pickle file
    base_path = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_path, 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # Create filename with timestamp and key parameters
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"simulation_T{T}_V{num_vehicles}_steps{stats['total_time_steps']}_{timestamp}.pkl"
    pickle_path = os.path.join(results_dir, filename)
    
    # Package all results
    results = {
        'stats': stats,
        'history': history,
        'computation_time': computation_time,
        'parameters': {
            'T': T,
            'timestep': timestep,
            'num_vehicles': num_vehicles,
            'Gamma_ch': Gamma_ch,
            'Gamma_dch': Gamma_dch,
            'e_min': e_min,
            'e_max': e_max,
            'mu_w': mu_w,
            'mu_Y': mu_Y,
            'mu_ch': mu_ch,
            'mu_dch': mu_dch,
            'mu_T': mu_T,
            'rho': 100.0,
            'max_iterations': 10,
            'seed': seed,
            'is_centralized': False,
            'num_nodes': len(nodes),
        }
    }
    
    with open(pickle_path, 'wb') as f:
        pickle.dump(results, f)
    
    print(f"\n✓ Results saved to: {pickle_path}")
    print(f"  File size: {os.path.getsize(pickle_path) / (1024*1024):.2f} MB")

    # Plot passenger and queue metrics
    passenger_path = os.path.join(base_path, 'time_figures', 'passenger_metrics.png')
    energy_path = os.path.join(base_path, 'time_figures', 'energy_metrics.png')
    
    plot_time_series(
        stats,
        ['unserved_queue_length', 'cumulative_passengers'],
        title='Passenger Service Metrics Over Time',
        save_path=passenger_path
    )

    # Plot energy metrics
    plot_time_series(
        stats,
        ['cumulative_charging_energy', 'cumulative_discharging_energy', 'cumulative_net_energy', 'total_battery_energy'],
        title='Energy Metrics Over Time',
        save_path=energy_path
    )