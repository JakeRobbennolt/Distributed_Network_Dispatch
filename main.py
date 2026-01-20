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

    # Parameter lists for sweeps
    rho_list = [5.0] #admm penalty parameter
    max_iterations_list = [25] #number of admm iterations   [10]   [1, 10, 25, 50]
    num_steps_list = [240] #number of simulation steps
    T_list = [18] #time horizon [10]   [6, 12, 18, 24]
    timestep_list = [300] #time step in seconds
    demand_scale_list = [750] #demand scaling factor
    num_vehicles_list = [150] #number of vehicles  [150]   [50, 100, 150, 200, 250]
    approach_list = ['decentralized_sp'] #['centralized', 'decentralized_exact', 'decentralized_sp', 'decentralized_sequential', 'decentralized_greedy']

    mu_w_list = [250] #useed to be 250
    mu_Y_list = [5.0]
    mu_ch_list = [2.0]
    mu_dch_list = [-2.0]
    mu_T_list = [1.0]

    # Track all simulation results
    all_results = []

    # Nested loops for parameter sweep
    for rho in rho_list:
        for max_iterations in max_iterations_list:
            for num_steps in num_steps_list:
                for T in T_list:
                    for timestep in timestep_list:
                        for demand_scale in demand_scale_list:
                            for num_vehicles in num_vehicles_list:
                                for mu_w in mu_w_list:
                                    for mu_Y in mu_Y_list:
                                        for mu_ch in mu_ch_list:
                                            for mu_dch in mu_dch_list:
                                                for mu_T in mu_T_list:
                                                    for approach in approach_list:
                                                        print(f"\n{'='*60}")
                                                        print(f"Running simulation with parameters:")
                                                        print(f"  rho={rho}, max_iter={max_iterations}, steps={num_steps}")
                                                        print(f"  T={T}, timestep={timestep}, demand_scale={demand_scale}")
                                                        print(f"  num_vehicles={num_vehicles}")
                                                        print(f"  mu_w={mu_w}, mu_Y={mu_Y}, mu_ch={mu_ch}")
                                                        print(f"  mu_dch={mu_dch}, mu_T={mu_T}")
                                                        print(f"{'='*60}\n")
                                                        
                                                        Gamma_ch = 50/3600*timestep # Charging rate (kw/3600 seconds*timestep)
                                                        Gamma_dch = 50/3600*timestep # Discharging rate (kw/3600 seconds*timestep)
                                                        e_min = 20 # Minimum energy level (kWh)
                                                        e_max = 100 # Maximum energy capacity (kWh)

                                                        nodes, N_q, C_qr, B_qr, d_qr = get_network(demand_scale)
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
                                                            time_limit=600,
                                                            mip_gap=10e-2,
                                                            NumFocus = 3,
                                                            intTol = 1e-2,
                                                            feasTol = 1e-2, 
                                                            threads = 23,
                                                            verbose = False,
                                                            seed = seed,
                                                            approach = approach,          # Centralized or decentralized dispatch
                                                            vehicle_groups = vehicle_groups, # Vehicle groups for decentralized dispatch
                                                            rho = rho,                       # ADMM penalty parameter
                                                            max_iterations = max_iterations,            # Maximum ADMM iterations
                                                            convergence_tol = 1e-2,          # ADMM convergence tolerance
                                                            parallel_groups = True,            # Enable parallel group updates
                                                            max_workers = 23,                   # Max parallel workers (default: num_groups)
                                                            store_full_history=True
                                                        )
                                                        
                                                        # Create initial state by multiplying demand by 100
                                                        w_qr = [[math.floor(val * 20000) for val in row] for row in d_qr]
                                                        w_qr = np.array(w_qr, dtype=np.int16)
                                                        print(sum(sum(w_qr)))
                                                        
                                                        x_v = np.random.choice(range(len(nodes)), size=len(vehicles)).tolist()  # Random initial node indices
                                                        t_v = [0] * len(vehicles)  # All vehicles start available
                                                        e_v = np.random.uniform(25, 30, size=len(vehicles)).tolist()  # Random energy levels (probably between 20 and 100)

                                                        # Initialize the simulation
                                                        simulator.initialize_simulation(w_qr, d_qr, x_v, t_v, e_v)

                                                        # Run the simulation
                                                        start_time = time.time()
                                                        history = simulator.simulate(num_steps=num_steps)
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

                                                        # Create folder with mu parameters (same for figures and pickle)
                                                        base_path = os.path.dirname(os.path.abspath(__file__))
                                                        folder_name = f"mu_w{mu_w}_mu_Y{mu_Y}_mu_ch{mu_ch}_mu_dch{mu_dch}_mu_T{mu_T}"
                                                        results_dir = os.path.join(base_path, 'comparison_results', folder_name)
                                                        os.makedirs(results_dir, exist_ok=True)
                                                        
                                                        # Create file name with simulation parameters (consistent naming)
                                                        params_str = f"iter{max_iterations}_steps{num_steps}_T{T}_ts{timestep}_dem{demand_scale}_veh{num_vehicles}"
                                                        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                                                        filename = f"{approach}_simulation_{params_str}_{timestamp}.pkl"
                                                        pickle_path = os.path.join(results_dir, filename)
                                                        
                                                        # Package all results
                                                        results = {
                                                            'stats': stats,
                                                            'history': history,
                                                            'computation_time': computation_time,
                                                            'parameters': {
                                                                'num_steps': num_steps,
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
                                                                'rho': rho,
                                                                'max_iterations': max_iterations,
                                                                'seed': seed,
                                                                'is_centralized': False,
                                                                'num_nodes': len(nodes),
                                                                'nodes': nodes,
                                                                'N_q': N_q,
                                                                'C_qr': C_qr,
                                                                'B_qr': B_qr,
                                                                'd_qr': d_qr,
                                                                'w_qr_initial': w_qr.tolist(),
                                                                'x_v_initial': x_v,
                                                                't_v_initial': t_v,
                                                                'e_v_initial': e_v
                                                            }
                                                        }
                                                        
                                                        with open(pickle_path, 'wb') as f:
                                                            pickle.dump(results, f)
                                                        
                                                        print(f"\n✓ Results saved to: {pickle_path}")
                                                        print(f"  File size: {os.path.getsize(pickle_path) / (1024*1024):.2f} MB")

                                                        # Store this run's results
                                                        all_results.append({
                                                            'approach': approach,
                                                            'rho': rho,
                                                            'max_iterations': max_iterations,
                                                            'num_steps': num_steps,
                                                            'T': T,
                                                            'timestep': timestep,
                                                            'demand_scale': demand_scale,
                                                            'num_vehicles': num_vehicles,
                                                            'mu_w': mu_w,
                                                            'mu_Y': mu_Y,
                                                            'mu_ch': mu_ch,
                                                            'mu_dch': mu_dch,
                                                            'mu_T': mu_T,
                                                            'computation_time': computation_time,
                                                            'passengers_served': stats['total_passengers_served']
                                                        })

                                                        # Create figures in same folder structure
                                                        figures_dir = os.path.join(base_path, 'comparison_results', folder_name)
                                                        os.makedirs(figures_dir, exist_ok=True)
                                                        
                                                        # Create file name with simulation parameters
                                                        passenger_path = os.path.join(figures_dir, f'{approach}_passenger_metrics_{params_str}.png')
                                                        energy_path = os.path.join(figures_dir, f'{approach}_energy_metrics_{params_str}.png')
                                                        
                                                        # Plot passenger and queue metrics
                                                        plot_time_series(
                                                            stats,
                                                            ['unserved_queue_length', 'cumulative_passengers'],
                                                            title='Passenger Service Metrics Over Time',
                                                            save_path=passenger_path,
                                                            close_after_save=True,
                                                            timestep_seconds=timestep
                                                        )

                                                        # Plot energy metrics
                                                        plot_time_series(
                                                            stats,
                                                            ['cumulative_charging_energy', 'cumulative_discharging_energy', 'cumulative_net_energy', 'total_battery_energy'],
                                                            title='Energy Metrics Over Time',
                                                            save_path=energy_path,
                                                            close_after_save=True,
                                                            timestep_seconds=timestep
                                                        )
                                                        
    # Print summary of all runs
    print("\n" + "="*100)
    print("SUMMARY OF ALL PARAMETER COMBINATIONS")
    print("="*100)
    print(f"\nTotal combinations run: {len(all_results)}\n")
    
    # Print header
    header = f"{'Approach':<20} {'Iter':<6} {'Steps':<7} {'T':<5} {'Veh':<6} {'mu_w':<8} {'mu_Y':<7} {'Comp Time (s)':<15} {'Pass Served':<12}"
    print(header)
    print("-" * len(header))
    
    # Print each result
    for result in all_results:
        print(f"{result['approach']:<20} {result['max_iterations']:<6} {result['num_steps']:<7} {result['T']:<5} "
              f"{result['num_vehicles']:<6} {result['mu_w']:<8} {result['mu_Y']:<7} "
              f"{result['computation_time']:<15.2f} {result['passengers_served']:<12}")
    
    # Print total computation time
    total_time = sum(r['computation_time'] for r in all_results)
    print("-" * len(header))
    print(f"\nTotal computation time across all runs: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print("="*100 + "\n")
