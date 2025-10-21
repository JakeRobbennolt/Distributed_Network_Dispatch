from centralized_dispatch import CentralizedDispatch
from decentralized_dispatch_serial import DecentralizedDispatch_Serial
from decentralized_dispatch_parallel import DecentralizedDispatch_Parallel
import math
import numpy as np
import pandas as pd
import time
from typing import Dict, List, Tuple, Set
from collections import defaultdict
import multiprocessing

class SAEVSimulator:
    """
    Simulator for Shared Autonomous Electric Vehicles (SAEVs) using the Maximum Stability Dispatch policy.
    Integrates optimization and simulation in a single framework.
    """
    
    def __init__(self, 
                 N: List[int],                 # Set of nodes
                 V: List[int],                 # Set of vehicles
                 N_q: List[int],               # Charging capacity at each node
                 C_qr: List[List[int]],        # Travel time between nodes
                 B_qr: List[List[float]],      # Energy consumption between nodes
                 Gamma_ch: float,              # Charging rate
                 Gamma_dch: float,             # Discharging rate 
                 e_min: float,                 # Minimum energy level 
                 e_max: float,                 # Maximum energy capacity 
                 T: int,                       # Time horizon for optimization
                 timestep: int,                # Time step in seconds
                 mu_w: float = 1.0,            # Weight for pressure term
                 mu_Y: float = 1.0,            # Weight for passenger service value
                 mu_ch: float = 1.0,           # Weight for charging cost
                 mu_dch: float = 1.0,          # Weight for discharging benefit
                 mu_T: float = 1.0,            # Weight for time-sensitive service
                 time_limit: int = None,       # Time limit for optimization (seconds)
                 mip_gap: float = 0.01,        # MIP gap tolerance
                 NumFocus: int = 3,       # Numeric focus for solution quality
                 intTol: float = 1e-9,         # Integer feasibility tolerance
                 feasTol: float = 1e-9,        # Feasibility tolerance
                 threads: int = None,          # Number of threads
                 verbose: bool = False,         # Whether to display solver output
                 seed: int = 123,               # Random seed
                 is_centralized: bool = True,   # Whether to use centralized or decentralized dispatch
                 vehicle_groups: List[List[int]] = None, # Vehicle groups for decentralized dispatch
                 rho: float = 1.0,              # ADMM penalty parameter
                 max_iterations: int = 100,     # Maximum ADMM iterations
                 convergence_tol: float = 1e-3, # ADMM convergence tolerance
                 parallel_groups: bool = True,   # Enable parallel group updates
                 max_workers: int = None,        # Max parallel workers (default: num_groups)
                 ):

        """
        Initialize the SAEV simulator with network and vehicle parameters.
        """
        # Set random seed
        np.random.seed(seed)
        
        # Store network parameters
        self.N = N
        self.V = V
        self.N_q = N_q
        self.C_qr = C_qr
        self.B_qr = B_qr
        self.Gamma_ch = Gamma_ch
        self.Gamma_dch = Gamma_dch
        self.e_min = e_min
        self.e_max = e_max
        self.T = T
        self.timestep = timestep
        
        # Store objective weights
        self.mu_w = mu_w
        self.mu_Y = mu_Y
        self.mu_ch = mu_ch
        self.mu_dch = mu_dch
        self.mu_T = mu_T
        
        # Store solver parameters
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.NumFocus  = NumFocus
        self.intTol  = intTol
        self.feasTol = feasTol

        self.threads = threads
        self.verbose = verbose

        self.parallel_groups = parallel_groups
        self.max_workers = max_workers

        # Dispatch method parameters
        self.is_centralized = is_centralized
        self.vehicle_groups = vehicle_groups if vehicle_groups is not None else [[v] for v in range(len(V))]
        self.rho = rho
        self.max_iterations = max_iterations
        self.convergence_tol = convergence_tol
        self.seed = seed
        
        # Initialize simulation state variables
        self.current_time = 0
        self.w_qr = None  # Current queue lengths
        self.d_qr = None  # Predicted demand
        self.x_v = None   # Vehicle locations
        self.t_v = None   # Time until vehicle available
        self.e_v = None   # Vehicle energy levels
        
        # NEW: Initialize persistent worker attributes BEFORE creating optimizer
        self._persistent_workers = None
        self._persistent_task_queues = None
        self._persistent_result_queue = None
        
        # Create persistent workers if using parallel decentralized dispatch
        if not self.is_centralized and self.parallel_groups and len(self.vehicle_groups) > 1:
            print("Simulator: Creating persistent workers for all timesteps...")
            self._create_persistent_workers()
        
        # Create the optimizer (now that persistent workers are initialized)
        self.optimizer = self._create_optimizer()
        
        # Storage for simulation history
        self.history = {
            'time': [],
            'queue_lengths': [],
            'vehicle_locations': [],
            'vehicle_availability': [],
            'vehicle_energy': [],
            'decisions': []
        }
    
    def _create_persistent_workers(self):
        """Create persistent worker processes that will be reused across all timesteps."""
        from decentralized_dispatch_parallel import _dedicated_worker_loop
        
        num_groups = len(self.vehicle_groups)
        num_workers = min(self.max_workers, num_groups)
        
        print(f"Creating {num_workers} persistent worker processes...")
        
        # Create queues and workers
        self._persistent_result_queue = multiprocessing.Queue()
        self._persistent_task_queues = []
        self._persistent_workers = []
        
        for worker_id in range(num_workers):
            task_queue = multiprocessing.Queue()
            self._persistent_task_queues.append(task_queue)
            
            worker = multiprocessing.Process(
                target=_dedicated_worker_loop,
                args=(worker_id, task_queue, self._persistent_result_queue)
            )
            worker.start()
            self._persistent_workers.append(worker)
        
        import time
        time.sleep(0.5)  # Wait for workers to be ready
        print(f"Created {num_workers} persistent workers")
    
    def _create_optimizer(self):
        """Create the appropriate optimizer instance with persistent workers if available."""
        if self.is_centralized:
            return CentralizedDispatch(
                N=self.N,
                V=self.V,
                N_q=self.N_q,
                C_qr=self.C_qr,
                B_qr=self.B_qr,
                Gamma_ch=self.Gamma_ch,
                Gamma_dch=self.Gamma_dch,
                e_min=self.e_min,
                e_max=self.e_max,
                T=self.T,
                timestep=self.timestep,
                mu_w=self.mu_w,
                mu_Y=self.mu_Y,
                mu_ch=self.mu_ch,
                mu_dch=self.mu_dch,
                mu_T=self.mu_T,
                time_limit=self.time_limit,
                mip_gap=self.mip_gap,
                threads=self.threads,
                verbose=self.verbose
            )
        else:
            # Pass persistent workers to optimizer
            persistent_workers = None
            if self._persistent_workers is not None:
                persistent_workers = (
                    self._persistent_workers,
                    self._persistent_task_queues,
                    self._persistent_result_queue
                )
            
            return DecentralizedDispatch_Parallel(
                N=self.N,
                V=self.V,
                vehicle_groups=self.vehicle_groups,
                N_q=self.N_q,
                C_qr=self.C_qr,
                B_qr=self.B_qr,
                Gamma_ch=self.Gamma_ch,
                Gamma_dch=self.Gamma_dch,
                e_min=self.e_min,
                e_max=self.e_max,
                T=self.T,
                timestep=self.timestep,
                mu_w=self.mu_w,
                mu_Y=self.mu_Y,
                mu_ch=self.mu_ch,
                mu_dch=self.mu_dch,
                mu_T=self.mu_T,
                rho=self.rho,
                max_iterations=self.max_iterations,
                convergence_tol=self.convergence_tol,
                time_limit=self.time_limit,
                mip_gap=self.mip_gap,
                NumFocus=self.NumFocus,
                intTol=self.intTol,
                feasTol=self.feasTol,
                threads=self.threads,
                verbose=self.verbose,
                parallel_groups=self.parallel_groups,
                max_workers=self.max_workers,
                persistent_workers=persistent_workers  # Pass persistent workers
            )

    
    def initialize_simulation(self, 
                             w_qr: List[List[int]],      # Initial queue lengths
                             d_qr: List[List[float]],    # Predicted future demand
                             x_v: List[int],             # Initial vehicle locations
                             t_v: List[int],             # Initial time until vehicle is available
                             e_v: List[float]):          # Initial energy levels
        """
        Initialize the simulation with starting conditions.
        """
        # Validate input dimensions
        if len(w_qr) != len(self.N) or len(w_qr[0]) != len(self.N):
            raise ValueError(f"Queue length matrix dimensions {len(w_qr)}x{len(w_qr[0])} don't match node count {len(self.N)}")
        
        if len(d_qr) != len(self.N) or len(d_qr[0]) != len(self.N):
            raise ValueError(f"Demand matrix dimensions {len(d_qr)}x{len(d_qr[0])} don't match node count {len(self.N)}")
        
        if len(x_v) != len(self.V):
            raise ValueError(f"Vehicle location count {len(x_v)} doesn't match vehicle count {len(self.V)}")
        
        if len(t_v) != len(self.V):
            raise ValueError(f"Vehicle availability count {len(t_v)} doesn't match vehicle count {len(self.V)}")
        
        if len(e_v) != len(self.V):
            raise ValueError(f"Vehicle energy count {len(e_v)} doesn't match vehicle count {len(self.V)}")
        
        # Store initial state
        self.current_time = 0
        self.w_qr = [row[:] for row in w_qr]  # Deep copy
        self.d_qr = [row[:] for row in d_qr]  # Deep copy
        self.x_v = x_v.copy()
        self.t_v = t_v.copy()
        self.e_v = e_v.copy()
        
        # Record initial state in history
        self._record_state(None)
        
        # Log initialization
        print(f"Simulation initialized at time {self.current_time}")
        print(f"Queue lengths: {self.w_qr}")
        print(f"Vehicle locations: {self.x_v}")
        print(f"Vehicle availability times: {self.t_v}")
        print(f"Vehicle energy levels: {self.e_v}")
    
    def simulate(self, num_steps: int):
        """
        Run the simulation for a specified number of time steps.
        
        Args:
            num_steps: Number of time steps to simulate
        
        Returns:
            Simulation history
        """
        if self.w_qr is None:
            raise ValueError("Simulation not initialized. Call initialize_simulation first.")
        
        print(f"Starting simulation for {num_steps} time steps...")
        
        for step in range(num_steps):
            self.current_time += self.timestep
            print(f"\n--- Time  {self.current_time} ---")
            
            # Solve the dispatch problem
            result = self.optimizer.solve_problem(
                self.w_qr, self.d_qr, self.x_v, self.t_v, self.e_v
            )
            
            # Extract decisions - now includes separate Y and Y_star
            y_decisions = result['y']
            Y_decisions = result['Y']
            Y_star_decisions = result['Y_star']
            gamma_ch_decisions = result['gamma_ch']
            gamma_dch_decisions = result['gamma_dch']
            
            # Update simulation state
            self.w_qr, self.x_v, self.t_v, self.e_v = self.update_simulation(
                y_decisions, Y_decisions, Y_star_decisions, gamma_ch_decisions, gamma_dch_decisions
            )
            
            # Record state
            self._record_state({
                'y': y_decisions,
                'Y': Y_decisions,
                'Y_star': Y_star_decisions,
                'gamma_ch': gamma_ch_decisions,
                'gamma_dch': gamma_dch_decisions,
                'objective_value': result['objective_value']
            })
            
        print(f"Simulation completed after {num_steps} time steps.")
        return self.history
    
    def update_simulation(self, 
                         y: Dict[Tuple, int], 
                         Y: Dict[Tuple, int],
                         Y_star: Dict[Tuple, int], 
                         gamma_ch: Dict[Tuple, float], 
                         gamma_dch: Dict[Tuple, float]):
        """
        Update the simulation state based on dispatch decisions and random passenger arrivals.
        
        Hierarchical structure:
            y: All vehicle movements {(v,q,r): 1 if vehicle v moves from q to r}
            Y: Passenger service movements {(v,q,r): 1 if vehicle v serves passengers} (Y ⊆ y)
            Y_star: Current queue passenger service {(v,q,r): 1 if from current queue} (Y_star ⊆ Y)
        """
        # Create deep copies to avoid modifying inputs
        new_w_qr = [row[:] for row in self.w_qr]
        new_x_v = self.x_v.copy()
        new_t_v = self.t_v.copy()
        new_e_v = self.e_v.copy()
        
        # Track vehicle movements and charging with new definitions
        movement_stats = {
            'total_movements': 0,
            'empty_movements': 0,
            'passenger_movements': 0,
        }
        
        # Track vehicle movements and charging
        charging_vehicles = defaultdict(int)
        # Track total queue length
        total_queue_length = sum(sum(row) for row in self.w_qr)
        avg_vehicle_energy = sum(self.e_v) / len(self.e_v)

        print(f"\nSystem State:")
        print(f"Total Queue Length: {total_queue_length}")
        print(f"Average Vehicle Energy: {avg_vehicle_energy:.2f}")
        
        # 1. Process vehicle decisions for available vehicles
        for v in range(len(self.V)):
            
            # Skip vehicles that are not yet available
            if new_t_v[v] > 0:
                new_t_v[v] -= 1
                # Check for disallowed movements with new variable structure
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r:
                            if (v, q, r) in y and y[(v, q, r)] > 0:
                                print(f"Warning: Vehicle {v} tried to move from {q} to {r} but is not available")
                            if (v, q, r) in Y and Y[(v, q, r)] > 0:
                                print(f"Warning: Vehicle {v} tried to pick up future passenger from {q} to {r} but is not available")
                            if (v, q, r) in Y_star and Y_star[(v, q, r)] > 0:
                                print(f"Warning: Vehicle {v} tried to pick up current passenger from {q} to {r} but is not available")
                    if (v, q) in gamma_ch and gamma_ch[(v, q)] > 0:
                        print(f"Warning: Vehicle {v} tried to charge at {q} but is not available")
                    if (v, q) in gamma_dch and gamma_dch[(v, q)] > 0:
                        print(f"Warning: Vehicle {v} tried to discharge at {q} but is not available")
                continue
            
            current_node = new_x_v[v]
            
            # Process vehicle movements using new hierarchical structure
            vehicle_moved = False
            
            # Check all movement decisions (y variables)
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r and (v, q, r) in y and y[(v, q, r)] == 1:
                        if q != current_node:
                            print(f"Warning: Vehicle {v} tried to move from {q} to {r} but is actually at {current_node}")
                            continue
                        
                        # Determine movement type based on Y and Y_star
                        has_passenger = (v, q, r) in Y and Y[(v, q, r)] == 1
                        is_current_passenger = (v, q, r) in Y_star and Y_star[(v, q, r)] == 1
                        
                        if has_passenger:
                            if is_current_passenger:
                                # Current passenger movement
                                if new_w_qr[q][r] <= 0:
                                    print(f"Warning: Vehicle {v} tried to pick up current passenger from {q} to {r} but queue is empty")
                                    continue
                                
                                # Execute current passenger pickup and movement
                                new_w_qr[q][r] -= 1
                                movement_type = "current_passenger"
                                movement_stats['passenger_movements'] += 1
                        else:
                            # Empty movement (y=1 but Y=0)
                            movement_type = "empty"
                            movement_stats['empty_movements'] += 1
                        
                        # Execute the movement
                        new_t_v[v] = math.ceil(self.C_qr[q][r]/self.timestep) - 1
                        new_x_v[v] = r
                        energy_consumed = self.B_qr[q][r]
                        new_e_v[v] -= energy_consumed
                        
                        vehicle_moved = True
                        movement_stats['total_movements'] += 1
                        
                        # Check energy constraints after movement
                        if new_e_v[v] < self.e_min:
                            print(f"Warning: Vehicle {v} energy fell below minimum after {movement_type} movement ({new_e_v[v]} < {self.e_min})")
                            new_e_v[v] = self.e_min
                        
                        break
                if vehicle_moved:
                    break
            
            # Check energy constraints after movement
            if vehicle_moved and new_e_v[v] < self.e_min:
                print(f"Warning: Vehicle {v} energy fell below minimum after {movement_type} movement ({new_e_v[v]} < {self.e_min})")
                new_e_v[v] = self.e_min
            
            # Process charging if vehicle didn't move
            if not vehicle_moved:
                for q in range(len(self.N)):
                    if (v, q) in gamma_ch and gamma_ch[(v, q)] > 0:
                        if q != current_node:
                            print(f"Warning: Vehicle {v} tried to charge at {q} but is not actually at {current_node}")
                            continue
                        
                        # Check charging station capacity
                        charging_vehicles[q] += 1
                        if charging_vehicles[q] > self.N_q[q]:
                            print(f"Warning: Charging capacity exceeded at node {q}")
                            continue
                        
                        # Update energy from charging
                        energy_gained = gamma_ch[(v, q)] * self.Gamma_ch
                        new_e_v[v] += energy_gained
                        
                        # Check if energy went above maximum
                        if new_e_v[v] > self.e_max:
                            print(f"Warning: Vehicle {v} energy exceeded maximum ({new_e_v[v]} > {self.e_max})")
                            new_e_v[v] = self.e_max
            
            # Process discharging if vehicle didn't move
            if not vehicle_moved:
                for q in range(len(self.N)):
                    if (v, q) in gamma_dch and gamma_dch[(v, q)] > 0:
                        if q != current_node:
                            print(f"Warning: Vehicle {v} tried to discharge at {q} but is not actually at {current_node}")
                            continue
                        
                        # Check discharging station capacity
                        charging_vehicles[q] += 1
                        if charging_vehicles[q] > self.N_q[q]:
                            print(f"Warning: Discharging capacity exceeded at node {q}")
                            continue
                        
                        # Update energy from discharging
                        energy_lost = gamma_dch[(v, q)] * self.Gamma_dch
                        new_e_v[v] -= energy_lost
                        
                        # Check if energy went below minimum
                        if new_e_v[v] < self.e_min:
                            print(f"Warning: Vehicle {v} energy fell below minimum ({new_e_v[v]} < {self.e_min})")
                            new_e_v[v] = self.e_min
        
        # 2. Generate random new passenger arrivals (Poisson distribution)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r and self.d_qr[q][r] > 0:
                    # Generate Poisson random number with mean d_qr[q][r]
                    new_arrivals = np.random.poisson(self.d_qr[q][r]*self.timestep)
                    new_w_qr[q][r] += new_arrivals
        
        # Print movement statistics with new categories
        print("\nMovement Statistics:")
        print(f"Available Vehicles: {sum(1 for t in self.t_v if t == 0)}")
        print(f"Total Movements: {movement_stats['total_movements']}")
        print(f"Empty Movements: {movement_stats['empty_movements']}")
        print(f"Passenger Movements: {movement_stats['passenger_movements']}")
        print(f"Total Charging Vehicles: {sum(1 for v in gamma_ch.values() if v > 0)}")
        print(f"Total Discharging Vehicles: {sum(1 for v in gamma_dch.values() if v > 0)}")
        
        # Energy consistency check between continuous and binary variables
        charging_continuous = sum(rate for rate in gamma_ch.values())
        discharging_continuous = sum(rate for rate in gamma_dch.values())
        print(f"Continuous Charging Rate: {charging_continuous:.2f}")
        print(f"Continuous Discharging Rate: {discharging_continuous:.2f}")
        
        return new_w_qr, new_x_v, new_t_v, new_e_v
    
    def _record_state(self, decisions):
        """
        Record the current simulation state in history.
        """
        self.history['time'].append(self.current_time)
        self.history['queue_lengths'].append([row[:] for row in self.w_qr])
        self.history['vehicle_locations'].append(self.x_v.copy())
        self.history['vehicle_availability'].append(self.t_v.copy())
        self.history['vehicle_energy'].append(self.e_v.copy())
        self.history['decisions'].append(decisions)
    
    def get_summary_statistics(self):
        """
        Calculate summary statistics from the simulation history.
        Updated for new variable definitions.
        """
        if not self.history['time']:
            return "No simulation history available."
        
        # Initialize cumulative trackers
        cumulative_stats = {
            'time_steps': [],
            'unserved_queue_length': [],
            'cumulative_passengers': [],
            'cumulative_charging_energy': [],
            'cumulative_discharging_energy': [],
            'cumulative_net_energy': [],
            'total_battery_energy': []}
        
        charging_energy = 0.0
        discharging_energy = 0.0
        cum_passengers = 0
        
        total_movements = 0
        total_passengers_served = 0
        total_empty_movements = 0
        total_charging_events = 0
        total_discharging_events = 0
        
        for t in range(1, len(self.history['time'])):
            cumulative_stats['time_steps'].append(t)
            
            # Calculate total unserved queue length at this time
            queue_length = sum(sum(row) for row in self.history['queue_lengths'][t])
            cumulative_stats['unserved_queue_length'].append(queue_length)
            
            # Calculate cumulative passengers served
            if t > 0 and self.history['decisions'][t]:
                decisions = self.history['decisions'][t]
                
                # Count movements and passengers using new hierarchical structure
                movements_this_step = len(decisions['y'])  # Total movements
                passengers_this_step = len(decisions['Y'])  # Total passengers served
                empty_movements_this_step = movements_this_step - passengers_this_step
                
                cum_passengers += passengers_this_step
                
                # Calculate energy changes from all sources
                charging_energy += sum(
                    rate * self.Gamma_ch
                    for rate in decisions['gamma_ch'].values()
                )
                discharging_energy += sum(
                    rate * self.Gamma_dch
                    for rate in decisions['gamma_dch'].values()
                )
                net_energy = charging_energy - discharging_energy
                
            cumulative_stats['cumulative_passengers'].append(cum_passengers)
            cumulative_stats['cumulative_charging_energy'].append(charging_energy)
            cumulative_stats['cumulative_discharging_energy'].append(discharging_energy)
            cumulative_stats['cumulative_net_energy'].append(net_energy)
            
            # Track total system energy
            total_energy = sum(self.history['vehicle_energy'][t])
            cumulative_stats['total_battery_energy'].append(total_energy)

            # Update total statistics 
            decisions = self.history['decisions'][t]
            if decisions:
                total_movements += movements_this_step
                total_passengers_served += passengers_this_step
                total_empty_movements += empty_movements_this_step
                total_charging_events += len(decisions['gamma_ch'])
                total_discharging_events += len(decisions['gamma_dch'])
        
        # Calculate average queue lengths over time
        avg_queue_lengths = []
        for queues in self.history['queue_lengths']:
            total = sum(sum(row) for row in queues)
            # Only count valid O-D pairs (exclude diagonal)
            valid_pairs = len(self.N) * (len(self.N) - 1)
            avg_queue_lengths.append(total / valid_pairs if valid_pairs > 0 else 0)
        
        # Calculate average energy levels over time
        avg_energy_levels = []
        for energies in self.history['vehicle_energy']:
            avg_energy_levels.append(sum(energies) / len(self.V))
        
        return {
            'total_time_steps': len(self.history['time']) - 1,
            'total_movements': total_movements,
            'total_passengers_served': total_passengers_served,
            'total_charging_events': total_charging_events,
            'total_discharging_events': total_discharging_events,
            'total_empty_movements': total_empty_movements,
            'avg_passengers_per_step': total_passengers_served / (len(self.history['time']) - 1) if len(self.history['time']) > 1 else 0,
            'avg_movements_per_step': total_movements / (len(self.history['time']) - 1) if len(self.history['time']) > 1 else 0,
            'passenger_service_rate': total_passengers_served / total_movements if total_movements > 0 else 0,
            'avg_queue_lengths': avg_queue_lengths,
            'avg_energy_levels': avg_energy_levels,
            'cumulative_stats': cumulative_stats
        }
    
    def __del__(self):
        """Cleanup persistent workers when simulator is destroyed."""
        self._shutdown_workers()

    def close(self):
        """Explicitly shutdown persistent workers. Should be called when done with simulator."""
        self._shutdown_workers()
    
    def _shutdown_workers(self):
        """Shutdown persistent workers."""
        if hasattr(self, '_persistent_workers') and self._persistent_workers is not None:
            print("Simulator: Shutting down persistent workers...")
            # Send sentinel to all workers
            for task_queue in self._persistent_task_queues:
                task_queue.put(None)
            
            # Wait for workers to finish
            for worker in self._persistent_workers:
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.terminate()
            
            self._persistent_workers = None
            self._persistent_task_queues = None
            self._persistent_result_queue = None
            print("Simulator: Workers shut down")