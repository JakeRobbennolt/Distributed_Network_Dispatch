from centralized_dispatch import CentralizedDispatch
from decentralized_dispatch_serial import DecentralizedDispatch_Serial
from decentralized_dispatch_parallel import DecentralizedDispatch_Parallel
from decentralized_dispatch_sequential import SequentialDecentralizedDispatch
from decentralized_dispatch_greedy import GreedyDecentralizedDispatch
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
    Optimized for large-scale simulations with hundreds of vehicles.
    """
    
    def __init__(self, 
                 N: List[int],
                 V: List[int],
                 N_q: List[int],
                 C_qr: List[List[int]],
                 B_qr: List[List[float]],
                 Gamma_ch: float,
                 Gamma_dch: float,
                 e_min: float,
                 e_max: float,
                 T: int,
                 timestep: int,
                 mu_w: float = 1.0,
                 mu_Y: float = 1.0,
                 mu_ch: float = 1.0,
                 mu_dch: float = 1.0,
                 mu_T: float = 1.0,
                 time_limit: int = None,
                 mip_gap: float = 0.01,
                 NumFocus: int = 3,
                 intTol: float = 1e-9,
                 feasTol: float = 1e-9,
                 threads: int = None,
                 verbose: bool = False,
                 seed: int = 123,
                 approach: str = 'centralized',
                 vehicle_groups: List[List[int]] = None,
                 rho: float = 1.0,
                 max_iterations: int = 100,
                 convergence_tol: float = 1e-3,
                 parallel_groups: bool = True,
                 max_workers: int = None,
                 store_full_history: bool = False  # NEW: Option to reduce memory
                 ):

        """Initialize the SAEV simulator with network and vehicle parameters."""
        np.random.seed(seed)
        
        # Store network parameters
        self.N = N
        self.V = V
        self.num_nodes = len(N)
        self.num_vehicles = len(V)
        
        # Convert to NumPy arrays for vectorized operations
        self.N_q = np.array(N_q, dtype=np.int32)
        self.C_qr = np.array(C_qr, dtype=np.int32)
        self.B_qr = np.array(B_qr, dtype=np.float32)
        
        self.Gamma_ch = Gamma_ch
        self.Gamma_dch = Gamma_dch
        self.e_min = e_min
        self.e_max = e_max
        self.T = T
        self.timestep = timestep
        
        # Pre-compute travel time matrix in timesteps (vectorized)
        self.travel_times = np.ceil(self.C_qr / timestep).astype(np.int32)
        
        # Store objective weights
        self.mu_w = mu_w
        self.mu_Y = mu_Y
        self.mu_ch = mu_ch
        self.mu_dch = mu_dch
        self.mu_T = mu_T
        
        # Store solver parameters
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.NumFocus = NumFocus
        self.intTol = intTol
        self.feasTol = feasTol
        self.threads = threads
        self.verbose = verbose
        self.parallel_groups = parallel_groups
        self.max_workers = max_workers
        self.store_full_history = store_full_history

        # Dispatch method parameters
        self.approach = approach
        self.vehicle_groups = vehicle_groups if vehicle_groups is not None else [[v] for v in range(len(V))]
        self.rho = rho
        self.max_iterations = max_iterations
        self.convergence_tol = convergence_tol
        self.seed = seed
        
        # Initialize simulation state variables (NumPy arrays)
        self.current_time = 0
        self.w_qr = None  # NumPy array (num_nodes, num_nodes)
        self.d_qr = None  # NumPy array (num_nodes, num_nodes)
        self.x_v = None   # NumPy array (num_vehicles,)
        self.t_v = None   # NumPy array (num_vehicles,)
        self.e_v = None   # NumPy array (num_vehicles,)
        
        # Initialize persistent worker attributes
        self._persistent_workers = None
        self._persistent_task_queues = None
        self._persistent_result_queue = None
        
        # NEW: Initialize passenger tracking for waiting times (cohort-based)
        # Each queue (q,r) has a list of cohorts: [(arrival_time, count), ...]
        self.passenger_cohorts = defaultdict(list)  # (q,r) -> [(time, count), ...]
        
        # Create persistent workers if using parallel decentralized dispatch
        if not self.approach == 'centralized' and self.parallel_groups and len(self.vehicle_groups) > 1:
            print("Simulator: Creating persistent workers for all timesteps...")
            self._create_persistent_workers()
        
        # Create the optimizer
        self.optimizer = self._create_optimizer()
        
        # OPTIMIZED: Lightweight history storage
        if store_full_history:
            # Full history (memory intensive)
            self.history = {
                'time': [],
                'queue_lengths': [],
                'vehicle_locations': [],
                'vehicle_availability': [],
                'vehicle_energy': [],
                'decisions': [],
                'passenger_arrivals': [],  # NEW: arrivals per OD pair at each timestep
                'service_rates': [],       # NEW: service counts per OD pair at each timestep
                'waiting_times': []        # MODIFIED: dict of {(q,r): [wait_times]} per timestep
            }
        else:
            # Minimal history (summary stats only)
            self.history = {
                'time': [],
                'total_queue_length': [],
                'avg_energy': [],
                'passengers_served': [],
                'movements': [],
                'charging_events': [],
                'discharging_events': []
            }
        
        self.store_full_history = store_full_history
    
    def _create_persistent_workers(self):
        """Create persistent worker processes that will be reused across all timesteps."""
        from decentralized_dispatch_parallel import _dedicated_worker_loop
        
        num_groups = len(self.vehicle_groups)
        num_workers = min(self.max_workers or num_groups, num_groups)
        
        print(f"Creating {num_workers} persistent worker processes...")
        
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
        
        time.sleep(0.5)
        print(f"Created {num_workers} persistent workers")
    
    def _create_optimizer(self):
        """Create the appropriate optimizer instance with persistent workers if available."""
        if self.approach == 'centralized':
            return CentralizedDispatch(
                N=self.N,
                V=self.V,
                N_q=self.N_q.tolist(),  # Convert back to list for optimizer
                C_qr=self.C_qr.tolist(),
                B_qr=self.B_qr.tolist(),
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
        elif self.approach == 'decentralized_sp':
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
                N_q=self.N_q.tolist(),
                C_qr=self.C_qr.tolist(),
                B_qr=self.B_qr.tolist(),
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
                persistent_workers=persistent_workers
            )
        elif self.approach == 'decentralized_exact':
            persistent_workers = None
            if self._persistent_workers is not None:
                persistent_workers = (
                    self._persistent_workers,
                    self._persistent_task_queues,
                    self._persistent_result_queue
                )
            
            return DecentralizedDispatch_Serial(
                N=self.N,
                V=self.V,
                vehicle_groups=self.vehicle_groups,
                N_q=self.N_q.tolist(),
                C_qr=self.C_qr.tolist(),
                B_qr=self.B_qr.tolist(),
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
                persistent_workers=persistent_workers
            )
        
        elif self.approach == 'decentralized_sequential':
            persistent_workers = None
            if self._persistent_workers is not None:
                persistent_workers = (
                    self._persistent_workers,
                    self._persistent_task_queues,
                    self._persistent_result_queue
                )
            
            return SequentialDecentralizedDispatch(
                N=self.N,
                V=self.V,
                vehicle_groups=self.vehicle_groups,
                N_q=self.N_q.tolist(),
                C_qr=self.C_qr.tolist(),
                B_qr=self.B_qr.tolist(),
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
                persistent_workers=persistent_workers
            )
            
        elif self.approach == 'decentralized_greedy':
            persistent_workers = None
            if self._persistent_workers is not None:
                persistent_workers = (
                    self._persistent_workers,
                    self._persistent_task_queues,
                    self._persistent_result_queue
                )
            
            return GreedyDecentralizedDispatch(
                N=self.N,
                V=self.V,
                vehicle_groups=self.vehicle_groups,
                N_q=self.N_q.tolist(),
                C_qr=self.C_qr.tolist(),
                B_qr=self.B_qr.tolist(),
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
                persistent_workers=persistent_workers
            )



    def initialize_simulation(self, 
                             w_qr: List[List[int]],
                             d_qr: List[List[float]],
                             x_v: List[int],
                             t_v: List[int],
                             e_v: List[float]):
        """Initialize the simulation with starting conditions using NumPy arrays."""
        # Validate and convert to NumPy arrays
        self.w_qr = np.array(w_qr, dtype=np.int32)
        self.d_qr = np.array(d_qr, dtype=np.float32)
        self.x_v = np.array(x_v, dtype=np.int32)
        self.t_v = np.array(t_v, dtype=np.int32)
        self.e_v = np.array(e_v, dtype=np.float32)
        
        # Validate dimensions
        assert self.w_qr.shape == (self.num_nodes, self.num_nodes)
        assert self.d_qr.shape == (self.num_nodes, self.num_nodes)
        assert self.x_v.shape == (self.num_vehicles,)
        assert self.t_v.shape == (self.num_vehicles,)
        assert self.e_v.shape == (self.num_vehicles,)
        
        self.current_time = 0
        
        # NEW: Initialize cohorts for any existing passengers in initial queue
        # Assume they all arrived at time 0
        self.passenger_cohorts.clear()
        for q in range(self.num_nodes):
            for r in range(self.num_nodes):
                if q != r and self.w_qr[q, r] > 0:
                    self.passenger_cohorts[(q, r)].append((0, int(self.w_qr[q, r])))
        
        self._record_state(None)
        
        if self.verbose:
            print(f"Simulation initialized at time {self.current_time}")
            print(f"Total queue length: {self.w_qr.sum()}")
            print(f"Available vehicles: {(self.t_v == 0).sum()}")
            print(f"Average energy: {self.e_v.mean():.2f}")
    
    def simulate(self, num_steps: int):
        """Run the simulation for a specified number of time steps."""
        if self.w_qr is None:
            raise ValueError("Simulation not initialized. Call initialize_simulation first.")
        
        print(f"Starting simulation for {num_steps} time steps...")
        
        for step in range(num_steps):
            self.current_time += self.timestep
            print(f"\n--- Time {self.current_time} (Step {step+1}/{num_steps}) ---")
            
            # Solve the dispatch problem (pass lists to optimizer)
            result = self.optimizer.solve_problem(
                self.w_qr.tolist(), 
                self.d_qr.tolist(), 
                self.x_v.tolist(), 
                self.t_v.tolist(), 
                self.e_v.tolist()#,
                #self.current_time
            )
            
            # Update simulation state (vectorized) and get stats
            stats = self._update_simulation_vectorized(result)
            
            # Merge stats into result for recording
            result['arrivals'] = stats['arrivals']
            result['service_counts'] = stats['service_counts']
            result['waiting_times'] = stats['waiting_times']
            
            # Record state
            self._record_state(result)
        
        print(f"Simulation completed after {num_steps} time steps.")
        return self.history
    
    def _update_simulation_vectorized(self, result: Dict):
        """Vectorized simulation update using NumPy operations."""
        y_decisions = result['y']
        Y_decisions = result['Y']
        Y_star_decisions = result['Y_star']
        gamma_ch_decisions = result['gamma_ch']
        gamma_dch_decisions = result['gamma_dch']
        
        # Track statistics
        stats = {
            'movements': 0,
            'passengers': 0,
            'charging': 0,
            'discharging': 0
        }
        
        # NEW: Track service rates per OD pair (using y, not Y)
        service_counts = {}  # (q,r) -> count of y movements (potential service)
        waiting_times_by_od = {}   # MODIFIED: {(q,r): [wait_times]} for served passengers
        
        # Get available vehicles mask
        available_mask = (self.t_v == 0)

        # Decrement availability timers (vectorized)
        self.t_v = np.maximum(0, self.t_v - 1)
        
        # Process each vehicle decision
        for v in np.where(available_mask)[0]:
            current_node = self.x_v[v]
            vehicle_moved = False
            
            # Check for movements
            for (vid, q, r), value in y_decisions.items():
                if vid == v and value == 1 and q == current_node:
                    # NEW: Count this as a potential service for OD pair (q,r)
                    service_counts[(q, r)] = service_counts.get((q, r), 0) + 1
                    
                    # Determine if passenger service
                    has_passenger = Y_decisions.get((v, q, r), 0) == 1
                    is_current = Y_star_decisions.get((v, q, r), 0) == 1
                    
                    # Update queue if current passenger
                    if has_passenger and is_current:
                        if self.w_qr[q, r] > 0:
                            self.w_qr[q, r] -= 1
                            stats['passengers'] += 1
                            
                            # MODIFIED: Calculate waiting time and store by OD pair
                            if (q, r) in self.passenger_cohorts and self.passenger_cohorts[(q, r)]:
                                # Serve from oldest cohort (FIFO)
                                oldest_cohort_time, oldest_cohort_count = self.passenger_cohorts[(q, r)][0]
                                # Waiting time = time when served - time when arrived
                                wait_time = self.current_time - oldest_cohort_time
                                
                                # Store waiting time by OD pair
                                if (q, r) not in waiting_times_by_od:
                                    waiting_times_by_od[(q, r)] = []
                                waiting_times_by_od[(q, r)].append(wait_time)
                                
                                # Decrement cohort count
                                if oldest_cohort_count > 1:
                                    self.passenger_cohorts[(q, r)][0] = (oldest_cohort_time, oldest_cohort_count - 1)
                                else:
                                    # Remove empty cohort
                                    self.passenger_cohorts[(q, r)].pop(0)
                            else:
                                # Edge case: serving from queue but no cohort tracked (shouldn't happen in normal operation)
                                print(f"Warning: Served passenger from ({q},{r}) but no cohort exists")
                        else:
                            print(f"Warning: Vehicle {v} attempted to pick up passenger from empty queue {q}->{r}")
                            continue  # Skip if queue empty
                    
                    # Execute movement (vectorized)
                    self.t_v[v] = self.travel_times[q, r] - 1
                    self.x_v[v] = r
                    self.e_v[v] -= self.B_qr[q, r]
                    self.e_v[v] = max(self.e_min, self.e_v[v])
                    
                    vehicle_moved = True
                    stats['movements'] += 1
                    break
            
            # Process charging/discharging if not moved
            if not vehicle_moved:
                for (vid, q), rate in gamma_ch_decisions.items():
                    if vid == v and q == current_node and rate > 0:
                        energy_gain = rate * self.Gamma_ch
                        self.e_v[v] = min(self.e_max, self.e_v[v] + energy_gain)
                        stats['charging'] += 1
                        break
                
                for (vid, q), rate in gamma_dch_decisions.items():
                    if vid == v and q == current_node and rate > 0:
                        energy_loss = rate * self.Gamma_dch
                        self.e_v[v] = max(self.e_min, self.e_v[v] - energy_loss)
                        stats['discharging'] += 1
                        print(f"  Vehicle {v} DISCHARGED at node {q}: -{energy_loss:.2f} kWh (rate={rate:.4f})")
                        break
        
        # IMPORTANT: Generate new arrivals AFTER serving passengers
        # This ensures waiting time calculation is correct:
        # - Passengers arriving NOW (at current_time) will be served in FUTURE timesteps
        # - Their waiting time = (future_time - current_time)
        new_arrivals = np.random.poisson(self.d_qr * self.timestep)
        self.w_qr += new_arrivals.astype(np.int32)
        
        # NEW: Track arrivals per OD pair and add to cohorts
        # These passengers arrive at current_time and will wait until served
        arrivals_dict = {}
        for q in range(self.num_nodes):
            for r in range(self.num_nodes):
                if q != r and new_arrivals[q, r] > 0:
                    arrivals_dict[(q, r)] = int(new_arrivals[q, r])
                    # Add new cohort of passengers arriving at current_time
                    self.passenger_cohorts[(q, r)].append((self.current_time, int(new_arrivals[q, r])))
        
        # Store in stats for recording
        stats['arrivals'] = arrivals_dict
        stats['service_counts'] = service_counts  # Now counts all y=1 movements per OD pair
        stats['waiting_times'] = waiting_times_by_od  # MODIFIED: dict of {(q,r): [wait_times]}
        
        #if self.verbose:
        print(f"Movements: {stats['movements']}, "
                f"Passengers: {stats['passengers']}, "
                f"Charging: {stats['charging']}, "
                f"Discharging: {stats['discharging']}")
        print(f"Available vehicles: {available_mask.sum()}, Total queue: {self.w_qr.sum()}, Avg energy: {self.e_v.mean():.2f}")
        
        return stats
    
    def update_simulation(self, y, Y, Y_star, gamma_ch, gamma_dch):
        """Legacy method - calls vectorized version."""
        result = {
            'y': y, 'Y': Y, 'Y_star': Y_star,
            'gamma_ch': gamma_ch, 'gamma_dch': gamma_dch
        }
        return self._update_simulation_vectorized(result)
    
    def _record_state(self, decisions):
        """Record the current simulation state (optimized for memory)."""
        self.history['time'].append(self.current_time)
        
        if self.store_full_history:
            # Full history storage
            self.history['queue_lengths'].append(self.w_qr.copy())
            self.history['vehicle_locations'].append(self.x_v.copy())
            self.history['vehicle_availability'].append(self.t_v.copy())
            self.history['vehicle_energy'].append(self.e_v.copy())
            self.history['decisions'].append(decisions)
            
            # MODIFIED: Record arrivals, service rates, and waiting times by OD pair
            if decisions and 'arrivals' in decisions:
                self.history['passenger_arrivals'].append(decisions['arrivals'].copy())
                self.history['service_rates'].append(decisions['service_counts'].copy())
                self.history['waiting_times'].append(decisions['waiting_times'].copy())  # Now dict of {(q,r): [wait_times]}
            else:
                self.history['passenger_arrivals'].append({})
                self.history['service_rates'].append({})
                self.history['waiting_times'].append({})  # Empty dict instead of empty list
        else:
            # Minimal storage (summary statistics only)
            self.history['total_queue_length'].append(int(self.w_qr.sum()))
            self.history['avg_energy'].append(float(self.e_v.mean()))
            
            if decisions:
                self.history['passengers_served'].append(len(decisions.get('Y', {})))
                self.history['movements'].append(len(decisions.get('y', {})))
                self.history['charging_events'].append(len(decisions.get('gamma_ch', {})))
                self.history['discharging_events'].append(len(decisions.get('gamma_dch', {})))
            else:
                self.history['passengers_served'].append(0)
                self.history['movements'].append(0)
                self.history['charging_events'].append(0)
                self.history['discharging_events'].append(0)
    
    def get_summary_statistics(self):
        """Calculate summary statistics from the simulation history."""
        if not self.history['time']:
            return "No simulation history available."
        
        # Initialize cumulative trackers for plotting
        cumulative_stats = {
            'time_steps': [],
            'unserved_queue_length': [],
            'cumulative_passengers': [],
            'cumulative_charging_energy': [],
            'cumulative_discharging_energy': [],
            'cumulative_net_energy': [],
            'total_battery_energy': []
        }
        
        charging_energy = 0.0
        discharging_energy = 0.0
        cum_passengers = 0
        
        if self.store_full_history:
            # Compute from full history
            total_passengers = sum(
                len(d.get('Y', {})) for d in self.history['decisions'] if d
            )
            total_movements = sum(
                len(d.get('y', {})) for d in self.history['decisions'] if d
            )
            total_charging = sum(
                len(d.get('gamma_ch', {})) for d in self.history['decisions'] if d
            )
            total_discharging = sum(
                len(d.get('gamma_dch', {})) for d in self.history['decisions'] if d
            )
            
            # Build cumulative stats from full history
            for t in range(1, len(self.history['time'])):
                cumulative_stats['time_steps'].append(t)
                cumulative_stats['unserved_queue_length'].append(int(self.history['queue_lengths'][t].sum()))
                
                if self.history['decisions'][t]:
                    decisions = self.history['decisions'][t]
                    cum_passengers += len(decisions.get('Y', {}))
                    
                    charging_energy += sum(rate * self.Gamma_ch for rate in decisions.get('gamma_ch', {}).values())
                    discharging_energy += sum(rate * self.Gamma_dch for rate in decisions.get('gamma_dch', {}).values())
                
                cumulative_stats['cumulative_passengers'].append(cum_passengers)
                cumulative_stats['cumulative_charging_energy'].append(charging_energy)
                cumulative_stats['cumulative_discharging_energy'].append(discharging_energy)
                cumulative_stats['cumulative_net_energy'].append(charging_energy - discharging_energy)
                cumulative_stats['total_battery_energy'].append(float(self.history['vehicle_energy'][t].sum()))
            
            # Extract arrays
            avg_queue = [q.sum() / (self.num_nodes * (self.num_nodes - 1)) 
                        for q in self.history['queue_lengths']]
            avg_energy = [e.mean() for e in self.history['vehicle_energy']]
        else:
            # Use pre-computed summaries
            total_passengers = sum(self.history['passengers_served'])
            total_movements = sum(self.history['movements'])
            total_charging = sum(self.history['charging_events'])
            total_discharging = sum(self.history['discharging_events'])
            
            # Build cumulative stats from minimal history
            for t in range(1, len(self.history['time'])):
                cumulative_stats['time_steps'].append(t)
                cumulative_stats['unserved_queue_length'].append(self.history['total_queue_length'][t])
                
                cum_passengers += self.history['passengers_served'][t]
                cumulative_stats['cumulative_passengers'].append(cum_passengers)
                
                # Approximate energy from event counts
                charging_energy += self.history['charging_events'][t] * self.Gamma_ch
                discharging_energy += self.history['discharging_events'][t] * self.Gamma_dch
                
                cumulative_stats['cumulative_charging_energy'].append(charging_energy)
                cumulative_stats['cumulative_discharging_energy'].append(discharging_energy)
                cumulative_stats['cumulative_net_energy'].append(charging_energy - discharging_energy)
                cumulative_stats['total_battery_energy'].append(self.history['avg_energy'][t] * self.num_vehicles)
            
            avg_queue = [q / (self.num_nodes * (self.num_nodes - 1)) 
                        for q in self.history['total_queue_length']]
            avg_energy = self.history['avg_energy']
        
        num_steps = len(self.history['time']) - 1
        
        return {
            'total_time_steps': num_steps,
            'total_movements': total_movements,
            'total_passengers_served': total_passengers,
            'total_charging_events': total_charging,
            'total_discharging_events': total_discharging,
            'total_empty_movements': total_movements - total_passengers,
            'avg_passengers_per_step': total_passengers / num_steps if num_steps > 0 else 0,
            'avg_movements_per_step': total_movements / num_steps if num_steps > 0 else 0,
            'passenger_service_rate': total_passengers / total_movements if total_movements > 0 else 0,
            'avg_queue_lengths': avg_queue,
            'avg_energy_levels': avg_energy,
            'final_queue_length': self.history['total_queue_length'][-1] if not self.store_full_history else self.history['queue_lengths'][-1].sum(),
            'final_avg_energy': self.history['avg_energy'][-1] if not self.store_full_history else self.history['vehicle_energy'][-1].mean(),
            'cumulative_stats': cumulative_stats  # ADDED for plotting compatibility
        }
    
    def __del__(self):
        """Cleanup persistent workers when simulator is destroyed."""
        self._shutdown_workers()

    def close(self):
        """Explicitly shutdown persistent workers."""
        self._shutdown_workers()
    
    def _shutdown_workers(self):
        """Shutdown persistent workers."""
        if hasattr(self, '_persistent_workers') and self._persistent_workers is not None:
            print("Simulator: Shutting down persistent workers...")
            for task_queue in self._persistent_task_queues:
                task_queue.put(None)
            
            for worker in self._persistent_workers:
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.terminate()
            
            self._persistent_workers = None
            self._persistent_task_queues = None
            self._persistent_result_queue = None
            print("Simulator: Workers shut down")