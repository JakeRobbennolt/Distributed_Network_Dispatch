from Decentralized.vehicle_shortest_path_linearized import VehicleGroupSubproblem  #vehicles.py for optimization-based, vehicle.py for shortest-path 
from Decentralized.tnc import TNCCoordinator
from Decentralized.charging_stations import ChargingStationOperator
import math
import numpy as np
from typing import Dict, List, Tuple, Set
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed  # Changed from ThreadPoolExecutor
import threading
import os
import multiprocessing
import pickle
import queue
import time

# Module-level storage for subproblems (persistent across ADMM iterations within a timestep)
_worker_subproblems = {}

def _dedicated_worker_loop(worker_id, task_queue, result_queue):
    """
    Dedicated worker process that processes tasks from its queue.
    OPTIMIZED: Minimize data transfers, cache cost arrays.
    """
    local_subproblems = {}
    
    # Cache full consensus state per group (persistent across iterations)
    group_consensus_state = {}
    
    print(f"Worker {worker_id} (PID {os.getpid()}) started and waiting for tasks")
    
    while True:
        try:
            task = task_queue.get()
            
            if task is None:
                print(f"Worker {worker_id} shutting down")
                break
            
            task_type = task[0]
            
            if task_type == 'INIT_MODEL':
                # Initialize/update subproblems for new timestep
                _, assigned_groups, all_subproblem_params = task
                
                for group_id in assigned_groups:
                    subproblem_params = all_subproblem_params[group_id]
                    
                    # Create the subproblem
                    subproblem = VehicleGroupSubproblem(
                        group_id=subproblem_params['group_id'],
                        vehicle_ids=subproblem_params['vehicle_ids'],
                        N=subproblem_params['N'],
                        N_q=subproblem_params['N_q'],
                        C_qr=subproblem_params['C_qr'],
                        B_qr=subproblem_params['B_qr'],
                        Gamma_ch=subproblem_params['Gamma_ch'],
                        Gamma_dch=subproblem_params['Gamma_dch'],
                        e_min=subproblem_params['e_min'],
                        e_max=subproblem_params['e_max'],
                        T=subproblem_params['T'],
                        timestep=subproblem_params['timestep'],
                        mu_w=subproblem_params['mu_w'],
                        mu_Y=subproblem_params['mu_Y'],
                        mu_ch=subproblem_params['mu_ch'],
                        mu_dch=subproblem_params['mu_dch'],
                        mu_T=subproblem_params['mu_T'],
                        rho=subproblem_params['rho'],
                        time_limit=subproblem_params['time_limit'],
                        mip_gap=subproblem_params['mip_gap'],
                        NumFocus=subproblem_params['NumFocus'],
                        intTol=subproblem_params['intTol'],
                        feasTol=subproblem_params['feasTol'],
                        threads=subproblem_params['threads'],
                        verbose=subproblem_params['verbose']
                    )
                    
                    # Build graphs for this timestep
                    subproblem.update_model_data(
                        subproblem_params['w_qr'],
                        subproblem_params['d_qr'],
                        subproblem_params['x_v'],
                        subproblem_params['t_v'],
                        subproblem_params['e_v'],
                        subproblem_params['current_time']
                    )
                    
                    local_subproblems[group_id] = subproblem
                    # Initialize consensus state cache
                    group_consensus_state[group_id] = {}
                
                result_queue.put(('INIT_COMPLETE', worker_id, None))
            
            elif task_type == 'UPDATE_RHO':
                # Update rho in all local subproblems
                _, new_rho = task
                for group_id in local_subproblems:
                    local_subproblems[group_id].rho = new_rho
                
                result_queue.put(('RHO_UPDATE_COMPLETE', worker_id, None))
            
            elif task_type == 'SOLVE':
                # Get task parameters
                _, group_id, consensus_update, z_vars, eta_vars, dual_vars, iteration = task
                
                if group_id not in local_subproblems:
                    result_queue.put(('SOLVE_RESULT', group_id, None, f"Group {group_id} not assigned to worker {worker_id}"))
                    continue
                
                # FIXED: Properly maintain full consensus state
                if iteration == 0:
                    # First iteration: full consensus provided
                    group_consensus_state[group_id] = consensus_update.copy()
                else:
                    # Subsequent iterations: merge update into cached state
                    group_consensus_state[group_id].update(consensus_update)
                
                # Use the full consensus state for solving
                full_consensus = group_consensus_state[group_id]
                
                # Solve the subproblem
                subproblem = local_subproblems[group_id]
                subproblem.update_and_solve_vehicles(
                    consensus_vars=full_consensus,
                    z_vars=z_vars,
                    eta_vars=eta_vars,
                    dual_vars=dual_vars,
                    iteration=iteration
                )
                
                # Get updated consensus variables
                group_consensus = subproblem.get_consensus_variables()
                
                # Store updated state in cache for next iteration
                group_consensus_state[group_id] = group_consensus.copy()
                
                # Send back full consensus (not sparse) to ensure main process has complete state
                result_queue.put(('SOLVE_RESULT', group_id, group_consensus, None))
            
            elif task_type == 'EXTRACT_SOLUTION':
                _, group_id = task
                
                if group_id not in local_subproblems:
                    result_queue.put(('SOLUTION_RESULT', group_id, None, f"Group {group_id} not in worker {worker_id}"))
                    continue
                
                subproblem = local_subproblems[group_id]
                solution = subproblem._extract_solution()
                
                result_queue.put(('SOLUTION_RESULT', group_id, solution, None))
            
        except Exception as e:
            result_queue.put(('ERROR', None, None, f"Worker {worker_id} error: {str(e)}"))
            import traceback
            traceback.print_exc()

class DecentralizedDispatch_Parallel:
    """
    Implements the Maximum Stability Dispatch policy for Shared Autonomous Electric Vehicles (SAEVs)
    using ADMM (Alternating Direction Method of Multipliers) for decentralized optimization.
    
    The problem is decomposed by vehicle groups, where each group solves its own subproblem
    and consensus variables are used to coordinate non-separable constraints through:
    - TNC (Transportation Network Company) for fleet-level coordination
    - Charging Station Operators for charging capacity constraints
    """
    
    def __init__(self, 
                 N: List[int],                 # Set of nodes
                 V: List[int],                 # Set of vehicles
                 vehicle_groups: List[List[int]],  # Groups of vehicles (default: individual vehicles)
                 N_q: List[int],               # Charging capacity at each node
                 C_qr: List[List[int]],        # Travel time between nodes
                 B_qr: List[List[float]],      # Energy consumption between nodes
                 Gamma_ch: float,              # Charging rate for each vehicle at each node
                 Gamma_dch: float,             # Discharging rate for each vehicle at each node
                 e_min: float,                 # Minimum energy level for each vehicle
                 e_max: float,                 # Maximum energy capacity for each vehicle
                 T: int,                       # Time horizon
                 timestep: int,                # Time step in seconds
                 mu_w: float = 1.0,            # Weight for pressure term
                 mu_Y: float = 1.0,            # Weight for passenger service value
                 mu_ch: float = 1.0,           # Weight for charging cost
                 mu_dch: float = 1.0,          # Weight for discharging benefit
                 mu_T: float = 1.0,            # Weight for time-sensitive service
                 # ADMM parameters
                 rho: float = 1.0,             # ADMM penalty parameter
                 max_iterations: int = 100,    # Maximum ADMM iterations
                 convergence_tol: float = 1e-3, # ADMM convergence tolerance
                 # Solver parameters
                 time_limit: int = None,       # Time limit for each subproblem (seconds)
                 mip_gap: float = 0.01,        # MIP gap tolerance
                 NumFocus: int = 3,            # Numeric focus for solution quality
                 intTol: float = 1e-9,         # Integer feasibility tolerance
                 feasTol: float = 1e-9,        # Feasibility tolerance
                 threads: int = None,          # Number of threads
                 verbose: bool = False,        # Whether to display solver output
                 parallel_groups: bool = True,
                 max_workers: int = None,
                 persistent_workers: tuple = None):  # NEW: (workers, task_queues, result_queue)
        """
        Initialize the Decentralized Maximum Stability Dispatch optimizer.
        
        Args:
            parallel_groups: If True, solve vehicle group subproblems in parallel
            max_workers: Maximum number of parallel workers (default: number of CPU cores)
            persistent_workers: Tuple of (workers, task_queues, result_queue) for reuse across timesteps
        """
        # Store problem parameters
        self.N = N
        self.V = V
        self.vehicle_groups = vehicle_groups

        self.N_q = N_q
        self.C_qr = C_qr
        self.B_qr = B_qr
        self.Gamma_ch = Gamma_ch
        self.Gamma_dch = Gamma_dch
        self.e_min = e_min
        self.e_max = e_max
        self.T = T
        self.timestep = timestep
        
        # Weights for objective function
        self.mu_w = mu_w
        self.mu_Y = mu_Y
        self.mu_ch = mu_ch
        self.mu_dch = mu_dch
        self.mu_T = mu_T
        
        # ADMM parameters
        self.rho = rho
        self.base_rho = rho
        self.max_iterations = max_iterations
        self.convergence_tol = convergence_tol
        
        # Solver parameters
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.NumFocus = NumFocus
        self.intTol = intTol
        self.feasTol = feasTol
        self.threads = threads
        self.verbose = verbose
        
        # OPTIMIZATION: Parallel execution parameters
        self.parallel_groups = parallel_groups
        self.max_workers = max_workers if max_workers is not None else multiprocessing.cpu_count()
        
        # Worker infrastructure - either passed in or None
        if persistent_workers is not None:
            self._workers, self._task_queues, self._result_queue = persistent_workers
            self._owns_workers = False  # Don't shutdown workers we don't own
        else:
            self._workers = []
            self._task_queues = []
            self._result_queue = None
            self._owns_workers = True  # We created them, we can shutdown
        
        self._group_to_worker = {}
        
        if self.verbose and self.parallel_groups:
            print(f"Parallel execution enabled: {self.max_workers} workers (CPU cores: {multiprocessing.cpu_count()}) for {len(vehicle_groups)} vehicle groups")
        
        # Vehicle group subproblems
        self.vehicle_subproblems = {}
        
        # ADMM variables
        self.consensus_vars = {}
        self.dual_vars = {}
        self.eta_vars = {}
        self.z_vars = {}
        
        # Coordinators
        self.tnc = None  # Transportation Network Company coordinator
        self.charging_station_operators = {}  # One operator per charging station
        
        # Build the decomposed model structure
        self._build_decomposed_model()
    
    def _build_decomposed_model(self):
        """
        Build the decomposed optimization model with vehicle group subproblems and coordinators.
        """
        # Create vehicle group subproblems
        for group_id, vehicle_group in enumerate(self.vehicle_groups):
            self.vehicle_subproblems[group_id] = VehicleGroupSubproblem(
                group_id=group_id,
                vehicle_ids=vehicle_group,
                N=self.N,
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
                time_limit=self.time_limit,
                mip_gap=self.mip_gap,
                NumFocus=self.NumFocus,
                intTol=self.intTol,
                feasTol=self.feasTol,
                threads=self.threads,
                verbose=self.verbose
            )
        
        # Create TNC coordinator (for fleet-level coordination)
        self.tnc = TNCCoordinator(
            N=self.N,
            V=self.V,
            vehicle_groups=self.vehicle_groups,
            T=self.T,
            rho=self.rho,
            time_limit=self.time_limit,
            mip_gap=self.mip_gap,
            threads=self.threads,
            verbose=self.verbose
        )
        
        # Create charging station operators (one per node with charging capacity)
        for q in range(len(self.N)):
            if self.N_q[q] > 0:  # Only create operator if there's charging capacity
                self.charging_station_operators[q] = ChargingStationOperator(
                    station_id=q,
                    charging_capacity=self.N_q[q],
                    V=self.V,
                    vehicle_groups=self.vehicle_groups,
                    T=self.T,
                    rho=self.rho,
                    time_limit=self.time_limit,
                    mip_gap=self.mip_gap,
                    threads=self.threads,
                    verbose=self.verbose
                )
        
        # Initialize ADMM variables
        self._initialize_admm_variables()
    
    def _initialize_admm_variables(self):
        """
        Initialize ADMM consensus and dual variables.
        """
        # Initialize consensus variables z^g for each vehicle group
        for group_id in range(len(self.vehicle_groups)):
            self.consensus_vars[group_id] = {}
            vehicle_group = self.vehicle_groups[group_id]
            
            # Initialize consensus variables for each vehicle in group
            for v in vehicle_group:
                # TNC consensus variables - Y_star_tot (NEW) and Y (unchanged)
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r:
                            # Y_star_tot - total over all timesteps (replaces individual Y_star timesteps)
                            self.consensus_vars[group_id][('Y_star_tot', v, q, r)] = 0.0
                            
                            # Y - still individual timesteps
                            for tau in range(self.T + 1):
                                self.consensus_vars[group_id][('Y', v, q, r, tau)] = 0.0
                
                # Charging station consensus variables (for charging capacity coordination)
                for q in range(len(self.N)):
                    for tau in range(self.T + 1):
                        self.consensus_vars[group_id][('gamma_hat_ch_dch', v, q, tau)] = 0.0
        
        # Initialize z_vars (averaged consensus variables) for coordinators
        self.z_vars = {
            'tnc': {},
            'charging_stations': {}
        }
        
        # TNC z_vars - Y_star_tot (NEW) and Y (unchanged)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    # Y_star_tot - total variables (replaces individual timestep Y_star)
                    self.z_vars['tnc'][('Y_star_tot', q, r)] = 0.0
                    
                    # Y - still individual timesteps
                    for tau in range(self.T + 1):
                        self.z_vars['tnc'][('Y', q, r, tau)] = 0.0
        
        # Charging station z_vars (averaged charging variables)
        for q in range(len(self.N)):
            if self.N_q[q] > 0:
                self.z_vars['charging_stations'][q] = {}
                for tau in range(self.T + 1):
                    self.z_vars['charging_stations'][q][('gamma_hat_ch_dch', tau)] = 0.0
        
        # Initialize dual variables u (separated by coordinator type)
        self.dual_vars = {
            'tnc': {},
            'charging_stations': {}
        }
        
        # TNC dual variables - Y_star_tot (NEW) and Y (unchanged)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    # Y_star_tot dual variables
                    self.dual_vars['tnc'][('Y_star_tot', q, r)] = 0.0
                    
                    # Y dual variables - still individual timesteps
                    for tau in range(self.T + 1):
                        self.dual_vars['tnc'][('Y', q, r, tau)] = 0.0
        
        # Charging station dual variables (for charging capacity constraints)
        for q in range(len(self.N)):
            if self.N_q[q] > 0:
                self.dual_vars['charging_stations'][q] = {}
                for tau in range(self.T + 1):
                    self.dual_vars['charging_stations'][q][('gamma_hat_ch_dch', tau)] = 0.0
        
        # Initialize eta variables (consensus coordinator variables)
        self.eta_vars = {
            'tnc': {},
            'charging_stations': {}
        }
        
        # TNC eta variables - Y_star_tot (NEW) and Y (unchanged)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    # Y_star_tot eta variables
                    self.eta_vars['tnc'][('Y_star_tot', q, r)] = 0.0
                    
                    # Y eta variables - still individual timesteps
                    for tau in range(self.T + 1):
                        self.eta_vars['tnc'][('Y', q, r, tau)] = 0.0
        
        # Charging station eta variables
        for q in range(len(self.N)):
            if self.N_q[q] > 0:
                self.eta_vars['charging_stations'][q] = {}
                for tau in range(self.T + 1):
                    self.eta_vars['charging_stations'][q][('gamma_hat_ch_dch', tau)] = 0.0
    
    def solve_problem(self, 
                     w_qr: List[List[int]],      # Current queue lengths
                     d_qr: List[List[float]],    # Predicted future demand
                     x_v: List[int],             # Current or future vehicle locations
                     t_v: List[int],             # Time until vehicle is available at location x_v
                     e_v: List[float],           # Current energy levels
                     current_time: int = 0):
        """
        Solve the decentralized optimization problem using ADMM.
        OPTIMIZED: Batch worker communication, reduce data transfers.
        
        Args:
            w_qr: Current queue lengths for each origin-destination pair
            d_qr: Predicted future demand for each origin-destination pair
            x_v: Current location (node) of each vehicle, or future location if t_v > 0
            t_v: Time until each vehicle is available at location x_v (0 if already available)
            e_v: Current energy level of each vehicle
            
        Returns:
            Dictionary with optimal decisions and ADMM convergence information
        """
        print("Starting ADMM iterations...")
        
        # Store problem data
        self.w_qr = w_qr
        self.d_qr = d_qr
        self.x_v = x_v
        self.t_v = t_v
        self.e_v = e_v
        
        self.rho = self.base_rho
        self._update_rho_in_subproblems()

        if self.parallel_groups and len(self.vehicle_groups) > 1:
            if not self._workers:
                print("WARNING: Creating workers in solve_problem (should be passed from simulator)")
                self._create_workers()
            
            print("Using persistent worker processes...")
            start_time = time.time()
            
            # Prepare subproblem parameters (OPTIMIZED: reuse numpy arrays)
            all_subproblem_params = {}
            for group_id in range(len(self.vehicle_groups)):
                subproblem = self.vehicle_subproblems[group_id]
                
                all_subproblem_params[group_id] = {
                    'group_id': subproblem.group_id,
                    'vehicle_ids': subproblem.vehicle_ids,
                    'N': subproblem.N,
                    'N_q': subproblem.N_q,
                    'C_qr': subproblem.C_qr,
                    'B_qr': subproblem.B_qr,
                    'Gamma_ch': subproblem.Gamma_ch,
                    'Gamma_dch': subproblem.Gamma_dch,
                    'e_min': subproblem.e_min,
                    'e_max': subproblem.e_max,
                    'T': subproblem.T,
                    'timestep': subproblem.timestep,
                    'mu_w': subproblem.mu_w,
                    'mu_Y': subproblem.mu_Y,
                    'mu_ch': subproblem.mu_ch,
                    'mu_dch': subproblem.mu_dch,
                    'mu_T': subproblem.mu_T,
                    'rho': subproblem.rho,
                    'time_limit': None,
                    'mip_gap': 0.01,
                    'NumFocus': 3,
                    'intTol': 1e-9,
                    'feasTol': 1e-9,
                    'threads': 1,
                    'verbose': subproblem.verbose,
                    'w_qr': w_qr,
                    'd_qr': d_qr,
                    'x_v': x_v,
                    't_v': t_v,
                    'e_v': e_v,
                    'current_time': current_time
                }
            
            # Worker assignments
            num_groups = len(self.vehicle_groups)
            num_workers = len(self._workers)
            
            worker_assignments = [[] for _ in range(num_workers)]
            for group_id in range(num_groups):
                worker_id = group_id % num_workers
                worker_assignments[worker_id].append(group_id)
            
            self._group_to_worker = {}
            for worker_id, assigned_groups in enumerate(worker_assignments):
                for group_id in assigned_groups:
                    self._group_to_worker[group_id] = worker_id
            
            # Send INIT_MODEL tasks
            for worker_id in range(num_workers):
                task = ('INIT_MODEL', worker_assignments[worker_id], all_subproblem_params)
                self._task_queues[worker_id].put(task)
            
            # Wait for initialization
            for _ in range(num_workers):
                msg_type, worker_id, error = self._result_queue.get()
                if msg_type != 'INIT_COMPLETE':
                    raise RuntimeError(f"Worker initialization failed: {error}")
            
            elapsed = time.time() - start_time
            if self.verbose:
                print(f"Worker model initialization completed in {elapsed:.3f}s")
            
            # Update TNC queue constraints ONCE
            self.tnc.update_queue_constraints(w_qr, d_qr)

            # ADMM main loop with optimizations
            for iteration in range(self.max_iterations):
                print(f"ADMM Iteration {iteration + 1}/{self.max_iterations}")
                iter_start = time.time()
                
                # OPTIMIZED: Update vehicle subproblems with batched communication
                self._update_vehicle_subproblems_dedicated_optimized(iteration)
                vehicle_time = time.time() - iter_start
                
                coord_start = time.time()
                # Update coordinators
                self._update_tnc_coordinator()
                self._update_charging_station_operators()
                
                # Update dual variables
                self._update_tnc_dual_variables()        
                self._update_charging_station_dual_variables()
                coord_time = time.time() - coord_start
                
                print(f"  Vehicle updates: {vehicle_time:.3f}s | Coordinators: {coord_time:.3f}s")

                # Check convergence
                if self._check_convergence(iteration):
                    print(f"ADMM converged after {iteration + 1} iterations")
                    break
            else:
                print(f"ADMM reached maximum iterations ({self.max_iterations})")
            
            self._used_parallel = True
        
        else:
            # Sequential update
            for group_id in range(len(self.vehicle_groups)):
                print(f"Updating model data for vehicle group {group_id}...")
                self.vehicle_subproblems[group_id].update_model_data(w_qr, d_qr, x_v, t_v, e_v, current_time)

            self.tnc.update_queue_constraints(w_qr, d_qr)

            for iteration in range(self.max_iterations):
                print(f"ADMM Iteration {iteration + 1}/{self.max_iterations}")
                
                self._update_vehicle_subproblems(iteration)
                self._update_tnc_coordinator()
                self._update_charging_station_operators()
                self._update_tnc_dual_variables()        
                self._update_charging_station_dual_variables()

                if self._check_convergence(iteration):
                    print(f"ADMM converged after {iteration + 1} iterations")
                    break
            else:
                print(f"ADMM reached maximum iterations ({self.max_iterations})")
        
        # Extract and return results
        return self._extract_admm_results()
    
    def _create_workers(self):
        """Create worker processes (fallback if not passed from simulator)."""
        num_groups = len(self.vehicle_groups)
        num_workers = min(self.max_workers, num_groups)
        
        print(f"Creating {num_workers} worker processes...")
        
        # Create queues and workers
        self._result_queue = multiprocessing.Queue()
        self._task_queues = []
        self._workers = []
        
        for worker_id in range(num_workers):
            task_queue = multiprocessing.Queue()
            self._task_queues.append(task_queue)
            
            worker = multiprocessing.Process(
                target=_dedicated_worker_loop,
                args=(worker_id, task_queue, self._result_queue)
            )
            worker.start()
            self._workers.append(worker)
        
        time.sleep(0.5)  # Wait for workers to be ready
    
    def _update_vehicle_subproblems_dedicated_optimized(self, iteration):
        """
        OPTIMIZED: Update vehicle subproblems with minimal data transfers.
        - Only send changed consensus variables to reduce serialization overhead
        - Workers maintain full state internally
        - Returns always include full consensus for main process
        """
        num_groups = len(self.vehicle_groups)
        
        # OPTIMIZATION: Pre-compute which consensus variables changed (send delta to workers)
        if iteration > 0 and hasattr(self, '_prev_consensus'):
            # Only send deltas for changed variables to reduce transfer size
            consensus_deltas = {}
            for group_id in range(num_groups):
                delta = {}
                for key, value in self.consensus_vars[group_id].items():
                    prev_val = self._prev_consensus.get(group_id, {}).get(key, 0.0)
                    if abs(value - prev_val) > 1e-9:
                        delta[key] = value
                
                # If no changes, send empty dict (worker will use cached state)
                consensus_deltas[group_id] = delta
                
                if self.verbose and iteration <= 2:
                    print(f"  Group {group_id}: Sending {len(delta)}/{len(self.consensus_vars[group_id])} changed vars")
        else:
            # First iteration: send full consensus
            consensus_deltas = {gid: self.consensus_vars[gid].copy() for gid in range(num_groups)}
        
        # Store current consensus for next iteration's delta computation
        self._prev_consensus = copy.deepcopy(self.consensus_vars)
        
        # OPTIMIZATION: Batch submit all tasks first, then collect
        for group_id in range(num_groups):
            worker_id = self._group_to_worker[group_id]
            
            # Send delta update (workers maintain full state internally)
            task = ('SOLVE', group_id, consensus_deltas[group_id], 
                   self.z_vars, self.eta_vars, self.dual_vars, iteration)
            self._task_queues[worker_id].put(task)
        
        # Collect results (workers return FULL consensus, not sparse)
        for _ in range(num_groups):
            try:
                msg_type, group_id, group_consensus, error = self._result_queue.get(timeout=120)
                
                if msg_type != 'SOLVE_RESULT' or error:
                    raise RuntimeError(error or f"Unexpected message: {msg_type}")
                
                # Update with full consensus from worker (not a sparse update)
                self.consensus_vars[group_id] = group_consensus
                
                # Also update main process subproblem for result extraction
                self.vehicle_subproblems[group_id].consensus_vars = group_consensus
                
            except queue.Empty:
                raise RuntimeError(f"Timeout waiting for results")
    
    def _update_vehicle_subproblems(self, iteration):
        """
        Update all vehicle group subproblems (z-update step).
        Sequential execution (for non-parallel mode).
        """
        # Sequential execution (for non-parallel mode)
        for group_id in range(len(self.vehicle_groups)):
            self.vehicle_subproblems[group_id].update_and_solve_vehicles(
                consensus_vars=self.consensus_vars,
                z_vars=self.z_vars,
                eta_vars=self.eta_vars,
                dual_vars=self.dual_vars,
                iteration=iteration
            )
            # Update consensus variables with new solution
            self.consensus_vars[group_id] = self.vehicle_subproblems[group_id].get_consensus_variables()
    
    def _update_tnc_coordinator(self):
        """
        Update the TNC coordinator for fleet-level constraints.
        First compute z_bar (averaged consensus variables), then update TNC.
        """
        # Compute z_bar: average of consensus variables across all vehicle groups for TNC variables
        z_bar_tnc = {}
        
        # For Y_star_tot variables (NEW) - compute average across all groups
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    # Y_star_tot variables - sum across all vehicles and groups
                    y_star_tot_sum = 0.0
                    total_vehicles = 0
                    
                    for v in range(len(self.V)):
                        for group_id in range(len(self.vehicle_groups)):
                            if v in self.vehicle_groups[group_id]:
                                key = ('Y_star_tot', v, q, r)
                                y_star_tot_sum += self.consensus_vars[group_id].get(key, 0.0)
                                total_vehicles += 1
                                break  # Vehicle found in this group, move to next vehicle
                        
                    # Store averaged value
                    z_bar_key = ('Y_star_tot', q, r)
                    z_bar_tnc[z_bar_key] = y_star_tot_sum / max(total_vehicles, 1)
        
        # For Y variables (UNCHANGED) - still individual timesteps
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T + 1):
                        # Y variables - same pattern as before
                        y_sum = 0.0
                        total_vehicles_y = 0
                        
                        for v in range(len(self.V)):
                            for group_id in range(len(self.vehicle_groups)):
                                if v in self.vehicle_groups[group_id]:
                                    key = ('Y', v, q, r, tau)
                                    y_sum += self.consensus_vars[group_id].get(key, 0.0)
                                    total_vehicles_y += 1
                                    break
            
                        z_bar_key_y = ('Y', q, r, tau)
                        z_bar_tnc[z_bar_key_y] = y_sum / max(total_vehicles_y, 1)
        
        # Update z_vars for TNC with the computed averages
        self.z_vars['tnc'] = z_bar_tnc
        
        # Now update TNC coordinator with the averaged values and dual variables
        self.tnc.update_and_solve_TNC(z_bar_tnc, self.dual_vars['tnc'])
        
        # Update TNC eta variables with the solution from coordinator
        self.eta_vars['tnc'] = self.tnc.get_eta_variables_TNC()
    
    def _update_charging_station_operators(self):
        """
        Update all charging station operators for charging capacity constraints.
        """
        for q in range(len(self.N)):
            if q in self.charging_station_operators:
                # Compute average of consensus variables for this charging station
                z_avg_station = {}
                
                for tau in range(self.T + 1):
                    # Sum gamma_hat_ch_dch across all vehicles for this station and time
                    gamma_sum = 0.0
                    total_vehicles = 0
                    
                    for v in range(len(self.V)):
                        for group_id in range(len(self.vehicle_groups)):
                            if v in self.vehicle_groups[group_id]:
                                consensus_key = ("gamma_hat_ch_dch", v, q, tau)
                                gamma_sum += self.consensus_vars[group_id].get(consensus_key, 0.0)
                                total_vehicles += 1
                                break  # Vehicle found in this group, move to next vehicle
            
                    # Store averaged value in the format expected by charging station operator
                    key = ("gamma_hat_ch_dch", tau)
                    z_avg_station[key] = gamma_sum / max(total_vehicles, 1)
                
                # Update z_vars for this charging station with the computed averages
                self.z_vars['charging_stations'][q] = z_avg_station
            
                
                # Update charging station operator
                self.charging_station_operators[q].update_and_solve_charging_station(
                    z_avg_station, 
                    self.dual_vars['charging_stations'][q]
                )
                
                # Update charging station eta variables
                self.eta_vars['charging_stations'][q] = self.charging_station_operators[q].get_eta_variables_charging_stations()
    
    def _update_tnc_dual_variables(self):
        """
        Update dual variables for TNC coordinator.
        """
        # Update dual variables for Y_star_tot variables (NEW)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    key = ('Y_star_tot', q, r)
                    
                    # Get z_val from averaged consensus variables
                    z_val = self.z_vars['tnc'].get(key, 0.0)
                    
                    # Update dual variable: u_{k+1} = u_k + z_{k+1} - eta_{k+1}
                    if key not in self.dual_vars['tnc']:
                        self.dual_vars['tnc'][key] = 0.0
                    self.dual_vars['tnc'][key] += z_val - self.eta_vars['tnc'].get(key, 0.0)
        
        # Update dual variables for Y variables (UNCHANGED - still individual timesteps)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T + 1):
                        key = ('Y', q, r, tau)
                        
                        # Get z_val from averaged consensus variables
                        z_val = self.z_vars['tnc'].get(key, 0.0)
                        
                        # Update dual variable: u_{k+1} = u_k + z_{k+1} - eta_{k+1}
                        if key not in self.dual_vars['tnc']:
                            self.dual_vars['tnc'][key] = 0.0
                        self.dual_vars['tnc'][key] += z_val - self.eta_vars['tnc'].get(key, 0.0)
    
    def _update_charging_station_dual_variables(self):
        """
        Update dual variables for charging station operators.
        """
        for q in range(len(self.N)):
            if q in self.charging_station_operators:
                for tau in range(self.T + 1):
                    key = ("gamma_hat_ch_dch", tau)
                    
                    # Get z_val from averaged consensus variables (same pattern as TNC)
                    z_val = self.z_vars['charging_stations'][q].get(key, 0.0)
                    
                    # Update dual variable: u_{k+1} = u_k + z_{k+1} - eta_{k+1}
                    if key not in self.dual_vars['charging_stations'][q]:
                        self.dual_vars['charging_stations'][q][key] = 0.0
                    self.dual_vars['charging_stations'][q][key] += (
                        z_val - self.eta_vars['charging_stations'][q].get(key, 0.0)
                    )

    def _check_convergence(self, iteration):
        """
        Check ADMM convergence based on primal and dual residuals.
        Adaptively update rho to balance primal and dual residuals (conservative for MILP).
        """
        # Compute primal residual: ||z_avg - eta||
        primal_residual_squared = 0.0
        
        # TNC primal residual
        for key, z_val in self.z_vars['tnc'].items():
            eta_val = self.eta_vars['tnc'].get(key, 0.0)
            residual = abs(z_val - eta_val)
            primal_residual_squared += residual ** 2
        
        # Charging station primal residuals
        for q in self.z_vars['charging_stations']:
            for key, z_val in self.z_vars['charging_stations'][q].items():
                eta_val = self.eta_vars['charging_stations'][q].get(key, 0.0)
                residual = abs(z_val - eta_val)
                primal_residual_squared += residual ** 2
        
        primal_residual = math.sqrt(primal_residual_squared)
        
        # Compute dual residual: ||eta_new - eta_old||
        dual_residual_squared = 0.0
        
        if hasattr(self, 'prev_eta_vars'):
            # TNC dual residual
            for key, eta_val in self.eta_vars['tnc'].items():
                prev_eta_val = self.prev_eta_vars['tnc'].get(key, 0.0)
                dual_residual_squared += (eta_val - prev_eta_val) ** 2
            
            # Charging station dual residuals
            for q in self.eta_vars['charging_stations']:
                for key, eta_val in self.eta_vars['charging_stations'][q].items():
                    prev_eta_val = self.prev_eta_vars['charging_stations'][q].get(key, 0.0)
                    dual_residual_squared += (eta_val - prev_eta_val) ** 2
        
        dual_residual = math.sqrt(dual_residual_squared)
        
        # Store current eta_vars for next iteration's dual residual computation
        self.prev_eta_vars = copy.deepcopy(self.eta_vars)
        
        print(f"  Primal residual: {primal_residual:.6f}")
        print(f"  Dual residual: {dual_residual:.6f}")
        print(f"  Current rho: {self.rho:.4f}")
        
        # Conservative adaptive rho scaling for MILP subproblems
        # Only adjust every 5 iterations and use smaller scaling factors
        if iteration > 0 and iteration % 5 == 0 and hasattr(self, 'prev_eta_vars'):
            old_rho = self.rho
            
            # More conservative: only adjust if residuals differ by factor of 50
            # Use smaller scaling factor (1.5x instead of 2x)
            if primal_residual > 100 * dual_residual and primal_residual > self.convergence_tol:
                self.rho *= 1.2
                print(f"  Increasing rho: {old_rho:.4f} -> {self.rho:.4f}")
                self._update_rho_in_subproblems()
            elif dual_residual > 100 * primal_residual and dual_residual > self.convergence_tol:
                self.rho /= 1.2
                print(f"  Decreasing rho: {old_rho:.4f} -> {self.rho:.4f}")
                self._update_rho_in_subproblems()
                
        # Check both primal and dual residuals for convergence
        converged = (primal_residual < self.convergence_tol and 
                dual_residual < self.convergence_tol)

        return converged and iteration >= 1

    def _update_rho_in_subproblems(self):
        """
        Update rho parameter in all vehicle subproblems and coordinators.
        For parallel execution, this updates the worker processes.
        """
        # Update vehicle subproblems
        for group_id in range(len(self.vehicle_groups)):
            self.vehicle_subproblems[group_id].rho = self.rho
        
        # Update TNC coordinator
        self.tnc.rho = self.rho
        
        # Update charging station operators
        for q in self.charging_station_operators:
            self.charging_station_operators[q].rho = self.rho
        
        # For parallel execution, update workers
        if hasattr(self, '_workers') and self._workers:
            # Send rho update to all workers
            for worker_id in range(len(self._workers)):
                task = ('UPDATE_RHO', self.rho)
                self._task_queues[worker_id].put(task)
            
            # Wait for acknowledgment from all workers
            for _ in range(len(self._workers)):
                msg_type, worker_id, error = self._result_queue.get()
                if msg_type != 'RHO_UPDATE_COMPLETE':
                    print(f"Warning: Worker {worker_id} rho update failed")

    def _extract_admm_results(self):
        """
        Extract the final ADMM results from all vehicle group subproblems.
        For parallel execution, requests full solutions from worker processes.
        """
        # Combine results from all vehicle group subproblems
        combined_results = {
            'status': 'optimal',
            'objective_value': 0.0,
            'y': {},
            'Y': {},
            'Y_star': {},
            'gamma_ch': {},
            'gamma_dch': {},
            'admm_info': {
                'consensus_vars': self.consensus_vars,
                'eta_vars': self.eta_vars,
                'dual_vars': self.dual_vars
            }
        }
        
        # Extract decisions from each vehicle group subproblem
        if hasattr(self, '_used_parallel') and self._used_parallel:
            # Parallel execution - request solutions from workers
            print("Extracting solutions from worker processes...")
            
            num_groups = len(self.vehicle_groups)
            
            # Send EXTRACT_SOLUTION tasks to workers
            for group_id in range(num_groups):
                worker_id = self._group_to_worker[group_id]
                task = ('EXTRACT_SOLUTION', group_id)
                self._task_queues[worker_id].put(task)
            
            # Collect solutions
            for _ in range(num_groups):
                msg_type, group_id, solution, error = self._result_queue.get()
                
                if msg_type != 'SOLUTION_RESULT' or error:
                    raise RuntimeError(error or f"Failed to extract solution for group {group_id}")
                
                # Merge solution into combined results
                combined_results['objective_value'] += solution.get('objective_value', 0.0)
                
                for decision_type in ['y', 'Y', 'Y_star', 'gamma_ch', 'gamma_dch']:
                    for key, value in solution.get(decision_type, {}).items():
                        combined_results[decision_type][key] = value
        else:
            # Sequential execution - extract from main process subproblems
            for group_id in range(len(self.vehicle_groups)):
                group_results = self.vehicle_subproblems[group_id]._extract_solution()
                
                # Add group's contribution to objective
                combined_results['objective_value'] += group_results.get('objective_value', 0.0)
                
                # Merge group decisions
                for decision_type in ['y', 'Y', 'Y_star', 'gamma_ch', 'gamma_dch']:
                    for key, value in group_results.get(decision_type, {}).items():
                        combined_results[decision_type][key] = value
        
        return combined_results
