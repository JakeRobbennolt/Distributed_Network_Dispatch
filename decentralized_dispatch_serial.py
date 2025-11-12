from Decentralized.vehicle_optimization import VehicleGroupSubproblem
from Decentralized.tnc import TNCCoordinator
from Decentralized.charging_stations import ChargingStationOperator
import math
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from typing import Dict, List, Tuple, Set
import copy
import time

class DecentralizedDispatch_Serial:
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
                 verbose: bool = False,         # Whether to display solver output
                 parallel_groups: bool = True,  # Enable parallel group updates
                 max_workers: int = 23,          # Max parallel workers (default: num_groups)
                 persistent_workers: bool = True # Use persistent workers for parallelism
    ):
        """
        Initialize the Decentralized Maximum Stability Dispatch optimizer.
        """
        # Store problem parameters
        self.N = N
        self.V = V
        self.vehicle_groups = vehicle_groups
        
        # Set up vehicle groups (default: each vehicle is its own group)
        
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
                     e_v: List[float]):          # Current energy levels
        """
        Solve the decentralized optimization problem using ADMM.
        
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
        
        # Update all vehicle subproblems with current data ONCE before ADMM iterations
        max_init_time = 0.0
        for group_id in range(len(self.vehicle_groups)):
            start_time = time.time()
            self.vehicle_subproblems[group_id].update_model_data(w_qr, d_qr, x_v, t_v, e_v)
            end_time = time.time()
            computation_time = end_time - start_time
            if computation_time > max_init_time:
                max_init_time = computation_time
        tot_time = max_init_time
        # Update TNC queue constraints ONCE before ADMM iterations
        start_time = time.time()
        self.tnc.update_queue_constraints(w_qr, d_qr)
        end_time = time.time()
        tnc_time = end_time - start_time
        tot_time += tnc_time

        # ADMM main loop
        for iteration in range(self.max_iterations):
            print(f"ADMM Iteration {iteration + 1}/{self.max_iterations}")
            
            # Step 1: Update vehicle subproblems (z-update) - only proximal terms change
            vehicle_time = self._update_vehicle_subproblems(iteration)

            # Step 2: Update TNC and charging station operators (eta-update)
            tnc_time = self._update_tnc_coordinator()
            iso_time = self._update_charging_station_operators()
            
            # Step 3: Update dual variables (u-update)
            self._update_tnc_dual_variables()        
            self._update_charging_station_dual_variables()
            tot_time += vehicle_time + tnc_time + iso_time
            # Check convergence
            if self._check_convergence(iteration):
                print(f"ADMM converged after {iteration + 1} iterations")
                break
        else:
            print(f"ADMM reached maximum iterations ({self.max_iterations})")
        
        # Extract and return results
        print(f"!!!!!!!!!!!!!!!!!!!!!!!!!Dispatch optimization completed in {tot_time:.2f} seconds")
        return self._extract_admm_results()
    
    def _update_vehicle_subproblems(self, iteration):
        """
        Update all vehicle group subproblems in parallel (z-update step).
        """
        init_max_time = 0.0
        for group_id in range(len(self.vehicle_groups)):
            start_time = time.time()
            # Update vehicle group's subproblem with current consensus and dual variables
            self.vehicle_subproblems[group_id].update_and_solve_vehicles(
                consensus_vars=self.consensus_vars,
                z_vars=self.z_vars,
                eta_vars=self.eta_vars,
                dual_vars=self.dual_vars,
                iteration=iteration
            )
            
            # Update consensus variables with new solution
            self.consensus_vars[group_id] = self.vehicle_subproblems[group_id].get_consensus_variables()
            end_time = time.time()
            computation_time = end_time - start_time
            if computation_time > init_max_time:
                init_max_time = computation_time
        return init_max_time
       
    def _update_tnc_coordinator(self):
        """
        Update the TNC coordinator for fleet-level constraints.
        First compute z_bar (averaged consensus variables), then update TNC.
        """
        start_time = time.time()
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
        end_time = time.time()
        return end_time - start_time

    def _update_charging_station_operators(self):
        """
        Update all charging station operators for charging capacity constraints.
        """
        max_init_time = 0.0
        for q in range(len(self.N)):
            if q in self.charging_station_operators:
                start_time = time.time()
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
                end_time = time.time()
                computation_time = end_time - start_time
                if computation_time > max_init_time:
                    max_init_time = computation_time
        return max_init_time
    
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
                
        # Check both primal and dual residuals for convergence
        converged = (primal_residual < self.convergence_tol and 
                dual_residual < self.convergence_tol)

        return converged and iteration >= 1

    def _extract_admm_results(self):
        """
        Extract the final ADMM results from all vehicle group subproblems.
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
        for group_id in range(len(self.vehicle_groups)):
            group_results = self.vehicle_subproblems[group_id]._extract_solution()
            
            # Add group's contribution to objective
            combined_results['objective_value'] += group_results.get('objective_value', 0.0)
            
            # Merge group decisions
            for decision_type in ['y', 'Y', 'Y_star', 'gamma_ch', 'gamma_dch']:
                for key, value in group_results.get(decision_type, {}).items():
                    combined_results[decision_type][key] = value
        
        return combined_results
