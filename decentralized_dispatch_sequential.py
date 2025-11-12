from Decentralized.vehicle_sequential import GreedyVehicleGraph
import numpy as np
from typing import Dict, List, Tuple
import copy

class SequentialDecentralizedDispatch:
    """
    Greedy sequential dispatch: solve vehicles one at a time in order,
    updating resource availability after each vehicle's decision.
    Only solves vehicles with t_v = 0 (immediately available).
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
                 persistent_workers: tuple = None): 
        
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
        self.mu_w = mu_w
        self.mu_Y = mu_Y
        self.mu_ch = mu_ch
        self.mu_dch = mu_dch
        self.mu_T = mu_T
        self.verbose = verbose
        
        # Create vehicle graphs (reusable)
        self.vehicle_graphs = {}
        for v in V:
            self.vehicle_graphs[v] = GreedyVehicleGraph(
                vehicle_id=v,
                N=N,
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
                mu_T=mu_T
            )
    
    def _compute_time_dependent_demand(self, w_qr: List[List[int]], d_qr: List[List[float]]) -> np.ndarray:
        """
        Compute time-dependent passenger demand: w_qr_tau = w_qr + d_qr * tau
        Returns array of shape (num_nodes, num_nodes, T+1)
        """
        num_nodes = len(self.N)
        w_qr_time = np.zeros((num_nodes, num_nodes, self.T + 1))
        
        for q in range(num_nodes):
            for r in range(num_nodes):
                if q != r:
                    for tau in range(self.T + 1):
                        w_qr_time[q, r, tau] = w_qr[q][r] + d_qr[q][r] * tau
        
        return w_qr_time
    
    def solve_problem(self,
                     w_qr: List[List[int]],
                     d_qr: List[List[float]],
                     x_v: List[int],
                     t_v: List[int],
                     e_v: List[float]):
        """
        Solve greedy sequential dispatch.
        Only vehicles with t_v = 0 make decisions.
        
        Returns:
            Dictionary with optimal decisions (τ=0 only for execution)
        """
        if self.verbose:
            print("Starting greedy sequential dispatch...")
        
        # Compute time-dependent passenger demand
        w_qr_time = self._compute_time_dependent_demand(w_qr, d_qr)
        
        # Initialize remaining resources (time-dependent)
        w_qr_remaining = w_qr_time.copy()  # (num_nodes, num_nodes, T+1)
        N_q_remaining = np.tile(np.array(self.N_q)[:, np.newaxis], (1, self.T + 1))  # (num_nodes, T+1)
        
        # Combined solution
        combined_solution = {
            'status': 'optimal',
            'objective_value': 0.0,
            'y': {},
            'Y': {},
            'Y_star': {},
            'gamma_ch': {},
            'gamma_dch': {}
        }
        
        # Solve vehicles in order (only those with t_v = 0)
        available_vehicles = [v for v in self.V if t_v[v] == 0]
        
        if self.verbose:
            print(f"Solving {len(available_vehicles)} available vehicles (out of {len(self.V)} total)")
        
        for v in available_vehicles:
            # Build constraint dictionaries for this vehicle
            passenger_availability = {}
            charging_capacity = {}
            
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for tau in range(self.T + 1):
                            passenger_availability[(q, r, tau)] = w_qr_remaining[q, r, tau]
                
                for tau in range(self.T + 1):
                    charging_capacity[(q, tau)] = int(N_q_remaining[q, tau])
            
            # Build graph with constraints
            self.vehicle_graphs[v].build_graph_with_constraints(
                start_location=x_v[v],
                start_time=t_v[v],
                start_energy=e_v[v],
                passenger_availability=passenger_availability,
                charging_capacity=charging_capacity
            )
            
            # Solve shortest path
            vehicle_decisions, vehicle_cost = self.vehicle_graphs[v].solve_shortest_path()
            
            if vehicle_cost == float('inf'):
                if self.verbose:
                    print(f"Warning: Vehicle {v} has no feasible solution")
                continue
            
            # Accumulate objective (negate cost for maximization)
            combined_solution['objective_value'] -= vehicle_cost
            
            # Update remaining resources based on vehicle's decisions
            for tau in range(self.T + 1):
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r:
                            # If vehicle serves current passengers, reduce availability
                            y_star_key = (v, q, r, tau)
                            if vehicle_decisions.get('Y_star', {}).get(y_star_key, 0) > 0.5:
                                w_qr_remaining[q, r, tau] = max(0, w_qr_remaining[q, r, tau] - 1)
                    
                    # If vehicle charges/discharges, reduce charging capacity
                    gamma_ch_key = (v, q, tau)
                    gamma_dch_key = (v, q, tau)
                    
                    if vehicle_decisions.get('gamma_ch', {}).get(gamma_ch_key, 0) > 0.01:
                        N_q_remaining[q, tau] = max(0, N_q_remaining[q, tau] - 1)
                    
                    if vehicle_decisions.get('gamma_dch', {}).get(gamma_dch_key, 0) > 0.01:
                        N_q_remaining[q, tau] = max(0, N_q_remaining[q, tau] - 1)
            
            # Extract τ=0 decisions for execution
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        y_key = (v, q, r, 0)
                        if vehicle_decisions.get('y', {}).get(y_key, 0) > 0.5:
                            combined_solution['y'][(v, q, r)] = 1
                        
                        Y_key = (v, q, r, 0)
                        if vehicle_decisions.get('Y', {}).get(Y_key, 0) > 0.5:
                            combined_solution['Y'][(v, q, r)] = 1
                        
                        Y_star_key = (v, q, r, 0)
                        if vehicle_decisions.get('Y_star', {}).get(Y_star_key, 0) > 0.5:
                            combined_solution['Y_star'][(v, q, r)] = 1
                
                gamma_ch_key = (v, q, 0)
                gamma_ch_val = vehicle_decisions.get('gamma_ch', {}).get(gamma_ch_key, 0.0)
                if gamma_ch_val > 0.01:
                    combined_solution['gamma_ch'][(v, q)] = gamma_ch_val
                
                gamma_dch_key = (v, q, 0)
                gamma_dch_val = vehicle_decisions.get('gamma_dch', {}).get(gamma_dch_key, 0.0)
                if gamma_dch_val > 0.01:
                    combined_solution['gamma_dch'][(v, q)] = gamma_dch_val
            
            if self.verbose:
                print(f"Vehicle {v}: cost = {vehicle_cost:.4f}")
        
        if self.verbose:
            print(f"Greedy dispatch complete: objective = {combined_solution['objective_value']:.4f}")
        
        return combined_solution
