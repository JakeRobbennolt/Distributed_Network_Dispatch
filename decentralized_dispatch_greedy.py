from Decentralized.vehicle_greedy import GreedyVehicle
import numpy as np
from typing import Dict, List
import math

class GreedyDecentralizedDispatch:
    """
    Greedy sequential dispatch using rule-based decisions.
    Vehicles are solved one at a time, updating resource availability after each.
    Only vehicles with t_v = 0 make decisions.
    """
    
    def __init__(self, 
                 N: List[int],
                 V: List[int],
                 vehicle_groups: List[List[int]],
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
                 rho: float = 1.0,
                 max_iterations: int = 100,
                 convergence_tol: float = 1e-3,
                 time_limit: int = None,
                 mip_gap: float = 0.01,
                 NumFocus: int = 3,
                 intTol: float = 1e-9,
                 feasTol: float = 1e-9,
                 threads: int = None,
                 verbose: bool = False,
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
        self.verbose = verbose
        
        # Create greedy vehicles (reusable)
        self.vehicles = {}
        for v in V:
            self.vehicles[v] = GreedyVehicle(
                vehicle_id=v,
                N=N,
                N_q=N_q,
                C_qr=C_qr,
                B_qr=B_qr,
                Gamma_ch=Gamma_ch,
                e_min=e_min,
                e_max=e_max
            )
    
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
            print("Starting greedy rule-based dispatch...")
        
        num_nodes = len(self.N)
        
        # Initialize remaining resources (only current state, no future)
        w_qr_remaining = np.array(w_qr, dtype=np.float32)  # (num_nodes, num_nodes)
        N_q_remaining = np.array(self.N_q, dtype=np.int32)  # (num_nodes,)
        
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
            current_location = x_v[v]
            current_energy = e_v[v]
            
            # Make greedy decision
            decision = self.vehicles[v].make_decision(
                current_location=current_location,
                current_energy=current_energy,
                w_qr_remaining=w_qr_remaining,
                N_q_remaining=N_q_remaining
            )
            
            action = decision['action']
            
            if action == 'serve_passenger':
                q = decision['origin']
                r = decision['destination']
                
                # FIXED: Use consistent keys (v, q, r) not (v, q, r, 0)
                combined_solution['y'][(v, q, r)] = 1
                combined_solution['Y'][(v, q, r)] = 1
                combined_solution['Y_star'][(v, q, r)] = 1
                
                # Update remaining passengers
                w_qr_remaining[q, r] = max(0, w_qr_remaining[q, r] - 1)
                
                if self.verbose:
                    print(f"Vehicle {v}: Serve passenger {q}->{r} (energy: {current_energy:.1f})")
            
            elif action == 'travel_to_charger':
                r = decision['destination']
                q = current_location
                
                # FIXED: Consistent key structure
                combined_solution['y'][(v, q, r)] = 1
                
                if self.verbose:
                    print(f"Vehicle {v}: Travel to charger at node {r} (energy: {current_energy:.1f})")
            
            elif action == 'charge':
                charge_amount = decision['charge_amount']
                
                # FIXED: Key is (v, q) not (v, q, 0)
                gamma_fraction = min(1.0, charge_amount / self.Gamma_ch)
                combined_solution['gamma_ch'][(v, current_location)] = gamma_fraction
                
                # Update charging capacity
                N_q_remaining[current_location] = max(0, N_q_remaining[current_location] - 1)
                
                if self.verbose:
                    print(f"Vehicle {v}: Charging at node {current_location} (amount: {charge_amount:.1f})")
            
            elif action == 'idle':
                # FIXED: No decision recorded (consistent with optimization approaches)
                if self.verbose:
                    at_charger = self.N_q[current_location] > 0
                    needs_charge = current_energy < self.e_max - 0.01
                    at_capacity = N_q_remaining[current_location] == 0
                    
                    if at_charger and needs_charge and at_capacity:
                        print(f"Vehicle {v}: Waiting at charging station (at capacity)")
                    else:
                        print(f"Vehicle {v}: Idle at node {current_location}")
        
        if self.verbose:
            total_passengers_served = sum(1 for key in combined_solution['Y_star'])
            print(f"Greedy dispatch complete: {total_passengers_served} passengers served")
        
        return combined_solution
