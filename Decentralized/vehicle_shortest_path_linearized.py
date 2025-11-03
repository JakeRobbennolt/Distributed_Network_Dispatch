import math
import numpy as np
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict
import copy

class TimeExpandedVehicleGraph:
    """
    Memory-optimized time-expanded graph using NumPy arrays.
    States are represented by integer IDs instead of tuples.
    """
    
    def __init__(self, 
                 vehicle_id: int,
                 N: List[int],
                 N_q: List[int],
                 C_qr: List[List[int]],
                 B_qr: List[List[float]],
                 Gamma_ch: float,
                 Gamma_dch: float,
                 e_min: float,
                 e_max: float,
                 T: int,
                 timestep: int):
        
        self.vehicle_id = vehicle_id
        self.N = N
        self.N_q = N_q
        self.num_nodes = len(N)
        self.C_qr = np.array(C_qr)
        self.B_qr = np.array(B_qr)
        self.Gamma_ch = Gamma_ch
        self.Gamma_dch = Gamma_dch
        self.e_min = e_min
        self.e_max = e_max
        self.T = T
        self.timestep = timestep
        
        # State encoding: (q, t, e) -> unique integer ID
        self.state_to_id = {}  # Only for building
        self.id_to_state = []  # List of (q, t, e) tuples
        self.num_states = 0
        
        # Transition storage: Use ragged array approach
        # For each state_id, store: [next_state_id, action_type, action_idx]
        # action_type: 0=travel_empty, 1=travel_current, 2=travel_future, 3=charge, 4=discharge, 5=idle
        self.transitions = []  # List of arrays per state
        self.action_data = []  # List of action parameter arrays per state
        
        # Time-indexed state lists (NumPy arrays of state IDs)
        self.states_by_time = {}  # t -> np.array of state_ids
        
        self.terminal_state_id = -1
        
        # Pre-computed travel parameters (num_nodes x num_nodes)
        self.travel_times = np.zeros((self.num_nodes, self.num_nodes), dtype=np.int32)
        self.energy_consumption = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        
        for q in range(self.num_nodes):
            for r in range(self.num_nodes):
                if q != r:
                    self.travel_times[q, r] = math.ceil(self.C_qr[q, r] / timestep)
                    self.energy_consumption[q, r] = self.B_qr[q, r]
        
        # Cost computation arrays (allocated once, reused)
        self.cost_params = {
            'pressure_rewards': None,  # (num_nodes, num_nodes, T+1)
            'future_rewards': None,    # (num_nodes, num_nodes, T+1)
            # Sparse consensus arrays indexed by (q, r, tau) or (q, tau)
            'y_star_tot_linear': None,  # (num_nodes, num_nodes)
            'y_admm_proximal': None,    # (num_nodes, num_nodes, T+1)
            'gamma_admm_proximal': None, # (num_nodes, T+1)
            'mu_ch': 0.0,
            'mu_dch': 0.0,
            'iteration': 0
        }
    
    def _get_or_create_state_id(self, q: int, t: int, e: float) -> int:
        """Get or create state ID for (q, t, e) tuple."""
        # Quantize energy to reduce state space
        e_quant = round(e, 0)  # 2 decimal precision
        state = (q, t, e_quant)
        
        if state in self.state_to_id:
            return self.state_to_id[state]
        
        state_id = self.num_states
        self.state_to_id[state] = state_id
        self.id_to_state.append(state)
        self.num_states += 1
        return state_id

    def _build_reachable_graph(self, start_location: int, start_time: int, start_energy: float, w_qr, d_qr):
        """Build graph using NumPy arrays for compact storage."""
        # Reset
        self.state_to_id.clear()
        self.id_to_state.clear()
        self.num_states = 0
        self.transitions.clear()
        self.action_data.clear()
        self.states_by_time.clear()
        
        # Create terminal state
        self.terminal_state_id = self._get_or_create_state_id(-1, self.T + 1, -1)
        self.transitions.append(np.empty((0, 3), dtype=np.int32))
        self.action_data.append(np.empty((0, 4), dtype=np.float32))
        
        # Create start state
        start_state_id = self._get_or_create_state_id(start_location, start_time, start_energy)
        self.start_state_id = start_state_id
        self.states_by_time[start_time] = [start_state_id]
        
        # BFS queue
        queue = [start_state_id]
        processed = set()
        
        while queue:
            current_id = queue.pop(0)
            if current_id in processed:
                continue
            processed.add(current_id)
            
            q, t, e = self.id_to_state[current_id]
            
            if t >= self.T or current_id == self.terminal_state_id:
                self.transitions.append(np.empty((0, 3), dtype=np.int32))
                self.action_data.append(np.empty((0, 4), dtype=np.float32))
                continue
            
            # Build transitions for this state
            trans_list = []
            action_list = []
            
            # Travel actions (3 types per destination)
            for r in range(self.num_nodes):
                if q != r:
                    travel_time = self.travel_times[q, r]
                    energy_cons = self.energy_consumption[q, r]
                    
                    if e - energy_cons >= self.e_min:
                        new_energy = e - energy_cons
                        new_time = t + travel_time
                        
                        if new_time <= self.T:
                            next_id = self._get_or_create_state_id(r, new_time, new_energy)
                            if next_id not in processed and next_id not in queue:
                                queue.append(next_id)
                                if new_time not in self.states_by_time:
                                    self.states_by_time[new_time] = []
                                self.states_by_time[new_time].append(next_id)
                        else:
                            next_id = self.terminal_state_id
                        
                        # Travel empty: [next_id, 0, q, r, t, 0]
                        trans_list.append([next_id, 0, len(action_list)])
                        action_list.append([q, r, t, 0])  # q, r, tau, unused

                        if w_qr[q][r] > 0:
                            # Travel current: [next_id, 1, q, r, t, 0]
                            trans_list.append([next_id, 1, len(action_list)])
                            action_list.append([q, r, t, 0])
                        
                        # Travel future: [next_id, 2, q, r, t, 0]
                        trans_list.append([next_id, 2, len(action_list)])
                        action_list.append([q, r, t, 0])
            
            # Charging
            if e < self.e_max and self.N_q[q] > 0:
                optimal_charge = min(self.Gamma_ch, self.e_max - e)
                new_energy = e + optimal_charge
                new_time = t + 1
                
                if new_time <= self.T and self.N_q[q] > 0:
                    next_id = self._get_or_create_state_id(q, new_time, new_energy)
                    if next_id not in processed and next_id not in queue:
                        queue.append(next_id)
                        if new_time not in self.states_by_time:
                            self.states_by_time[new_time] = []
                        self.states_by_time[new_time].append(next_id)
                else:
                    next_id = self.terminal_state_id
                
                trans_list.append([next_id, 3, len(action_list)])
                action_list.append([q, 0, t, optimal_charge])
            
            # Discharging
            if e > self.e_min and self.N_q[q] > 0 and self.Gamma_dch > 0:
                optimal_discharge = min(self.Gamma_dch, e - self.e_min)
                new_energy = e - optimal_discharge
                new_time = t + 1
                
                if new_time <= self.T:
                    next_id = self._get_or_create_state_id(q, new_time, new_energy)
                    if next_id not in processed and next_id not in queue:
                        queue.append(next_id)
                        if new_time not in self.states_by_time:
                            self.states_by_time[new_time] = []
                        self.states_by_time[new_time].append(next_id)
                else:
                    next_id = self.terminal_state_id
                
                trans_list.append([next_id, 4, len(action_list)])
                action_list.append([q, 0, t, optimal_discharge])
            
            # Idle
            new_time = t + 1
            if new_time <= self.T:
                next_id = self._get_or_create_state_id(q, new_time, e)
                if next_id not in processed and next_id not in queue:
                    queue.append(next_id)
                    if new_time not in self.states_by_time:
                        self.states_by_time[new_time] = []
                    self.states_by_time[new_time].append(next_id)
            else:
                next_id = self.terminal_state_id
            
            trans_list.append([next_id, 5, len(action_list)])
            action_list.append([q, 0, t, 0])
            
            # Store as NumPy arrays
            self.transitions.append(np.array(trans_list, dtype=np.int32))
            self.action_data.append(np.array(action_list, dtype=np.float32))
        
        # Convert states_by_time to NumPy arrays
        for t in self.states_by_time:
            self.states_by_time[t] = np.array(self.states_by_time[t], dtype=np.int32)
    
        print(f"Vehicle {self.vehicle_id}: Built {self.num_states} states")

    def prepare_cost_computation(self, 
                                w_qr: List[List[int]],
                                d_qr: List[List[float]],
                                mu_w: float,
                                mu_Y: float,
                                mu_ch: float, 
                                mu_dch: float,
                                mu_T: float,
                                consensus_vars: Dict,
                                z_vars: Dict,
                                eta_vars: Dict,
                                dual_vars: Dict,
                                rho: float,
                                epsilon: float,
                                iteration: int):
        """Prepare cost arrays using NumPy for vectorized computation."""
        params = self.cost_params
        params['mu_ch'] = mu_ch
        params['mu_dch'] = mu_dch
        params['iteration'] = iteration
        
        # Pre-compute reward arrays (dense, vectorized)
        if params['pressure_rewards'] is None:
            params['pressure_rewards'] = np.zeros((self.num_nodes, self.num_nodes, self.T + 1), dtype=np.float32)
            params['future_rewards'] = np.zeros((self.num_nodes, self.num_nodes, self.T + 1), dtype=np.float32)
        
        w_qr_arr = np.array(w_qr, dtype=np.float32)
        
        for tau in range(self.T + 1):
            tau_factor = 1.0 / (tau + 1)
            params['pressure_rewards'][:, :, tau] = -(mu_w * w_qr_arr + mu_T * tau_factor) / self.T
            params['future_rewards'][:, :, tau] = -(mu_Y * tau_factor) / self.T
        
        if iteration == 0:
            params['y_star_tot_linear'] = None
            params['y_admm_proximal'] = None
            params['gamma_admm_proximal'] = None
            return
        
        # Sparse consensus arrays (only non-zero entries)
        params['y_star_tot_linear'] = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        params['y_admm_proximal'] = np.zeros((self.num_nodes, self.num_nodes, self.T + 1), dtype=np.float32)
        params['gamma_admm_proximal'] = np.zeros((self.num_nodes, self.T + 1), dtype=np.float32)
        
        # Y_star_tot linearized penalties
        for q in range(self.num_nodes):
            for r in range(self.num_nodes):
                if q != r:
                    z_k = consensus_vars.get(('Y_star_tot', self.vehicle_id, q, r), 0.0)
                    z_bar = z_vars.get('tnc', {}).get(('Y_star_tot', q, r), 0.0)
                    eta = eta_vars.get('tnc', {}).get(('Y_star_tot', q, r), 0.0)
                    u = dual_vars.get('tnc', {}).get(('Y_star_tot', q, r), 0.0)
                    
                    delta = -z_k + z_bar - eta + u
                    params['y_star_tot_linear'][q, r] = rho * (0.5 + delta) + epsilon * (0.5 - z_k)
        
        # Y ADMM + proximal
        tnc_z = z_vars.get('tnc', {})
        tnc_eta = eta_vars.get('tnc', {})
        tnc_dual = dual_vars.get('tnc', {})
        
        for y_key in consensus_vars:
            if y_key[0] == 'Y' and y_key[1] == self.vehicle_id:
                z_v_k = consensus_vars[y_key]
                q, r, tau = y_key[2], y_key[3], y_key[4]
                
                tnc_y_key = ('Y', q, r, tau)
                z_bar_k = tnc_z.get(tnc_y_key, 0.0)
                eta_bar_k = tnc_eta.get(tnc_y_key, 0.0)
                u_k = tnc_dual.get(tnc_y_key, 0.0)
                
                constant_term = -z_v_k + z_bar_k - eta_bar_k + u_k
                params['y_admm_proximal'][q, r, tau] = rho * (0.5 + constant_term) + epsilon * (0.5 - z_v_k)
        
        # Gamma ADMM + proximal
        for q in range(self.num_nodes):
            if q in dual_vars.get('charging_stations', {}):
                cs_z = z_vars.get('charging_stations', {}).get(q, {})
                cs_eta = eta_vars.get('charging_stations', {}).get(q, {})
                cs_dual = dual_vars['charging_stations'][q]
                
                for gamma_key in consensus_vars:
                    if (gamma_key[0] == 'gamma_hat_ch_dch' and 
                        gamma_key[1] == self.vehicle_id and gamma_key[2] == q):
                        
                        tau = gamma_key[3]
                        z_v_k = consensus_vars[gamma_key]
                        
                        cs_key = ('gamma_hat_ch_dch', q, tau)
                        z_bar_k = cs_z.get(cs_key, 0.0)
                        eta_bar_k = cs_eta.get(cs_key, 0.0)
                        u_k = cs_dual.get(cs_key, 0.0)
                        
                        constant_term = -z_v_k + z_bar_k - eta_bar_k + u_k
                        params['gamma_admm_proximal'][q, tau] = rho * (0.5 + constant_term) + epsilon * (0.5 - z_v_k)
    
    def _compute_transition_cost(self, action_type: int, action_params: np.ndarray) -> float:
        """Vectorized cost computation using NumPy arrays."""
        params = self.cost_params
        q, r, tau = int(action_params[0]), int(action_params[1]), int(action_params[2])
        
        if action_type == 0:  # travel_empty
            return 0.0
        
        elif action_type == 1:  # travel_current
            cost = params['pressure_rewards'][q, r, tau]
            if params['iteration'] > 0:
                cost += params['y_star_tot_linear'][q, r]
            return cost
        
        elif action_type == 2:  # travel_future
            cost = params['future_rewards'][q, r, tau]
            if params['iteration'] > 0:
                cost += params['y_admm_proximal'][q, r, tau]
            return cost
        
        elif action_type == 3:  # charge
            energy_change = action_params[3]
            cost = (params['mu_ch'] * energy_change) / self.T
            if params['iteration'] > 0:
                cost += params['gamma_admm_proximal'][q, tau]
            return cost
        
        elif action_type == 4:  # discharge
            energy_change = action_params[3]
            cost = (-params['mu_dch'] * energy_change) / self.T
            if params['iteration'] > 0:
                cost += params['gamma_admm_proximal'][q, tau]
            return cost
        
        else:  # idle
            return 0.0
    
    def solve_shortest_path(self) -> Tuple[Dict, float]:
        """Optimized shortest path using NumPy arrays."""
        if self.num_states == 0:
            return {}, float('inf')
        
        # Initialize distance array
        distances = np.full(self.num_states, np.inf, dtype=np.float32)
        distances[self.terminal_state_id] = 0.0
        
        # Parent tracking: [parent_state_id, action_type, action_idx]
        parents = np.full((self.num_states, 3), -1, dtype=np.int32)
        
        # Backward DP
        for t in sorted(self.states_by_time.keys(), reverse=True):
            state_ids = self.states_by_time[t]
            
            for current_id in state_ids:
                if current_id == self.terminal_state_id:
                    continue
                
                trans = self.transitions[current_id]
                actions = self.action_data[current_id]
                
                if len(trans) == 0:
                    continue
                
                # Vectorized cost computation for all transitions
                costs = np.array([
                    self._compute_transition_cost(trans[i, 1], actions[trans[i, 2]])
                    for i in range(len(trans))
                ], dtype=np.float32)
                
                next_distances = distances[trans[:, 0]]
                total_costs = costs + next_distances
                
                best_idx = np.argmin(total_costs)
                distances[current_id] = total_costs[best_idx]
                parents[current_id] = trans[best_idx]
        
        best_cost = distances[self.start_state_id]
        
        if best_cost == np.inf or parents[self.start_state_id, 0] == -1:
            return {}, float('inf')
        
        # Extract decisions
        decisions = {
            'y': {}, 'Y': {}, 'Y_star': {}, 'Y_star_tot': {},
            'gamma_ch': {}, 'gamma_dch': {}, 'gamma_hat_ch': {},
            'gamma_hat_dch': {}, 'gamma_hat_ch_dch': {},
            'first_decision_time': self.id_to_state[self.start_state_id][1]
        }
        
        y_star_tot_counter = {}
        
        # Follow parent pointers
        current_id = self.start_state_id
        while current_id != self.terminal_state_id and parents[current_id, 0] != -1:
            next_id, action_type, action_idx = parents[current_id]
            action_params = self.action_data[current_id][action_idx]
            
            q, r, tau = int(action_params[0]), int(action_params[1]), int(action_params[2])
            
            if action_type == 0:  # travel_empty
                decisions['y'][(self.vehicle_id, q, r, tau)] = 1
            elif action_type == 1:  # travel_current
                decisions['y'][(self.vehicle_id, q, r, tau)] = 1
                decisions['Y'][(self.vehicle_id, q, r, tau)] = 1
                decisions['Y_star'][(self.vehicle_id, q, r, tau)] = 1
                key = (self.vehicle_id, q, r)
                y_star_tot_counter[key] = y_star_tot_counter.get(key, 0) + 1
            elif action_type == 2:  # travel_future
                decisions['y'][(self.vehicle_id, q, r, tau)] = 1
                decisions['Y'][(self.vehicle_id, q, r, tau)] = 1
            elif action_type == 3:  # charge
                energy_change = action_params[3]
                decisions['gamma_ch'][(self.vehicle_id, q, tau)] = min(1.0, energy_change / self.Gamma_ch)
                decisions['gamma_hat_ch'][(self.vehicle_id, q, tau)] = 1
                decisions['gamma_hat_ch_dch'][(self.vehicle_id, q, tau)] = 1
            elif action_type == 4:  # discharge
                energy_change = action_params[3]
                decisions['gamma_dch'][(self.vehicle_id, q, tau)] = min(1.0, energy_change / self.Gamma_dch)
                decisions['gamma_hat_dch'][(self.vehicle_id, q, tau)] = 1
                decisions['gamma_hat_ch_dch'][(self.vehicle_id, q, tau)] = 1
            
            current_id = next_id
        
        for key, count in y_star_tot_counter.items():
            decisions['Y_star_tot'][key] = float(count)
        
        return decisions, float(best_cost)


class VehicleGroupSubproblem:
    """
    Individual vehicle group subproblem for ADMM decomposition using time-expanded graphs.
    Maintains the same interface as the original MIP-based implementation.
    """
    
    def __init__(self, group_id, vehicle_ids, N, N_q, C_qr, B_qr, Gamma_ch, Gamma_dch, 
                 e_min, e_max, T, timestep, mu_w, mu_Y, mu_ch, mu_dch, mu_T, rho,
                 time_limit, mip_gap, NumFocus, intTol, feasTol, threads, verbose):
        """
        Initialize vehicle group subproblem using time-expanded graphs.
        """
        self.group_id = group_id
        self.vehicle_ids = vehicle_ids
        self.N = N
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
        self.rho = rho
        self.verbose = verbose

        # Random epsilon for stabilization (matching MIP approach)
        np.random.seed(group_id+123)
        self.epsilon = np.random.uniform(0.5, 1.5)
        
        # Create time-expanded graphs for each vehicle
        self.vehicle_graphs = {}
        for vehicle_id in vehicle_ids:
            self.vehicle_graphs[vehicle_id] = TimeExpandedVehicleGraph(
                vehicle_id=vehicle_id,
                N=N,
                N_q=N_q,
                C_qr=C_qr,
                B_qr=B_qr,
                Gamma_ch=Gamma_ch,
                Gamma_dch=Gamma_dch,
                e_min=e_min,
                e_max=e_max,
                T=T,
                timestep=timestep
            )
        
        # Current problem data
        self.w_qr = None
        self.d_qr = None
        self.x_v = None
        self.t_v = None
        self.e_v = None
        
        # Current solution - add missing variable types
        self.current_solution = {
            'objective_value': 0.0,
            'y': {},
            'Y': {},
            'Y_star': {},
            'Y_star_tot': {},  # Add missing variable type
            'gamma_ch': {},
            'gamma_dch': {},
            'gamma_hat_ch': {},      # Add missing variable type
            'gamma_hat_dch': {},     # Add missing variable type
            'gamma_hat_ch_dch': {}   # Add missing variable type
        }
        
        # Add status tracking to match MIP interface
        self.status = "optimal"  # Always optimal for shortest path solutions
    
    def update_model_data(self, w_qr, d_qr, x_v, t_v, e_v):
        """
        Update the model with time-varying data and build graphs for all vehicles.
        This is called once per time step, before ADMM iterations begin.
        """
        self.w_qr = w_qr
        self.d_qr = d_qr
        self.x_v = x_v
        self.t_v = t_v
        self.e_v = e_v
        
        # Build graphs for all vehicles in this group (done once per time step)
        for vehicle_id in self.vehicle_ids:
            start_location = self.x_v[vehicle_id]
            start_time = self.t_v[vehicle_id]  # When vehicle becomes available
            start_energy = self.e_v[vehicle_id]

            # print(f"Building graph for vehicle {vehicle_id} starting at loc {start_location}, time {start_time}, energy {start_energy}")
            # Build the reachable graph starting from when vehicle becomes available
            self.vehicle_graphs[vehicle_id]._build_reachable_graph(
                start_location, start_time, start_energy, self.w_qr, self.d_qr
            )
    
    def update_and_solve_vehicles(self, consensus_vars, z_vars, eta_vars, dual_vars, iteration):
        """
        Update arc costs and solve shortest paths for all vehicles.
        OPTIMIZED: Prepare cost lookups once, compute during shortest path.
        """
        if self.w_qr is None:
            print(f"Vehicle group {self.group_id}: No problem data available")
            return
        
        # Extract group-specific consensus variables (matching vehicles.py pattern)
        group_consensus = consensus_vars.get(self.group_id, {})
        
        if iteration <= 2 and self.verbose:
            print(f"\n=== GROUP {self.group_id} ITERATION {iteration} DEBUG ===")
            print(f"Size of group_consensus: {len(group_consensus)}")
            if group_consensus:
                items_gt_zero = {k: v for k, v in group_consensus.items() if v > 0}
                print(f"Items with value > 0: {len(items_gt_zero)}")
                if items_gt_zero:
                    sample = list(items_gt_zero.items())[:30]
                    print(f"Sample from group_consensus (>0): {sample}")
                else:
                    print("No items with value > 0")
        
        # Initialize combined solution (matching vehicles.py structure)
        combined_solution = {
            'objective_value': 0.0,
            'y': {},
            'Y': {},
            'Y_star': {},
            'gamma_ch': {},
            'gamma_dch': {}
        }
        
        # Initialize consensus variables dictionary
        combined_consensus_vars = {}
        
        # Solve shortest path for each vehicle
        for vehicle_id in self.vehicle_ids:            
            # Prepare cost computation (minimal pre-processing)
            self.vehicle_graphs[vehicle_id].prepare_cost_computation(
                w_qr=self.w_qr,
                d_qr=self.d_qr,
                mu_w=self.mu_w,
                mu_Y=self.mu_Y,
                mu_ch=self.mu_ch,
                mu_dch=self.mu_dch,
                mu_T=self.mu_T,
                consensus_vars=group_consensus,
                z_vars=z_vars,
                eta_vars=eta_vars,
                dual_vars=dual_vars,
                rho=self.rho,
                epsilon=self.epsilon,
                iteration=iteration
            )
            
            # Solve shortest path (costs computed on-the-fly)
            vehicle_decisions, vehicle_cost = self.vehicle_graphs[vehicle_id].solve_shortest_path()

            # Accumulate objective value (negate cost for maximization comparison)
            combined_solution['objective_value'] -= vehicle_cost
            
            # Extract τ=0 execution decisions for current_solution (matching vehicles.py)
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        # Extract τ=0 routing decisions
                        y_key = (vehicle_id, q, r, 0)
                        if vehicle_decisions.get('y', {}).get(y_key, 0) > 0.5:
                            combined_solution['y'][(vehicle_id, q, r)] = 1
                        
                        Y_key = (vehicle_id, q, r, 0)
                        if vehicle_decisions.get('Y', {}).get(Y_key, 0) > 0.5:
                            combined_solution['Y'][(vehicle_id, q, r)] = 1
                        
                        Y_star_key = (vehicle_id, q, r, 0)
                        if vehicle_decisions.get('Y_star', {}).get(Y_star_key, 0) > 0.5:
                            combined_solution['Y_star'][(vehicle_id, q, r)] = 1
                
                # Extract τ=0 charging decisions
                gamma_ch_key = (vehicle_id, q, 0)
                gamma_ch_val = vehicle_decisions.get('gamma_ch', {}).get(gamma_ch_key, 0.0)
                if gamma_ch_val > 0.01:
                    combined_solution['gamma_ch'][(vehicle_id, q)] = gamma_ch_val
                
                gamma_dch_key = (vehicle_id, q, 0)
                gamma_dch_val = vehicle_decisions.get('gamma_dch', {}).get(gamma_dch_key, 0.0)
                if gamma_dch_val > 0.01:
                    combined_solution['gamma_dch'][(vehicle_id, q)] = gamma_dch_val
            
            # Build consensus variables for this vehicle (matching vehicles.py pattern)
            num_nodes = len(self.N)
            
            # Y_star_tot consensus (aggregated over time)
            for q in range(num_nodes):
                for r in range(num_nodes):
                    if q != r:
                        key = ('Y_star_tot', vehicle_id, q, r)
                        # Sum up all Y_star decisions for this OD pair
                        total = sum(vehicle_decisions.get('Y_star', {}).get((vehicle_id, q, r, tau), 0) 
                                  for tau in range(self.T + 1))
                        combined_consensus_vars[key] = float(total)
            
            # Y_star consensus (individual timesteps) - ADDED to match vehicles.py
            for tau in range(self.T + 1):
                for q in range(num_nodes):
                    for r in range(num_nodes):
                        if q != r:
                            key = ('Y_star', vehicle_id, q, r, tau)
                            value = vehicle_decisions.get('Y_star', {}).get((vehicle_id, q, r, tau), 0)
                            combined_consensus_vars[key] = float(value)
            
            # Y consensus (individual timesteps)
            for tau in range(self.T + 1):
                for q in range(num_nodes):
                    for r in range(num_nodes):
                        if q != r:
                            key = ('Y', vehicle_id, q, r, tau)
                            value = vehicle_decisions.get('Y', {}).get((vehicle_id, q, r, tau), 0)
                            combined_consensus_vars[key] = float(value)
            
            # Charging consensus (gamma_hat_ch_dch)
            for tau in range(self.T + 1):
                for q in range(num_nodes):
                    key = ('gamma_hat_ch_dch', vehicle_id, q, tau)
                    value = vehicle_decisions.get('gamma_hat_ch_dch', {}).get((vehicle_id, q, tau), 0)
                    combined_consensus_vars[key] = float(value)
        
        # Store results (matching vehicles.py pattern)
        self.current_solution = combined_solution
        self.consensus_vars = combined_consensus_vars
        
        if self.verbose:
            print(f"Vehicle group {self.group_id}: Solved with objective {combined_solution['objective_value']:.4f}")
            print(f"Group {self.group_id} consensus variables (> 0.01):")
            for key, value in combined_consensus_vars.items():
                if value > 0.01:
                    print(f"  {key}: {value:.4f}")
    
    def _extract_solution(self):
        """
        Extract only τ=0 decisions for execution (matching vehicles.py exactly).
        During ADMM, we solve for all future timesteps, but only execute τ=0.
        """
        vehicle_set = self.vehicle_ids
        solution = {
            'objective_value': self.current_solution.get('objective_value', 0.0),
            'y': {},
            'Y': {},
            'Y_star': {},
            'gamma_ch': {},
            'gamma_dch': {}
        }
        
        # Extract τ=0 decisions for ALL vehicles in this group
        for vehicle_id in vehicle_set:
            # Note: current_solution only contains execution decisions (τ=0)
            # which are already filtered, just need to copy them over
            for decision_type in ['y', 'Y', 'Y_star']:
                for key, value in self.current_solution.get(decision_type, {}).items():
                    if key[0] == vehicle_id:
                        solution[decision_type][key] = value
            
            # Charging decisions
            for decision_type in ['gamma_ch', 'gamma_dch']:
                for key, value in self.current_solution.get(decision_type, {}).items():
                    if key[0] == vehicle_id:
                        solution[decision_type][key] = value
        
        return solution
    
    def get_consensus_variables(self):
        """
        Get the current consensus variables for this vehicle group.
        Returns the stored consensus_vars directly (matching vehicles.py pattern).
        """
        if self.verbose:
            print(f"Group {self.group_id} consensus variables (> 0.01):")
            for key, value in self.consensus_vars.items():
                if value > 0.01:
                    print(f"  {key}: {value:.4f}")
        
        return self.consensus_vars