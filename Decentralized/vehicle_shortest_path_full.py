import math
import numpy as np
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict
import copy

class TimeExpandedVehicleGraph:
    """
    Time-expanded graph representation for a single vehicle's shortest path problem.
    Nodes represent (location, time, energy, queue_state) states.
    queue_state tracks remaining passengers at each OD pair.
    Builds graph dynamically from starting state, propagating forward.
    """
    
    def __init__(self, 
                 vehicle_id: int,
                 N: List[int],           # Nodes
                 C_qr: List[List[int]],  # Travel times
                 B_qr: List[List[float]], # Energy consumption
                 Gamma_ch: float,        # Charging rate
                 Gamma_dch: float,       # Discharging rate
                 e_min: float,           # Min energy
                 e_max: float,           # Max energy
                 T: int,                 # Time horizon
                 timestep: int):         # Time step in seconds
        
        self.vehicle_id = vehicle_id
        self.N = N
        self.C_qr = C_qr
        self.B_qr = B_qr
        self.Gamma_ch = Gamma_ch
        self.Gamma_dch = Gamma_dch
        self.e_min = e_min
        self.e_max = e_max
        self.T = T
        self.timestep = timestep
        
        # Dynamic graph built from starting state
        self.reachable_states = {}  # (q, t, e) -> reachable flag
        self.transitions = {}       # (q, t, e) -> list of (next_state, base_cost, action_type, action_data)
        
        # Single terminal state for all actions that go beyond time horizon
        self.terminal_state = (-1, self.T + 1, -1)  # Special terminal state
        
        # OPTIMIZATION: Store cost parameters instead of pre-computed costs
        self.cost_params = {
            'w_qr': None,
            'd_qr': None,
            'mu_w': 0.0,
            'mu_Y': 0.0,
            'mu_ch': 0.0,
            'mu_dch': 0.0,
            'mu_T': 0.0,
            'rho': 0.0,
            'epsilon': 0.0,
            'iteration': 0,
            # Pre-computed lookup tables for consensus (only what's needed)
            'y_star_tot_penalties': {},
            'y_star_proximal': {},
            'y_admm_proximal': {},
            'gamma_admm_proximal': {},
            # Pre-computed rewards (small arrays)
            'pressure_rewards': None,
            'future_rewards': None
        }
    
    def _build_reachable_graph(self, start_location: int, start_time: int, start_energy: float, start_passengers_dict: Dict[int, Dict[int, int]], w_qr: List[List[int]]):
        """
        Build graph of reachable states starting from the given initial state.
        This only needs to be called once - the graph structure doesn't change during ADMM.
        start_time should be when the vehicle becomes available (t_v[v] from the MIP).
        start_passengers_dict: nested dict {origin: {dest: count}} tracking served passengers
        """
        
        # Helper function to convert passengers dict to hashable tuple
        def passengers_to_tuple(passengers_dict):
            """Convert nested dict to tuple of tuples for hashing"""
            return tuple(tuple(passengers_dict[q][r] for r in range(len(self.N))) 
                        for q in range(len(self.N)))
        
        # Helper function to convert passengers tuple back to dict
        def tuple_to_passengers(passengers_tuple):
            """Convert tuple of tuples back to nested dict"""
            return {q: {r: passengers_tuple[q][r] for r in range(len(self.N))} 
                    for q in range(len(self.N))}
        
        # Clear previous graph
        self.reachable_states.clear()
        self.transitions.clear()
        
        # Convert start passengers to hashable format
        start_passengers_tuple = passengers_to_tuple(start_passengers_dict)
        
        # Initialize starting state - vehicle becomes available at start_time
        start_state = (start_location, start_time, start_energy, start_passengers_tuple)
        self.start_state = start_state
        self.reachable_states[start_state] = True
        
        # Queue for forward propagation: (location, time, energy, passengers_tuple)
        queue = [start_state]
        processed = set()
        
        while queue:
            current_state = queue.pop(0)
            if current_state in processed:
                continue
            processed.add(current_state)
            
            q, t, e, passengers_tuple = current_state
            passengers = tuple_to_passengers(passengers_tuple)
            
            # If we've reached the time horizon, don't generate further transitions
            if t >= self.T:
                continue
            
            # Generate all possible transitions from current state
            possible_transitions = []
            
            # Travel actions - CREATE THREE TYPES
            for r in range(len(self.N)):
                if q != r:
                    travel_time = math.ceil(self.C_qr[q][r] / self.timestep)
                    energy_consumption = self.B_qr[q][r]
                    
                    # Check energy feasibility
                    if e + self.e_min >= energy_consumption:
                        new_energy = e - energy_consumption
                        new_time = t + travel_time
                        
                        # 1. Empty travel (y variables)
                        if new_time <= self.T:
                            next_state_empty = (r, new_time, new_energy, passengers_tuple)
                        else:
                            next_state_empty = self.terminal_state
                        
                        action_data_empty = {
                            'type': 'travel_empty',
                            'origin': q,
                            'dest': r,
                            'departure_time': t,
                            'travel_time': travel_time,
                            'energy_consumption': energy_consumption
                        }
                        possible_transitions.append((next_state_empty, 0.0, 'travel_empty', action_data_empty))
                        
                        # 2. Travel with current queue passengers (Y_star variables)
                        if passengers[q][r] < w_qr[q][r]:  # Check if there are passengers waiting to be served
                            # Deep copy passengers and increment for this OD pair
                            next_passengers = {i: {j: passengers[i][j] for j in range(len(self.N))} 
                                            for i in range(len(self.N))}
                            next_passengers[q][r] = passengers[q][r] + 1
                            next_passengers_tuple = passengers_to_tuple(next_passengers)
                            
                            if new_time <= self.T:
                                next_state_current = (r, new_time, new_energy, next_passengers_tuple)
                            else:
                                next_state_current = self.terminal_state
                            
                            action_data_current = {
                                'type': 'travel_current',
                                'origin': q,
                                'dest': r,
                                'departure_time': t,
                                'travel_time': travel_time,
                                'energy_consumption': energy_consumption,
                                'passengers_served': (q, r)  # Track which OD pair is served
                            }
                            possible_transitions.append((next_state_current, 0.0, 'travel_current', action_data_current))
                            
                        # 3. Travel with future passengers (Y variables)
                        if new_time <= self.T:
                            next_state_future = (r, new_time, new_energy, passengers_tuple)
                        else:
                            next_state_future = self.terminal_state
                        
                        action_data_future = {
                            'type': 'travel_future',
                            'origin': q,
                            'dest': r,
                            'departure_time': t,
                            'travel_time': travel_time,
                            'energy_consumption': energy_consumption
                        }
                        possible_transitions.append((next_state_future, 0.0, 'travel_future', action_data_future))
            
            # Charging: charge at maximum rate unless it would exceed e_max
            if e < self.e_max:
                optimal_charge = min(self.Gamma_ch, self.e_max - e)
                new_energy = e + optimal_charge
                next_state = (q, t + 1, new_energy, passengers_tuple) if t + 1 <= self.T else self.terminal_state
                
                action_data = {
                    'type': 'charge',
                    'location': q,
                    'departure_time': t,
                    'energy_change': optimal_charge
                }
                possible_transitions.append((next_state, 0.0, 'charge', action_data))
            
            # Discharging: discharge at maximum rate unless it would go below e_min
            if e > self.e_min:
                optimal_discharge = min(self.Gamma_dch, e - self.e_min)
                new_energy = e - optimal_discharge
                next_state = (q, t + 1, new_energy, passengers_tuple) if t + 1 <= self.T else self.terminal_state
                
                action_data = {
                    'type': 'discharge',
                    'location': q,
                    'departure_time': t,
                    'energy_change': -optimal_discharge
                }
                possible_transitions.append((next_state, 0.0, 'discharge', action_data))
            
            # Stay idle
            next_state = (q, t + 1, e, passengers_tuple) if t + 1 <= self.T else self.terminal_state
            action_data = {
                'type': 'idle',
                'location': q,
                'departure_time': t
            }
            possible_transitions.append((next_state, 0.0, 'idle', action_data))
            
            # Store transitions
            self.transitions[current_state] = possible_transitions
            
            # Add new states to queue if not seen before (exclude terminal state)
            for next_state, _, _, _ in possible_transitions:
                if next_state != self.terminal_state and next_state not in self.reachable_states:
                    self.reachable_states[next_state] = True
                    queue.append(next_state)
        
        # Add terminal state to reachable states
        self.reachable_states[self.terminal_state] = True
    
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
            """
            Prepare minimal lookup tables for on-the-fly cost computation.
            Matches vehicles.py objective exactly.
            """
            params = self.cost_params
            params['w_qr'] = w_qr
            params['d_qr'] = d_qr
            params['mu_w'] = mu_w
            params['mu_Y'] = mu_Y
            params['mu_ch'] = mu_ch
            params['mu_dch'] = mu_dch
            params['mu_T'] = mu_T
            params['rho'] = rho
            params['epsilon'] = epsilon
            params['iteration'] = iteration
            
            # Pre-compute rewards (small dense arrays - very fast)
            num_nodes = len(self.N)
            params['pressure_rewards'] = np.zeros((num_nodes, num_nodes, self.T + 1))
            params['future_rewards'] = np.zeros((num_nodes, num_nodes, self.T + 1))
            
            for q in range(num_nodes):
                for r in range(num_nodes):
                    if q != r:
                        for tau in range(self.T + 1):
                            # Match vehicles.py: (mu_w * w_qr + mu_T/(tau+1)) / T
                            params['pressure_rewards'][q, r, tau] = (mu_w * w_qr[q][r] + mu_T/(tau+1)) / self.T
                            # Match vehicles.py: mu_Y/(tau+1) / T
                            params['future_rewards'][q, r, tau] = (mu_Y/(tau+1)) / self.T  ############################################NEED /(tau+1)?
            
            if iteration == 0:
                # Clear lookups for iteration 0
                params['y_star_tot_penalties'].clear()
                params['y_admm_proximal'].clear()
                params['gamma_admm_proximal'].clear()
                
                # Store consensus vars for Y_star_tot calculation at final state
                params['consensus_vars_cache'] = {}
                params['z_vars_cache'] = {}
                params['eta_vars_cache'] = {}
                params['dual_vars_cache'] = {}
                return
            
            # Pre-compute only the consensus lookups (sparse)
            y_star_tot_penalties = {}
            y_admm_proximal = {}
            gamma_admm_proximal = {}
            
            # Store consensus variables for Y_star_tot calculation at final state
            params['consensus_vars_cache'] = consensus_vars
            params['z_vars_cache'] = z_vars
            params['eta_vars_cache'] = eta_vars
            params['dual_vars_cache'] = dual_vars
            
            # Y ADMM + proximal (for travel_future AND travel_current to match vehicles.py)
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
                    
                    # ADMM linear term: rho * (z^v_k - z_bar + eta_bar - u)
                    constant_term = -z_v_k + z_bar_k - eta_bar_k + u_k
                    # Store combined cost: rho * (0.5 + c) + epsilon * (0.5 - z_k)
                    y_admm_proximal[(q, r, tau)] = rho * (0.5 + constant_term) + epsilon * (0.5 - z_v_k)
            
            # Gamma ADMM + proximal (charging/discharging)
            for q in range(num_nodes):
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
                            # Store combined cost
                            gamma_admm_proximal[(q, tau)] = rho * (0.5 + constant_term) + epsilon * (0.5 - z_v_k)
            
            # Store in params (remove y_star_tot_penalties, add caches)
            params['y_star_tot_penalties'] = y_star_tot_penalties
            params['y_admm_proximal'] = y_admm_proximal
            params['gamma_admm_proximal'] = gamma_admm_proximal
    
    def _compute_transition_cost(self, action_type: str, action_data: Dict) -> float:
        """
        Compute transition cost on-the-fly during shortest path.
        Matches vehicles.py objective exactly.
        """
        params = self.cost_params
        departure_time = action_data['departure_time']
        cost = 0.0
        
        if action_type == 'travel_empty':
            return 0.0
        
        elif action_type == 'travel_current':
            q, r = action_data['origin'], action_data['dest']
            
            # Pressure reward (matches vehicles.py)
            cost = params['pressure_rewards'][q, r, departure_time]
            
            if params['iteration'] > 0:
                # Y proximal (linear term only) - MATCHES vehicles.py
                cost += params['y_admm_proximal'].get((q, r, departure_time), 0.0)
            
            return cost
        
        elif action_type == 'travel_future':
            q, r = action_data['origin'], action_data['dest']
            
            # Future reward (matches vehicles.py)
            cost = params['future_rewards'][q, r, departure_time]
            
            if params['iteration'] > 0:
                # Y ADMM + proximal (linear terms only)
                cost += params['y_admm_proximal'].get((q, r, departure_time), 0.0)
            
            return cost
        
        elif action_type == 'charge':
            q = action_data['location']
            energy_change = action_data['energy_change']
            # Charging cost (matches vehicles.py: -mu_ch * gamma_ch * Gamma_ch / T)
            cost = (params['mu_ch'] * energy_change) / self.T
            
            if params['iteration'] > 0:
                cost += params['gamma_admm_proximal'].get((q, departure_time), 0.0)
            
            return cost
        
        elif action_type == 'discharge':
            q = action_data['location']
            energy_change = abs(action_data['energy_change'])
            # Discharging value (matches vehicles.py: mu_dch * gamma_dch * Gamma_dch / T)
            cost = (-params['mu_dch'] * energy_change) / self.T
            
            if params['iteration'] > 0:
                cost += params['gamma_admm_proximal'].get((q, departure_time), 0.0)
            
            return cost
        
        else:  # idle
            return 0.0
    
    def _compute_y_star_tot_penalty(self, final_state: Tuple) -> float:
        """
        Compute Y_star_tot ADMM and proximal penalty based on final passenger counts.
        This matches the quadratic structure in vehicles.py.
        
        Quadratic form: rho/2 * (Y_star_tot - Y_star_tot_k + z_bar - eta_bar + u)^2
                      + epsilon/2 * (Y_star_tot - Y_star_tot_k)^2
        """
        if self.cost_params['iteration'] == 0:
            return 0.0
        
        q, t, e, passengers_tuple = final_state
        
        # Helper to convert tuple back to dict
        def tuple_to_passengers(passengers_tuple):
            return {i: {j: passengers_tuple[i][j] for j in range(len(self.N))} 
                    for i in range(len(self.N))}
        
        passengers = tuple_to_passengers(passengers_tuple)
        
        rho = self.cost_params['rho']
        epsilon = self.cost_params['epsilon']
        
        consensus_vars = self.cost_params['consensus_vars_cache']
        z_vars = self.cost_params['z_vars_cache']
        eta_vars = self.cost_params['eta_vars_cache']
        dual_vars = self.cost_params['dual_vars_cache']
        
        total_penalty = 0.0
        
        # Calculate penalty for each OD pair based on accumulated passengers
        for q_od in range(len(self.N)):
            for r_od in range(len(self.N)):
                if q_od != r_od:
                    y_star_tot_value = passengers[q_od][r_od]
                    
                    if y_star_tot_value > 0:
                        y_star_tot_key = ('Y_star_tot', self.vehicle_id, q_od, r_od)
                        y_star_tot_k = consensus_vars.get(y_star_tot_key, 0.0)
                        
                        tnc_key = ('Y_star_tot', q_od, r_od)
                        z_bar_k = z_vars.get('tnc', {}).get(tnc_key, 0.0)
                        eta_bar_k = eta_vars.get('tnc', {}).get(tnc_key, 0.0)
                        u_k = dual_vars.get('tnc', {}).get(tnc_key, 0.0)
                        
                        # ADMM quadratic: rho/2 * (Y_star_tot - Y_star_tot_k + z_bar - eta_bar + u)^2
                        admm_residual = y_star_tot_value - y_star_tot_k + z_bar_k - eta_bar_k + u_k
                        admm_penalty = (rho / 2.0) * admm_residual * admm_residual
                        
                        # Proximal quadratic: epsilon/2 * (Y_star_tot - Y_star_tot_k)^2
                        proximal_residual = y_star_tot_value - y_star_tot_k
                        proximal_penalty = (epsilon / 2.0) * proximal_residual * proximal_residual
                        
                        total_penalty += admm_penalty + proximal_penalty
        
        return total_penalty
    
    def solve_shortest_path(self) -> Tuple[Dict, float]:
        """
        Solve shortest path with ON-THE-FLY cost computation.
        Y_star_tot penalty applied as transition cost to terminal state.
        """
        
        if not self.reachable_states:
            return {}, float('inf')
        
        start_state = self.start_state
        
        # Initialize distances
        distances = {state: float('inf') for state in self.reachable_states}
        distances[self.terminal_state] = 0.0
        optimal_actions = {}
        
        # Sort states by time in reverse order
        states_by_time = defaultdict(list)
        for state in self.reachable_states:
            if state == self.terminal_state:
                states_by_time[self.T + 1].append(state)
            else:
                q, t, e, passengers_tuple = state
                states_by_time[t].append(state)
        
        # Backward DP with on-the-fly cost computation
        for t in sorted(states_by_time.keys(), reverse=True):
            for current_state in states_by_time[t]:
                if current_state == self.terminal_state:
                    continue
                
                best_cost = float('inf')
                best_action = None
                
                for next_state, _, action_type, action_data in self.transitions.get(current_state, []):
                    # Compute regular transition cost
                    transition_cost = self._compute_transition_cost(action_type, action_data)
                    
                    # If transitioning to terminal state, add Y_star_tot penalty
                    if next_state == self.terminal_state:
                        y_star_tot_penalty = self._compute_y_star_tot_penalty(current_state)
                        transition_cost += y_star_tot_penalty
                    
                    total_cost = transition_cost + distances[next_state]
                    
                    if total_cost < best_cost:
                        best_cost = total_cost
                        best_action = (next_state, action_type, action_data)
        
                if best_action is not None:
                    distances[current_state] = best_cost
                    optimal_actions[current_state] = best_action
        
        # Extract solution
        best_cost = distances.get(start_state, float('inf'))
        
        if best_cost == float('inf') or start_state not in optimal_actions:
            return {}, float('inf')
        
        # Build decisions from path
        decisions = {
            'y': {},
            'Y': {},
            'Y_star': {},
            'Y_star_tot': {},
            'gamma_ch': {},
            'gamma_dch': {},
            'gamma_hat_ch': {},
            'gamma_hat_dch': {},
            'gamma_hat_ch_dch': {},
            'first_decision_time': start_state[1]
        }
        
        y_star_tot_counter = {}
        
        # Extract FULL PATH
        current = start_state
        while current in optimal_actions and current != self.terminal_state:
            next_state, action_type, action_data = optimal_actions[current]
            
            tau = action_data['departure_time']
            
            if action_type == 'travel_empty':
                q, r = action_data['origin'], action_data['dest']
                decisions['y'][(self.vehicle_id, q, r, tau)] = 1
                
            elif action_type == 'travel_current':
                q, r = action_data['origin'], action_data['dest']
                decisions['y'][(self.vehicle_id, q, r, tau)] = 1
                decisions['Y'][(self.vehicle_id, q, r, tau)] = 1
                decisions['Y_star'][(self.vehicle_id, q, r, tau)] = 1
                
                key = (self.vehicle_id, q, r)
                y_star_tot_counter[key] = y_star_tot_counter.get(key, 0) + 1
                
            elif action_type == 'travel_future':
                q, r = action_data['origin'], action_data['dest']
                decisions['y'][(self.vehicle_id, q, r, tau)] = 1
                decisions['Y'][(self.vehicle_id, q, r, tau)] = 1
                
            elif action_type == 'charge':
                q = action_data['location']
                energy_change = action_data['energy_change']
                decisions['gamma_ch'][(self.vehicle_id, q, tau)] = min(1.0, energy_change / self.Gamma_ch)
                decisions['gamma_hat_ch'][(self.vehicle_id, q, tau)] = 1
                decisions['gamma_hat_ch_dch'][(self.vehicle_id, q, tau)] = 1
                
            elif action_type == 'discharge':
                q = action_data['location']
                energy_change = abs(action_data['energy_change'])
                decisions['gamma_dch'][(self.vehicle_id, q, tau)] = min(1.0, energy_change / self.Gamma_dch)
                decisions['gamma_hat_dch'][(self.vehicle_id, q, tau)] = 1
                decisions['gamma_hat_ch_dch'][(self.vehicle_id, q, tau)] = 1
            
            current = next_state
        
        for key, count in y_star_tot_counter.items():
            decisions['Y_star_tot'][key] = float(count)
        
        return decisions, best_cost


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
        self.epsilon = np.random.uniform(0.05, 0.15)
        
        # Create time-expanded graphs for each vehicle
        self.vehicle_graphs = {}
        for vehicle_id in vehicle_ids:
            self.vehicle_graphs[vehicle_id] = TimeExpandedVehicleGraph(
                vehicle_id=vehicle_id,
                N=N,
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
            start_passengers = {q: {r: 0 for r in range(len(self.N))} 
                           for q in range(len(self.N))}
            print(f"Building graph for vehicle {vehicle_id} starting at loc {start_location}, time {start_time}, energy {start_energy}")
            # Build the reachable graph starting from when vehicle becomes available
            self.vehicle_graphs[vehicle_id]._build_reachable_graph(
                start_location, start_time, start_energy, start_passengers, w_qr=self.w_qr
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
            start_location = self.x_v[vehicle_id]
            start_time = self.t_v[vehicle_id]
            start_energy = self.e_v[vehicle_id]
            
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