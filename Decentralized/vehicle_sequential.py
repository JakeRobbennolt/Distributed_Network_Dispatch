import math
import numpy as np
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict

class GreedyVehicleGraph:
    """
    Time-expanded graph for greedy sequential dispatch.
    Accepts time-dependent passenger availability and charging capacity as constraints.
    """
    
    def __init__(self, 
                 vehicle_id: int,
                 N: List[int],
                 C_qr: List[List[int]],
                 B_qr: List[List[float]],
                 Gamma_ch: float,
                 Gamma_dch: float,
                 e_min: float,
                 e_max: float,
                 T: int,
                 timestep: int,
                 mu_w: float,
                 mu_Y: float,
                 mu_ch: float,
                 mu_dch: float,
                 mu_T: float):
        
        self.vehicle_id = vehicle_id
        self.N = N
        self.num_nodes = len(N)
        self.C_qr = np.array(C_qr)
        self.B_qr = np.array(B_qr)
        self.Gamma_ch = Gamma_ch
        self.Gamma_dch = Gamma_dch
        self.e_min = e_min
        self.e_max = e_max
        self.T = T
        self.timestep = timestep
        
        # Objective weights
        self.mu_w = mu_w
        self.mu_Y = mu_Y
        self.mu_ch = mu_ch
        self.mu_dch = mu_dch
        self.mu_T = mu_T
        
        # State management
        self.state_to_id = {}
        self.id_to_state = []
        self.num_states = 0
        
        # Transitions: list of (next_state_id, action_type, cost, action_params)
        self.transitions = []
        
        # Pre-computed travel parameters
        self.travel_times = np.zeros((self.num_nodes, self.num_nodes), dtype=np.int32)
        self.energy_consumption = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        
        for q in range(self.num_nodes):
            for r in range(self.num_nodes):
                if q != r:
                    self.travel_times[q, r] = math.ceil(self.C_qr[q, r] / timestep)
                    self.energy_consumption[q, r] = self.B_qr[q, r]
        
        # Time-dependent resource availability (updated by dispatcher)
        self.passenger_availability = {}  # (q, r, tau) -> available passengers
        self.charging_capacity = {}  # (q, tau) -> available charging slots
        
        self.terminal_state_id = -1
        self.start_state_id = -1
    
    def _get_or_create_state_id(self, q: int, t: int, e: float) -> int:
        """Get or create state ID for (q, t, e) tuple."""
        e_quant = round(e, 0)
        state = (q, t, e_quant)
        
        if state in self.state_to_id:
            return self.state_to_id[state]
        
        state_id = self.num_states
        self.state_to_id[state] = state_id
        self.id_to_state.append(state)
        self.num_states += 1
        return state_id
    
    def build_graph_with_constraints(self,
                                     start_location: int,
                                     start_time: int,
                                     start_energy: float,
                                     passenger_availability: Dict[Tuple[int, int, int], float],
                                     charging_capacity: Dict[Tuple[int, int], int]):
        """
        Build time-expanded graph with time-dependent constraints.
        
        Args:
            passenger_availability: (q, r, tau) -> remaining passengers (w_qr_remaining[q][r][tau])
            charging_capacity: (q, tau) -> remaining charging slots (N_q_remaining[q][tau])
        """
        # Reset
        self.state_to_id.clear()
        self.id_to_state.clear()
        self.num_states = 0
        self.transitions.clear()
        
        # Store constraints
        self.passenger_availability = passenger_availability
        self.charging_capacity = charging_capacity
        
        # Create terminal state
        self.terminal_state_id = self._get_or_create_state_id(-1, self.T + 1, -1)
        self.transitions.append([])
        
        # Create start state
        self.start_state_id = self._get_or_create_state_id(start_location, start_time, start_energy)
        
        # BFS to build reachable states
        queue = [self.start_state_id]
        processed = set()
        
        while queue:
            current_id = queue.pop(0)
            if current_id in processed:
                continue
            processed.add(current_id)
            
            q, t, e = self.id_to_state[current_id]
            
            if t >= self.T or current_id == self.terminal_state_id:
                self.transitions.append([])
                continue
            
            trans_list = []
            
            # Travel actions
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
                        else:
                            next_id = self.terminal_state_id
                        
                        # Check passenger availability for current demand service
                        available_passengers = self.passenger_availability.get((q, r, t), 0.0)
                        
                        # Travel empty (always allowed)
                        cost = 0.0
                        trans_list.append((next_id, 'travel_empty', cost, (q, r, t)))
                        
                        # Travel with current passengers (only if available)
                        if available_passengers > 0.5:
                            time_factor = 1.0 / (t + 1)
                            cost = -(self.mu_w * available_passengers + self.mu_T * time_factor) / self.T
                            trans_list.append((next_id, 'travel_current', cost, (q, r, t)))
                        
                        # Travel for future demand (only if t > 0)
                        if t > 0:
                            time_factor = 1.0 / (t + 1)
                            cost = -(self.mu_Y * time_factor) / self.T
                            trans_list.append((next_id, 'travel_future', cost, (q, r, t)))
            
            # Charging (check availability)
            available_slots = self.charging_capacity.get((q, t), 0)
            if e < self.e_max and available_slots > 0:
                optimal_charge = min(self.Gamma_ch, self.e_max - e)
                new_energy = e + optimal_charge
                new_time = t + 1
                
                if new_time <= self.T:
                    next_id = self._get_or_create_state_id(q, new_time, new_energy)
                    if next_id not in processed and next_id not in queue:
                        queue.append(next_id)
                else:
                    next_id = self.terminal_state_id
                
                cost = (self.mu_ch * optimal_charge) / self.T
                trans_list.append((next_id, 'charge', cost, (q, t, optimal_charge)))
            
            # Discharging (check availability)
            if e > self.e_min and available_slots > 0 and self.mu_dch > 0:
                optimal_discharge = min(self.Gamma_dch, e - self.e_min)
                new_energy = e - optimal_discharge
                new_time = t + 1
                
                if new_time <= self.T:
                    next_id = self._get_or_create_state_id(q, new_time, new_energy)
                    if next_id not in processed and next_id not in queue:
                        queue.append(next_id)
                else:
                    next_id = self.terminal_state_id
                
                time_factor = 1.0 / (t + 1)
                cost = (-self.mu_dch * optimal_discharge - self.mu_T * time_factor) / self.T
                trans_list.append((next_id, 'discharge', cost, (q, t, optimal_discharge)))
            
            # Idle (always allowed)
            new_time = t + 1
            if new_time <= self.T:
                next_id = self._get_or_create_state_id(q, new_time, e)
                if next_id not in processed and next_id not in queue:
                    queue.append(next_id)
            else:
                next_id = self.terminal_state_id
            
            trans_list.append((next_id, 'idle', 0.0, (q, t)))
            
            self.transitions.append(trans_list)
    
    def solve_shortest_path(self) -> Tuple[Dict, float]:
        """Solve shortest path using backward DP."""
        if self.num_states == 0:
            return {}, float('inf')
        
        # Initialize distances
        distances = [float('inf')] * self.num_states
        distances[self.terminal_state_id] = 0.0
        parents = [None] * self.num_states
        
        # Backward DP
        for t in range(self.T, -1, -1):
            for state_id in range(self.num_states):
                q_curr, t_curr, e_curr = self.id_to_state[state_id]
                
                if t_curr != t or state_id == self.terminal_state_id:
                    continue
                
                best_cost = float('inf')
                best_transition = None
                
                for next_id, action_type, cost, params in self.transitions[state_id]:
                    total_cost = cost + distances[next_id]
                    if total_cost < best_cost:
                        best_cost = total_cost
                        best_transition = (next_id, action_type, params)
                
                if best_transition is not None:
                    distances[state_id] = best_cost
                    parents[state_id] = best_transition
        
        best_cost = distances[self.start_state_id]
        
        if best_cost == float('inf') or parents[self.start_state_id] is None:
            return {}, float('inf')
        
        # Extract decisions
        decisions = {
            'y': {}, 'Y': {}, 'Y_star': {},
            'gamma_ch': {}, 'gamma_dch': {}
        }
        
        # Follow path
        current_id = self.start_state_id
        while current_id != self.terminal_state_id and parents[current_id] is not None:
            next_id, action_type, params = parents[current_id]
            
            if action_type == 'travel_empty':
                q, r, tau = params
                decisions['y'][(self.vehicle_id, q, r, tau)] = 1
            
            elif action_type == 'travel_current':
                q, r, tau = params
                decisions['y'][(self.vehicle_id, q, r, tau)] = 1
                decisions['Y'][(self.vehicle_id, q, r, tau)] = 1
                decisions['Y_star'][(self.vehicle_id, q, r, tau)] = 1
            
            elif action_type == 'travel_future':
                q, r, tau = params
                decisions['y'][(self.vehicle_id, q, r, tau)] = 1
                decisions['Y'][(self.vehicle_id, q, r, tau)] = 1
            
            elif action_type == 'charge':
                q, tau, energy_change = params
                decisions['gamma_ch'][(self.vehicle_id, q, tau)] = min(1.0, energy_change / self.Gamma_ch)
            
            elif action_type == 'discharge':
                q, tau, energy_change = params
                decisions['gamma_dch'][(self.vehicle_id, q, tau)] = min(1.0, energy_change / self.Gamma_dch)
            
            current_id = next_id
        
        return decisions, float(best_cost)
