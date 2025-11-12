import math
import numpy as np
from typing import Dict, List, Tuple, Optional

class GreedyVehicle:
    """
    Rule-based greedy vehicle dispatch.
    - Serve shortest trip from current location if available
    - Otherwise move to nearest node with passengers
    - If no passengers feasible, go to nearest charging station
    - Always charge completely before leaving
    """
    
    def __init__(self,
                 vehicle_id: int,
                 N: List[int],
                 N_q: List[int],
                 C_qr: List[List[int]],
                 B_qr: List[List[float]],
                 Gamma_ch: float,
                 e_min: float,
                 e_max: float):
        
        self.vehicle_id = vehicle_id
        self.N = N
        self.N_q = N_q
        self.num_nodes = len(N)
        self.C_qr = np.array(C_qr)
        self.B_qr = np.array(B_qr)
        self.Gamma_ch = Gamma_ch
        self.e_min = e_min
        self.e_max = e_max
        
        # Pre-compute minimum energy to reach any charging station from each node
        self.min_energy_to_charger = self._compute_min_energy_to_charger()
    
    def _compute_min_energy_to_charger(self) -> np.ndarray:
        """
        Compute minimum energy needed to reach nearest charging station from each node.
        Returns: min_energy[q] = min energy to reach any charging station from q
        """
        charging_nodes = [q for q in range(self.num_nodes) if self.N_q[q] > 0]
        
        if len(charging_nodes) == 0:
            return np.zeros(self.num_nodes, dtype=np.float32)
        
        min_energy = np.zeros(self.num_nodes, dtype=np.float32)
        
        for q in range(self.num_nodes):
            if self.N_q[q] > 0:
                min_energy[q] = 0.0  # Already at charging station
            else:
                min_energy[q] = min(self.B_qr[q][r] for r in charging_nodes)
        
        return min_energy
    
    def _find_nearest_charger(self, current_location: int) -> Optional[int]:
        """Find nearest charging station from current location."""
        charging_nodes = [q for q in range(self.num_nodes) if self.N_q[q] > 0]
        
        if len(charging_nodes) == 0:
            return None
        
        if current_location in charging_nodes:
            return current_location
        
        # Find nearest charger by energy consumption
        min_energy = float('inf')
        nearest_charger = None
        
        for charger_node in charging_nodes:
            energy = self.B_qr[current_location][charger_node]
            if energy < min_energy:
                min_energy = energy
                nearest_charger = charger_node
        
        return nearest_charger
    
    def _find_shortest_local_trip(self,
                                  current_location: int,
                                  current_energy: float,
                                  w_qr_remaining: np.ndarray) -> Optional[int]:
        """
        Find shortest trip originating from current location.
        
        Returns:
            destination node if feasible trip found, else None
        """
        q = current_location
        best_destination = None
        min_travel_time = float('inf')
        
        for r in range(self.num_nodes):
            if q == r or w_qr_remaining[q, r] < 0.5:
                continue
            
            # Energy needed: q -> r -> nearest_charger_from_r
            energy_to_dest = self.B_qr[q][r]
            energy_to_charger = self.min_energy_to_charger[r]
            total_energy_needed = energy_to_dest + energy_to_charger
            
            # Check if feasible
            if current_energy - total_energy_needed >= self.e_min:
                # Prefer shortest travel time
                if self.C_qr[q][r] < min_travel_time:
                    min_travel_time = self.C_qr[q][r]
                    best_destination = r
        
        return best_destination
    
    def _find_nearest_node_with_passengers(self,
                                          current_location: int,
                                          current_energy: float,
                                          w_qr_remaining: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Find nearest node with available passengers that vehicle can serve.
        
        Returns:
            (origin, destination) if feasible passenger found, else None
        """
        best_od = None
        min_distance_to_origin = float('inf')
        
        for q in range(self.num_nodes):
            if q == current_location:
                continue  # Already checked local trips
            
            # Check if this node has any passengers
            has_passengers = False
            for r in range(self.num_nodes):
                if q != r and w_qr_remaining[q, r] >= 0.5:
                    has_passengers = True
                    break
            
            if not has_passengers:
                continue
            
            # Find best destination from this origin
            for r in range(self.num_nodes):
                if q == r or w_qr_remaining[q, r] < 0.5:
                    continue
                
                # Energy needed: current_loc -> q -> r -> nearest_charger_from_r
                energy_to_origin = self.B_qr[current_location][q]
                energy_to_dest = self.B_qr[q][r]
                energy_to_charger = self.min_energy_to_charger[r]
                total_energy_needed = energy_to_origin + energy_to_dest + energy_to_charger
                
                # Check if feasible
                if current_energy - total_energy_needed >= self.e_min:
                    # Prefer nearest origin
                    if self.C_qr[current_location][q] < min_distance_to_origin:
                        min_distance_to_origin = self.C_qr[current_location][q]
                        # Choose shortest trip from this origin
                        best_r = min(
                            (rr for rr in range(self.num_nodes) 
                             if q != rr and w_qr_remaining[q, rr] >= 0.5
                             and current_energy - (self.B_qr[current_location][q] + self.B_qr[q][rr] + self.min_energy_to_charger[rr]) >= self.e_min),
                            key=lambda rr: self.C_qr[q][rr],
                            default=None
                        )
                        if best_r is not None:
                            best_od = (q, best_r)
        
        return best_od
    
    def make_decision(self,
                     current_location: int,
                     current_energy: float,
                     w_qr_remaining: np.ndarray,
                     N_q_remaining: np.ndarray) -> Dict:
        """
        Make greedy decision for this vehicle.
        
        Priority:
        1. Charge if at station and not fully charged
        2. Serve shortest local trip if available
        3. Move to nearest node with passengers
        4. Go to charging station if low energy
        5. Idle
        
        Returns:
            decisions: Dict with 'action', 'origin', 'destination', 'charge_amount'
        """
        decisions = {
            'action': None,
            'origin': None,
            'destination': None,
            'charge_amount': 0.0
        }
        
        # Check if at a charging station
        at_charging_station = self.N_q[current_location] > 0
        
        if at_charging_station:
            # If not fully charged and capacity available, charge
            if current_energy < self.e_max - 0.01 and N_q_remaining[current_location] > 0:
                charge_amount = min(self.Gamma_ch, self.e_max - current_energy)
                decisions['action'] = 'charge'
                decisions['charge_amount'] = charge_amount
                return decisions
            
            # If at capacity but need to charge, wait
            if current_energy < self.e_max - 0.01 and N_q_remaining[current_location] == 0:
                decisions['action'] = 'idle'
                return decisions
        
        # Priority 1: Serve shortest trip from current location
        local_destination = self._find_shortest_local_trip(
            current_location, current_energy, w_qr_remaining
        )
        
        if local_destination is not None:
            decisions['action'] = 'serve_passenger'
            decisions['origin'] = current_location
            decisions['destination'] = local_destination
            return decisions
        
        # Priority 2: Move to nearest node with passengers
        remote_passenger = self._find_nearest_node_with_passengers(
            current_location, current_energy, w_qr_remaining
        )
        
        if remote_passenger is not None:
            decisions['action'] = 'serve_passenger'
            decisions['origin'] = remote_passenger[0]
            decisions['destination'] = remote_passenger[1]
            return decisions
        
        # Priority 3: No feasible passengers - go to nearest charger
        nearest_charger = self._find_nearest_charger(current_location)
        
        if nearest_charger is not None and nearest_charger != current_location:
            # Check if we have enough energy to reach charger
            energy_to_charger = self.B_qr[current_location][nearest_charger]
            
            if current_energy - energy_to_charger >= self.e_min:
                decisions['action'] = 'travel_to_charger'
                decisions['destination'] = nearest_charger
                return decisions
        
        # Can't do anything - idle
        decisions['action'] = 'idle'
        return decisions
