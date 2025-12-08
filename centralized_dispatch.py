import math
import gurobipy as gp
from gurobipy import GRB
from typing import Dict, List, Tuple, Set

class CentralizedDispatch:
    """
    Implements the Maximum Stability Dispatch policy for Shared Autonomous Electric Vehicles (SAEVs)
    as described in the updated paper formulation, using Gurobi for optimization.
    """
    
    def __init__(self, 
                 N: List[int],                 # Set of nodes
                 V: List[int],                 # Set of vehicles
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
                 time_limit: int = None,       # Time limit for optimization (seconds)
                 mip_gap: float = 0.01,        # MIP gap tolerance
                 NumFocus: int = 3,            # Numeric focus for solution quality
                 intTol: float = 1e-9,         # Integer feasibility tolerance
                 feasTol: float = 1e-9,        # Feasibility tolerance
                 threads: int = None,          # Number of threads
                 verbose: bool = False):       # Whether to display solver output
        """
        Initialize the Maximum Stability Dispatch optimizer.
        """
        # Store parameters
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
        
        # Weights for objective function
        self.mu_w = mu_w
        self.mu_Y = mu_Y
        self.mu_ch = mu_ch
        self.mu_dch = mu_dch
        self.mu_T = mu_T
        
        # Solver parameters
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.NumFocus  = NumFocus
        self.intTol  = intTol
        self.feasTol = feasTol
        
        self.threads = threads
        self.verbose = verbose
        
        # Pre-compute adaptive minimum energy (energy needed to reach nearest charger)
        self.min_energy_to_charger = self._precompute_min_energy_to_charger()
        self.e_min_adaptive = [self.e_min + self.min_energy_to_charger[q] for q in range(len(N))]
        
        # Model and variables
        self.model = None
        self.vars = {}
        self.constraints = {}
        
        # Build the model structure (without data)
        self._build_model_structure()
    
    def _precompute_min_energy_to_charger(self) -> List[float]:
        """
        Pre-compute minimum energy needed to reach nearest charging station from each node.
        Matches the implementation in vehicle_shortest_path_linearized.py
        
        Returns:
            List[float]: min_energy[q] = minimum energy to reach any charging station from node q
        """
        num_nodes = len(self.N)
        
        # Identify charging station nodes
        charging_nodes = [q for q in range(num_nodes) if self.N_q[q] > 0]
        
        if len(charging_nodes) == 0:
            # No charging stations - return zeros (shouldn't happen in practice)
            return [0.0] * num_nodes
        
        min_energy = [0.0] * num_nodes
        
        for q in range(num_nodes):
            if self.N_q[q] > 0:
                # Already at a charging station
                min_energy[q] = 0.0
            else:
                # Find minimum energy to reach any charging station
                # B_qr[q][r] = energy from q to r
                min_energy[q] = min(self.B_qr[q][r] for r in charging_nodes)
        
        return min_energy

    def _build_model_structure(self):
        """
        Build the optimization model structure with static constraints that don't depend on time-varying data.
        """
        # Create a new model
        self.model = gp.Model("SAEV_Maximum_Stability_Dispatch")
        
        # Set model parameters
        if self.time_limit is not None:
            self.model.setParam('TimeLimit', self.time_limit)
        self.model.setParam('MIPGap', self.mip_gap)
        if self.threads is not None:
            self.model.setParam('Threads', self.threads)
        if not self.verbose:
            self.model.setParam('OutputFlag', 0)
            
        # Solution quality parameters
        if self.NumFocus is not None:
            self.model.setParam('NumericFocus', self.NumFocus)  # Highest precision
        if self.intTol is not None:
            self.model.setParam('IntFeasTol', self.intTol)  # Tighter integer feasibility
        if self.feasTol is not None:
            self.model.setParam('FeasibilityTol', self.feasTol)  # Tighter feasibility tolerance
        
        # Create decision variables
        self._create_variables()
        
        # Create constraints that don't depend on time-varying data
        self._create_static_constraints()
        
        # Create dictionaries for dynamic constraints
        self.constraints['initial_x'] = {}
        self.constraints['initial_e'] = {}
        self.constraints['initial_w'] = {}
        self.constraints['queue_dynamics'] = {}
        self.constraints['vehicle_availability'] = {}
        
        # Create the objective variable
        self.obj = self.model.addVar(name="objective", lb=-float('inf'), ub=float('inf'))
        self.model.setObjective(self.obj, GRB.MAXIMIZE)
        
        self.model.update()
    
    def _create_variables(self):
        """
        Create all decision variables for the model.
        """
        # y_qr^v(t+τ) - Vehicle movement variables (empty movement)
        y = {}
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:  # No self-loops for empty movement
                        for tau in range(self.T + 1):
                            y[v, q, r, tau] = self.model.addVar(
                                vtype=GRB.BINARY,
                                name=f"y_{v}_{q}_{r}_{tau}"
                            )
        self.vars['y'] = y
        
        # Y_qr^v(t+τ) - Future passenger pickup variables
        Y = {}
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:  # No self-loops for passenger trips
                        for tau in range(self.T + 1):
                            Y[v, q, r, tau] = self.model.addVar(
                                vtype=GRB.BINARY,
                                name=f"Y_{v}_{q}_{r}_{tau}"
                            )
        self.vars['Y'] = Y
        
        # Y*_qr^v(t+τ) - Current queue passenger pickup variables
        Y_star = {}
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:  # No self-loops for passenger trips
                        for tau in range(self.T + 1):
                            Y_star[v, q, r, tau] = self.model.addVar(
                                vtype=GRB.BINARY,
                                name=f"Y_star_{v}_{q}_{r}_{tau}"
                            )
        self.vars['Y_star'] = Y_star
        
        # γ_q,ch^v(t+τ) - Continuous charging decision variables
        gamma_ch = {}
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    gamma_ch[v, q, tau] = self.model.addVar(
                        vtype=GRB.CONTINUOUS,
                        lb=0.0,
                        ub=1.0,
                        name=f"gamma_ch_{v}_{q}_{tau}"
                    )
        self.vars['gamma_ch'] = gamma_ch
        
        # γ_q,dch^v(t+τ) - Continuous discharging decision variables
        gamma_dch = {}
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    gamma_dch[v, q, tau] = self.model.addVar(
                        vtype=GRB.CONTINUOUS,
                        lb=0.0,
                        ub=1.0,
                        name=f"gamma_dch_{v}_{q}_{tau}"
                    )
        self.vars['gamma_dch'] = gamma_dch
        
        # γ̂_q,ch^v(t+τ) - Binary charging decision variables
        gamma_hat_ch = {}
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    gamma_hat_ch[v, q, tau] = self.model.addVar(
                        vtype=GRB.BINARY,
                        name=f"gamma_hat_ch_{v}_{q}_{tau}"
                    )
        self.vars['gamma_hat_ch'] = gamma_hat_ch
        
        # γ̂_q,dch^v(t+τ) - Binary discharging decision variables
        gamma_hat_dch = {}
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    gamma_hat_dch[v, q, tau] = self.model.addVar(
                        vtype=GRB.BINARY,
                        name=f"gamma_hat_dch_{v}_{q}_{tau}"
                    )
        self.vars['gamma_hat_dch'] = gamma_hat_dch
        
        # x_q^v(t+τ) - Vehicle location variables
        x = {}
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    x[v, q, tau] = self.model.addVar(
                        vtype=GRB.BINARY,
                        name=f"x_{v}_{q}_{tau}"
                    )
        self.vars['x'] = x
        
        # w_qr(t+τ) - Queue length variables
        w = {}
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:  # Only need queues for different O-D pairs
                    for tau in range(self.T + 1):
                        w[q, r, tau] = self.model.addVar(
                            vtype=GRB.CONTINUOUS,
                            lb=0.0,
                            name=f"w_{q}_{r}_{tau}"
                        )
        self.vars['w'] = w
        
        # e^v(t+τ) - Energy level variables with ADAPTIVE bounds
        e = {}
        for v in range(len(self.V)):
            for tau in range(self.T + 1):
                e[v, tau] = self.model.addVar(
                    vtype=GRB.CONTINUOUS,
                    lb=self.e_min,  # Global minimum
                    ub=self.e_max,
                    name=f"e_{v}_{tau}"
                )
        self.vars['e'] = e
        
        self.model.update()
    
    def _create_static_constraints(self):
        """
        Create constraints that don't depend on time-varying data.
        """
        # Initialize constraint dictionaries
        self.constraints = {
            'vehicle_flow': {},       # Constraint (ConstM1)
            'energy_dynamics': {},    # Constraint (gamma)
            'vehicle_action': {},     # Constraint (ConstM2)
            'pickup_limit': {},       # Constraint (ConstM3)
            'charger_capacity': {},   # Constraint (NQ)
            'charging_binary': {},    # Constraint (chargedecision)
            'discharging_binary': {}, # Constraint (dischargedecision)
            'Y_star_inequality': {}, # Constraint (Y_star_inequality)
            'Y_inequality': {},       # Constraint (Y_inequality)
            'energy_bounds': {},      # Constraint (ebounds) - ADAPTIVE
            'energy_feasibility': {}  # Constraint for travel feasibility
        }
        
        # Y_star total definition constraints - link Y_star_tot to sum of Y_star over time
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for tau in range(self.T + 1):
                            self.constraints['Y_star_inequality'][v, q, r, tau] = self.model.addConstr(
                                self.vars['Y_star'][v, q, r, tau] <= self.vars['Y'][v, q, r, tau],
                                name=f"Y_star_inequality_{v}_{q}_{r}_{tau}"
                            )
                            self.constraints['Y_inequality'][v, q, r, tau] = self.model.addConstr(
                                self.vars['Y'][v, q, r, tau] <= self.vars['y'][v, q, r, tau],
                                name=f"Y_inequality_{v}_{q}_{r}_{tau}"
                            )

        # Vehicle flow conservation constraints (ConstM1) - Updated formulation
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for tau in range(self.T):  # tau from 0 to T-1
                    # Inflow from other nodes
                    inflow_expr = gp.LinExpr()
                    for s in range(len(self.N)):
                        if s != q and tau + 1 - math.ceil(self.C_qr[s][q]/self.timestep) >= 0:
                            # Add all types of arrivals: Y_star, Y, and y
                            if (v, s, q, tau + 1 - math.ceil(self.C_qr[s][q]/self.timestep)) in self.vars['y']:
                                inflow_expr.add(self.vars['y'][v, s, q, tau + 1 - math.ceil(self.C_qr[s][q]/self.timestep)])
                    
                    # Outflow to other nodes
                    outflow_expr = gp.LinExpr()
                    for r in range(len(self.N)):
                        if r != q:
                            # Add all types of departures: Y_star, Y, and y
                            if (v, q, r, tau) in self.vars['y']:
                                outflow_expr.add(self.vars['y'][v, q, r, tau])
                    
                    self.constraints['vehicle_flow'][v, q, tau] = self.model.addConstr(
                        self.vars['x'][v, q, tau + 1] == self.vars['x'][v, q, tau] + inflow_expr - outflow_expr,
                        name=f"vehicle_flow_{v}_{q}_{tau}"
                    )
        
        # Energy dynamics constraints (gamma) - Updated formulation
        for v in range(len(self.V)):
            for tau in range(self.T):  # tau from 0 to T-1
                energy_expr = gp.LinExpr(self.vars['e'][v, tau])
                
                # Subtract energy consumed by all types of travel
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r:
                            energy_consumption = 0
                            if (v, q, r, tau) in self.vars['y']:
                                energy_consumption += self.vars['y'][v, q, r, tau] * self.B_qr[q][r]
                            energy_expr.add(-energy_consumption)
                
                # Add energy from charging and subtract from discharging
                for q in range(len(self.N)):
                    energy_expr.add(self.vars['gamma_ch'][v, q, tau] * self.Gamma_ch)
                    energy_expr.add(self.vars['gamma_dch'][v, q, tau] * (-self.Gamma_dch))
                
                self.constraints['energy_dynamics'][v, tau] = self.model.addConstr(
                    self.vars['e'][v, tau + 1] == energy_expr,
                    name=f"energy_dynamics_{v}_{tau}"
                )
        
        # Vehicle action constraints (ConstM2) - Updated formulation
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    action_expr = gp.LinExpr()
                    
                    # Add all outgoing actions
                    for r in range(len(self.N)):
                        if r != q:
                            if (v, q, r, tau) in self.vars['y']:
                                action_expr.add(self.vars['y'][v, q, r, tau])
                    
                    # Add charging/discharging actions
                    action_expr.add(self.vars['gamma_hat_ch'][v, q, tau])
                    action_expr.add(self.vars['gamma_hat_dch'][v, q, tau])
                    
                    self.constraints['vehicle_action'][v, q, tau] = self.model.addConstr(
                        action_expr <= self.vars['x'][v, q, tau],
                        name=f"vehicle_action_{v}_{q}_{tau}"
                    )
        
        # Pickup limit constraints (ConstM3) - Updated formulation
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T + 1):
                        pickup_expr = gp.LinExpr()
                        for v in range(len(self.V)):
                            if (v, q, r, tau) in self.vars['Y']:
                                pickup_expr.add(self.vars['Y'][v, q, r, tau])
                        
                        self.constraints['pickup_limit'][q, r, tau] = self.model.addConstr(
                            pickup_expr <= self.vars['w'][q, r, tau],
                            name=f"pickup_limit_{q}_{r}_{tau}"
                        )
        
        # Charger capacity constraints (NQ)
        for q in range(len(self.N)):
            for tau in range(self.T + 1):
                charge_expr = gp.LinExpr()
                for v in range(len(self.V)):
                    charge_expr.add(self.vars['gamma_hat_ch'][v, q, tau])
                    charge_expr.add(self.vars['gamma_hat_dch'][v, q, tau])
                
                self.constraints['charger_capacity'][q, tau] = self.model.addConstr(
                    charge_expr <= self.N_q[q],
                    name=f"charger_capacity_{q}_{tau}"
                )
        
        # Charging binary constraints (chargedecision)
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    self.constraints['charging_binary'][v, q, tau] = self.model.addConstr(
                        self.vars['gamma_ch'][v, q, tau] <= self.vars['gamma_hat_ch'][v, q, tau],
                        name=f"charging_binary_{v}_{q}_{tau}"
                    )
        
        # Discharging binary constraints (dischargedecision)
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    self.constraints['discharging_binary'][v, q, tau] = self.model.addConstr(
                        self.vars['gamma_dch'][v, q, tau] <= self.vars['gamma_hat_dch'][v, q, tau],
                        name=f"discharging_binary_{v}_{q}_{tau}"
                    )
        
        # Add ADAPTIVE energy feasibility constraints for travel
        # Vehicle can only travel if it has enough energy to reach destination AND nearest charger
        for v in range(len(self.V)):
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for tau in range(self.T + 1):
                            if (v, q, r, tau) in self.vars['y']:
                                # Energy after travel must be >= adaptive minimum at destination
                                energy_needed = self.B_qr[q][r]
                                min_energy_at_dest = self.e_min_adaptive[r]
                                
                                # This constraint ensures: e[v,tau] - B_qr[q,r] >= e_min_adaptive[r] when y=1
                                # Reformulated as: e[v,tau] >= y * (B_qr[q,r] + e_min_adaptive[r])
                                self.constraints['energy_feasibility'][v, q, r, tau] = self.model.addConstr(
                                    self.vars['e'][v, tau] >= self.vars['y'][v, q, r, tau] * (energy_needed + min_energy_at_dest),
                                    name=f"energy_feasibility_{v}_{q}_{r}_{tau}"
                                )
        
        self.model.update()
    
    def solve_problem(self, 
                     w_qr: List[List[int]],      # Current queue lengths
                     d_qr: List[List[float]],    # Predicted future demand
                     x_v: List[int],             # Current or future vehicle locations
                     t_v: List[int],             # Time until vehicle is available at location x_v
                     e_v: List[float]):          # Current energy levels
        """
        Update the model with current data and solve the optimization problem.
        
        Args:
            w_qr: Current queue lengths for each origin-destination pair
            d_qr: Predicted future demand for each origin-destination pair
            x_v: Current location (node) of each vehicle, or future location if t_v > 0
            t_v: Time until each vehicle is available at location x_v (0 if already available)
            e_v: Current energy level of each vehicle
            
        Returns:
            Dictionary with optimal decisions: y, Y, Y_star, gamma_ch, gamma_dch
        """
        # Update the model with current data
        self._update_model_data(w_qr, d_qr, x_v, t_v, e_v)
        
        # Solve the model
        self.model.optimize()
            
        # Extract and return the results
        return self._extract_results()
    
    def _update_model_data(self, w_qr, d_qr, x_v, t_v, e_v):
        """
        Update the model with time-varying data.
        """
        # Remove previous dynamic constraints
        for constraint_type in ['initial_x', 'initial_e', 'initial_w', 'queue_dynamics', 'current_queue_limit', 'vehicle_availability']:
            for key, constr in self.constraints.get(constraint_type, {}).items():
                self.model.remove(constr)
            self.constraints[constraint_type] = {}
        
        # Update initial vehicle locations and availability based on t_v
        for v in range(len(self.V)):
            arrival_time = t_v[v]
            target_location = x_v[v]
            
            # Handle initial vehicle locations
            for q in range(len(self.N)):
                if q == target_location:
                    self.constraints['initial_x'][v, q] = self.model.addConstr(
                        self.vars['x'][v, q, 0] == 1,
                        name=f"initial_x_{v}_{q}"
                    )
                else:
                    self.constraints['initial_x'][v, q] = self.model.addConstr(
                        self.vars['x'][v, q, 0] == 0,
                        name=f"initial_x_{v}_{q}"
                    )
            
            # Vehicle availability constraints for future time periods
            if arrival_time > 0:
                # Vehicle cannot be used for any actions before arrival time
                for tau in range(min(arrival_time, self.T + 1)):
                    for q in range(len(self.N)):
                        # No movement from any node
                        for r in range(len(self.N)):
                            if q != r:
                                if (v, q, r, tau) in self.vars['y']:
                                    self.constraints['vehicle_availability'][v, q, r, tau, 'y'] = self.model.addConstr(
                                        self.vars['y'][v, q, r, tau] == 0,
                                        name=f"no_movement_y_{v}_{q}_{r}_{tau}"
                                    )
                                
                        # No charging or discharging at any node
                        self.constraints['vehicle_availability'][v, q, tau, 'ch'] = self.model.addConstr(
                            self.vars['gamma_hat_ch'][v, q, tau] == 0,
                            name=f"no_charging_{v}_{q}_{tau}"
                        )
                        
                        self.constraints['vehicle_availability'][v, q, tau, 'dch'] = self.model.addConstr(
                            self.vars['gamma_hat_dch'][v, q, tau] == 0,
                            name=f"no_discharging_{v}_{q}_{tau}"
                        )
        
        # Update initial energy levels
        for v in range(len(self.V)):
            self.constraints['initial_e'][v] = self.model.addConstr(
                self.vars['e'][v, 0] == e_v[v],
                name=f"initial_e_{v}"
            )
        
        # Update initial queue lengths
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    self.constraints['initial_w'][q, r] = self.model.addConstr(
                        self.vars['w'][q, r, 0] == w_qr[q][r],
                        name=f"initial_w_{q}_{r}"
                    )
        
        # Update queue dynamics constraints (eqw) - Updated formulation
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T):  # tau from 0 to T-1
                        pickup_expr = gp.LinExpr()
                        for v in range(len(self.V)):
                            if (v, q, r, tau) in self.vars['Y']:
                                pickup_expr.add(self.vars['Y'][v, q, r, tau])
                        
                        self.constraints['queue_dynamics'][q, r, tau] = self.model.addConstr(
                            self.vars['w'][q, r, tau + 1] == self.vars['w'][q, r, tau] + d_qr[q][r]*self.timestep - pickup_expr,
                            name=f"queue_dynamics_{q}_{r}_{tau}"
                        )
        
        # Update current queue limit constraints (localW) - New constraint
        self.constraints['current_queue_limit'] = {}
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    pickup_expr = gp.LinExpr()
                    for tau in range(1, self.T + 1):  # tau from 1 to T
                        for v in range(len(self.V)):
                            if (v, q, r, tau) in self.vars['Y_star']:
                                pickup_expr.add(self.vars['Y_star'][v, q, r, tau])
                    
                    self.constraints['current_queue_limit'][q, r] = self.model.addConstr(
                        pickup_expr <= w_qr[q][r],
                        name=f"current_queue_limit_{q}_{r}"
                    )
        
        # Update the objective function
        obj_expr = self._create_objective_expression(w_qr)
        
        # Remove old objective definition if it exists
        for constr in self.model.getConstrs():
            if constr.ConstrName == "obj_def":
                self.model.remove(constr)
                
        # Update the objective
        self.model.addConstr(self.obj == obj_expr, name="obj_def")
        
        self.model.update()
    
    def _create_objective_expression(self, w_qr):
        """
        Create the objective function expression based on updated formulation.
        """
        obj_expr = gp.LinExpr()
        
        # Updated objective function as per new formulation
        for tau in range(self.T + 1):  # tau from 1 to T
            # Term 1: Pressure term (μ_w * w_qr(t) * Y*_qr^v(t + τ))
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for v in range(len(self.V)):
                            if (v, q, r, tau) in self.vars['Y_star']:
                                obj_expr.add(self.mu_w * w_qr[q][r] * self.vars['Y_star'][v, q, r, tau])
            
            # Term 2: Service value term (μ_Y * (Y*_qr^v(t+τ) + Y_qr^v(t+τ)))
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for v in range(len(self.V)):
                            if (v, q, r, tau) in self.vars['Y']:
                                obj_expr.add(self.mu_Y/(tau+1) * self.vars['Y'][v, q, r, tau])
            
            # Term 3: Charging cost term (-μ_ch * γ_q,ch^v(t+τ) * Γ_q,ch^v)
            for q in range(len(self.N)):
                for v in range(len(self.V)):
                    obj_expr.add(-self.mu_ch * self.vars['gamma_ch'][v, q, tau] * self.Gamma_ch)
            
            # Term 4: Discharging value term (μ_dch * γ_q,dch^v(t+τ) * Γ_q,dch^v)
            for q in range(len(self.N)):
                for v in range(len(self.V)):
                    obj_expr.add(self.mu_dch * self.vars['gamma_dch'][v, q, tau] * self.Gamma_dch)
            
            # Term 5: Time-sensitive service term (μ_T * Y*_qr^v(t+τ) / τ)
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for v in range(len(self.V)):
                            if (v, q, r, tau) in self.vars['Y_star']:
                                obj_expr.add(self.mu_T * self.vars['Y_star'][v, q, r, tau] / (tau+1))  # Avoid division by zero
        
        # Normalize by time horizon
        obj_expr = obj_expr * (1.0 / self.T)
        
        return obj_expr
    
    def _extract_results(self):
        """
        Extract the optimization results.
        """
        if self.model.status == GRB.OPTIMAL or self.model.status == GRB.TIME_LIMIT:
            # Extract empty vehicle movement decisions
            y_decisions = {}
            for v in range(len(self.V)):
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r and (v, q, r, 0) in self.vars['y']:
                            y_val = self.vars['y'][v, q, r, 0].X
                            if y_val > 0.5:  # Binary variable threshold
                                y_decisions[(v, q, r)] = 1
            
            # Extract future passenger pickup decisions
            Y_decisions = {}
            for v in range(len(self.V)):
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r and (v, q, r, 0) in self.vars['Y']:
                            Y_val = self.vars['Y'][v, q, r, 0].X
                            if Y_val > 0.5:  # Binary variable threshold
                                Y_decisions[(v, q, r)] = 1
            
            # Extract current queue passenger pickup decisions
            Y_star_decisions = {}
            for v in range(len(self.V)):
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r and (v, q, r, 0) in self.vars['Y_star']:
                            Y_star_val = self.vars['Y_star'][v, q, r, 0].X
                            if Y_star_val > 0.5:  # Binary variable threshold
                                Y_star_decisions[(v, q, r)] = 1
            
            # Extract charging decisions
            gamma_ch_decisions = {}
            for v in range(len(self.V)):
                for q in range(len(self.N)):
                    gamma_ch_val = self.vars['gamma_ch'][v, q, 0].X
                    if gamma_ch_val > 0.01:  # Continuous variable threshold
                        gamma_ch_decisions[(v, q)] = gamma_ch_val
            
            # Extract discharging decisions
            gamma_dch_decisions = {}
            for v in range(len(self.V)):
                for q in range(len(self.N)):
                    gamma_dch_val = self.vars['gamma_dch'][v, q, 0].X
                    if gamma_dch_val > 0.01:  # Continuous variable threshold
                        gamma_dch_decisions[(v, q)] = gamma_dch_val
            
            return {
                'status': 'optimal' if self.model.status == GRB.OPTIMAL else 'time_limit',
                'objective_value': self.model.objVal,
                'y': y_decisions,
                'Y': Y_decisions,
                'Y_star': Y_star_decisions,
                'gamma_ch': gamma_ch_decisions,
                'gamma_dch': gamma_dch_decisions
            }
        else:
            return {
                'status': 'infeasible' if self.model.status == GRB.INFEASIBLE else 'error',
                'objective_value': None,
                'y': {},
                'Y': {},
                'Y_star': {},
                'gamma_ch': {},
                'gamma_dch': {}
            }