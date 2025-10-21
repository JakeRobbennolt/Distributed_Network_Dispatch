import math
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from typing import Dict, List, Tuple, Set
import copy

class VehicleGroupSubproblem:
    """
    Individual vehicle group subproblem for ADMM decomposition.
    """
    
    def __init__(self, group_id, vehicle_ids, N, N_q, C_qr, B_qr, Gamma_ch, Gamma_dch, 
                 e_min, e_max, T, timestep, mu_w, mu_Y, mu_ch, mu_dch, mu_T, rho,
                 time_limit, mip_gap, NumFocus, intTol, feasTol, threads, verbose):
        """
        Initialize vehicle group subproblem.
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

        self.epsilon = np.random.uniform(0.05, 0.15)  # Random between 0.05 and 0.15

        # Solver parameters
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.NumFocus = NumFocus
        self.intTol = intTol
        self.feasTol = feasTol
        self.threads = threads
        self.verbose = verbose
        
        # Model and variables
        self.model = None
        self.vars = {}
        self.constraints = {}
        
        # Current solution
        self.current_solution = {}
        
        # Build the vehicle group subproblem structure
        self._build_vehicle_group_model()
    
    def _build_vehicle_group_model(self):
        """
        Build the optimization model for this vehicle group (based on centralized structure).
        """
        # Create a new model
        self.model = gp.Model(f"SAEV_Vehicle_Group_{self.group_id}")
        
        # Set model parameters
        if self.time_limit is not None:
            self.model.setParam('TimeLimit', self.time_limit)
        self.model.setParam('MIPGap', self.mip_gap)
        if self.threads is not None:
            self.model.setParam('Threads', self.threads)
        if not self.verbose:
            self.model.setParam('OutputFlag', 0)
            
        # Network flow specific parameters
        self.model.setParam('Method', 2)  # Barrier method for QP
        self.model.setParam('NetworkAlg', 1)  # Network simplex for LP relaxation
        self.model.setParam('Cuts', 2)  # Aggressive cuts
        self.model.setParam('Presolve', 2)  # Aggressive presolve
        self.model.setParam('PreCrush', 1)  # Enable presolve crushing
        
        # For mixed-integer problems with network structure
        self.model.setParam('MIPFocus', 1)  # Focus on finding feasible solutions quickly
        self.model.setParam('Heuristics', 0.2)  # More time on heuristics
        self.model.setParam('NodeMethod', 2)  # Barrier at nodes
        
        # Solution quality parameters
        if self.NumFocus is not None:
            self.model.setParam('NumericFocus', self.NumFocus)
        if self.intTol is not None:
            self.model.setParam('IntFeasTol', self.intTol)
        if self.feasTol is not None:
            self.model.setParam('FeasibilityTol', self.feasTol)
        
        
        # Create decision variables (only for vehicles in this group)
        self._create_variables()
        
        # Create constraints that don't depend on time-varying data
        self._create_static_constraints()
        
        # Create dictionaries for dynamic constraints
        self.constraints['initial_x'] = {}
        self.constraints['initial_e'] = {}
        self.constraints['initial_w'] = {}
        self.constraints['queue_dynamics'] = {}
        self.constraints['vehicle_availability'] = {}
        self.constraints['proximal_terms'] = {}
        
        # Create the objective variable
        self.obj = self.model.addVar(name="objective", lb=-float('inf'), ub=float('inf'))
        self.model.setObjective(self.obj, GRB.MAXIMIZE)
        
        self.model.update()
    
    def _create_variables(self):
        """
        Create all decision variables for the vehicles in this group.
        """
        # Only create variables for vehicles in this group
        vehicle_set = self.vehicle_ids
        
        # y_qr^v(t+τ) - Vehicle movement variables (empty movement)
        y = {}
        for v in vehicle_set:
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for tau in range(self.T + 1):
                            y[v, q, r, tau] = self.model.addVar(
                                vtype=GRB.BINARY,
                                name=f"y_{v}_{q}_{r}_{tau}"
                            )
        self.vars['y'] = y
        
        # Y_qr^v(t+τ) - Future passenger pickup variables
        Y = {}
        for v in vehicle_set:
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for tau in range(self.T + 1):
                            Y[v, q, r, tau] = self.model.addVar(
                                vtype=GRB.BINARY,
                                name=f"Y_{v}_{q}_{r}_{tau}"
                            )
        self.vars['Y'] = Y
        
        # Y*_qr^v(t+τ) - Current queue passenger pickup variables
        Y_star = {}
        for v in vehicle_set:
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for tau in range(self.T + 1):
                            Y_star[v, q, r, tau] = self.model.addVar(
                                vtype=GRB.BINARY,
                                name=f"Y_star_{v}_{q}_{r}_{tau}"
                            )
        self.vars['Y_star'] = Y_star
        
        # Y*_qr_tot^v - Total current queue passenger pickups (sum over all timesteps)
        Y_star_tot = {}
        for v in vehicle_set:
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        Y_star_tot[v, q, r] = self.model.addVar(
                            vtype=GRB.CONTINUOUS,
                            lb=0.0,
                            name=f"Y_star_tot_{v}_{q}_{r}"
                        )
        self.vars['Y_star_tot'] = Y_star_tot
        
        # γ_q,ch^v(t+τ) - Continuous charging decision variables
        gamma_ch = {}
        for v in vehicle_set:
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
        for v in vehicle_set:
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
        for v in vehicle_set:
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    gamma_hat_ch[v, q, tau] = self.model.addVar(
                        vtype=GRB.BINARY,
                        name=f"gamma_hat_ch_{v}_{q}_{tau}"
                    )
        self.vars['gamma_hat_ch'] = gamma_hat_ch
        
        # γ̂_q,dch^v(t+τ) - Binary discharging decision variables
        gamma_hat_dch = {}
        for v in vehicle_set:
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    gamma_hat_dch[v, q, tau] = self.model.addVar(
                        vtype=GRB.BINARY,
                        name=f"gamma_hat_dch_{v}_{q}_{tau}"
                    )
        self.vars['gamma_hat_dch'] = gamma_hat_dch
        
        # γ̂_q,chdch^v(t+τ) - Binary charging station usage decision variables
        gamma_hat_ch_dch = {}
        for v in vehicle_set:
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    gamma_hat_ch_dch[v, q, tau] = self.model.addVar(
                        vtype=GRB.BINARY,
                        name=f"gamma_hat_ch_dch{v}_{q}_{tau}"
                    )
        self.vars['gamma_hat_ch_dch'] = gamma_hat_ch_dch

        # x_q^v(t+τ) - Vehicle location variables
        x = {}
        for v in vehicle_set:
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    x[v, q, tau] = self.model.addVar(
                        vtype=GRB.BINARY,
                        name=f"x_{v}_{q}_{tau}"
                    )
        self.vars['x'] = x
        
        # w_qr(t+τ) - Queue length variables (shared across all vehicle groups)
        w = {}
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T + 1):
                        w[q, r, tau] = self.model.addVar(
                            vtype=GRB.CONTINUOUS,
                            lb=0.0,
                            name=f"w_{q}_{r}_{tau}"
                        )
        self.vars['w'] = w
        
        # e^v(t+τ) - Energy level variables
        e = {}
        for v in vehicle_set:
            for tau in range(self.T + 1):
                e[v, tau] = self.model.addVar(
                    vtype=GRB.CONTINUOUS,
                    lb=self.e_min,
                    ub=self.e_max,
                    name=f"e_{v}_{tau}"
                )
        self.vars['e'] = e
        
        self.model.update()
    
    def _create_static_constraints(self):
        """
        Create constraints that don't depend on time-varying data (same as centralized but only for this group's vehicles).
        """
        vehicle_set = self.vehicle_ids
        
        # Initialize constraint dictionaries
        self.constraints = {
            'vehicle_flow': {},
            'energy_dynamics': {},
            'vehicle_action': {},
            'pickup_limit': {},
            'charging_binary': {},
            'discharging_binary': {},
            'energy_bounds': {},
            'charging_station_usage': {},
            'Y_star_inequality': {},  # New constraint type
            'Y_inequality': {},  # New constraint type
            'Y_star_total_definition': {},  # New constraint type
            'valid_inequalities': {}
        }
        
        # Y_star total definition constraints - link Y_star_tot to sum of Y_star over time
        for v in vehicle_set:
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        y_star_sum = gp.LinExpr()
                        for tau in range(self.T + 1):
                            if (v, q, r, tau) in self.vars['Y_star']:
                                y_star_sum.add(self.vars['Y_star'][v, q, r, tau])
                        
                        self.constraints['Y_star_total_definition'][v, q, r] = self.model.addConstr(
                            self.vars['Y_star_tot'][v, q, r] == y_star_sum,
                            name=f"Y_star_total_{v}_{q}_{r}"
                        )
        
        # Y_star total definition constraints - link Y_star_tot to sum of Y_star over time
        for v in vehicle_set:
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

        # Vehicle flow conservation constraints (only for vehicles in this group)
        for v in vehicle_set:
            for q in range(len(self.N)):
                for tau in range(self.T):
                    # Inflow from other nodes
                    inflow_expr = gp.LinExpr()
                    for s in range(len(self.N)):
                        if s != q and tau + 1 - math.ceil(self.C_qr[s][q]/self.timestep) >= 0:
                            if (v, s, q, tau + 1 - math.ceil(self.C_qr[s][q]/self.timestep)) in self.vars['y']:
                                inflow_expr.add(self.vars['y'][v, s, q, tau + 1 - math.ceil(self.C_qr[s][q]/self.timestep)])
                    
                    # Outflow to other nodes
                    outflow_expr = gp.LinExpr()
                    for r in range(len(self.N)):
                        if r != q:
                            if (v, q, r, tau) in self.vars['y']:
                                outflow_expr.add(self.vars['y'][v, q, r, tau])
                    
                    self.constraints['vehicle_flow'][v, q, tau] = self.model.addConstr(
                        self.vars['x'][v, q, tau + 1] == self.vars['x'][v, q, tau] + inflow_expr - outflow_expr,
                        name=f"vehicle_flow_{v}_{q}_{tau}"
                    )
        
        # Energy dynamics constraints (only for vehicles in this group)
        for v in vehicle_set:
            for tau in range(self.T):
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
        
        # Vehicle action constraints (only for vehicles in this group)
        for v in vehicle_set:
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    action_expr = gp.LinExpr()
                    
                    for r in range(len(self.N)):
                        if r != q:
                            if (v, q, r, tau) in self.vars['y']:
                                action_expr.add(self.vars['y'][v, q, r, tau])
                    
                    action_expr.add(self.vars['gamma_hat_ch'][v, q, tau])
                    action_expr.add(self.vars['gamma_hat_dch'][v, q, tau])
                    
                    self.constraints['vehicle_action'][v, q, tau] = self.model.addConstr(
                        action_expr <= self.vars['x'][v, q, tau],
                        name=f"vehicle_action_{v}_{q}_{tau}"
                    )
        
        # Pickup limit constraints (shared across all groups)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T + 1):
                        pickup_expr = gp.LinExpr()
                        for v in vehicle_set:  # Only count vehicles in this group
                            if (v, q, r, tau) in self.vars['Y']:
                                pickup_expr.add(self.vars['Y'][v, q, r, tau])
                        
                        self.constraints['pickup_limit'][q, r, tau] = self.model.addConstr(
                            pickup_expr <= self.vars['w'][q, r, tau],
                            name=f"pickup_limit_{q}_{r}_{tau}"
                        )
        
        # Charging binary constraints (only for vehicles in this group)
        for v in vehicle_set:
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    self.constraints['charging_binary'][v, q, tau] = self.model.addConstr(
                        self.vars['gamma_ch'][v, q, tau] <= self.vars['gamma_hat_ch'][v, q, tau],
                        name=f"charging_binary_{v}_{q}_{tau}"
                    )
        
        # Discharging binary constraints (only for vehicles in this group)
        for v in vehicle_set:
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    self.constraints['discharging_binary'][v, q, tau] = self.model.addConstr(
                        self.vars['gamma_dch'][v, q, tau] <= self.vars['gamma_hat_dch'][v, q, tau],
                        name=f"discharging_binary_{v}_{q}_{tau}"
                    )
        
        # charging station usage binary constraints (only for vehicles in this group)
        for v in vehicle_set:
            for q in range(len(self.N)):
                for tau in range(self.T + 1):
                    self.constraints['charging_station_usage'][v, q, tau] = self.model.addConstr(
                        self.vars['gamma_hat_ch'][v, q, tau] + self.vars['gamma_hat_dch'][v, q, tau] == self.vars['gamma_hat_ch_dch'][v, q, tau],
                        name=f"charging_station_usage_{v}_{q}_{tau}"
                    )

            
        #self._add_valid_inequalities()

        self.model.update()
    
    def update_and_solve_vehicles(self, consensus_vars, z_vars, eta_vars, dual_vars, iteration):
        """
        Update the vehicle group subproblem with ADMM variables and solve.
        """
        # Only update ADMM proximal terms (not the base model data)
        if iteration == 0:
            self.model.setObjective(self.base_objective, GRB.MAXIMIZE)
            self.model.update()
        else:
            self._update_proximal_terms(consensus_vars, z_vars, eta_vars, dual_vars)
        
        # Solve the model
        self.model.optimize()
        
        # Print optimization status and feasibility
        status_map = {
            GRB.OPTIMAL: "OPTIMAL",
            GRB.INFEASIBLE: "INFEASIBLE", 
            GRB.INF_OR_UNBD: "INFEASIBLE_OR_UNBOUNDED",
            GRB.UNBOUNDED: "UNBOUNDED",
            GRB.CUTOFF: "CUTOFF",
            GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
            GRB.NODE_LIMIT: "NODE_LIMIT", 
            GRB.TIME_LIMIT: "TIME_LIMIT",
            GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
            GRB.INTERRUPTED: "INTERRUPTED",
            GRB.NUMERIC: "NUMERIC_ISSUES",
            GRB.SUBOPTIMAL: "SUBOPTIMAL",
            GRB.INPROGRESS: "IN_PROGRESS"
        }
        
        status_name = status_map.get(self.model.status, f"UNKNOWN({self.model.status})")
        
        if self.verbose or self.model.status not in [GRB.OPTIMAL, GRB.TIME_LIMIT]:
            print(f"Group {self.group_id} optimization status: {status_name}")
            
            if hasattr(self.model, 'objVal') and self.model.status == GRB.OPTIMAL:
                print(f"  Objective value: {self.model.objVal:.6f}")
            elif self.model.status == GRB.TIME_LIMIT:
                if hasattr(self.model, 'objVal'):
                    print(f"  Best objective found: {self.model.objVal:.6f}")
                print(f"  MIP gap: {self.model.MIPGap:.4f}")
            elif self.model.status == GRB.INFEASIBLE:
                print(f"  Problem is INFEASIBLE - no feasible solution exists")
                # Optionally compute IIS (Irreducible Inconsistent Subsystem)
                if self.verbose:
                    try:
                        self.model.computeIIS()
                        print(f"  Computing IIS to identify conflicting constraints...")
                        iis_constrs = [c.constrName for c in self.model.getConstrs() if c.IISConstr]
                        if iis_constrs:
                            print(f"  Conflicting constraints: {iis_constrs[:5]}...")  # Show first 5
                    except:
                        print(f"  Could not compute IIS")
        

        # Extract and store the current solution
        if self.model.status == GRB.OPTIMAL or self.model.status == GRB.TIME_LIMIT:
            self.current_solution = self._extract_solution()
        else:
            print(f"Vehicle group {self.group_id} subproblem is infeasible or error occurred")
            self.current_solution = {}

    def update_model_data(self, w_qr, d_qr, x_v, t_v, e_v):
        """
        Update the model with time-varying data (similar to centralized approach).
        """
        vehicle_set = self.vehicle_ids
        
        # Remove previous dynamic constraints
        for constraint_type in ['initial_x', 'initial_e', 'initial_w', 'queue_dynamics', 'current_queue_limit', 'vehicle_availability']:
            for key, constr in self.constraints.get(constraint_type, {}).items():
                self.model.remove(constr)
            self.constraints[constraint_type] = {}
        
        # Update initial vehicle locations and availability (only for vehicles in this group)
        for v in vehicle_set:
            arrival_time = t_v[v]
            target_location = x_v[v]
            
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
            
            # Vehicle availability constraints
            if arrival_time > 0:
                for tau in range(min(arrival_time, self.T + 1)):
                    for q in range(len(self.N)):
                        for r in range(len(self.N)):
                            if q != r:
                                if (v, q, r, tau) in self.vars['y']:
                                    self.constraints['vehicle_availability'][v, q, r, tau, 'y'] = self.model.addConstr(
                                        self.vars['y'][v, q, r, tau] == 0,
                                        name=f"no_movement_y_{v}_{q}_{r}_{tau}"
                                    )
                        
                        self.constraints['vehicle_availability'][v, q, tau, 'ch'] = self.model.addConstr(
                            self.vars['gamma_hat_ch'][v, q, tau] == 0,
                            name=f"no_charging_{v}_{q}_{tau}"
                        )
                        
                        self.constraints['vehicle_availability'][v, q, tau, 'dch'] = self.model.addConstr(
                            self.vars['gamma_hat_dch'][v, q, tau] == 0,
                            name=f"no_discharging_{v}_{q}_{tau}"
                        )
        
        # Update initial energy levels (only for vehicles in this group)
        for v in vehicle_set:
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
        
        # Update queue dynamics constraints
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T):
                        pickup_expr = gp.LinExpr()
                        for v in vehicle_set:  # Only count vehicles in this group
                            if (v, q, r, tau) in self.vars['Y']:
                                pickup_expr.add(self.vars['Y'][v, q, r, tau])
                        
                        self.constraints['queue_dynamics'][q, r, tau] = self.model.addConstr(
                            self.vars['w'][q, r, tau + 1] == self.vars['w'][q, r, tau] + d_qr[q][r]*self.timestep - pickup_expr,
                            name=f"queue_dynamics_{q}_{r}_{tau}"
                        )
        
        # Update current queue limit constraints
        self.constraints['current_queue_limit'] = {}
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    pickup_expr = gp.LinExpr()
                    for tau in range(1, self.T + 1):
                        for v in vehicle_set:  # Only count vehicles in this group
                            if (v, q, r, tau) in self.vars['Y_star']:
                                pickup_expr.add(self.vars['Y_star'][v, q, r, tau])
                    
                    self.constraints['current_queue_limit'][q, r] = self.model.addConstr(
                        pickup_expr <= w_qr[q][r],
                        name=f"current_queue_limit_{q}_{r}"
                    )
        
        # Update the base objective function
        obj_expr = self._create_objective_expression(w_qr)
        
        # Store base objective for proximal term addition
        self.base_objective = obj_expr
        
        self.model.update()
    
    def _update_proximal_terms(self, consensus_vars, z_vars, eta_vars, dual_vars):
        """
        Add/update ADMM proximal terms to the objective function.
        The proximal term is: ρ/2 * ||z^v - z^v_k + z̄_k - η̄_k + u_k||² + ε/2 * ||z^v - z^v_k||²
        """
        vehicle_set = self.vehicle_ids
        
        # Create proximal term expression
        proximal_expr = gp.QuadExpr()
        
        # Proximal regularization parameter
        self.epsilon = 0.1  # Adjust this value to control stabilization strength
        
        # Add ADMM consensus proximal terms for Y_star_tot (NEW APPROACH)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    # Y_star_tot consensus terms (replaces individual timestep Y_star consensus)
                    y_star_tot_sum = gp.LinExpr()
                    z_v_k_sum = 0.0
                    
                    for v in vehicle_set:
                        if (v, q, r) in self.vars['Y_star_tot']:
                            y_star_tot_sum.add(self.vars['Y_star_tot'][v, q, r])
                            var_key = ('Y_star_tot', v, q, r)
                            z_v_k_sum += consensus_vars[self.group_id].get(var_key, 0.0)
                    
                    # ADMM consensus terms for Y_star_tot
                    agg_key = ('Y_star_tot', q, r)
                    z_bar_k = z_vars['tnc'].get(agg_key, 0.0)*len(vehicle_set)
                    eta_k = eta_vars['tnc'].get(agg_key, 0.0)*len(vehicle_set)
                    u_k = dual_vars['tnc'].get(agg_key, 0.0)*len(vehicle_set)
                    
                    constant_term = -z_v_k_sum + z_bar_k - eta_k + u_k
                    quad_coeff = self.rho / 2.0
                    linear_coeff = self.rho * constant_term
                    
                    # Add ADMM consensus terms
                    for v in vehicle_set:
                        if (v, q, r) in self.vars['Y_star_tot']:
                            proximal_expr.add(quad_coeff * self.vars['Y_star_tot'][v, q, r] * self.vars['Y_star_tot'][v, q, r])
                            for v2 in vehicle_set:
                                if v2 > v and (v2, q, r) in self.vars['Y_star_tot']:
                                    proximal_expr.add(self.rho * self.vars['Y_star_tot'][v, q, r] * self.vars['Y_star_tot'][v2, q, r])
                            proximal_expr.add(linear_coeff * self.vars['Y_star_tot'][v, q, r])
                    
                    # ADD PROXIMAL REGULARIZATION TERMS for Y_star_tot
                    for v in vehicle_set:
                        if (v, q, r) in self.vars['Y_star_tot']:
                            var_key = ('Y_star_tot', v, q, r)
                            z_v_k = consensus_vars[self.group_id].get(var_key, 0.0)
                            
                            proximal_expr.add((self.epsilon / 2.0) * self.vars['Y_star_tot'][v, q, r] * self.vars['Y_star_tot'][v, q, r])
                            proximal_expr.add(-self.epsilon * z_v_k * self.vars['Y_star_tot'][v, q, r])
        
        # Keep Y consensus terms for individual timesteps (unchanged)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T + 1):
                        y_sum = gp.LinExpr()
                        z_v_k_sum_Y = 0.0
                        
                        for v in vehicle_set:
                            if (v, q, r, tau) in self.vars['Y']:
                                y_sum.add(self.vars['Y'][v, q, r, tau])
                                var_key = ('Y', v, q, r, tau)
                                z_v_k_sum_Y += consensus_vars[self.group_id].get(var_key, 0.0)
                        
                        # ADMM consensus terms for Y
                        agg_key_Y = ('Y', q, r, tau)
                        z_bar_k_Y = z_vars['tnc'].get(agg_key_Y, 0.0)*len(vehicle_set)
                        eta_k_Y = eta_vars['tnc'].get(agg_key_Y, 0.0)*len(vehicle_set)
                        u_k_Y = dual_vars['tnc'].get(agg_key_Y, 0.0)*len(vehicle_set)
                        
                        constant_term_Y = -z_v_k_sum_Y + z_bar_k_Y - eta_k_Y + u_k_Y
                        linear_coeff_Y = self.rho * constant_term_Y
                        
                        for v in vehicle_set:
                            if (v, q, r, tau) in self.vars['Y']:
                                # ADMM terms
                                proximal_expr.add(quad_coeff * self.vars['Y'][v, q, r, tau] * self.vars['Y'][v, q, r, tau])
                                for v2 in vehicle_set:
                                    if v2 > v and (v2, q, r, tau) in self.vars['Y']:
                                        proximal_expr.add(self.rho * self.vars['Y'][v, q, r, tau] * self.vars['Y'][v2, q, r, tau])
                                proximal_expr.add(linear_coeff_Y * self.vars['Y'][v, q, r, tau])
                                
                                # PROXIMAL REGULARIZATION for Y
                                var_key = ('Y', v, q, r, tau)
                                z_v_k = consensus_vars[self.group_id].get(var_key, 0.0)
                                proximal_expr.add((self.epsilon / 2.0) * self.vars['Y'][v, q, r, tau] * self.vars['Y'][v, q, r, tau])
                                proximal_expr.add(-self.epsilon * z_v_k * self.vars['Y'][v, q, r, tau])
        
        # Add proximal terms for charging station consensus variables
        for q in range(len(self.N)):
            if self.N_q[q] > 0:
                for tau in range(self.T + 1):
                    var_sum = gp.LinExpr()
                    z_v_k_sum = 0.0
                    
                    for v in vehicle_set:
                        if (v, q, tau) in self.vars['gamma_hat_ch_dch']:
                            var_sum.add(self.vars['gamma_hat_ch_dch'][v, q, tau])
                            var_key = ('gamma_hat_ch_dch', v, q, tau)
                            z_v_k_sum += consensus_vars[self.group_id].get(var_key, 0.0)
                    
                    # ADMM consensus terms
                    agg_key = ('gamma_hat_ch_dch', q, tau)
                    z_bar_k = z_vars['charging_stations'][q].get(agg_key, 0.0)*len(vehicle_set)
                    eta_k = eta_vars['charging_stations'][q].get(agg_key, 0.0)*len(vehicle_set)
                    u_k = dual_vars['charging_stations'][q].get(agg_key, 0.0)*len(vehicle_set)
                    
                    constant_term = -z_v_k_sum + z_bar_k - eta_k + u_k
                    quad_coeff = self.rho / 2.0
                    linear_coeff = self.rho * constant_term

                    for v in vehicle_set:
                        if (v, q, tau) in self.vars['gamma_hat_ch_dch']:
                            # ADMM terms
                            proximal_expr.add(quad_coeff * self.vars['gamma_hat_ch_dch'][v, q, tau] * self.vars['gamma_hat_ch_dch'][v, q, tau])
                            for v2 in vehicle_set:
                                if v2 > v and (v2, q, tau) in self.vars['gamma_hat_ch_dch']:
                                    proximal_expr.add(self.rho * self.vars['gamma_hat_ch_dch'][v, q, tau] * self.vars['gamma_hat_ch_dch'][v2, q, tau])
                            proximal_expr.add(linear_coeff * self.vars['gamma_hat_ch_dch'][v, q, tau])
                            
                            # PROXIMAL REGULARIZATION for charging
                            var_key = ('gamma_hat_ch_dch', v, q, tau)
                            z_v_k = consensus_vars[self.group_id].get(var_key, 0.0)
                            proximal_expr.add((self.epsilon / 2.0) * self.vars['gamma_hat_ch_dch'][v, q, tau] * self.vars['gamma_hat_ch_dch'][v, q, tau])
                            proximal_expr.add(-self.epsilon * z_v_k * self.vars['gamma_hat_ch_dch'][v, q, tau])
        
        # Set the quadratic objective with all proximal terms
        total_obj_expr = self.base_objective - proximal_expr
        self.model.setObjective(total_obj_expr, GRB.MAXIMIZE)
        self.model.update()
    
    def _create_objective_expression(self, w_qr):
        """
        Create the base objective function expression (same as centralized but only for this group's vehicles).
        """
        obj_expr = gp.LinExpr()
        vehicle_set = self.vehicle_ids
        
        for tau in range(self.T + 1):
            # Pressure term
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for v in vehicle_set:
                            if (v, q, r, tau) in self.vars['Y_star']:
                                obj_expr.add(self.mu_w * w_qr[q][r] * self.vars['Y_star'][v, q, r, tau])
            
            # Service value term
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for v in vehicle_set:
                            if (v, q, r, tau) in self.vars['Y']:
                                obj_expr.add(self.mu_Y/(tau+1) * self.vars['Y'][v, q, r, tau])
            
            # Charging cost term
            for q in range(len(self.N)):
                for v in vehicle_set:
                    obj_expr.add(-self.mu_ch * self.vars['gamma_ch'][v, q, tau] * self.Gamma_ch)
            
            # Discharging value term
            for q in range(len(self.N)):
                for v in vehicle_set:
                    obj_expr.add(self.mu_dch * self.vars['gamma_dch'][v, q, tau] * self.Gamma_dch)
            
            # Time-sensitive service term
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        for v in vehicle_set:
                            if (v, q, r, tau) in self.vars['Y_star']:
                                obj_expr.add(self.mu_T * self.vars['Y_star'][v, q, r, tau] / (tau+1))
        
        # Normalize by time horizon
        obj_expr = obj_expr * (1.0 / self.T)
        
        return obj_expr
    
    def _extract_solution(self):
        """
        Extract the current solution from the model.
        """
        vehicle_set = self.vehicle_ids
        solution = {}
        
        if self.model.status == GRB.OPTIMAL or self.model.status == GRB.TIME_LIMIT:
            solution['objective_value'] = self.model.objVal
            
            # Extract decisions for first time period (τ=0)
            solution['y'] = {}
            solution['Y'] = {}
            solution['Y_star'] = {}
            solution['gamma_ch'] = {}
            solution['gamma_dch'] = {}
            
            for v in vehicle_set:
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r and (v, q, r, 0) in self.vars['y']:
                            y_val = self.vars['y'][v, q, r, 0].X
                            if y_val > 0.5:
                                solution['y'][(v, q, r)] = 1
                        
                        if q != r and (v, q, r, 0) in self.vars['Y']:
                            Y_val = self.vars['Y'][v, q, r, 0].X
                            if Y_val > 0.5:
                                solution['Y'][(v, q, r)] = 1
                        
                        if q != r and (v, q, r, 0) in self.vars['Y_star']:
                            Y_star_val = self.vars['Y_star'][v, q, r, 0].X
                            if Y_star_val > 0.5:
                                solution['Y_star'][(v, q, r)] = 1
                    
                    # Charging decisions
                    gamma_ch_val = self.vars['gamma_ch'][v, q, 0].X
                    if gamma_ch_val > 0.01:
                        solution['gamma_ch'][(v, q)] = gamma_ch_val
                    
                    gamma_dch_val = self.vars['gamma_dch'][v, q, 0].X
                    if gamma_dch_val > 0.01:
                        solution['gamma_dch'][(v, q)] = gamma_dch_val
        
        return solution
    
    def get_consensus_variables(self):
        """
        Get the current consensus variables for this vehicle group.
        """
        consensus_vars = {}
        vehicle_set = self.vehicle_ids
        
        if self.model.status == GRB.OPTIMAL or self.model.status == GRB.TIME_LIMIT:
            # Extract Y_star_tot consensus variables (aggregated over time)
            for v in vehicle_set:
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r:
                            if (v, q, r) in self.vars['Y_star_tot']:
                                key = ('Y_star_tot', v, q, r)
                                consensus_vars[key] = self.vars['Y_star_tot'][v, q, r].X
            
            # Extract Y_star consensus variables (individual timesteps) - ADDED
            for v in vehicle_set:
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r:
                            for tau in range(self.T + 1):
                                if (v, q, r, tau) in self.vars['Y_star']:
                                    key = ('Y_star', v, q, r, tau)
                                    consensus_vars[key] = self.vars['Y_star'][v, q, r, tau].X
            
            # Extract Y consensus variables (individual timesteps)
            for v in vehicle_set:
                for q in range(len(self.N)):
                    for r in range(len(self.N)):
                        if q != r:
                            for tau in range(self.T + 1):
                                if (v, q, r, tau) in self.vars['Y']:
                                    key = ('Y', v, q, r, tau)
                                    consensus_vars[key] = self.vars['Y'][v, q, r, tau].X
            
            # Extract charging station consensus variables
            for v in vehicle_set:
                for q in range(len(self.N)):
                    for tau in range(self.T + 1):
                        if (v, q, tau) in self.vars["gamma_hat_ch_dch"]:
                            key = ('gamma_hat_ch_dch', v, q, tau)
                            consensus_vars[key] = self.vars['gamma_hat_ch_dch'][v, q, tau].X
        if self.verbose:
            print(f"Group {self.group_id} consensus variables (> 0.01):")
            for key, value in consensus_vars.items():
                if value > 0.01:
                    print(f"  {key}: {value:.4f}")

        return consensus_vars