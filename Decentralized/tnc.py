import math
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from typing import Dict, List, Tuple, Set
import copy

class TNCCoordinator:
    """
    Transportation Network Company coordinator for handling fleet-level constraints in ADMM.
    """
    
    def __init__(self, N, V, vehicle_groups, T, rho, time_limit, mip_gap, threads, verbose):
        """
        Initialize TNC coordinator.
        """
        self.N = N
        self.V = V
        self.vehicle_groups = vehicle_groups
        self.T = T
        self.rho = rho
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.threads = threads
        self.verbose = verbose
        
        # Model and variables
        self.model = None
        self.vars = {}
        
        # Current solution
        self.current_eta = {}
        
        # Build the TNC coordinator model
        self._build_tnc_model()
    
    def _build_tnc_model(self):
        """
        Build the TNC coordinator optimization model for fleet-level constraints.
        """
        # Create a new model
        self.model = gp.Model("TNC_Coordinator")
        
        # Set model parameters
        if self.time_limit is not None:
            self.model.setParam('TimeLimit', self.time_limit)
        self.model.setParam('MIPGap', self.mip_gap)
        if self.threads is not None:
            self.model.setParam('Threads', self.threads)
        if not self.verbose:
            self.model.setParam('OutputFlag', 0)
        
        # Create eta_bar variables for Y_star_tot (NEW) and Y (unchanged)
        eta_bar_Y_star_tot = {}  # NEW: Total Y_star variables (no time dimension)
        eta_bar_Y = {}           # UNCHANGED: Individual timestep Y variables
        
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    # Y_star_tot variables - no time dimension, represents total over all timesteps
                    eta_bar_Y_star_tot[q, r] = self.model.addVar(
                        vtype=GRB.CONTINUOUS,
                        lb=0.0,
                        name=f"eta_bar_Y_star_tot_{q}_{r}"
                    )
                    
                    # Y variables - still individual timesteps
                    for tau in range(self.T + 1):
                        eta_bar_Y[q, r, tau] = self.model.addVar(
                            vtype=GRB.CONTINUOUS,
                            lb=0.0,
                            ub=1.0,
                            name=f"eta_bar_Y_{q}_{r}_{tau}"
                        )
        
        self.vars['eta_bar_Y_star_tot'] = eta_bar_Y_star_tot
        self.vars['eta_bar_Y'] = eta_bar_Y
        
        # Create queue variables w for the constraints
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
        
        # Create static constraints
        self._create_tnc_static_constraints()
        
        self.model.update()
    
    def _create_tnc_static_constraints(self):
        """
        Create static constraints for the TNC coordinator.
        These will be the queue-related constraints that couple the Y variables.
        """
        # Constraint: |V| * (eta_bar_Y_star_tot) <= total queue capacity
        # This constraint ensures total pickups don't exceed queue limits
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T + 1):
                        pickup_expr = gp.LinExpr()
                        
                        # Individual timestep Y pickups
                        if (q, r, tau) in self.vars['eta_bar_Y']:
                            pickup_expr.add(len(self.V) * self.vars['eta_bar_Y'][q, r, tau])
                        
                        # This constraint applies to each timestep individually
                        self.model.addConstr(
                            pickup_expr <= self.vars['w'][q, r, tau],
                            name=f"pickup_capacity_Y_{q}_{r}_{tau}"
                        )
    
    def update_and_solve_TNC(self, z_avg, dual_vars):
        """
        Update the TNC coordinator with averaged consensus variables and solve.
        Now handles both Y_star_tot and Y variables.
        """
       
        # Create objective: minimize |V|ρ/2 ||η̄ - z̄ - u̅||²
        obj_expr = gp.QuadExpr()
        
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    # Y_star_tot: use pre-computed average from z_avg (NEW)
                    z_avg_key = ('Y_star_tot', q, r)
                    if z_avg_key in z_avg:
                        z_bar_Y_star_tot = z_avg[z_avg_key]

                        u_key = ('Y_star_tot', q, r)
                        u_bar_Y_star_tot = dual_vars.get(u_key, 0.0)
                        
                        # Proximal term: |V|ρ/2 * (η̄ - z̄ - u̅)²
                        target = z_bar_Y_star_tot + u_bar_Y_star_tot
                        quad_coeff = len(self.V) * self.rho / 2.0
                        linear_coeff = -len(self.V) * self.rho * target
                        
                        if (q, r) in self.vars['eta_bar_Y_star_tot']:
                            obj_expr.add(quad_coeff * self.vars['eta_bar_Y_star_tot'][q, r] * self.vars['eta_bar_Y_star_tot'][q, r])
                            obj_expr.add(linear_coeff * self.vars['eta_bar_Y_star_tot'][q, r])
                    
                    # Y: use pre-computed average from z_avg (UNCHANGED)
                    for tau in range(self.T + 1):
                        z_avg_key = ('Y', q, r, tau)
                        if z_avg_key in z_avg:
                            z_bar_Y = z_avg[z_avg_key]

                            u_key = ('Y', q, r, tau)
                            u_bar_Y = dual_vars.get(u_key, 0.0)
                            
                            # Proximal term: |V|ρ/2 * (η̄ - z̄ - u̅)²
                            target = z_bar_Y + u_bar_Y
                            quad_coeff = len(self.V) * self.rho / 2.0
                            linear_coeff = -len(self.V) * self.rho * target
                            
                            if (q, r, tau) in self.vars['eta_bar_Y']:
                                obj_expr.add(quad_coeff * self.vars['eta_bar_Y'][q, r, tau] * self.vars['eta_bar_Y'][q, r, tau])
                                obj_expr.add(linear_coeff * self.vars['eta_bar_Y'][q, r, tau])
        
        # Set objective
        self.model.setObjective(obj_expr, GRB.MINIMIZE)
        
        # Solve the model
        self.model.optimize()
        
        # Store current solution - convert back to per-vehicle format for compatibility
        if self.model.status == GRB.OPTIMAL or self.model.status == GRB.TIME_LIMIT:
            self.current_eta = {}
            
            for q in range(len(self.N)):
                for r in range(len(self.N)):
                    if q != r:
                        # Y_star_tot variables (NEW)
                        if (q, r) in self.vars['eta_bar_Y_star_tot']:
                            key = ('Y_star_tot', q, r)
                            self.current_eta[key] = self.vars['eta_bar_Y_star_tot'][q, r].X
                        
                        # Y variables (UNCHANGED)
                        for tau in range(self.T + 1):
                            if (q, r, tau) in self.vars['eta_bar_Y']:
                                key = ('Y', q, r, tau)
                                self.current_eta[key] = self.vars['eta_bar_Y'][q, r, tau].X

    def update_queue_constraints(self, w_qr, d_qr):
        """
        Update the queue-related constraints with current data.
        Modified to handle Y_star_tot variables.
        """
        # Remove previous queue constraints
        for constr in self.model.getConstrs():
            if constr.ConstrName.startswith(('current_queue_limit', 'queue_dynamics', 'initial_w')):
                self.model.remove(constr)
        
        # Initial queue lengths
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    self.model.addConstr(
                        self.vars['w'][q, r, 0] == w_qr[q][r],
                        name=f"initial_w_{q}_{r}"
                    )
        
        # Current queue limit constraints: |V| * eta_bar_Y_star_tot <= w(t) (total constraint)
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    if (q, r) in self.vars['eta_bar_Y_star_tot']:
                        self.model.addConstr(
                            len(self.V) * self.vars['eta_bar_Y_star_tot'][q, r] <= w_qr[q][r],
                            name=f"current_queue_limit_tot_{q}_{r}"
                        )
        
        # Queue dynamics constraints: w(t+tau+1) = w(t+tau) + d*timestep - |V| * eta_bar_Y
        for q in range(len(self.N)):
            for r in range(len(self.N)):
                if q != r:
                    for tau in range(self.T):  # tau from 0 to T-1
                        pickup_expr = gp.LinExpr()
                        # Only Y variables affect dynamics (new demand pickups)
                        if (q, r, tau) in self.vars['eta_bar_Y']:
                            pickup_expr.add(len(self.V) * self.vars['eta_bar_Y'][q, r, tau])
                        
                        self.model.addConstr(
                            self.vars['w'][q, r, tau + 1] == self.vars['w'][q, r, tau] + d_qr[q][r] - pickup_expr,
                            name=f"queue_dynamics_{q}_{r}_{tau}"
                        )
        
        self.model.update()
    
    def get_eta_variables_TNC(self):
        """
        Get the current eta variables from the TNC coordinator.
        """
        return self.current_eta