import math
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from typing import Dict, List, Tuple, Set
import copy

class ChargingStationOperator:
    """
    Charging station operator for handling charging capacity constraints in ADMM.
    """
    
    def __init__(self, station_id, charging_capacity, V, vehicle_groups, T, rho, 
                 time_limit, mip_gap, threads, verbose):
        """
        Initialize charging station operator.
        """
        self.station_id = station_id
        self.charging_capacity = charging_capacity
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
        
        # Build the charging station operator model
        self._build_charging_station_model()
    
    def _build_charging_station_model(self):
        """
        Build the charging station operator optimization model for capacity constraints.
        """
        # Create a new model
        self.model = gp.Model(f"ChargingStation_{self.station_id}")
        
        # Set model parameters
        if self.time_limit is not None:
            self.model.setParam('TimeLimit', self.time_limit)
        self.model.setParam('MIPGap', self.mip_gap)
        if self.threads is not None:
            self.model.setParam('Threads', self.threads)
        if not self.verbose:
            self.model.setParam('OutputFlag', 0)
        
        # Create eta variables for charging/discharging decisions at this station
        eta_gamma_hat_ch_dch = {}
        
        for tau in range(self.T + 1):
            eta_gamma_hat_ch_dch[tau] = self.model.addVar(
                vtype=GRB.CONTINUOUS,
                lb=0.0,  
                ub=1.0,  
                name=f"eta_gamma_hat_ch_dch_{tau}"
            )
        
        self.vars['eta_gamma_hat_ch_dch'] = eta_gamma_hat_ch_dch
        
        # Create static constraints for charging capacity
        self._create_charging_station_static_constraints()
        
        self.model.update()
    
    def _create_charging_station_static_constraints(self):
        """
        Create static constraints for the charging station operator.
        These are the charging capacity constraints that couple vehicles at this station.
        """
        # Charging capacity constraint: aggregate charging decision * |V| <= charging_capacity
        for tau in range(self.T + 1):
            charging_expr = gp.LinExpr()
            if (tau) in self.vars['eta_gamma_hat_ch_dch']:
                charging_expr.add(len(self.V) * self.vars['eta_gamma_hat_ch_dch'][tau])

            # Total charging capacity constraint
            self.model.addConstr(
                charging_expr <= self.charging_capacity,
                name=f"charging_capacity_limit_{tau}"
            )

    def update_and_solve_charging_station(self, z_avg, dual_vars):
        """
        Update the charging station operator with averaged consensus variables and solve.
        Implements: η̄_{k+1} = argmin_η̄ |V|ρ/2 ||η̄ - z̄_{k+1} - u_k||²
        subject to: charging capacity constraints
        """
       
        # Create objective: minimize |V|ρ/2 ||η̄ - z̄ - u̅||²
        obj_expr = gp.QuadExpr()
        
        for tau in range(self.T + 1):
            # Use charging/discharging variable
            z_avg_key = ('gamma_hat_ch_dch', tau)
            if z_avg_key in z_avg:
                z_bar_gamma_hat_ch_dch = z_avg[z_avg_key]
                u_bar_gamma_hat_ch_dch = 0.0

                u_key = ('gamma_hat_ch_dch', tau)
                if u_key in dual_vars:
                    u_bar_gamma_hat_ch_dch = dual_vars[u_key]
                
                # Proximal term: |V|ρ/2 * (η̄ - z̄ - u̅)²
                target = z_bar_gamma_hat_ch_dch + u_bar_gamma_hat_ch_dch
                quad_coeff = len(self.V) * self.rho / 2.0
                linear_coeff = -len(self.V) * self.rho * target
                
                if tau in self.vars['eta_gamma_hat_ch_dch']:
                    obj_expr.add(quad_coeff * self.vars['eta_gamma_hat_ch_dch'][tau] * self.vars['eta_gamma_hat_ch_dch'][tau])
                    obj_expr.add(linear_coeff * self.vars['eta_gamma_hat_ch_dch'][tau])
        
        # Set objective
        self.model.setObjective(obj_expr, GRB.MINIMIZE)
        
        # Solve the model
        self.model.optimize()
        
        # Store current solution
        if self.model.status == GRB.OPTIMAL or self.model.status == GRB.TIME_LIMIT:
            self.current_eta = {}
            for tau in range(self.T + 1):
                if tau in self.vars['eta_gamma_hat_ch_dch']:
                    key = ('gamma_hat_ch_dch', tau)
                    self.current_eta[key] = self.vars['eta_gamma_hat_ch_dch'][tau].X

    def get_eta_variables_charging_stations(self):
        """
        Get the current eta variables from the charging station operator.
        """
        return self.current_eta
