# Distributed Network Dispatch

A simulation framework for optimizing electric vehicle fleet dispatching in transportation networks using distributed optimization techniques.

## Overview

This project implements and compares multiple approaches for coordinating electric vehicle fleets to serve passenger demand while managing energy constraints:

- **Centralized**: Single optimization problem solved globally (maximum stabilityy dispatch)
- **Decentralized (ADMM-based)**: Distributed optimization using Alternating Direction Method of Multipliers
  - Exact subproblem solutions
  - Shortest path approximations
- **Benchmarks**:
  - Sequential greedy heuristics
  - Greedy heuristics

## Key Features

- Multi-timestep simulation of vehicle routing and passenger pickup/dropoff
- Battery energy management with charging/discharging constraints
- Queue-based passenger demand modeling
- Network graph representation with travel times and energy costs
- Performance metrics: queue length, energy usage, passengers served

## Optimization Approaches

The project explores the tradeoff between solution quality and computational efficiency across different decentralized algorithms, with configurable ADMM iteration counts, time horizons, and fleet sizes.

## Usage

Results are analyzed using parameter sweeps across key variables (fleet size, ADMM iterations, planning horizon) to compare method performance and generate visualizations.

To run simulations use **main.py** (adjust parameters as necessary). To visualize results use **read_results.py**. 

## Publication

For usage and development notes see: **Towards Distributed Optimization Frameworks for Maximum-Stability Dispatch of Shared Autonomous Electric Vehicles** by Jake Robbennolt, Javad Mohammadi, and Stephen D. Boyles. 
