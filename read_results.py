import pickle
import pprint
import os

num_vehicles = 100 # Number of vehicles
total_timesteps = 120  # Total time steps used in the simulation
T = 18 # Time horizon (Time-steps)
timestamp = "20251104_085807"  # Replace with the actual timestamp from your saved file

base_path = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(base_path, 'results')

filename = f"simulation_T{T}_V{num_vehicles}_steps{total_timesteps}_{timestamp}.pkl"
pickle_path = os.path.join(results_dir, filename)

with open(pickle_path, "rb") as f:
    data = pickle.load(f)

# inspect top-level keys/types
pprint.pprint({k: type(v) for k, v in data.items()})

# e.g. view stats
print("stats keys:", list(data.get("stats", {}).keys()))
pprint.pprint(data.get("stats"))