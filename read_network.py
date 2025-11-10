import networkx as nx
import numpy as np
import re

def load_tntp_links_to_graph(link_file_path):
    G = nx.DiGraph()
    with open(link_file_path, 'r') as f:
        for line in f:
            if line.strip().startswith('~') or line.strip().startswith('<') or not line.strip():
                continue
            parts = line.strip().split()
            try:
                u = int(parts[0])
                v = int(parts[1])
                travel_time = float(parts[4])*60  # free_flow_time converted to seconds
                G.add_edge(u, v, weight=travel_time)
            except (ValueError, IndexError):
                continue
    return G

def compute_travel_time_matrix(G, node_list):
    n = len(node_list)
    C_qr = [[float('inf')] * n for _ in range(n)]
    node_to_index = {node: idx for idx, node in enumerate(node_list)}

    for source in node_list:
        lengths = nx.single_source_dijkstra_path_length(G, source, weight='weight')
        for target in node_list:
            if target in lengths:
                i = node_to_index[source]
                j = node_to_index[target]
                C_qr[i][j] = lengths[target]
    return C_qr

def load_tntp_demand(trips_file_path):
    with open(trips_file_path, 'r') as f:
        content = f.read()

    # Extract number of zones from metadata
    match = re.search(r'<NUMBER OF ZONES>\s+(\d+)', content)
    num_zones = int(match.group(1)) if match else 0

    # Initialize demand matrix
    demand_matrix = np.zeros((num_zones, num_zones))

    # Extract origin blocks
    origin_blocks = re.findall(r'Origin\s+(\d+)\s+(.*?)(?=Origin|\Z)', content, re.DOTALL)

    for origin_str, block in origin_blocks:
        origin = int(origin_str) - 1  # zero-indexed
        destinations = re.findall(r'(\d+)\s*:\s*([\d\.]+)', block)
        for dest_str, flow_str in destinations:
            dest = int(dest_str) - 1  # zero-indexed
            flow = float(flow_str)
            demand_matrix[origin][dest] = flow

    return demand_matrix






def get_network(demand_scale):
    link_file = "networks/SiouxFalls/SiouxFalls_net.tntp"
    G = load_tntp_links_to_graph(link_file)
    nodes = sorted(G.nodes)

    #N_q = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    #N_q = np.array([50]*len(nodes))  # Each node has 50 chargers
    N_q = np.zeros(len(nodes), dtype=int)
    chosen_indices = np.random.choice(len(nodes), size=4, replace=False)
    for idx in chosen_indices:
        N_q[idx] = 50

    C_qr = np.array(compute_travel_time_matrix(G, nodes))
    B_qr = C_qr * 0.0029167 #kWh/second

    trips_file = "networks/SiouxFalls/SiouxFalls_trips.tntp"
    d_qr = np.array(load_tntp_demand(trips_file))
    total_demand = d_qr.sum()
    #scaling_factor = 10115 / total_demand #match hourly demand of kang and levin
    #scaling_factor = 5000 / total_demand #
    scaling_factor = demand_scale / total_demand #50
    d_qr = d_qr * scaling_factor / 3600  # 3600 seconds in an hour

    
    return nodes, N_q, C_qr, B_qr, d_qr
