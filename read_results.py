import pickle
import pprint
import os
import glob
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional

def plot_queue_comparison(queue_data_dict, y_label="Queue Length", 
                         save_path=None, timestep_seconds=300, figsize=(12, 6)):
    """
    Create a comparison plot of queue lengths across different approaches.
    
    Args:
        queue_data_dict: Dict with keys as legend labels and values as dicts containing
                        'queue_lengths' and 'timestep'
        y_label: Y-axis label
        save_path: Path to save the figure
        timestep_seconds: Length of each timestep in seconds
        figsize: Figure size tuple (width, height)
    """
    plt.figure(figsize=figsize)
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']

    for idx, (label, data_dict) in enumerate(queue_data_dict.items()):
        queue_lengths = data_dict['queue_lengths']
        timestep = data_dict.get('timestep', timestep_seconds)
        
        # Convert to hours
        time_hours = np.arange(len(queue_lengths)) * timestep / 3600.0
        
        plt.plot(time_hours, 
                queue_lengths,
                label=label,
                color=colors[idx % len(colors)],
                marker='o',
                markersize=4,
                linestyle='-',
                linewidth=2)
    
    max_value = max([max(data_dict['queue_lengths']) for data_dict in queue_data_dict.values()])
    # Increase font sizes
    plt.xlabel('Time (hours)', fontsize=14)
    plt.ylabel(y_label, fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # Set x-axis limits to 2-18 hours
    plt.xlim(2, 18)
    plt.ylim(0, max_value)

    # Remove top and right spines
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    # Add legend with larger font
    plt.legend(fontsize=12, frameon=False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Figure saved to: {save_path}")
    
    plt.close()


def plot_parameter_sensitivity(param_data_dict, x_label="Parameter Value", 
                               y_label="Average Queue Length", 
                               save_path=None, figsize=(10, 6)):
    """
    Create a plot showing how a metric varies with a parameter value.
    
    Args:
        param_data_dict: Dict with keys as approach labels and values as dicts containing
                        'param_values' and 'metric_means', 'metric_stds' (optional)
        x_label: X-axis label (parameter name)
        y_label: Y-axis label (metric name)
        save_path: Path to save the figure
        figsize: Figure size tuple (width, height)
    """
    plt.figure(figsize=figsize)
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']

    for idx, (label, data_dict) in enumerate(param_data_dict.items()):
        param_values = data_dict['param_values']
        metric_means = data_dict['metric_means']
        metric_stds = data_dict.get('metric_stds', None)
        
        # Plot with error bars if standard deviations are available
        if metric_stds is not None:
            plt.errorbar(param_values, metric_means, yerr=metric_stds,
                        label=label,
                        color=colors[idx % len(colors)],
                        marker=markers[idx % len(markers)],
                        markersize=8,
                        linestyle='-',
                        linewidth=2,
                        capsize=5)
        else:
            plt.plot(param_values, metric_means,
                    label=label,
                    color=colors[idx % len(colors)],
                    marker=markers[idx % len(markers)],
                    markersize=8,
                    linestyle='-',
                    linewidth=2)
    
    # Increase font sizes
    plt.xlabel(x_label, fontsize=14)
    plt.ylabel(y_label, fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # Remove top and right spines
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    # Add grid for better readability
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # Add legend with larger font
    plt.legend(fontsize=12, frameon=False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Figure saved to: {save_path}")
    
    plt.close()


def run_parameter_sweep(
    base_path: str,
    rho_list: List[float],
    max_iterations_list: List[int],
    num_steps_list: List[int],
    T_list: List[int],
    timestep_list: List[int],
    demand_scale_list: List[int],
    num_vehicles_list: List[int],
    approach_list: List[str],
    mu_w_list: List[float],
    mu_Y_list: List[float],
    mu_ch_list: List[float],
    mu_dch_list: List[float],
    mu_T_list: List[float],
    display_names: Optional[List[str]] = None,
    plot_prefix: str = "",
    metrics: List[str] = ['unserved_queue_length', 'cumulative_net_energy']
):
    """
    Run a parameter sweep to extract and plot simulation results.
    
    Args:
        base_path: Base directory containing comparison_results
        rho_list through mu_T_list: Parameter sweep lists
        approach_list: List of approach names to process
        display_names: Optional list of display names. If provided, must match the total
                      number of parameter combinations being swept.
        plot_prefix: Prefix for saved plot filenames
        metrics: List of metrics to extract and plot
    """
    
    # Store all data for different metrics
    metric_data = {metric: {} for metric in metrics}
    
    # Counter for assigning display names
    combination_index = 0
    
    # Nested loops to match main.py structure
    for rho in rho_list:
        for max_iterations in max_iterations_list:
            for num_steps in num_steps_list:
                for T in T_list:
                    for timestep in timestep_list:
                        for demand_scale in demand_scale_list:
                            for num_vehicles in num_vehicles_list:
                                for mu_w in mu_w_list:
                                    for mu_Y in mu_Y_list:
                                        for mu_ch in mu_ch_list:
                                            for mu_dch in mu_dch_list:
                                                for mu_T in mu_T_list:
                                                    for approach in approach_list:
                                                        # Construct the folder path
                                                        folder_name = f"mu_w{mu_w}_mu_Y{mu_Y}_mu_ch{mu_ch}_mu_dch{mu_dch}_mu_T{mu_T}"
                                                        results_dir = os.path.join(base_path, 'comparison_results', folder_name)
                                                        
                                                        if not os.path.exists(results_dir):
                                                            combination_index += 1
                                                            continue
                                                        
                                                        # Construct the pattern for matching files
                                                        params_str = f"iter{max_iterations}_steps{num_steps}_T{T}_ts{timestep}_dem{demand_scale}_veh{num_vehicles}"
                                                        pattern = os.path.join(results_dir, f"{approach}_simulation_{params_str}_*.pkl")
                                                        pickle_files = sorted(glob.glob(pattern))
                                                        
                                                        if not pickle_files:
                                                            combination_index += 1
                                                            continue
                                                        
                                                        # Determine display name
                                                        if display_names and combination_index < len(display_names):
                                                            display_name = display_names[combination_index]
                                                        else:
                                                            # Generate default name based on varying parameters
                                                            display_name = f"{approach}_iter{max_iterations}_T{T}_veh{num_vehicles}"
                                                        
                                                        for pickle_path in pickle_files:
                                                            filename = os.path.basename(pickle_path)
                                                            print(f"Reading: {filename} -> {display_name}")
                                                            
                                                            try:
                                                                with open(pickle_path, "rb") as f:
                                                                    data = pickle.load(f)
                                                                
                                                                # Extract data from stats
                                                                if "stats" in data:
                                                                    stats = data['stats']
                                                                    cumulative_stats = stats.get('cumulative_stats', {})
                                                                    
                                                                    # Extract each requested metric
                                                                    for metric in metrics:
                                                                        if metric in cumulative_stats:
                                                                            metric_values = cumulative_stats[metric]
                                                                            
                                                                            metric_data[metric][display_name] = {
                                                                                'queue_lengths': metric_values,  # Generic key for plot function
                                                                                'approach': approach,
                                                                                'max_iterations': max_iterations,
                                                                                'T': T,
                                                                                'num_vehicles': num_vehicles,
                                                                                'timestep': timestep
                                                                            }
                                                                            print(f"  ✓ Extracted {metric} data (length: {len(metric_values)})")
                                                                
                                                            except Exception as e:
                                                                print(f"  ✗ Error reading file: {e}")
                                                        
                                                        combination_index += 1
    
    # Create plots for each metric
    plot_dir = os.path.join(base_path, 'comparison_results')
    
    # Metric configurations
    metric_configs = {
        'unserved_queue_length': {
            'y_label': 'Unserved Queue Length',
            'filename': f'{plot_prefix}queue_length_comparison.png',
            'unit': ''
        },
        'cumulative_net_energy': {
            'y_label': 'Cumulative Net Energy (kWh)',
            'filename': f'{plot_prefix}net_energy_comparison.png',
            'unit': 'kWh'
        },
        'cumulative_passengers': {
            'y_label': 'Cumulative Passengers Served',
            'filename': f'{plot_prefix}passengers_comparison.png',
            'unit': ''
        },
        'total_battery_energy': {
            'y_label': 'Total Battery Energy (kWh)',
            'filename': f'{plot_prefix}battery_energy_comparison.png',
            'unit': 'kWh'
        }
    }
    
    for metric in metrics:
        if metric_data[metric]:
            config = metric_configs.get(metric, {
                'y_label': metric.replace('_', ' ').title(),
                'filename': f'{plot_prefix}{metric}_comparison.png',
                'unit': ''
            })
            
            print(f"\nCreating {metric} plot for {len(metric_data[metric])} datasets...")
            
            plot_path = os.path.join(plot_dir, config['filename'])
            plot_queue_comparison(
                metric_data[metric],
                y_label=config['y_label'],
                save_path=plot_path,
                timestep_seconds=300,
                figsize=(6, 4)
            )
            
            # Create summary statistics
            print(f"\n=== {config['y_label']} Summary Statistics ===")
            for label, data_dict in metric_data[metric].items():
                values = np.array(data_dict['queue_lengths'])
                unit = f" {config['unit']}" if config['unit'] else ""
                print(f"\n{label}:")
                print(f"  Mean: {np.mean(values):.2f}{unit}")
                print(f"  Max: {np.max(values):.2f}{unit}")
                print(f"  Final: {values[-1]:.2f}{unit}")
                print(f"  Std dev: {np.std(values):.2f}{unit}")
        else:
            print(f"\nNo {metric} data found to plot.")


def run_parameter_analysis(
    base_path: str,
    rho_list: List[float],
    max_iterations_list: List[int],
    num_steps_list: List[int],
    T_list: List[int],
    timestep_list: List[int],
    demand_scale_list: List[int],
    num_vehicles_list: List[int],
    approach_list: List[str],
    mu_w_list: List[float],
    mu_Y_list: List[float],
    mu_ch_list: List[float],
    mu_dch_list: List[float],
    mu_T_list: List[float],
    sweep_parameter: str,
    sweep_values: List,
    metric: str = 'unserved_queue_length',
    aggregation: str = 'mean',
    x_label: str = "Parameter Value",
    y_label: str = "Average Queue Length",
    plot_filename: str = "parameter_analysis.png"
):
    """
    Analyze how a metric changes with a swept parameter.
    
    Args:
        base_path: Base directory containing comparison_results
        rho_list through mu_T_list: Parameter lists
        approach_list: List of approach names to process
        sweep_parameter: Name of the parameter being swept ('max_iterations', 'num_vehicles', 'T')
        sweep_values: List of values for the swept parameter
        metric: Metric to analyze ('unserved_queue_length', 'cumulative_net_energy', etc.)
        aggregation: How to aggregate over time ('mean', 'max', 'final', 'std')
        x_label: X-axis label
        y_label: Y-axis label
        plot_filename: Output filename for the plot
    """
    
    # Store results: approach -> {param_values: [], metric_means: []}
    results = {approach: {'param_values': [], 'metric_means': []} for approach in approach_list}
    
    # Map parameter names to their lists
    param_map = {
        'max_iterations': max_iterations_list,
        'num_vehicles': num_vehicles_list,
        'T': T_list,
        'demand_scale': demand_scale_list,
        'timestep': timestep_list
    }
    
    # Iterate over the swept parameter values
    for sweep_val in sweep_values:
        # Update the appropriate parameter list
        current_params = {
            'max_iterations_list': max_iterations_list,
            'num_vehicles_list': num_vehicles_list,
            'T_list': T_list,
            'demand_scale_list': demand_scale_list,
            'timestep_list': timestep_list
        }
        current_params[f'{sweep_parameter}_list'] = [sweep_val]
        
        # Extract data for this parameter value
        for approach in approach_list:
            found_data = False
            
            for mu_w in mu_w_list:
                for mu_Y in mu_Y_list:
                    for mu_ch in mu_ch_list:
                        for mu_dch in mu_dch_list:
                            for mu_T in mu_T_list:
                                folder_name = f"mu_w{mu_w}_mu_Y{mu_Y}_mu_ch{mu_ch}_mu_dch{mu_dch}_mu_T{mu_T}"
                                results_dir = os.path.join(base_path, 'comparison_results', folder_name)
                                
                                if not os.path.exists(results_dir):
                                    continue
                                
                                # Build pattern based on current parameters
                                for max_iter in current_params['max_iterations_list']:
                                    for num_steps in num_steps_list:
                                        for T in current_params['T_list']:
                                            for timestep in current_params['timestep_list']:
                                                for demand_scale in current_params['demand_scale_list']:
                                                    for num_veh in current_params['num_vehicles_list']:
                                                        params_str = f"iter{max_iter}_steps{num_steps}_T{T}_ts{timestep}_dem{demand_scale}_veh{num_veh}"
                                                        pattern = os.path.join(results_dir, f"{approach}_simulation_{params_str}_*.pkl")
                                                        pickle_files = sorted(glob.glob(pattern))
                                                        
                                                        if not pickle_files:
                                                            continue
                                                        
                                                        for pickle_path in pickle_files:
                                                            try:
                                                                with open(pickle_path, "rb") as f:
                                                                    data = pickle.load(f)
                                                                
                                                                if "stats" in data:
                                                                    stats = data['stats']
                                                                    cumulative_stats = stats.get('cumulative_stats', {})
                                                                    
                                                                    if metric in cumulative_stats:
                                                                        metric_values = np.array(cumulative_stats[metric])
                                                                        
                                                                        # Aggregate based on specified method
                                                                        if aggregation == 'mean':
                                                                            agg_value = np.mean(metric_values)
                                                                        elif aggregation == 'max':
                                                                            agg_value = np.max(metric_values)
                                                                        elif aggregation == 'final':
                                                                            agg_value = metric_values[-1]
                                                                        elif aggregation == 'std':
                                                                            agg_value = np.std(metric_values)
                                                                        else:
                                                                            agg_value = np.mean(metric_values)
                                                                        
                                                                        results[approach]['param_values'].append(sweep_val)
                                                                        results[approach]['metric_means'].append(agg_value)
                                                                        found_data = True
                                                                        print(f"  ✓ {approach} @ {sweep_parameter}={sweep_val}: {agg_value:.2f}")
                                                                        break
                                                            except Exception as e:
                                                                print(f"  ✗ Error reading file: {e}")
                                                        
                                                        if found_data:
                                                            break
                                                    if found_data:
                                                        break
                                            if found_data:
                                                break
                                    if found_data:
                                        break
                            if found_data:
                                break
    
    # Create the plot
    plot_dir = os.path.join(base_path, 'comparison_results')
    plot_path = os.path.join(plot_dir, plot_filename)
    
    print(f"\nCreating parameter analysis plot...")
    plot_parameter_sensitivity(
        results,
        x_label=x_label,
        y_label=y_label,
        save_path=plot_path,
        figsize=(10, 6)
    )
    
    # Print summary
    print(f"\n=== Parameter Analysis Summary ===")
    for approach, data in results.items():
        if data['param_values']:
            print(f"\n{approach}:")
            for param_val, metric_val in zip(data['param_values'], data['metric_means']):
                print(f"  {sweep_parameter}={param_val}: {metric_val:.2f}")


if __name__ == "__main__":
    base_path = "C:\\Users\\jr73453\\Desktop\\Distributed_Dispatch_Results"
    
    rho_list = [5.0] #admm penalty parameter
    max_iterations_list = [25] #number of admm iterations   [10]   [1, 10, 25, 50]
    num_steps_list = [240] #number of simulation steps
    T_list = [18] #time horizon [10]   [6, 12, 18, 24]
    timestep_list = [300] #time step in seconds
    demand_scale_list = [750] #demand scaling factor
    num_vehicles_list = [150] #number of vehicles  [150]   [50, 100, 150, 200, 250]
    approach_list = ['decentralized_sp'] #['centralized', 'decentralized_exact', 'decentralized_sp', 'decentralized_sequential', 'decentralized_greedy']

    mu_w_list = [250.0] #useed to be 250
    mu_Y_list = [5.0]
    mu_ch_list = [2.0]
    mu_dch_list = [-2.0]
    mu_T_list = [1.0]
    '''
    # Sweep 1: Compare discharging
    run_parameter_sweep(
        base_path=base_path,
        rho_list=rho_list,
        max_iterations_list=[1],
        num_steps_list=num_steps_list,
        T_list=[12],
        timestep_list=timestep_list,
        demand_scale_list=[500],
        num_vehicles_list=[50, 100, 150, 200, 250],
        approach_list=approach_list,
        mu_w_list=[2.5],
        mu_Y_list=mu_Y_list,
        mu_ch_list=mu_ch_list,
        mu_dch_list=[4.0],
        mu_T_list=mu_T_list,
        display_names=['50 vehicles', '100 vehicles', '150 vehicles', '200 vehicles', '250 vehicles'],
        plot_prefix="vehicle_disch_comparison_",
        metrics=['unserved_queue_length', 'cumulative_net_energy','cumulative_discharging_energy']
    )
    
    '''
        # Sweep 1: Compare all methods
    run_parameter_sweep(
        base_path=base_path,
        rho_list=rho_list,
        max_iterations_list=[25],
        num_steps_list=num_steps_list,
        T_list=[12],
        timestep_list=timestep_list,
        demand_scale_list=[50],
        num_vehicles_list=[15],
        approach_list=['centralized', 'decentralized_exact', 'decentralized_sp', 'decentralized_sequential', 'decentralized_greedy'],
        mu_w_list=mu_w_list,
        mu_Y_list=mu_Y_list,
        mu_ch_list=mu_ch_list,
        mu_dch_list=mu_dch_list,
        mu_T_list=mu_T_list,
        display_names=['Centralized', 'Exact', 'Shortest Path', 'Sequential', 'Greedy'],
        plot_prefix="method_comparison_15_12_",
        metrics=['unserved_queue_length', 'cumulative_net_energy']
    )
    '''
    # Sweep 2: Compare iteration counts for shortest path
    run_parameter_sweep(
        base_path=base_path,
        rho_list=rho_list,
        max_iterations_list=[1, 10, 25, 50],
        num_steps_list=num_steps_list,
        T_list=T_list,
        timestep_list=timestep_list,
        demand_scale_list=demand_scale_list,
        num_vehicles_list=num_vehicles_list,
        approach_list=approach_list,
        mu_w_list=mu_w_list,
        mu_Y_list=mu_Y_list,
        mu_ch_list=mu_ch_list,
        mu_dch_list=mu_dch_list,
        mu_T_list=mu_T_list,
        display_names=['1 iteration', '10 iterations', '25 iterations', '50 iterations'],
        plot_prefix="iterations_comparison_",
        metrics=['unserved_queue_length', 'cumulative_net_energy']
    )

    # Sweep 3: Compare vehicle counts for shortest path
    run_parameter_sweep(
        base_path=base_path,
        rho_list=rho_list,
        max_iterations_list=max_iterations_list,
        num_steps_list=num_steps_list,
        T_list=T_list,
        timestep_list=timestep_list,
        demand_scale_list=demand_scale_list,
        num_vehicles_list=[50, 100, 150, 200, 250],
        approach_list=approach_list,
        mu_w_list=mu_w_list,
        mu_Y_list=mu_Y_list,
        mu_ch_list=mu_ch_list,
        mu_dch_list=mu_dch_list,
        mu_T_list=mu_T_list,
        display_names=['50 vehicles', '100 vehicles', '150 vehicles', '200 vehicles', '250 vehicles'],
        plot_prefix="vehicles_comparison_",
        metrics=['unserved_queue_length', 'cumulative_net_energy']
    )

    # Sweep 4: Compare time horizon for shortest path
    run_parameter_sweep(
        base_path=base_path,
        rho_list=rho_list,
        max_iterations_list=max_iterations_list,
        num_steps_list=num_steps_list,
        T_list=[6, 12, 18, 24],
        timestep_list=timestep_list,
        demand_scale_list=demand_scale_list,
        num_vehicles_list=num_vehicles_list,
        approach_list=approach_list,
        mu_w_list=mu_w_list,
        mu_Y_list=mu_Y_list,
        mu_ch_list=mu_ch_list,
        mu_dch_list=mu_dch_list,
        mu_T_list=mu_T_list,
        display_names=['30 minutes', '60 minutes', '90 minutes', '120 minutes'],
        plot_prefix="time_horizon_comparison_",
        metrics=['unserved_queue_length', 'cumulative_net_energy']
    )

    # Parameter Analysis 1: Average queue length vs iterations
    run_parameter_analysis(
        base_path=base_path,
        rho_list=rho_list,
        max_iterations_list=max_iterations_list,
        num_steps_list=num_steps_list,
        T_list=T_list,
        timestep_list=timestep_list,
        demand_scale_list=demand_scale_list,
        num_vehicles_list=num_vehicles_list,
        approach_list=['decentralized_sp'],
        mu_w_list=mu_w_list,
        mu_Y_list=mu_Y_list,
        mu_ch_list=mu_ch_list,
        mu_dch_list=mu_dch_list,
        mu_T_list=mu_T_list,
        sweep_parameter='max_iterations',
        sweep_values=[1, 10, 25, 50],
        metric='unserved_queue_length',
        aggregation='mean',
        x_label='Number of ADMM Iterations',
        y_label='Average Queue Length',
        plot_filename='param_analysis_iterations_queue.png'
    )

    # Parameter Analysis 2: Average net energy vs iterations
    run_parameter_analysis(
        base_path=base_path,
        rho_list=rho_list,
        max_iterations_list=max_iterations_list,
        num_steps_list=num_steps_list,
        T_list=T_list,
        timestep_list=timestep_list,
        demand_scale_list=demand_scale_list,
        num_vehicles_list=num_vehicles_list,
        approach_list=['decentralized_sp'],
        mu_w_list=mu_w_list,
        mu_Y_list=mu_Y_list,
        mu_ch_list=mu_ch_list,
        mu_dch_list=mu_dch_list,
        mu_T_list=mu_T_list,
        sweep_parameter='max_iterations',
        sweep_values=[1, 10, 25, 50],
        metric='cumulative_net_energy',
        aggregation='mean',
        x_label='Number of ADMM Iterations',
        y_label='Average Net Energy (kWh)',
        plot_filename='param_analysis_iterations_energy.png'
    )

    # Parameter Analysis 3: Average queue length vs number of vehicles
    run_parameter_analysis(
        base_path=base_path,
        rho_list=rho_list,
        max_iterations_list=max_iterations_list,
        num_steps_list=num_steps_list,
        T_list=T_list,
        timestep_list=timestep_list,
        demand_scale_list=demand_scale_list,
        num_vehicles_list=num_vehicles_list,
        approach_list=['decentralized_sp'],
        mu_w_list=mu_w_list,
        mu_Y_list=mu_Y_list,
        mu_ch_list=mu_ch_list,
        mu_dch_list=mu_dch_list,
        mu_T_list=mu_T_list,
        sweep_parameter='num_vehicles',
        sweep_values=[50, 100, 150, 200, 250],
        metric='unserved_queue_length',
        aggregation='mean',
        x_label='Number of Vehicles',
        y_label='Average Queue Length',
        plot_filename='param_analysis_vehicles_queue.png'
    )

    # Parameter Analysis 4: Average net energy vs number of vehicles
    run_parameter_analysis(
        base_path=base_path,
        rho_list=rho_list,
        max_iterations_list=max_iterations_list,
        num_steps_list=num_steps_list,
        T_list=T_list,
        timestep_list=timestep_list,
        demand_scale_list=demand_scale_list,
        num_vehicles_list=num_vehicles_list,
        approach_list=['decentralized_sp'],
        mu_w_list=mu_w_list,
        mu_Y_list=mu_Y_list,
        mu_ch_list=mu_ch_list,
        mu_dch_list=mu_dch_list,
        mu_T_list=mu_T_list,
        sweep_parameter='num_vehicles',
        sweep_values=[50, 100, 150, 200, 250],
        metric='cumulative_net_energy',
        aggregation='mean',
        x_label='Number of Vehicles',
        y_label='Average Net Energy (kWh)',
        plot_filename='param_analysis_vehicles_energy.png'
    )
    '''