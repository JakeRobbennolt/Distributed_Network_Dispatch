import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional

def plot_time_series(stats: Dict, variables: List[str], title: Optional[str] = None, 
                    figsize: tuple = (12, 6), save_path: Optional[str] = None,
                    close_after_save: bool = False, timestep_seconds: int = 300):
    """
    Create time series plots for specified variables from simulation statistics.
    
    Args:
        stats: Dictionary containing simulation statistics
        variables: List of variable names to plot. Valid options:
                  - 'unserved_queue_length'
                  - 'cumulative_passengers'
                  - 'cumulative_charging_energy'
                  - 'cumulative_discharging_energy'
                  - 'cumulative_net_energy'
                  - 'total_battery_energy'
        title: Optional title for the plot
        figsize: Tuple specifying figure size (width, height)
        save_path: Optional path to save the plot
        close_after_save: If True, close the figure after saving
        timestep_seconds: Length of each timestep in seconds (default: 300)
    """
    # Variable name mappings for labels
    label_map = {
        'unserved_queue_length': 'Unserved Queue Length',
        'cumulative_passengers': 'Cumulative Passengers Served',
        'cumulative_charging_energy': 'Cumulative Charging Energy',
        'cumulative_discharging_energy': 'Cumulative Discharging Energy',
        'cumulative_net_energy': 'Net Energy Change',
        'total_battery_energy': 'Total System Battery Energy'
    }
    
    # Color mappings for consistency
    color_map = {
        'unserved_queue_length': 'red',
        'cumulative_passengers': 'blue',
        'cumulative_charging_energy': 'green',
        'cumulative_discharging_energy': 'orange',
        'cumulative_net_energy': 'purple',
        'total_battery_energy': 'brown'
    }
    
    plt.figure(figsize=figsize)
    
    time_steps = stats['cumulative_stats']['time_steps']
    # Convert timesteps to hours
    time_hours = [t * timestep_seconds / 3600 for t in time_steps]
    
    for var in variables:
        if var not in stats['cumulative_stats']:
            print(f"Warning: Variable {var} not found in statistics")
            continue
            
        plt.plot(time_hours, 
                stats['cumulative_stats'][var],
                label=label_map.get(var, var),
                color=color_map.get(var, 'gray'),
                marker='o',
                markersize=4,
                linestyle='-',
                linewidth=2)
    
    # Increase font sizes
    plt.xlabel('Time (hours)', fontsize=14)
    plt.ylabel('Value', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # Set x-axis limits to 2-18 hours
    plt.xlim(2, 18)
    
    # Remove top and right spines
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    # Add legend with larger font
    plt.legend(fontsize=12, frameon=False)
    
    if title:
        plt.title(title, fontsize=16)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Figure saved to: {save_path}")
    
    if close_after_save:
        plt.close()
    else:
        plt.show()