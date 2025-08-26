import numpy as np
import torch
import cantera as ct
import matplotlib.pyplot as plt
import time
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import seaborn as sns
from tqdm import tqdm

# Import your custom modules
from model import ReactionWeightedChemGNN
from graph_builder import ReactionWeightedGraph
from data_generator import HydrogenDataGenerator

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class HydrogenCombustionEvaluator:
    """Evaluates trained model against Cantera and SciPy ODE integration"""
    
    def __init__(self, model_path: str, config_path: str = 'config.json'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Initialize data generator and graph builder FIRST
        self.data_generator = HydrogenDataGenerator()
        self.graph_builder = ReactionWeightedGraph('gri30.yaml', self.data_generator.species_names)
        
        # Load trained model (now data_generator is available)
        self.model = self._load_model(model_path)
        
        # Cantera gas object
        self.gas = ct.Solution('gri30.yaml')
        
        # Simulation parameters
        self.max_time = self.config.get('max_time', 0.01)
        self.num_time_points = self.config.get('time_points', 100)
        self.times = np.logspace(-6, np.log10(self.max_time), self.num_time_points)
        
        logger.info("Evaluator initialized successfully")
    
    def _load_model(self, model_path: str) -> ReactionWeightedChemGNN:
        """Load the trained model"""
        # Use the actual training configuration, not config.json
        model = ReactionWeightedChemGNN(
            num_species=self.data_generator.num_species,
            hidden_dim=128,  # Actual training value
            num_layers=4     # Actual training value
        )
        
        checkpoint = torch.load(model_path, map_location=self.device)
        print(checkpoint.keys())
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Direct state dict format
            model.load_state_dict(checkpoint)
        model.to(self.device)
        model.eval()
        
        logger.info(f"Model loaded from {model_path}")
        return model
    
    def simulate_with_model(self, initial_state: np.ndarray, dt: float) -> np.ndarray:
        """Simulate one step using the trained model"""
        with torch.no_grad():
            # Normalize initial state
            initial_state_norm = self.data_generator.normalize_state(initial_state)
            
            # Create graph data
            current_state_tensor = torch.tensor(initial_state_norm, dtype=torch.float32)
            dummy_next = torch.zeros_like(current_state_tensor)  # Dummy target
            
            graph_data = self.graph_builder.create_graph_data(
                current_state_tensor, 
                dummy_next, 
                dt
            )
            
            # Move to device and predict
            graph_data = graph_data.to(self.device)
            predicted_next_norm = self.model(graph_data)
            
            # Denormalize to get actual state
            predicted_next_norm_np = predicted_next_norm.cpu().numpy()
            predicted_next = self.data_generator.denormalize_state(predicted_next_norm_np)
            
            return predicted_next
    
    def simulate_trajectory_model(self, T_init: float, phi: float) -> Dict:
        """Simulate full trajectory using the trained model"""
        start_time = time.time()
        
        # Set initial conditions using Cantera
        self.gas.set_equivalence_ratio(phi, 'H2:1', 'O2:1, N2:3.76')
        self.gas.TP = T_init, 101325.0
        
        # Extract initial state
        initial_state = np.zeros(self.data_generator.num_species + 1)
        for i, idx in enumerate(self.data_generator.species_indices):
            initial_state[i] = self.gas.Y[idx]
        initial_state[-1] = self.gas.T
        
        # Simulate trajectory step by step
        states = [initial_state.copy()]
        
        for i in range(len(self.times) - 1):
            dt = self.times[i+1] - self.times[i]
            
            # Predict next state (species + temperature)
            next_state = self.simulate_with_model(states[-1], dt)
            states.append(next_state)
        
        simulation_time = time.time() - start_time
        
        return {
            'states': np.array(states),
            'times': self.times,
            'T_init': T_init,
            'phi': phi,
            'simulation_time': simulation_time
        }
    
    def simulate_trajectory_cantera(self, T_init: float, phi: float) -> Dict:
        """Simulate trajectory using Cantera"""
        start_time = time.time()
        
        # Set initial conditions
        self.gas.set_equivalence_ratio(phi, 'H2:1', 'O2:1, N2:3.76')
        self.gas.TP = T_init, 101325.0
        
        # Create reactor
        reactor = ct.IdealGasConstPressureReactor(self.gas)
        sim = ct.ReactorNet([reactor])
        
        # Simulate trajectory
        states = []
        for t in self.times:
            sim.advance(t)
            
            # Extract state vector
            current_state = np.zeros(self.data_generator.num_species + 1)
            for i, idx in enumerate(self.data_generator.species_indices):
                current_state[i] = reactor.thermo.Y[idx]
            current_state[-1] = reactor.T
            
            states.append(current_state)
        
        simulation_time = time.time() - start_time
        
        return {
            'states': np.array(states),
            'times': self.times,
            'T_init': T_init,
            'phi': phi,
            'simulation_time': simulation_time
        }
    
    def simulate_trajectory_scipy(self, T_init: float, phi: float) -> Dict:
        """Simulate trajectory using SciPy ODE integration"""
        start_time = time.time()
        
        # Set initial conditions
        self.gas.set_equivalence_ratio(phi, 'H2:1', 'O2:1, N2:3.76')
        self.gas.TP = T_init, 101325.0
        
        # Extract initial state
        initial_state = np.zeros(self.data_generator.num_species + 1)
        for i, idx in enumerate(self.data_generator.species_indices):
            initial_state[i] = self.gas.Y[idx]
        initial_state[-1] = self.gas.T
        
        # Define ODE system
        def combustion_ode(t, state):
            # Create full state vector with zeros for untracked species
            full_state = np.zeros(self.gas.n_species + 1)  # All species + temperature
            
            # Set tracked species
            for i, idx in enumerate(self.data_generator.species_indices):
                full_state[idx] = state[i]
            
            # Set temperature
            full_state[-1] = state[-1]
            
            # Set gas state with full species vector
            self.gas.TDY = full_state[-1], 101325.0, full_state[:-1]
            
            # Get reaction rates
            wdot = self.gas.net_production_rates
            dYdt = wdot[self.data_generator.species_indices] / self.gas.density
            
            # Temperature change (adiabatic)
            h_species = self.gas.partial_molar_enthalpies
            cp_mix = self.gas.cp_mass
            
            dTdt = -np.sum(h_species[self.data_generator.species_indices] * dYdt) / cp_mix
            
            return np.concatenate([dYdt, [dTdt]])
        
        # Solve ODE
        solution = solve_ivp(
            combustion_ode,
            [0, self.max_time],
            initial_state,
            t_eval=self.times,
            method='BDF',
            rtol=1e-8,
            atol=1e-10
        )
        
        simulation_time = time.time() - start_time
        
        return {
            'states': solution.y.T,
            'times': solution.t,
            'T_init': T_init,
            'phi': phi,
            'simulation_time': simulation_time
        }
    
    def evaluate_accuracy(self, model_traj: Dict, reference_traj: Dict) -> Dict:
        """Calculate accuracy metrics between model and reference trajectories"""
        model_states = model_traj['states']
        ref_states = reference_traj['states']
        
        # Ensure same time points
        min_len = min(len(model_states), len(ref_states))
        model_states = model_states[:min_len]
        ref_states = ref_states[:min_len]
        
        # Calculate errors
        mse = np.mean((model_states - ref_states) ** 2, axis=0)
        mae = np.mean(np.abs(model_states - ref_states), axis=0)
        rel_error = np.mean(np.abs((model_states - ref_states) / (ref_states + 1e-12)), axis=0)
        
        # Species-specific metrics
        species_metrics = {}
        for i, species in enumerate(self.data_generator.species_names):
            species_metrics[species] = {
                'mse': float(mse[i]),
                'mae': float(mae[i]),
                'rel_error': float(rel_error[i])
            }
        
        # Temperature metrics
        temp_metrics = {
            'mse': float(mse[-1]),
            'mae': float(mae[-1]),
            'rel_error': float(rel_error[-1])
        }
        
        return {
            'species_metrics': species_metrics,
            'temperature_metrics': temp_metrics,
            'overall_mse': float(np.mean(mse)),
            'overall_mae': float(np.mean(mae)),
            'overall_rel_error': float(np.mean(rel_error))
        }
    
    def benchmark_performance(self, test_cases: List[Tuple[float, float]]) -> Dict:
        """Benchmark performance of all three methods"""
        results = {
            'model': {'times': [], 'accuracy': []},
            'cantera': {'times': [], 'accuracy': []},
            'scipy': {'times': [], 'accuracy': []}
        }
        
        logger.info(f"Benchmarking {len(test_cases)} test cases...")
        
        for T_init, phi in tqdm(test_cases, desc="Benchmarking"):
            try:
                # Model simulation
                model_traj = self.simulate_trajectory_model(T_init, phi)
                results['model']['times'].append(model_traj['simulation_time'])
                
                # Cantera simulation
                cantera_traj = self.simulate_trajectory_cantera(T_init, phi)
                results['cantera']['times'].append(cantera_traj['simulation_time'])
                
                # SciPy simulation
                scipy_traj = self.simulate_trajectory_scipy(T_init, phi)
                results['scipy']['times'].append(scipy_traj['simulation_time'])
                
                # Calculate accuracy (using Cantera as reference)
                model_accuracy = self.evaluate_accuracy(model_traj, cantera_traj)
                scipy_accuracy = self.evaluate_accuracy(scipy_traj, cantera_traj)
                
                results['model']['accuracy'].append(model_accuracy)
                results['scipy']['accuracy'].append(scipy_accuracy)
                
            except Exception as e:
                logger.warning(f"Failed to simulate case T={T_init}, phi={phi}: {e}")
                continue
        
        # Calculate summary statistics
        for method in results:
            if results[method]['times']:
                results[method]['avg_time'] = np.mean(results[method]['times'])
                results[method]['std_time'] = np.std(results[method]['times'])
                results[method]['min_time'] = np.min(results[method]['times'])
                results[method]['max_time'] = np.max(results[method]['times'])
                
                if method in ['model', 'scipy'] and results[method]['accuracy']:
                    accuracies = results[method]['accuracy']
                    results[method]['avg_accuracy'] = {
                        'overall_mse': np.mean([acc['overall_mse'] for acc in accuracies]),
                        'overall_mae': np.mean([acc['overall_mae'] for acc in accuracies]),
                        'overall_rel_error': np.mean([acc['overall_rel_error'] for acc in accuracies])
                    }
        
        return results
    
    def plot_comparison(self, T_init: float, phi: float, save_path: str = None):
        """Plot comparison of all three methods for a specific case"""
        logger.info(f"Generating comparison plot for T={T_init}K, phi={phi}")
        
        # Simulate with all methods
        model_traj = self.simulate_trajectory_model(T_init, phi)
        cantera_traj = self.simulate_trajectory_cantera(T_init, phi)
        scipy_traj = self.simulate_trajectory_scipy(T_init, phi)
        
        # Calculate subplot layout
        num_plots = len(self.data_generator.species_names) + 1  # species + temperature
        num_cols = 3  # 3 columns
        num_rows = (num_plots + num_cols - 1) // num_cols  # Ceiling division
        
        # Create subplots
        fig, axes = plt.subplots(num_rows, num_cols, figsize=(18, 4 * num_rows))
        fig.suptitle(f'Hydrogen Combustion Simulation Comparison\nT_init={T_init}K, φ={phi:.2f}', fontsize=16)
        
        # Ensure axes is always 2D
        if num_rows == 1:
            axes = axes.reshape(1, -1)
        elif num_cols == 1:
            axes = axes.reshape(-1, 1)
        
        # Plot species profiles
        for i, species in enumerate(self.data_generator.species_names):
            row = i // num_cols
            col = i % num_cols
            ax = axes[row, col]
            
            ax.plot(cantera_traj['times'], cantera_traj['states'][:, i], 
                   'k-', linewidth=2, label='Cantera (Reference)', alpha=0.8)
            ax.plot(scipy_traj['times'], scipy_traj['states'][:, i], 
                   'b--', linewidth=2, label='SciPy ODE', alpha=0.8)
            ax.plot(model_traj['times'], model_traj['states'][:, i], 
                   'r:', linewidth=2, label='Trained Model', alpha=0.8)
            
            ax.set_xscale('log')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel(f'{species} Mass Fraction')
            ax.set_title(f'{species} Evolution')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Plot temperature
        row = (num_plots - 1) // num_cols
        col = (num_plots - 1) % num_cols
        ax = axes[row, col]
        ax.plot(cantera_traj['times'], cantera_traj['states'][:, -1], 
               'k-', linewidth=2, label='Cantera (Reference)', alpha=0.8)
        ax.plot(scipy_traj['times'], scipy_traj['states'][:, -1], 
               'b--', linewidth=2, label='SciPy ODE', alpha=0.8)
        ax.plot(model_traj['times'], model_traj['states'][:, -1], 
               'r:', linewidth=2, label='Trained Model', alpha=0.8)
        
        ax.set_xscale('log')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Temperature (K)')
        ax.set_title('Temperature Evolution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(num_plots, num_rows * num_cols):
            row = i // num_cols
            col = i % num_cols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Comparison plot saved to {save_path}")
        
        plt.show()
    
    def generate_report(self, benchmark_results: Dict, save_path: str = 'evaluation_report.txt'):
        """Generate a comprehensive evaluation report"""
        report = []
        report.append("=" * 80)
        report.append("HYDROGEN COMBUSTION MODEL EVALUATION REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Performance comparison
        report.append("PERFORMANCE BENCHMARKING")
        report.append("-" * 40)
        
        for method in ['cantera', 'scipy', 'model']:
            if method in benchmark_results and 'avg_time' in benchmark_results[method]:
                report.append(f"\n{method.upper()} METHOD:")
                report.append(f"  Average simulation time: {benchmark_results[method]['avg_time']:.6f} ± {benchmark_results[method]['std_time']:.6f} s")
                report.append(f"  Time range: [{benchmark_results[method]['min_time']:.6f}, {benchmark_results[method]['max_time']:.6f}] s")
                
                if method in ['model', 'scipy'] and 'avg_accuracy' in benchmark_results[method]:
                    acc = benchmark_results[method]['avg_accuracy']
                    report.append(f"  Average accuracy metrics:")
                    report.append(f"    Overall MSE: {acc['overall_mse']:.6e}")
                    report.append(f"    Overall MAE: {acc['overall_mae']:.6e}")
                    report.append(f"    Overall Relative Error: {acc['overall_rel_error']:.6f}")
        
        # Speedup analysis
        if 'cantera' in benchmark_results and 'model' in benchmark_results:
            cantera_avg = benchmark_results['cantera']['avg_time']
            model_avg = benchmark_results['model']['avg_time']
            speedup = cantera_avg / model_avg
            report.append(f"\nSPEEDUP ANALYSIS:")
            report.append(f"  Model vs Cantera: {speedup:.2f}x faster")
        
        # Write report
        with open(save_path, 'w') as f:
            f.write('\n'.join(report))
        
        logger.info(f"Evaluation report saved to {save_path}")
        return report

def main():
    """Main evaluation function"""
    logger.info("Starting hydrogen combustion model evaluation")
    
    # Initialize evaluator
    evaluator = HydrogenCombustionEvaluator('best_reaction_weighted_model.pth')
    
    # Define test cases
    test_cases = [
        (1000, 1.0),   # Stoichiometric, moderate temperature
        (1100, 0.8),   # Lean, higher temperature
        (1050, 1.2),   # Rich, moderate temperature
        (1150, 1.0),   # Stoichiometric, high temperature
        (950, 0.9),    # Lean, low temperature
    ]
    
    # Benchmark performance
    logger.info("Running performance benchmark...")
    benchmark_results = evaluator.benchmark_performance(test_cases)
    
    # Generate comparison plots
    logger.info("Generating comparison plots...")
    for T_init, phi in test_cases[:2]:  # Plot first two cases
        plot_path = f"comparison_T{T_init}_phi{phi:.2f}.png"
        evaluator.plot_comparison(T_init, phi, save_path=plot_path)
    
    # Generate report
    logger.info("Generating evaluation report...")
    report = evaluator.generate_report(benchmark_results)
    
    # Print summary
    logger.info("Evaluation completed!")
    logger.info(f"Model average simulation time: {benchmark_results['model']['avg_time']:.6f} s")
    logger.info(f"Cantera average simulation time: {benchmark_results['cantera']['avg_time']:.6f} s")
    
    if 'cantera' in benchmark_results and 'model' in benchmark_results:
        speedup = benchmark_results['cantera']['avg_time'] / benchmark_results['model']['avg_time']
        logger.info(f"Model is {speedup:.2f}x faster than Cantera")

if __name__ == "__main__":
    main()
