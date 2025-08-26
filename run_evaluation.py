#!/usr/bin/env python3
"""
Simple script to run hydrogen combustion model evaluation
"""

import sys
import os
from evaluate_model import HydrogenCombustionEvaluator

def run_single_case(evaluator, T_init, phi):
    """Run evaluation for a single test case"""
    print(f"\n{'='*60}")
    print(f"Evaluating T_init={T_init}K, φ={phi}")
    print(f"{'='*60}")
    
    try:
        # Run all three methods
        print("Running model simulation...")
        model_traj = evaluator.simulate_trajectory_model(T_init, phi)
        print(f"Model simulation completed in {model_traj['simulation_time']:.6f}s")
        
        print("Running Cantera simulation...")
        cantera_traj = evaluator.simulate_trajectory_cantera(T_init, phi)
        print(f"Cantera simulation completed in {cantera_traj['simulation_time']:.6f}s")
        
        print("Running SciPy ODE simulation...")
        scipy_traj = evaluator.simulate_trajectory_scipy(T_init, phi)
        print(f"SciPy simulation completed in {scipy_traj['simulation_time']:.6f}s")
        
        # Calculate accuracy
        print("\nCalculating accuracy metrics...")
        model_accuracy = evaluator.evaluate_accuracy(model_traj, cantera_traj)
        scipy_accuracy = evaluator.evaluate_accuracy(scipy_traj, cantera_traj)
        
        print(f"\nModel vs Cantera:")
        print(f"  Overall MSE: {model_accuracy['overall_mse']:.6e}")
        print(f"  Overall MAE: {model_accuracy['overall_mae']:.6e}")
        print(f"  Overall Relative Error: {model_accuracy['overall_rel_error']:.6f}")
        
        print(f"\nSciPy vs Cantera:")
        print(f"  Overall MSE: {scipy_accuracy['overall_mse']:.6e}")
        print(f"  Overall MAE: {scipy_accuracy['overall_mae']:.6e}")
        print(f"  Overall Relative Error: {scipy_accuracy['overall_rel_error']:.6f}")
        
        # Performance comparison
        speedup_vs_cantera = cantera_traj['simulation_time'] / model_traj['simulation_time']
        speedup_vs_scipy = scipy_traj['simulation_time'] / model_traj['simulation_time']
        
        print(f"\nPerformance:")
        print(f"  Model vs Cantera: {speedup_vs_cantera:.2f}x faster")
        print(f"  Model vs SciPy: {speedup_vs_scipy:.2f}x faster")
        
        return True
        
    except Exception as e:
        print(f"Error in simulation: {e}")
        return False

def main():
    """Main function to run evaluation"""
    if len(sys.argv) != 2:
        print("Usage: python run_evaluation.py <model_path>")
        print("Example: python run_evaluation.py best_reaction_weighted_model.pth")
        sys.exit(1)
    
    model_path = sys.argv[1]
    
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found!")
        sys.exit(1)
    
    print("Initializing hydrogen combustion evaluator...")
    try:
        evaluator = HydrogenCombustionEvaluator(model_path)
    except Exception as e:
        print(f"Error initializing evaluator: {e}")
        sys.exit(1)
    
    # Test cases
    test_cases = [
        (1000, 1.0),   # Stoichiometric, moderate temperature
        (1100, 0.8),   # Lean, higher temperature
        (1050, 1.2),   # Rich, moderate temperature
    ]
    
    print(f"\nRunning evaluation for {len(test_cases)} test cases...")
    
    successful_cases = 0
    for T_init, phi in test_cases:
        if run_single_case(evaluator, T_init, phi):
            successful_cases += 1
    
    print(f"\n{'='*60}")
    print(f"Evaluation completed: {successful_cases}/{len(test_cases)} cases successful")
    print(f"{'='*60}")
    
    if successful_cases > 0:
        print("\nTo generate comparison plots, run:")
        print("python evaluate_model.py")

if __name__ == "__main__":
    main()
