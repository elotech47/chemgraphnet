import numpy as np
import torch
import pickle
import os
from pathlib import Path
import cantera as ct
from typing import List, Dict, Tuple
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

class HydrogenDataGenerator:
    """Generate hydrogen-air combustion data with caching and proper normalization"""
    
    def __init__(self, mechanism_file: str = 'gri30.yaml', cache_dir: str = 'data_cache'):
        self.gas = ct.Solution(mechanism_file)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Select key hydrogen-air species
        self.species_names = ['H2', 'O2', 'H2O', 'OH', 'H', 'O', 'N2']
        self.species_indices = [self.gas.species_index(name) for name in self.species_names]
        self.num_species = len(self.species_names)
        
        # Normalization constants
        self.temp_norm = 2000.0  # Kelvin
        
        logger.info(f"Initialized with {self.num_species} species: {self.species_names}")
    
    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        """Normalize state vector using 1/5 power transformation"""
        normalized = np.zeros_like(state)
        
        # Apply 1/5 power transformation to species mass fractions
        for i in range(self.num_species):
            mass_fraction = max(state[i], 1e-15)
            normalized[i] = np.power(mass_fraction, 0.2)
        
        # Normalize temperature
        normalized[-1] = state[-1] / self.temp_norm
        
        return normalized
    
    def denormalize_state(self, normalized_state: np.ndarray) -> np.ndarray:
        """Reverse the normalization"""
        state = np.zeros_like(normalized_state)
        
        # Reverse 1/5 power transformation
        for i in range(self.num_species):
            state[i] = np.power(max(normalized_state[i], 1e-15), 5.0)
        
        # Denormalize temperature
        state[-1] = normalized_state[-1] * self.temp_norm
        
        return state
    
    def generate_trajectory(self, T_init: float, phi: float, 
                          max_time: float = 1e-2, num_points: int = 100) -> Dict:
        """Generate single trajectory with normalized states"""
        
        # Set initial conditions
        self.gas.set_equivalence_ratio(phi, 'H2:1', 'O2:1, N2:3.76')
        self.gas.TP = T_init, 101325.0
        
        # Create reactor
        reactor = ct.IdealGasConstPressureReactor(self.gas)
        sim = ct.ReactorNet([reactor])
        
        # Time points
        times = np.logspace(-6, np.log10(max_time), num_points)
        
        states = []
        
        for t in times:
            sim.advance(t)
            
            # Extract state vector
            current_state = np.zeros(self.num_species + 1)
            for i, idx in enumerate(self.species_indices):
                current_state[i] = reactor.thermo.Y[idx]
            current_state[-1] = reactor.T
            
            # Normalize and store
            normalized_state = self.normalize_state(current_state)
            states.append(normalized_state)
        
        return {
            'states': np.array(states),
            'times': times,
            'dt': np.diff(times),
            'T_init': T_init,
            'phi': phi
        }
    
    def generate_training_data(self, num_samples: int = 100, force_regenerate: bool = False) -> List[Dict]:
        """Generate training dataset with caching"""
        
        cache_file = self.cache_dir / f'hydrogen_trajectories_{num_samples}.pkl'
        
        # Try to load from cache
        if cache_file.exists() and not force_regenerate:
            logger.info(f"Loading cached data from {cache_file}")
            with open(cache_file, 'rb') as f:
                trajectories = pickle.load(f)
            logger.info(f"Loaded {len(trajectories)} cached trajectories")
            return trajectories
        
        # Generate new data
        logger.info(f"Generating {num_samples} new trajectories...")
        trajectories = []
        
        # Parameter ranges
        T_range = (1000, 1200)  # K
        phi_range = (0.7, 1.3)  # Equivalence ratio
        
        for i in tqdm(range(num_samples), desc="Generating trajectories"):
            T_init = np.random.uniform(*T_range)
            phi = np.random.uniform(*phi_range)
            
            try:
                trajectory = self.generate_trajectory(T_init, phi)
                trajectories.append(trajectory)
            except Exception as e:
                logger.warning(f"Failed to generate trajectory {i}: {e}")
                continue
        
        # Cache the results
        with open(cache_file, 'wb') as f:
            pickle.dump(trajectories, f)
        logger.info(f"Cached {len(trajectories)} trajectories to {cache_file}")
        
        return trajectories
    
    def analyze_data_statistics(self, trajectories: List[Dict]) -> Dict:
        """Analyze data statistics for debugging normalization issues"""
        
        all_states = []
        all_next_states = []
        
        for trajectory in trajectories:
            states = trajectory['states']
            for i in range(len(states) - 1):
                all_states.append(states[i])
                all_next_states.append(states[i + 1])
        
        all_states = np.array(all_states)
        all_next_states = np.array(all_next_states)
        
        stats = {}
        for i, species in enumerate(self.species_names):
            stats[species] = {
                'current_mean': np.mean(all_states[:, i]),
                'current_std': np.std(all_states[:, i]),
                'current_min': np.min(all_states[:, i]),
                'current_max': np.max(all_states[:, i]),
                'next_mean': np.mean(all_next_states[:, i]),
                'next_std': np.std(all_next_states[:, i]),
                'next_min': np.min(all_next_states[:, i]),
                'next_max': np.max(all_next_states[:, i]),
            }
        
        # Temperature stats
        stats['Temperature'] = {
            'current_mean': np.mean(all_states[:, -1]),
            'current_std': np.std(all_states[:, -1]),
            'current_min': np.min(all_states[:, -1]),
            'current_max': np.max(all_states[:, -1]),
        }
        
        return stats