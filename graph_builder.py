import torch
import numpy as np
import cantera as ct
from torch_geometric.data import Data
from typing import List, Tuple, Dict
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

class ReactionWeightedGraph:
    """Build reaction-weighted species graph for hydrogen-air system"""
    
    def __init__(self, mechanism_file: str, species_names: List[str]):
        self.gas = ct.Solution(mechanism_file)
        self.species_names = species_names
        self.num_species = len(species_names)
        
        # Build graph structure
        self.edge_index, self.edge_attr = self._build_reaction_weighted_graph()
        
        logger.info(f"Built reaction-weighted graph with {self.edge_index.shape[1]} edges")
    
    def _build_reaction_weighted_graph(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build species graph where edges encode reaction coupling strength"""
        
        # Initialize coupling matrix and reaction tracking
        coupling_matrix = torch.zeros(self.num_species, self.num_species)
        edge_reactions = defaultdict(list)
        
        # Process each reaction
        for reaction in self.gas.reactions():
            involved_species, stoichiometry = self._get_reaction_species(reaction)
            
            if len(involved_species) < 2:
                continue  # Skip single-species reactions
            
            # Calculate reaction importance (rate coefficient magnitude)
            rate_importance = self._calculate_reaction_importance(reaction)
            
            # Create coupling between all species pairs in this reaction
            for i in involved_species:
                for j in involved_species:
                    if i != j:
                        # Accumulate coupling strength
                        coupling_matrix[i, j] += rate_importance
                        
                        # Store reaction information for this edge
                        edge_reactions[(i, j)].append({
                            'rate_params': self._extract_rate_params(reaction),
                            'stoich_i': stoichiometry.get(i, 0.0),
                            'stoich_j': stoichiometry.get(j, 0.0),
                            'rate_importance': rate_importance
                        })
        
        # Create edges and features
        edges = []
        edge_features = []
        
        for i in range(self.num_species):
            for j in range(self.num_species):
                if i == j:
                    # Self-loop
                    edges.append([i, j])
                    edge_features.append(self._create_self_loop_features(i))
                elif coupling_matrix[i, j] > 1e-10:  # Threshold for meaningful coupling
                    edges.append([i, j])
                    edge_features.append(self._create_edge_features(i, j, edge_reactions[(i, j)]))
        
        if not edges:
            raise ValueError("No edges created - check species names and mechanism")
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float32)
        
        return edge_index, edge_attr
    
    def _get_reaction_species(self, reaction) -> Tuple[List[int], Dict[int, float]]:
        """Extract species indices and stoichiometry from reaction"""
        involved_species = []
        stoichiometry = {}
        
        # Reactants (negative stoichiometry)
        for species, coeff in reaction.reactants.items():
            if species in self.species_names:
                idx = self.species_names.index(species)
                involved_species.append(idx)
                stoichiometry[idx] = -coeff
        
        # Products (positive stoichiometry)
        for species, coeff in reaction.products.items():
            if species in self.species_names:
                idx = self.species_names.index(species)
                involved_species.append(idx)
                stoichiometry[idx] = coeff
        
        return involved_species, stoichiometry
    
    def _calculate_reaction_importance(self, reaction) -> float:
        """Calculate relative importance of reaction based on rate parameters"""
        rate_params = self._extract_rate_params(reaction)
        log_A, b, Ea_over_R = rate_params
        
        # Estimate rate at reference conditions (1000K)
        T_ref = 1000.0
        log_rate_ref = log_A + b * np.log10(T_ref) - Ea_over_R / (T_ref * np.log(10))
        
        # Return normalized importance (avoid extreme values)
        return np.clip(10 ** log_rate_ref, 1e-20, 1e20)
    
    def _extract_rate_params(self, reaction) -> Tuple[float, float, float]:
        """Extract Arrhenius parameters"""
        rate = reaction.rate
        
        if hasattr(rate, 'pre_exponential_factor'):
            A = max(rate.pre_exponential_factor, 1e-50)
            log_A = np.log10(A)
            b = rate.temperature_exponent
            Ea_over_R = rate.activation_energy / ct.gas_constant
        else:
            log_A, b, Ea_over_R = 0.0, 0.0, 0.0
        
        return log_A, b, Ea_over_R
    
    def _create_edge_features(self, i: int, j: int, reactions: List[Dict]) -> List[float]:
        """Create edge features by averaging over all reactions coupling species i and j"""
        
        if not reactions:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        
        # Weight reactions by their importance
        total_weight = sum(r['rate_importance'] for r in reactions)
        
        # Weighted averages
        avg_log_A = sum(r['rate_params'][0] * r['rate_importance'] for r in reactions) / total_weight
        avg_b = sum(r['rate_params'][1] * r['rate_importance'] for r in reactions) / total_weight
        avg_Ea = sum(r['rate_params'][2] * r['rate_importance'] for r in reactions) / total_weight
        avg_stoich_i = sum(r['stoich_i'] * r['rate_importance'] for r in reactions) / total_weight
        avg_stoich_j = sum(r['stoich_j'] * r['rate_importance'] for r in reactions) / total_weight
        
        # Coupling strength (log scale)
        coupling_strength = np.log10(total_weight + 1e-20)
        
        return [avg_log_A, avg_b, avg_Ea, avg_stoich_i, avg_stoich_j, coupling_strength]
    
    def _create_self_loop_features(self, i: int) -> List[float]:
        """Create features for self-loop edges"""
        # Get molecular weight for this species
        species_name = self.species_names[i]
        species_idx = self.gas.species_index(species_name)
        mw = self.gas.molecular_weights[species_idx]
        
        return [0.0, 0.0, 0.0, 1.0, 1.0, np.log10(mw)]
    
    def create_graph_data(self, current_state: torch.Tensor, 
                         next_state: torch.Tensor, dt: float) -> Data:
        """Create PyTorch Geometric Data object with consistent dimensions"""
        
        # Ensure current_state has exactly num_species + 1 elements
        if current_state.shape[0] != self.num_species + 1:
            raise ValueError(f"Expected current_state to have {self.num_species + 1} elements, got {current_state.shape[0]}")
        
        # Ensure next_state has exactly num_species + 1 elements
        if next_state.shape[0] != self.num_species + 1:
            raise ValueError(f"Expected next_state to have {self.num_species + 1} elements, got {next_state.shape[0]}")
        
        # Node features for species only (exclude temperature from node features)
        node_features = self._create_node_features(current_state)
        
        # Target is the full next state (species + temperature) - FLAT vector
        target_flat = next_state  # [num_species + 1]
        
        return Data(
            x=node_features,           # [num_species, 6] - node features
            edge_index=self.edge_index, # [2, num_edges] - edge connectivity
            edge_attr=self.edge_attr,   # [num_edges, 6] - edge features
            y=target_flat,             # [num_species + 1] - target state (FLAT)
            dt=torch.tensor(dt, dtype=torch.float32)  # scalar
        )
    
    def _create_node_features(self, state: torch.Tensor) -> torch.Tensor:
        """Create node features for each species"""
        
        concentrations = state[:-1]  # Species mass fractions [num_species]
        temperature = state[-1] * 2000.0  # Denormalized temperature
        
        node_features = []
        
        for i, species_name in enumerate(self.species_names):
            conc = concentrations[i]
            log_conc = torch.log10(torch.clamp(conc, min=1e-15))
            
            # Molecular properties
            species_idx = self.gas.species_index(species_name)
            mw = self.gas.molecular_weights[species_idx] / 50.0  # Normalized
            
            # Thermodynamic properties at current conditions
            try:
                # Get species thermodynamic data
                species_thermo = self.gas.species(species_idx).thermo
                h = species_thermo.h(temperature.item()) / (ct.gas_constant * temperature.item())  # Normalized
                s = species_thermo.s(temperature.item(), 101325.0) / ct.gas_constant  # Normalized
            except:
                h, s = 0.0, 0.0  # Fallback values
            
            features = torch.tensor([
                conc.item(),                    # Mass fraction
                log_conc.item(),               # Log mass fraction  
                temperature.item() / 2000.0,   # Normalized temperature
                mw,                            # Normalized molecular weight
                h,                             # Normalized enthalpy
                s                              # Normalized entropy
            ], dtype=torch.float32)
            
            node_features.append(features)
        
        return torch.stack(node_features)  # [num_species, 6]