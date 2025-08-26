import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_batch
import logging

logger = logging.getLogger(__name__)

class ReactionWeightedChemGNN(MessagePassing):
    """GNN with reaction-weighted edges for predicting next chemical state including temperature"""
    
    def __init__(self, num_species: int, hidden_dim: int = 128, num_layers: int = 4):
        super().__init__(aggr='mean')
        
        self.num_species = num_species
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Node encoder (6 features: conc, log_conc, temp, mw, h, s)
        self.node_encoder = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Edge encoder (6 features: log_A, b, Ea, stoich_i, stoich_j, coupling)
        self.edge_encoder = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Message passing layers
        self.message_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),  # node_i + node_j + edge
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(num_layers)
        ])
        
        # Node update layers
        self.update_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),  # current + message
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ) for _ in range(num_layers)
        ])
        
        # Single output head that predicts full state (species + temperature)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, self.num_species + 1)  # species + temperature
        )
        
    def forward(self, data: Data) -> torch.Tensor:
        """Forward pass to predict next state (species + temperature)"""
        
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        batch = getattr(data, 'batch', None)
        
        # Encode features
        h = self.node_encoder(x)  # [total_nodes, hidden_dim]
        edge_embed = self.edge_encoder(edge_attr)  # [num_edges, hidden_dim]
        
        # Message passing layers with residual connections
        for i in range(self.num_layers):
            h_residual = h
            messages = self.propagate(edge_index, x=h, edge_attr=edge_embed, layer_idx=i)
            h = self.update_layers[i](torch.cat([h, messages], dim=1))
            
            # Residual connection
            if h.shape == h_residual.shape:
                h = h + h_residual
        
        # Handle batched vs single graph
        if batch is not None:
            # Batched input - group nodes by graph
            h_batched, mask = to_dense_batch(h, batch)  # [batch_size, max_nodes, hidden_dim]
            batch_size = h_batched.shape[0]
            
            predictions = []
            for b in range(batch_size):
                # Get nodes for this graph (first num_species nodes)
                graph_h = h_batched[b, :self.num_species, :]  # [num_species, hidden_dim]
                
                # Predict species (one prediction per species node)
                species_preds = []
                for s in range(self.num_species):
                    species_pred = self.output_head(graph_h[s])  # [num_species + 1]
                    species_preds.append(species_pred[s])  # Take s-th element
                
                # Predict temperature using mean of all species representations
                avg_repr = torch.mean(graph_h, dim=0, keepdim=True)  # [1, hidden_dim]
                temp_pred = self.output_head(avg_repr)[0, -1]  # Take temperature element
                
                # Combine species and temperature
                graph_pred = torch.cat([torch.stack(species_preds), temp_pred.unsqueeze(0)])
                predictions.append(graph_pred)
            
            return torch.stack(predictions)  # [batch_size, num_species + 1]
        
        else:
            # Single graph - original logic
            species_predictions = []
            for i in range(self.num_species):
                species_pred = self.output_head(h[i])  # [num_species + 1]
                species_predictions.append(species_pred[i])  # Take i-th element
            
            species_next = torch.stack(species_predictions)  # [num_species]
            
            # Temperature using aggregated representation
            avg_node_repr = torch.mean(h[:self.num_species], dim=0, keepdim=True)
            temp_next = self.output_head(avg_node_repr)[0, -1]  # Take temperature element
            
            # Combine
            full_prediction = torch.cat([species_next, temp_next.unsqueeze(0)])
            
            return full_prediction
    
    def message(self, x_i, x_j, edge_attr, layer_idx):
        """Create messages between connected nodes"""
        message_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        return self.message_layers[layer_idx](message_input)
    
    def get_species_predictions(self, data: Data) -> torch.Tensor:
        """Get only species predictions (for debugging/analysis)"""
        full_pred = self.forward(data)
        if full_pred.dim() > 1:  # Batched
            return full_pred[:, :-1]
        else:  # Single
            return full_pred[:-1]
    
    def get_temperature_prediction(self, data: Data) -> torch.Tensor:
        """Get only temperature prediction (for debugging/analysis)"""
        full_pred = self.forward(data)
        if full_pred.dim() > 1:  # Batched
            return full_pred[:, -1]
        else:  # Single
            return full_pred[-1]