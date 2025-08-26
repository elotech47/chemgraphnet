import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_batch
import numpy as np
import time
import logging
from typing import Dict, List
from tqdm import tqdm

logger = logging.getLogger(__name__)

class ChemGraphTrainer:
    """Training framework with detailed loss analysis"""
    
    def __init__(self, model, num_species: int, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.num_species = num_species  
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-4, weight_decay=1e-4
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=10, factor=0.7
        )
        
        # Physics constraint weights
        self.constraint_weights = {
            'conservation': 0.001,
            'positivity': 0.01,
            'stability': 0.001,
            'smoothness': 0.001
        }
        
        logger.info(f"Trainer initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch with detailed loss tracking"""
        self.model.train()
        
        losses = {
            'total': 0.0,
            'mse': 0.0,
            'conservation': 0.0,
            'positivity': 0.0,
            'stability': 0.0,
            'smoothness': 0.0
        }
        
        pred_stats = []
        target_stats = []
        
        pbar = tqdm(train_loader, desc="Training")
        
        for batch in pbar:
            batch = batch.to(self.device)
            
            self.optimizer.zero_grad()
            
            print(f"Batch size: {batch.batch.max().item() + 1}")
            print(f"Batch x: {batch.x.shape}")
            print(f"Batch y: {batch.y.shape}")
            
            # Forward pass
            pred_next_state = self.model(batch)  # [batch_size, num_species + 1]
            
            # Reshape targets to match predictions
            if hasattr(batch, 'batch') and batch.batch is not None:
                # Batched data - each graph has (num_species + 1) target values
                batch_size = batch.batch.max().item() + 1
                target_next_state = batch.y.view(batch_size, self.num_species + 1)
                input_state = batch.x.view(batch_size, self.num_species, 6)
            else:
                # Single graph
                target_next_state = batch.y.unsqueeze(0) if batch.y.dim() == 1 else batch.y
                input_state = batch.x.unsqueeze(0) if batch.x.dim() == 1 else batch.x


            for i in range(self.num_species):   
                print(f"Species {i}: Input state: {input_state[0][i][0]} - {target_next_state[0][i]} | {pred_next_state[0][i]}")
            print("--------------------------------")
            
            # Track statistics
            pred_stats.append({
                'mean': pred_next_state.mean().item(),
                'std': pred_next_state.std().item(),
                'min': pred_next_state.min().item(),
                'max': pred_next_state.max().item()
            })
            target_stats.append({
                'mean': target_next_state.mean().item(),
                'std': target_next_state.std().item(),
                'min': target_next_state.min().item(),
                'max': target_next_state.max().item()
            })
            
            # Main prediction loss
            mse_loss = F.mse_loss(pred_next_state, target_next_state)
            
            # Physics-based constraints
            physics_losses = self._compute_physics_constraints(
                batch.x, pred_next_state, target_next_state, batch.dt, 
                getattr(batch, 'batch', None)
            )
            
            # Combined loss
            total_loss = mse_loss
            for constraint, weight in self.constraint_weights.items():
                if constraint in physics_losses:
                    total_loss += weight * physics_losses[constraint]
            
            # Backward pass
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # Accumulate losses
            losses['total'] += total_loss.item()
            losses['mse'] += mse_loss.item()
            for key, value in physics_losses.items():
                if key in losses:
                    losses[key] += value.item()
            
            # Update progress bar
            pbar.set_postfix({
                'MSE': f'{mse_loss.item():.6f}',
                'Pred': f'{pred_next_state.mean().item():.4f}±{pred_next_state.std().item():.4f}',
                'Targ': f'{target_next_state.mean().item():.4f}±{target_next_state.std().item():.4f}'
            })
        
        # Average losses
        num_batches = len(train_loader)
        for key in losses:
            losses[key] /= num_batches
        
        # Add statistics
        pred_means = [s['mean'] for s in pred_stats]
        pred_stds = [s['std'] for s in pred_stats]
        target_means = [s['mean'] for s in target_stats]
        target_stds = [s['std'] for s in target_stats]
        
        losses.update({
            'pred_mean': np.mean(pred_means),
            'pred_std': np.mean(pred_stds),
            'target_mean': np.mean(target_means),
            'target_std': np.mean(target_stds)
        })
        
        return losses
    
    def _compute_physics_constraints(self, current_state, pred_next_state, 
                                   target_next_state, dt, batch_tensor=None) -> Dict[str, torch.Tensor]:
        """Compute physics constraints with proper batch handling"""
        constraints = {}
        
        if batch_tensor is not None:
            # Batched data
            batch_size = pred_next_state.shape[0]
            
            # Get current state in dense format - group by batch
            current_dense, _ = to_dense_batch(current_state, batch_tensor)  # [batch_size, num_species, 6]
            
            # Extract species concentrations (first feature) and temperature (3rd feature)
            current_species = current_dense[:, :self.num_species, 0]  # [batch_size, num_species]
            current_temp = current_dense[:, 0, 2]  # [batch_size] - temperature from first node
            
            # Split predicted state
            pred_species = pred_next_state[:, :-1]  # [batch_size, num_species]
            pred_temp = pred_next_state[:, -1]      # [batch_size]

            
            # Handle dt - it should be a scalar per batch item
            if dt.dim() == 0:
                dt_expanded = dt.expand(batch_size)
            elif dt.dim() == 1 and dt.shape[0] == batch_size:
                dt_expanded = dt
            else:
                # dt might be batched differently, take first value for each batch
                unique_batch_ids = torch.unique(batch_tensor)
                dt_expanded = torch.stack([dt[batch_tensor == bid][0] for bid in unique_batch_ids])
            
        else:
            # Single graph - reshape for consistency
            batch_size = 1
            current_species = current_state[:self.num_species, 0].unsqueeze(0)  # [1, num_species]
            current_temp = current_state[0, 2].unsqueeze(0)  # [1]
            
            if pred_next_state.dim() == 1:
                pred_species = pred_next_state[:-1].unsqueeze(0)  # [1, num_species]
                pred_temp = pred_next_state[-1].unsqueeze(0)      # [1]
            else:
                pred_species = pred_next_state[:, :-1]  # [batch_size, num_species]
                pred_temp = pred_next_state[:, -1]      # [batch_size]
            
            dt_expanded = dt if dt.dim() > 0 else dt.unsqueeze(0)
        
        # 1. Mass conservation (species only)
        current_mass_sum = torch.sum(current_species, dim=1)
        pred_mass_sum = torch.sum(pred_species, dim=1)
        constraints['conservation'] = F.mse_loss(pred_mass_sum, current_mass_sum)
        
        # 2. Positivity constraint (species only)
        constraints['positivity'] = torch.mean(F.relu(-pred_species))
        
        # 3. Temperature bounds (reasonable range)
        temp_lower_bound = 300.0 / 2000.0   # 300K normalized
        temp_upper_bound = 3000.0 / 2000.0  # 3000K normalized
        constraints['temp_bounds'] = (
            torch.mean(F.relu(temp_lower_bound - pred_temp)) +
            torch.mean(F.relu(pred_temp - temp_upper_bound))
        )
        
        # 4. Temperature stability
        temp_rate = (pred_temp - current_temp) / (dt_expanded + 1e-8)
        constraints['temp_stability'] = torch.mean(F.relu(torch.abs(temp_rate) - 1e4))
        
        return constraints
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate with detailed analysis"""
        self.model.eval()
        
        losses = {
            'total': 0.0,
            'mse': 0.0,
            'mae': 0.0
        }
        
        pred_stats = []
        target_stats = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                batch = batch.to(self.device)
                
                pred_next_state = self.model(batch)
                
                # Handle target reshaping
                if hasattr(batch, 'batch') and batch.batch is not None:
                    batch_size = batch.batch.max().item() + 1
                    target_next_state = batch.y.view(batch_size, self.num_species + 1)
                else:
                    target_next_state = batch.y.unsqueeze(0) if batch.y.dim() == 1 else batch.y
                
                # Statistics
                pred_stats.append({
                    'mean': pred_next_state.mean().item(),
                    'std': pred_next_state.std().item()
                })
                target_stats.append({
                    'mean': target_next_state.mean().item(),
                    'std': target_next_state.std().item()
                })
                
                mse = F.mse_loss(pred_next_state, target_next_state)
                mae = F.l1_loss(pred_next_state, target_next_state)
                
                losses['mse'] += mse.item()
                losses['mae'] += mae.item()
        
        # Average
        num_batches = len(val_loader)
        for key in losses:
            losses[key] /= num_batches
        
        losses.update({
            'pred_mean': np.mean([s['mean'] for s in pred_stats]),
            'pred_std': np.mean([s['std'] for s in pred_stats]),
            'target_mean': np.mean([s['mean'] for s in target_stats]),
            'target_std': np.mean([s['std'] for s in target_stats])
        })
        
        return losses
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int = 100) -> Dict:
        """Main training loop with analysis"""
        
        history = {
            'train_losses': [],
            'val_losses': [],
            'detailed_train_losses': [],
            'detailed_val_losses': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience_limit = 20
        
        for epoch in range(num_epochs):
            start_time = time.time()
            
            # Training
            train_losses = self.train_epoch(train_loader)
            val_losses = self.validate(val_loader)
            
            # Record history
            history['train_losses'].append(train_losses['total'])
            history['val_losses'].append(val_losses['mse'])
            history['detailed_train_losses'].append(train_losses)
            history['detailed_val_losses'].append(val_losses)
            
            # Learning rate scheduling
            self.scheduler.step(val_losses['mse'])
            
            # Early stopping
            if val_losses['mse'] < best_val_loss:
                print(f"New best validation loss: {val_losses['mse']}")
                best_val_loss = val_losses['mse']
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_reaction_weighted_model.pth', 
                          _use_new_zipfile_serialization=False)
            else:
                patience_counter += 1
            
            # Detailed logging
            epoch_time = time.time() - start_time
            logger.info(f"Epoch {epoch:3d} | "
                       f"Train MSE: {train_losses['mse']:.6f} | "
                       f"Val MSE: {val_losses['mse']:.6f} | "
                       f"Val MAE: {val_losses['mae']:.6f} | "
                       f"Pred: {val_losses['pred_mean']:.4f}±{val_losses['pred_std']:.4f} | "
                       f"Targ: {val_losses['target_mean']:.4f}±{val_losses['target_std']:.4f} | "
                       f"Time: {epoch_time:.2f}s")
            
            if patience_counter >= patience_limit:
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # Load best model
        self.model.load_state_dict(torch.load('best_reaction_weighted_model.pth', 
                                             weights_only=True))
        
        return {
            'history': history,
            'best_val_loss': best_val_loss,
            'epochs_trained': epoch + 1
        }