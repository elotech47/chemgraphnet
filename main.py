import logging
import torch
from data_generator import HydrogenDataGenerator
from graph_builder import ReactionWeightedGraph
from model import ReactionWeightedChemGNN
from trainer import ChemGraphTrainer
from torch_geometric.loader import DataLoader as GeomDataLoader
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Main execution with data analysis and caching"""
    logger.info("Starting Reaction-Weighted Chemical GNN Experiment")
    
    config = {
        'num_samples': 150,
        'batch_size': 16,
        'hidden_dim': 128,
        'num_layers': 4,
        'num_epochs': 100,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    logger.info(f"Configuration: {config}")
    
    # Generate data with caching
    logger.info("Step 1: Generating/Loading training data...")
    data_generator = HydrogenDataGenerator()
    trajectories = data_generator.generate_training_data(
        num_samples=config['num_samples'], 
        force_regenerate=False
    )
    
    # Analyze data statistics
    logger.info("Analyzing data statistics...")
    data_stats = data_generator.analyze_data_statistics(trajectories)
    
    # Print key statistics
    logger.info("Data Statistics:")
    for species in ['H2', 'O2', 'H2O', 'Temperature']:
        if species in data_stats:
            stats = data_stats[species]
            if species == 'Temperature':
                logger.info(f"{species}: mean={stats['current_mean']:.4f}, "
                           f"range=[{stats['current_min']:.4f}, {stats['current_max']:.4f}]")
            else:
                logger.info(f"{species}: current=[{stats['current_min']:.4f}, {stats['current_max']:.4f}], "
                           f"next=[{stats['next_min']:.4f}, {stats['next_max']:.4f}]")
    
    # Build graph
    logger.info("Step 2: Building reaction-weighted graph...")
    graph_builder = ReactionWeightedGraph('gri30.yaml', data_generator.species_names)
    
    # Convert to graph format
    logger.info("Step 3: Converting to graph format...")
    graph_data = []
    
    for trajectory in trajectories:
        states = trajectory['states']
        dt_values = trajectory['dt']
        
        for i in range(len(states) - 1):
            current_state = torch.tensor(states[i], dtype=torch.float32)
            next_state = torch.tensor(states[i + 1], dtype=torch.float32)  # Include temperature
            # print(f"Current state: {current_state}")
            # print(f"Next state: {next_state}")
            dt = float(dt_values[i])
            
            data = graph_builder.create_graph_data(current_state, next_state, dt)
            graph_data.append(data)
    
    # Split data
    split_idx = int(len(graph_data) * 0.8)
    train_data = graph_data[:split_idx]
    val_data = graph_data[split_idx:]
    
    train_loader = GeomDataLoader(train_data, batch_size=config['batch_size'], shuffle=True)
    val_loader = GeomDataLoader(val_data, batch_size=config['batch_size'], shuffle=False)
    
    logger.info(f"Created {len(train_data)} train, {len(val_data)} val samples")
    
    # Initialize model
    model = ReactionWeightedChemGNN(
        num_species=data_generator.num_species,
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers']
    )
    
    trainer = ChemGraphTrainer(model, data_generator.num_species, device=config['device'])
    
    # Training
    logger.info("Step 4: Training model...")
    results = trainer.train(train_loader, val_loader, config['num_epochs'])
    
    # Save detailed results
    with open('training_results.json', 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if key == 'history':
                serializable_results[key] = value
            else:
                serializable_results[key] = float(value) if isinstance(value, (int, float)) else value
        json.dump(serializable_results, f, indent=2)
    
    # Summary
    logger.info("Training completed!")
    logger.info(f"Best validation loss: {results['best_val_loss']:.6f}")
    logger.info(f"Epochs trained: {results['epochs_trained']}")
    
    return model, trainer, results, data_stats

if __name__ == "__main__":
    main()