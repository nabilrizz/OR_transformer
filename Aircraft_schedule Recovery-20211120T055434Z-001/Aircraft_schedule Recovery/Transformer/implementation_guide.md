# Implementation Guide: Transformer-Based Dual Variable Prediction for Aircraft Schedule Recovery

## Quick Start Guide

### 1. Environment Setup

```bash
# Create conda environment
conda create -n transformer-cg python=3.9
conda activate transformer-cg

# Install core dependencies
pip install torch==1.12.0 torchvision==0.13.0 --index-url https://download.pytorch.org/whl/cu116
pip install numpy==1.23.0 pandas==1.4.3 scipy==1.9.1
pip install scikit-learn==1.1.2 matplotlib==3.5.3 seaborn==0.11.2

# Install optimization tools
# Note: CPLEX requires academic or commercial license
# Download from: https://www.ibm.com/products/ilog-cplex-optimization-studio
pip install docplex==2.23.222

# Optional: for visualization
pip install tensorboard==2.10.0
pip install plotly==5.10.0
```

### 2. Data Preparation

**Step 1: Collect Historical CG Trajectories**

```python
# File: collect_training_data.py

import numpy as np
import pandas as pd
from column_generation import ColumnGeneration
import pickle

def collect_cg_data(instance, save_path):
    """
    Run CG on instance and log all iterations
    """
    cg_solver = ColumnGeneration(instance)
    trajectory = []
    
    iteration = 0
    while not cg_solver.converged():
        # Solve RMP
        rmp_solution = cg_solver.solve_rmp()
        
        # Extract dual variables
        duals = {
            'iteration': iteration,
            'pi': rmp_solution.get_duals('flight_coverage'),
            'lambda': rmp_solution.get_duals('aircraft_assignment'),
            'mu': rmp_solution.get_duals('airport_balance'),
            'objective': rmp_solution.objective_value,
            'columns': len(cg_solver.current_columns)
        }
        
        # Extract instance features
        features = extract_instance_features(instance, cg_solver.current_columns)
        
        trajectory.append({
            'features': features,
            'duals': duals
        })
        
        # Pricing
        new_columns = cg_solver.pricing()
        cg_solver.add_columns(new_columns)
        iteration += 1
    
    # Save trajectory
    with open(save_path, 'wb') as f:
        pickle.dump(trajectory, f)
    
    return trajectory

def extract_instance_features(instance, current_columns):
    """
    Extract features for transformer input
    """
    features = {
        'flights': [],
        'aircraft': [],
        'airports': []
    }
    
    # Flight features
    for flight in instance.flights:
        features['flights'].append({
            'id': flight.id,
            'departure_time': flight.scheduled_departure,
            'arrival_time': flight.scheduled_arrival,
            'origin': flight.origin,
            'destination': flight.destination,
            'distance': flight.distance,
            'required_aircraft_type': flight.aircraft_type,
            'disrupted': flight.is_disrupted,
            'cancellation_penalty': flight.cancellation_penalty,
            'covered': is_flight_covered(flight, current_columns)
        })
    
    # Aircraft features
    for aircraft in instance.aircraft:
        features['aircraft'].append({
            'id': aircraft.id,
            'type': aircraft.aircraft_type,
            'location': aircraft.current_airport,
            'available_time': aircraft.available_from,
            'maintenance_due': aircraft.maintenance_required,
            'maintenance_time': aircraft.next_maintenance_hours,
            'capacity': aircraft.passenger_capacity,
            'assigned': is_aircraft_assigned(aircraft, current_columns)
        })
    
    # Airport features
    for airport in instance.airports:
        features['airports'].append({
            'id': airport.id,
            'capacity': airport.capacity,
            'notam_status': airport.has_notam,
            'closure_start': airport.closure_start if airport.has_notam else None,
            'closure_end': airport.closure_end if airport.has_notam else None,
            'aircraft_count': count_aircraft_at(airport, current_columns),
            'flow_imbalance': calculate_flow_imbalance(airport, current_columns)
        })
    
    return features

# Run data collection
if __name__ == '__main__':
    # Load instances
    instances = load_training_instances('data/instances/')
    
    for i, instance in enumerate(instances):
        print(f"Processing instance {i+1}/{len(instances)}")
        trajectory = collect_cg_data(instance, f'data/trajectories/instance_{i}.pkl')
        print(f"  Collected {len(trajectory)} iterations")
```

**Step 2: Create PyTorch Dataset**

```python
# File: dataset.py

import torch
from torch.utils.data import Dataset
import pickle
import numpy as np

class CGTrajectoryDataset(Dataset):
    def __init__(self, trajectory_files, max_flights=200, max_aircraft=30, max_airports=25):
        self.data = []
        self.max_flights = max_flights
        self.max_aircraft = max_aircraft
        self.max_airports = max_airports
        
        # Load all trajectories
        for file_path in trajectory_files:
            with open(file_path, 'rb') as f:
                trajectory = pickle.load(f)
                self.data.extend(trajectory)
        
        # Compute normalization statistics
        self.compute_statistics()
    
    def compute_statistics(self):
        """Compute mean/std for normalization"""
        all_pi = []
        all_lambda = []
        all_mu = []
        
        for sample in self.data:
            all_pi.extend(sample['duals']['pi'])
            all_lambda.extend(sample['duals']['lambda'])
            all_mu.extend(sample['duals']['mu'])
        
        self.pi_mean = np.mean(all_pi)
        self.pi_std = np.std(all_pi)
        self.lambda_mean = np.mean(all_lambda)
        self.lambda_std = np.std(all_lambda)
        self.mu_mean = np.mean(all_mu)
        self.mu_std = np.std(all_mu)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        features = sample['features']
        duals = sample['duals']
        
        # Convert features to tensors with padding
        flight_features = self.process_flights(features['flights'])
        aircraft_features = self.process_aircraft(features['aircraft'])
        airport_features = self.process_airports(features['airports'])
        
        # Convert duals to tensors with normalization
        pi_tensor = torch.tensor(duals['pi'], dtype=torch.float32)
        pi_tensor = (pi_tensor - self.pi_mean) / (self.pi_std + 1e-8)
        
        lambda_tensor = torch.tensor(duals['lambda'], dtype=torch.float32)
        lambda_tensor = (lambda_tensor - self.lambda_mean) / (self.lambda_std + 1e-8)
        
        mu_tensor = torch.tensor(duals['mu'], dtype=torch.float32)
        mu_tensor = (mu_tensor - self.mu_mean) / (self.mu_std + 1e-8)
        
        # Pad duals to max size
        pi_padded = torch.zeros(self.max_flights)
        pi_padded[:len(duals['pi'])] = pi_tensor
        
        lambda_padded = torch.zeros(self.max_aircraft)
        lambda_padded[:len(duals['lambda'])] = lambda_tensor
        
        mu_padded = torch.zeros(self.max_airports)
        mu_padded[:len(duals['mu'])] = mu_tensor
        
        return {
            'flight_features': flight_features,
            'aircraft_features': aircraft_features,
            'airport_features': airport_features,
            'pi': pi_padded,
            'lambda': lambda_padded,
            'mu': mu_padded,
            'num_flights': len(features['flights']),
            'num_aircraft': len(features['aircraft']),
            'num_airports': len(features['airports'])
        }
    
    def process_flights(self, flights):
        """Convert flight dict to tensor with padding"""
        num_flights = len(flights)
        feature_dim = 15  # Adjust based on actual features
        
        tensor = torch.zeros(self.max_flights, feature_dim)
        
        for i, flight in enumerate(flights):
            if i >= self.max_flights:
                break
            
            # Normalize features
            tensor[i, 0] = flight['departure_time'] / 1440.0  # Normalize to [0,1] (1440 min/day)
            tensor[i, 1] = flight['arrival_time'] / 1440.0
            tensor[i, 2] = flight['origin'] / 25.0  # Assuming max 25 airports
            tensor[i, 3] = flight['destination'] / 25.0
            tensor[i, 4] = flight['distance'] / 5000.0  # Normalize by max distance
            tensor[i, 5] = flight['required_aircraft_type'] / 3.0  # 3 aircraft types
            tensor[i, 6] = float(flight['disrupted'])
            tensor[i, 7] = flight['cancellation_penalty'] / 100000.0  # Normalize by max penalty
            tensor[i, 8] = float(flight['covered'])
            # Add more features as needed...
        
        return tensor
    
    def process_aircraft(self, aircraft):
        """Convert aircraft dict to tensor with padding"""
        num_aircraft = len(aircraft)
        feature_dim = 10
        
        tensor = torch.zeros(self.max_aircraft, feature_dim)
        
        for i, ac in enumerate(aircraft):
            if i >= self.max_aircraft:
                break
            
            tensor[i, 0] = ac['type'] / 3.0
            tensor[i, 1] = ac['location'] / 25.0
            tensor[i, 2] = ac['available_time'] / 1440.0
            tensor[i, 3] = float(ac['maintenance_due'])
            tensor[i, 4] = ac['maintenance_time'] / 200.0
            tensor[i, 5] = ac['capacity'] / 300.0
            tensor[i, 6] = float(ac['assigned'])
            # Add more features...
        
        return tensor
    
    def process_airports(self, airports):
        """Convert airport dict to tensor with padding"""
        num_airports = len(airports)
        feature_dim = 8
        
        tensor = torch.zeros(self.max_airports, feature_dim)
        
        for i, airport in enumerate(airports):
            if i >= self.max_airports:
                break
            
            tensor[i, 0] = i / 25.0  # Airport ID (normalized)
            tensor[i, 1] = airport['capacity'] / 100.0
            tensor[i, 2] = float(airport['notam_status'])
            if airport['closure_start'] is not None:
                tensor[i, 3] = airport['closure_start'] / 1440.0
                tensor[i, 4] = airport['closure_end'] / 1440.0
            tensor[i, 5] = airport['aircraft_count'] / 10.0
            tensor[i, 6] = airport['flow_imbalance'] / 5.0
            # Add more features...
        
        return tensor
```

### 3. Model Training

```python
# File: train_transformer.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import CGTrajectoryDataset
from model import DualPredictorTransformer
import os
from tqdm import tqdm

def train_model(train_files, val_files, config):
    # Create datasets
    train_dataset = CGTrajectoryDataset(train_files)
    val_dataset = CGTrajectoryDataset(val_files)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)
    
    # Initialize model
    model = DualPredictorTransformer(
        d_model=config['d_model'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        flight_feature_dim=15,
        aircraft_feature_dim=10,
        airport_feature_dim=8
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    
    # Loss function
    criterion = WeightedMSELoss(
        pi_weight=1.0 / (train_dataset.pi_std + 1e-8),
        lambda_weight=1.0 / (train_dataset.lambda_std + 1e-8),
        mu_weight=1.0 / (train_dataset.mu_std + 1e-8)
    )
    
    # Training loop
    best_val_loss = float('inf')
    patience = 20
    patience_counter = 0
    
    for epoch in range(config['epochs']):
        # Training
        model.train()
        train_loss = 0.0
        
        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["epochs"]}'):
            # Move to device
            flight_features = batch['flight_features'].to(device)
            aircraft_features = batch['aircraft_features'].to(device)
            airport_features = batch['airport_features'].to(device)
            pi_target = batch['pi'].to(device)
            lambda_target = batch['lambda'].to(device)
            mu_target = batch['mu'].to(device)
            
            # Forward pass
            optimizer.zero_grad()
            pi_pred, lambda_pred, mu_pred = model(flight_features, aircraft_features, airport_features)
            
            # Compute loss
            loss = criterion(pi_pred, pi_target, lambda_pred, lambda_target, mu_pred, mu_target)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                flight_features = batch['flight_features'].to(device)
                aircraft_features = batch['aircraft_features'].to(device)
                airport_features = batch['airport_features'].to(device)
                pi_target = batch['pi'].to(device)
                lambda_target = batch['lambda'].to(device)
                mu_target = batch['mu'].to(device)
                
                pi_pred, lambda_pred, mu_pred = model(flight_features, aircraft_features, airport_features)
                loss = criterion(pi_pred, pi_target, lambda_pred, lambda_target, mu_pred, mu_target)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f'Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}')
        
        # Learning rate scheduling
        scheduler.step()
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'config': config
            }, 'models/best_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break
    
    return model

class WeightedMSELoss(nn.Module):
    def __init__(self, pi_weight, lambda_weight, mu_weight):
        super().__init__()
        self.pi_weight = pi_weight
        self.lambda_weight = lambda_weight
        self.mu_weight = mu_weight
    
    def forward(self, pi_pred, pi_target, lambda_pred, lambda_target, mu_pred, mu_target):
        mse_pi = torch.mean((pi_pred - pi_target) ** 2)
        mse_lambda = torch.mean((lambda_pred - lambda_target) ** 2)
        mse_mu = torch.mean((mu_pred - mu_target) ** 2)
        
        total_loss = (self.pi_weight * mse_pi + 
                     self.lambda_weight * mse_lambda + 
                     self.mu_weight * mse_mu)
        
        return total_loss

if __name__ == '__main__':
    config = {
        'd_model': 256,
        'num_layers': 6,
        'num_heads': 8,
        'batch_size': 32,
        'lr': 1e-4,
        'weight_decay': 1e-5,
        'epochs': 150
    }
    
    # Get training and validation files
    import glob
    all_files = glob.glob('data/trajectories/*.pkl')
    split_idx = int(0.8 * len(all_files))
    train_files = all_files[:split_idx]
    val_files = all_files[split_idx:]
    
    model = train_model(train_files, val_files, config)
```

### 4. Integration with Column Generation

```python
# File: integrated_cg.py

import torch
from model import DualPredictorTransformer
from column_generation import ColumnGeneration
import time

class TransformerAcceleratedCG:
    def __init__(self, instance, model_path):
        self.instance = instance
        self.cg_solver = ColumnGeneration(instance)
        
        # Load transformer model
        checkpoint = torch.load(model_path)
        self.model = DualPredictorTransformer(**checkpoint['config'])
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
    
    def solve(self):
        """
        Solve aircraft recovery using transformer-accelerated CG
        """
        iteration = 0
        start_time = time.time()
        
        while not self.cg_solver.converged():
            # STEP 1: Predict dual variables using transformer
            prediction_start = time.time()
            features = self.extract_features()
            predicted_duals = self.predict_duals(features)
            prediction_time = time.time() - prediction_start
            
            # STEP 2: Warm-start RMP with predicted duals
            rmp_start = time.time()
            self.cg_solver.set_dual_warm_start(predicted_duals)
            rmp_solution = self.cg_solver.solve_rmp()
            rmp_time = time.time() - rmp_start
            
            # STEP 3: Pricing
            pricing_start = time.time()
            new_columns = self.cg_solver.pricing()
            pricing_time = time.time() - pricing_start
            
            # STEP 4: Add columns
            self.cg_solver.add_columns(new_columns)
            
            print(f"Iteration {iteration+1}: Obj={rmp_solution.objective_value:.2f}, "
                  f"Pred={prediction_time*1000:.1f}ms, RMP={rmp_time:.2f}s, "
                  f"Pricing={pricing_time:.2f}s, Columns={len(new_columns)}")
            
            iteration += 1
        
        total_time = time.time() - start_time
        final_solution = self.cg_solver.get_solution()
        
        print(f"\nConverged in {iteration} iterations, {total_time:.2f} seconds")
        print(f"Final cost: ${final_solution.total_cost:,.2f}")
        print(f"Flights canceled: {final_solution.num_canceled}")
        
        return final_solution
    
    def extract_features(self):
        """Extract current instance features for transformer"""
        current_columns = self.cg_solver.current_columns
        
        features = {
            'flights': self.extract_flight_features(),
            'aircraft': self.extract_aircraft_features(),
            'airports': self.extract_airport_features()
        }
        
        return features
    
    def predict_duals(self, features):
        """Run transformer to predict dual variables"""
        with torch.no_grad():
            # Convert features to tensors (same as training)
            flight_tensor = self.process_flight_features(features['flights'])
            aircraft_tensor = self.process_aircraft_features(features['aircraft'])
            airport_tensor = self.process_airport_features(features['airports'])
            
            # Move to device
            flight_tensor = flight_tensor.unsqueeze(0).to(self.device)
            aircraft_tensor = aircraft_tensor.unsqueeze(0).to(self.device)
            airport_tensor = airport_tensor.unsqueeze(0).to(self.device)
            
            # Predict
            pi_pred, lambda_pred, mu_pred = self.model(flight_tensor, aircraft_tensor, airport_tensor)
            
            # Convert back to numpy and denormalize
            pi = pi_pred.cpu().numpy()[0]
            lambda_vals = lambda_pred.cpu().numpy()[0]
            mu = mu_pred.cpu().numpy()[0]
            
            # Denormalize using statistics from training
            pi = pi * self.model.pi_std + self.model.pi_mean
            lambda_vals = lambda_vals * self.model.lambda_std + self.model.lambda_mean
            mu = mu * self.model.mu_std + self.model.mu_mean
            
        return {
            'pi': pi[:len(features['flights'])],
            'lambda': lambda_vals[:len(features['aircraft'])],
            'mu': mu[:len(features['airports'])]
        }

# Usage example
if __name__ == '__main__':
    from instance_loader import load_instance
    
    # Load test instance
    instance = load_instance('data/instances/test_instance_001.pkl')
    
    # Create solver
    solver = TransformerAcceleratedCG(instance, 'models/best_model.pth')
    
    # Solve
    solution = solver.solve()
    
    # Export solution
    solution.export('solutions/test_001_solution.json')
```

### 5. Evaluation and Benchmarking

```python
# File: benchmark.py

import pandas as pd
import numpy as np
from tqdm import tqdm
import time

def run_benchmark(test_instances, methods):
    """
    Comprehensive benchmark of all methods
    """
    results = []
    
    for instance_name, instance in tqdm(test_instances.items()):
        for method_name, method_solver in methods.items():
            # Run 5 replications
            for rep in range(5):
                start_time = time.time()
                solution = method_solver.solve(instance)
                runtime = time.time() - start_time
                
                results.append({
                    'instance': instance_name,
                    'method': method_name,
                    'replication': rep,
                    'cg_iterations': solution.num_iterations,
                    'total_runtime': runtime,
                    'total_cost': solution.total_cost,
                    'flights_canceled': solution.num_canceled,
                    'avg_delay': solution.avg_delay,
                    'objective_value': solution.objective_value
                })
    
    df = pd.DataFrame(results)
    return df

def statistical_analysis(results_df):
    """
    Perform statistical tests
    """
    from scipy import stats
    
    # Group by instance and method
    grouped = results_df.groupby(['instance', 'method'])
    
    # Compute means and std
    summary = grouped.agg({
        'cg_iterations': ['mean', 'std'],
        'total_runtime': ['mean', 'std'],
        'total_cost': ['mean', 'std']
    }).round(2)
    
    # Paired t-tests
    baseline = results_df[results_df['method'] == 'TradCG']
    transformer = results_df[results_df['method'] == 'Transformer']
    
    # Align by instance and replication
    merged = baseline.merge(transformer, on=['instance', 'replication'], suffixes=('_base', '_trans'))
    
    # Runtime comparison
    t_stat, p_value = stats.ttest_rel(merged['total_runtime_base'], merged['total_runtime_trans'])
    print(f"Runtime t-test: t={t_stat:.3f}, p={p_value:.4f}")
    
    # Cost comparison
    t_stat, p_value = stats.ttest_rel(merged['total_cost_base'], merged['total_cost_trans'])
    print(f"Cost t-test: t={t_stat:.3f}, p={p_value:.4f}")
    
    return summary

# Run benchmark
if __name__ == '__main__':
    from instance_loader import load_test_instances
    from integrated_cg import TransformerAcceleratedCG
    from baselines import TraditionalCG, PreviousWarmStart, DualStabilization
    
    test_instances = load_test_instances('data/test/')
    
    methods = {
        'TradCG': TraditionalCG(),
        'PrevWS': PreviousWarmStart(),
        'DualStab': DualStabilization(),
        'Transformer': TransformerAcceleratedCG(model_path='models/best_model.pth')
    }
    
    results_df = run_benchmark(test_instances, methods)
    results_df.to_csv('results/benchmark_results.csv', index=False)
    
    summary = statistical_analysis(results_df)
    summary.to_csv('results/statistical_summary.csv')
    print(summary)
```

### 6. Troubleshooting Common Issues

**Issue 1: CUDA Out of Memory**
```python
# Solution: Reduce batch size or model size
config['batch_size'] = 16  # Instead of 32
config['d_model'] = 128     # Instead of 256
```

**Issue 2: Slow Convergence**
```python
# Solution: Adjust learning rate or add gradient clipping
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)  # Lower LR
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)  # Stricter clipping
```

**Issue 3: Poor Generalization**
```python
# Solution: Add more regularization
config['weight_decay'] = 5e-5  # Stronger L2
config['dropout'] = 0.2        # Higher dropout
```

**Issue 4: CPLEX Integration Issues**
```python
# Make sure CPLEX is properly installed
from docplex.mp.model import Model

# Test CPLEX
model = Model()
x = model.continuous_var(name='x')
model.maximize(x)
model.add_constraint(x <= 10)
solution = model.solve()
print(f"CPLEX working: x = {solution.get_value(x)}")
```

## Advanced Topics

### Attention Visualization

```python
# File: visualize_attention.py

import matplotlib.pyplot as plt
import seaborn as sns
import torch

def visualize_attention_weights(model, instance):
    """
    Extract and visualize attention patterns
    """
    model.eval()
    
    with torch.no_grad():
        features = extract_features(instance)
        flight_tensor = process_features(features['flights']).unsqueeze(0)
        
        # Forward pass with attention extraction
        _, attention_weights = model(flight_tensor, return_attention=True)
        
        # Plot attention heatmap for each layer
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        for layer_idx in range(6):
            ax = axes[layer_idx // 3, layer_idx % 3]
            
            # Average across heads
            attn = attention_weights[layer_idx].mean(dim=0).cpu().numpy()
            
            sns.heatmap(attn, ax=ax, cmap='viridis', cbar=True)
            ax.set_title(f'Layer {layer_idx + 1}')
            ax.set_xlabel('Flight Index')
            ax.set_ylabel('Flight Index')
        
        plt.tight_layout()
        plt.savefig('attention_heatmap.png', dpi=300)
        plt.close()
```

### Model Ensemble

```python
# File: ensemble.py

class EnsembleDualPredictor:
    def __init__(self, model_paths):
        self.models = []
        for path in model_paths:
            model = load_model(path)
            model.eval()
            self.models.append(model)
    
    def predict(self, features):
        """
        Ensemble prediction with confidence estimation
        """
        predictions = []
        
        for model in self.models:
            pi, lambda_val, mu = model(features)
            predictions.append({
                'pi': pi.cpu().numpy(),
                'lambda': lambda_val.cpu().numpy(),
                'mu': mu.cpu().numpy()
            })
        
        # Average predictions
        ensemble_pred = {
            'pi': np.mean([p['pi'] for p in predictions], axis=0),
            'lambda': np.mean([p['lambda'] for p in predictions], axis=0),
            'mu': np.mean([p['mu'] for p in predictions], axis=0)
        }
        
        # Compute confidence (inverse of std)
        confidence = {
            'pi': 1.0 / (np.std([p['pi'] for p in predictions], axis=0) + 1e-6),
            'lambda': 1.0 / (np.std([p['lambda'] for p in predictions], axis=0) + 1e-6),
            'mu': 1.0 / (np.std([p['mu'] for p in predictions], axis=0) + 1e-6)
        }
        
        return ensemble_pred, confidence
```

## Performance Optimization Tips

1. **Use Mixed Precision Training**
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in train_loader:
    optimizer.zero_grad()
    
    with autocast():
        pi_pred, lambda_pred, mu_pred = model(...)
        loss = criterion(...)
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

2. **Compile Model with TorchScript**
```python
model.eval()
example_input = (torch.randn(1, 200, 15), torch.randn(1, 30, 10), torch.randn(1, 25, 8))
traced_model = torch.jit.trace(model, example_input)
traced_model.save('model_optimized.pt')
```

3. **Batch Prediction in CG**
```python
# Predict duals for multiple CG iterations in parallel
def batch_predict(model, iterations_data):
    features = [extract_features(iter_data) for iter_data in iterations_data]
    # Process in batch
    predictions = model(batch_features)
    return predictions
```

## Deployment Checklist

- [ ] Model trained and validated
- [ ] Checkpoint saved with all hyperparameters
- [ ] Integration tested with CPLEX
- [ ] Benchmark results documented
- [ ] Attention visualizations generated
- [ ] Code documented and commented
- [ ] Unit tests written
- [ ] Performance profiling completed
- [ ] Error handling implemented
- [ ] Logging configured
- [ ] Docker container created (optional)
- [ ] API endpoint deployed (optional)

## Contact and Support

For questions or issues, please contact:
- Technical: [Your email]
- Research collaboration: [Supervisor email]

Good luck with your implementation!
