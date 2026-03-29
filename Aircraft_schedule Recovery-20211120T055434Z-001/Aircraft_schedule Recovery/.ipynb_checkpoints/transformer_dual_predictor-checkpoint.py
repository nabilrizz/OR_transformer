"""
Transformer-Based Dual Variable Prediction for Column Generation
Implementation for Aircraft Schedule Recovery Problem

This module implements a Transformer model to predict dual variables,
enabling warm-starting of column generation iterations.

Author: Enhanced ASRP Research
Date: February 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer
    Adds position information to embeddings
    """
    def __init__(self, d_model, max_len=1000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Add batch dimension
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: Tensor of shape [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class EntityEmbedding(nn.Module):
    """
    Embeddings for different entity types (flights, aircraft, airports)
    """
    def __init__(self, entity_type, input_dim, d_model):
        super().__init__()
        self.entity_type = entity_type
        
        # Entity-specific embedding layers
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Entity type embedding
        self.type_embedding = nn.Embedding(3, d_model)  # 3 types: flight, aircraft, airport
    
    def forward(self, features, type_id):
        """
        Args:
            features: Entity features [batch_size, num_entities, input_dim]
            type_id: Entity type (0: flight, 1: aircraft, 2: airport)
        
        Returns:
            Entity embeddings [batch_size, num_entities, d_model]
        """
        # Feature embedding
        emb = self.embedding(features)
        
        # Add type embedding
        type_emb = self.type_embedding(torch.tensor([type_id], device=features.device))
        emb = emb + type_emb.unsqueeze(0).unsqueeze(0)
        
        return emb


class DualPredictorTransformer(nn.Module):
    """
    Transformer model to predict dual variables from problem state
    
    Architecture:
        1. Separate embeddings for flights, aircraft, airports
        2. Concatenate into single sequence
        3. Multi-layer transformer encoder
        4. Separate prediction heads for different dual types
    """
    def __init__(self, 
                 flight_features=10,
                 aircraft_features=8, 
                 airport_features=5,
                 d_model=256,
                 nhead=8,
                 num_layers=6,
                 dim_feedforward=1024,
                 dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        
        # Entity embeddings
        self.flight_embedding = EntityEmbedding('flight', flight_features, d_model)
        self.aircraft_embedding = EntityEmbedding('aircraft', aircraft_features, d_model)
        self.airport_embedding = EntityEmbedding('airport', airport_features, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-LN architecture for better stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Cross-attention layers for entity interactions
        self.flight_aircraft_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.flight_airport_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        
        # Output heads for different dual variables
        # Dual1: Flight coverage constraints (4.1b)
        self.flight_dual_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Dual2: Aircraft assignment constraints (4.1a)
        self.aircraft_dual_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Dual3: Airport balance constraints (4.1c)
        self.airport_dual_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
    def forward(self, flight_features, aircraft_features, airport_features,
                return_attention=False):
        """
        Predict dual variables from current problem state
        
        Args:
            flight_features: [batch_size, num_flights, flight_features]
            aircraft_features: [batch_size, num_aircraft, aircraft_features]
            airport_features: [batch_size, num_airports, airport_features]
            return_attention: If True, return attention weights
        
        Returns:
            dual1: Flight duals [batch_size, num_flights]
            dual2: Aircraft duals [batch_size, num_aircraft]
            dual3: Airport duals [batch_size, num_airports]
            attention_weights (optional): Dict of attention weights
        """
        batch_size = flight_features.shape[0]
        n_flights = flight_features.shape[1]
        n_aircraft = aircraft_features.shape[1]
        n_airports = airport_features.shape[1]
        
        # Embed different entity types
        flight_emb = self.flight_embedding(flight_features, type_id=0)
        aircraft_emb = self.aircraft_embedding(aircraft_features, type_id=1)
        airport_emb = self.airport_embedding(airport_features, type_id=2)
        
        # Concatenate into single sequence
        # [flights | aircraft | airports]
        seq = torch.cat([flight_emb, aircraft_emb, airport_emb], dim=1)
        
        # Add positional encoding
        seq = self.pos_encoder(seq)
        
        # Transform
        encoded = self.transformer(seq)
        
        # Extract entity-specific encodings
        flight_enc = encoded[:, :n_flights, :]
        aircraft_enc = encoded[:, n_flights:n_flights+n_aircraft, :]
        airport_enc = encoded[:, n_flights+n_aircraft:, :]
        
        # Cross-attention for richer representations
        # Flight-Aircraft interaction
        fa_attn, fa_weights = self.flight_aircraft_attn(
            flight_enc, aircraft_enc, aircraft_enc,
            need_weights=return_attention
        )
        flight_enc = flight_enc + fa_attn
        
        # Flight-Airport interaction
        fp_attn, fp_weights = self.flight_airport_attn(
            flight_enc, airport_enc, airport_enc,
            need_weights=return_attention
        )
        flight_enc = flight_enc + fp_attn
        
        # Predict duals
        dual1 = self.flight_dual_head(flight_enc).squeeze(-1)
        dual2 = self.aircraft_dual_head(aircraft_enc).squeeze(-1)
        dual3 = self.airport_dual_head(airport_enc).squeeze(-1)
        
        if return_attention:
            return dual1, dual2, dual3, {
                'flight_aircraft': fa_weights,
                'flight_airport': fp_weights
            }
        
        return dual1, dual2, dual3


class ColumnGenerationDataset(Dataset):
    """
    Dataset of column generation iterations
    
    Each sample contains:
        - Problem state features (flights, aircraft, airports)
        - True dual variables from that iteration
        - Iteration metadata
    """
    def __init__(self, trajectories):
        """
        Args:
            trajectories: List of dicts containing:
                - flight_features: [num_flights, flight_features]
                - aircraft_features: [num_aircraft, aircraft_features]
                - airport_features: [num_airports, airport_features]
                - dual1, dual2, dual3: True dual variables
                - iteration: CG iteration number
                - instance_id: Problem instance ID
        """
        self.trajectories = trajectories
    
    def __len__(self):
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        
        return {
            'flight_features': torch.tensor(traj['flight_features'], dtype=torch.float32),
            'aircraft_features': torch.tensor(traj['aircraft_features'], dtype=torch.float32),
            'airport_features': torch.tensor(traj['airport_features'], dtype=torch.float32),
            'dual1': torch.tensor(traj['dual1'], dtype=torch.float32),
            'dual2': torch.tensor(traj['dual2'], dtype=torch.float32),
            'dual3': torch.tensor(traj['dual3'], dtype=torch.float32),
            'iteration': traj['iteration'],
            'instance_id': traj['instance_id']
        }


def collate_fn(batch):
    """
    Custom collate function to handle variable-length sequences
    """
    # Find max lengths
    max_flights = max(item['flight_features'].shape[0] for item in batch)
    max_aircraft = max(item['aircraft_features'].shape[0] for item in batch)
    max_airports = max(item['airport_features'].shape[0] for item in batch)
    
    # Pad sequences
    flight_features_padded = []
    aircraft_features_padded = []
    airport_features_padded = []
    dual1_padded = []
    dual2_padded = []
    dual3_padded = []
    
    for item in batch:
        # Pad flights
        n_flights = item['flight_features'].shape[0]
        pad_flights = max_flights - n_flights
        flight_features_padded.append(
            F.pad(item['flight_features'], (0, 0, 0, pad_flights))
        )
        dual1_padded.append(
            F.pad(item['dual1'], (0, pad_flights))
        )
        
        # Pad aircraft
        n_aircraft = item['aircraft_features'].shape[0]
        pad_aircraft = max_aircraft - n_aircraft
        aircraft_features_padded.append(
            F.pad(item['aircraft_features'], (0, 0, 0, pad_aircraft))
        )
        dual2_padded.append(
            F.pad(item['dual2'], (0, pad_aircraft))
        )
        
        # Pad airports
        n_airports = item['airport_features'].shape[0]
        pad_airports = max_airports - n_airports
        airport_features_padded.append(
            F.pad(item['airport_features'], (0, 0, 0, pad_airports))
        )
        dual3_padded.append(
            F.pad(item['dual3'], (0, pad_airports))
        )
    
    return {
        'flight_features': torch.stack(flight_features_padded),
        'aircraft_features': torch.stack(aircraft_features_padded),
        'airport_features': torch.stack(airport_features_padded),
        'dual1': torch.stack(dual1_padded),
        'dual2': torch.stack(dual2_padded),
        'dual3': torch.stack(dual3_padded)
    }


def weighted_mse_loss(pred, target, weights=None):
    """
    MSE loss with importance weighting
    
    Larger dual values are more important to predict accurately
    """
    if weights is None:
        weights = torch.abs(target) + 1e-3
    
    weights = weights / weights.sum()  # Normalize
    
    loss = weights * (pred - target) ** 2
    return loss.mean()


def train_dual_predictor(training_trajectories, validation_trajectories,
                         num_epochs=100, batch_size=32, lr=1e-4,
                         save_path='dual_predictor.pt'):
    """
    Train transformer to predict dual variables
    
    Args:
        training_trajectories: List of CG trajectory dicts
        validation_trajectories: Validation trajectories
        num_epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        save_path: Path to save best model
    
    Returns:
        Trained model
    """
    # Create datasets
    train_dataset = ColumnGenerationDataset(training_trajectories)
    val_dataset = ColumnGenerationDataset(validation_trajectories)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    # Initialize model
    model = DualPredictorTransformer()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_loss1, train_loss2, train_loss3 = 0.0, 0.0, 0.0
        
        for batch in train_loader:
            # Move to device
            flight_feat = batch['flight_features'].to(device)
            aircraft_feat = batch['aircraft_features'].to(device)
            airport_feat = batch['airport_features'].to(device)
            true_dual1 = batch['dual1'].to(device)
            true_dual2 = batch['dual2'].to(device)
            true_dual3 = batch['dual3'].to(device)
            
            # Forward
            pred_dual1, pred_dual2, pred_dual3 = model(
                flight_feat, aircraft_feat, airport_feat
            )
            
            # Weighted loss (larger duals are more important)
            loss1 = weighted_mse_loss(pred_dual1, true_dual1, torch.abs(true_dual1))
            loss2 = weighted_mse_loss(pred_dual2, true_dual2, torch.abs(true_dual2))
            loss3 = weighted_mse_loss(pred_dual3, true_dual3, torch.abs(true_dual3))
            
            loss = loss1 + loss2 + loss3
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Accumulate
            train_loss += loss.item()
            train_loss1 += loss1.item()
            train_loss2 += loss2.item()
            train_loss3 += loss3.item()
        
        # Average training loss
        train_loss /= len(train_loader)
        train_loss1 /= len(train_loader)
        train_loss2 /= len(train_loader)
        train_loss3 /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_loss1, val_loss2, val_loss3 = 0.0, 0.0, 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                flight_feat = batch['flight_features'].to(device)
                aircraft_feat = batch['aircraft_features'].to(device)
                airport_feat = batch['airport_features'].to(device)
                true_dual1 = batch['dual1'].to(device)
                true_dual2 = batch['dual2'].to(device)
                true_dual3 = batch['dual3'].to(device)
                
                pred_dual1, pred_dual2, pred_dual3 = model(
                    flight_feat, aircraft_feat, airport_feat
                )
                
                loss1 = weighted_mse_loss(pred_dual1, true_dual1, torch.abs(true_dual1))
                loss2 = weighted_mse_loss(pred_dual2, true_dual2, torch.abs(true_dual2))
                loss3 = weighted_mse_loss(pred_dual3, true_dual3, torch.abs(true_dual3))
                
                loss = loss1 + loss2 + loss3
                
                val_loss += loss.item()
                val_loss1 += loss1.item()
                val_loss2 += loss2.item()
                val_loss3 += loss3.item()
        
        val_loss /= len(val_loader)
        val_loss1 /= len(val_loader)
        val_loss2 /= len(val_loader)
        val_loss3 /= len(val_loader)
        
        # Step scheduler
        scheduler.step()
        
        # Logging
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f} (Dual1: {train_loss1:.4f}, "
              f"Dual2: {train_loss2:.4f}, Dual3: {train_loss3:.4f})")
        print(f"  Val Loss: {val_loss:.4f} (Dual1: {val_loss1:.4f}, "
              f"Dual2: {val_loss2:.4f}, Dual3: {val_loss3:.4f})")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, save_path)
            print(f"  → New best model saved!")
    
    print(f"\nTraining complete. Best validation loss: {best_val_loss:.4f}")
    
    # Load best model
    checkpoint = torch.load(save_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model


def collect_cg_trajectories(instances, max_iterations=50):
    """
    Run traditional column generation and collect dual variable trajectories
    
    Args:
        instances: List of ASRP instances
        max_iterations: Max CG iterations per instance
    
    Returns:
        List of trajectory dicts
    """
    trajectories = []
    
    for instance_id, instance in enumerate(instances):
        print(f"Collecting trajectories from instance {instance_id+1}/{len(instances)}")
        
        # Initialize
        iteration = 0
        converged = False
        
        # Your existing CG implementation
        while not converged and iteration < max_iterations:
            # Solve master problem
            dual1, dual2, dual3 = solve_master_problem(instance)
            
            # Extract features
            flight_features = extract_flight_features(instance)
            aircraft_features = extract_aircraft_features(instance)
            airport_features = extract_airport_features(instance)
            
            # Store trajectory
            trajectories.append({
                'flight_features': flight_features,
                'aircraft_features': aircraft_features,
                'airport_features': airport_features,
                'dual1': dual1,
                'dual2': dual2,
                'dual3': dual3,
                'iteration': iteration,
                'instance_id': instance_id
            })
            
            # Solve subproblem
            new_columns = solve_subproblem(dual1, dual2, dual3)
            
            # Check convergence
            if all(col.reduced_cost >= -0.01 for col in new_columns):
                converged = True
            else:
                add_columns_to_instance(instance, new_columns)
            
            iteration += 1
        
        print(f"  Collected {iteration} iterations")
    
    return trajectories


def extract_flight_features(instance):
    """Extract features for each flight"""
    features = []
    for flight in instance.flights:
        feat = [
            flight.dep / 1620,
            flight.arr / 1620,
            flight.dur / 300,
            flight.delay_penalty / 100,
            flight.cancel_penalty / 1000,
            1.0 if flight.is_disrupted else 0.0,
            # ... more features
        ]
        features.append(feat)
    return np.array(features)


def extract_aircraft_features(instance):
    """Extract features for each aircraft"""
    features = []
    for aircraft in instance.aircraft:
        feat = [
            aircraft.capacity / 200,
            aircraft.start_time / 1620,
            1.0 if aircraft.is_available else 0.0,
            # ... more features
        ]
        features.append(feat)
    return np.array(features)


def extract_airport_features(instance):
    """Extract features for each airport"""
    features = []
    for airport in instance.airports:
        feat = [
            airport.num_gates / 50,
            1.0 if airport.is_closed else 0.0,
            # ... more features
        ]
        features.append(feat)
    return np.array(features)


# Integration with column generation
class HybridCG_WithDualPrediction:
    """
    Column generation with dual prediction warm-start
    """
    def __init__(self, dual_predictor_model):
        self.dual_predictor = dual_predictor_model
        self.dual_predictor.eval()
        
    def solve(self, instance):
        """Solve with predicted dual warm-start"""
        iteration = 0
        converged = False
        
        while not converged:
            if iteration == 0:
                # Predict duals for warm start
                with torch.no_grad():
                    flight_feat = torch.tensor(
                        extract_flight_features(instance),
                        dtype=torch.float32
                    ).unsqueeze(0)
                    
                    aircraft_feat = torch.tensor(
                        extract_aircraft_features(instance),
                        dtype=torch.float32
                    ).unsqueeze(0)
                    
                    airport_feat = torch.tensor(
                        extract_airport_features(instance),
                        dtype=torch.float32
                    ).unsqueeze(0)
                    
                    pred_dual1, pred_dual2, pred_dual3 = self.dual_predictor(
                        flight_feat, aircraft_feat, airport_feat
                    )
                    
                    # Use as warm start
                    dual1 = pred_dual1.squeeze().numpy()
                    dual2 = pred_dual2.squeeze().numpy()
                    dual3 = pred_dual3.squeeze().numpy()
                
                print(f"Iteration {iteration}: Using predicted duals for warm start")
            else:
                # Solve master problem normally
                dual1, dual2, dual3 = solve_master_problem(instance)
            
            # Solve subproblem
            new_columns = solve_subproblem(dual1, dual2, dual3)
            
            # Check convergence
            min_reduced_cost = min(col.reduced_cost for col in new_columns)
            
            if min_reduced_cost >= -0.01:
                converged = True
            else:
                add_columns_to_instance(instance, new_columns)
            
            iteration += 1
        
        return get_final_solution(instance)


if __name__ == "__main__":
    print("Dual Predictor Transformer - Training Script")
    print("="*50)
    
    # Example workflow:
    # 1. Collect CG trajectories
    # 2. Train dual predictor
    # 3. Integrate with CG
    
    print("\nWorkflow:")
    print("1. Collect CG trajectories: trajectories = collect_cg_trajectories(instances)")
    print("2. Train model: model = train_dual_predictor(train_traj, val_traj)")
    print("3. Use in CG: hybrid_cg = HybridCG_WithDualPrediction(model)")
