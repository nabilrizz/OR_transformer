# model.py
# Complete Transformer Model Implementation for Dual Variable Prediction

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for temporal ordering
    """
    def __init__(self, d_model, max_len=500):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        """
        return x + self.pe[:, :x.size(1), :]


class EntityEmbedding(nn.Module):
    """
    Embedding layer for flights, aircraft, or airports
    """
    def __init__(self, input_dim, d_model, dropout=0.1):
        super().__init__()
        
        self.projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model)
        )
    
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, num_entities, input_dim)
        Returns:
            Tensor of shape (batch_size, num_entities, d_model)
        """
        return self.projection(x)


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None, return_attention=False):
        """
        Args:
            query: (batch_size, seq_len_q, d_model)
            key: (batch_size, seq_len_k, d_model)
            value: (batch_size, seq_len_v, d_model)
            mask: (batch_size, seq_len_q, seq_len_k) optional
        Returns:
            output: (batch_size, seq_len_q, d_model)
            attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k) if return_attention=True
        """
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.W_q(query)  # (batch_size, seq_len_q, d_model)
        K = self.W_k(key)    # (batch_size, seq_len_k, d_model)
        V = self.W_v(value)  # (batch_size, seq_len_v, d_model)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len_q, d_k)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len_k, d_k)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len_v, d_k)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (batch_size, num_heads, seq_len_q, seq_len_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1) == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)  # (batch_size, num_heads, seq_len_q, d_k)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)  # (batch_size, seq_len_q, d_model)
        
        # Final linear projection
        output = self.W_o(context)
        
        if return_attention:
            return output, attention_weights
        else:
            return output


class FeedForwardNetwork(nn.Module):
    """
    Position-wise feed-forward network
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        Returns:
            output: (batch_size, seq_len, d_model)
        """
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    """
    Single transformer encoder layer with self-attention and cross-attention
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, use_cross_attention=False):
        super().__init__()
        
        self.use_cross_attention = use_cross_attention
        
        # Self-attention
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        
        # Cross-attention (optional)
        if use_cross_attention:
            self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
            self.norm2 = nn.LayerNorm(d_model)
            self.dropout2 = nn.Dropout(dropout)
        
        # Feed-forward
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(self, x, cross_x=None, self_mask=None, cross_mask=None, return_attention=False):
        """
        Args:
            x: (batch_size, seq_len, d_model) - input sequence
            cross_x: (batch_size, seq_len_cross, d_model) - cross-attention input (optional)
            self_mask: (batch_size, seq_len, seq_len) - self-attention mask
            cross_mask: (batch_size, seq_len, seq_len_cross) - cross-attention mask
        Returns:
            output: (batch_size, seq_len, d_model)
        """
        attention_weights = {}
        
        # Self-attention
        if return_attention:
            attn_output, self_attn_weights = self.self_attention(x, x, x, self_mask, return_attention=True)
            attention_weights['self'] = self_attn_weights
        else:
            attn_output = self.self_attention(x, x, x, self_mask)
        
        x = self.norm1(x + self.dropout1(attn_output))
        
        # Cross-attention
        if self.use_cross_attention and cross_x is not None:
            if return_attention:
                cross_attn_output, cross_attn_weights = self.cross_attention(x, cross_x, cross_x, cross_mask, return_attention=True)
                attention_weights['cross'] = cross_attn_weights
            else:
                cross_attn_output = self.cross_attention(x, cross_x, cross_x, cross_mask)
            
            x = self.norm2(x + self.dropout2(cross_attn_output))
        
        # Feed-forward
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_output))
        
        if return_attention:
            return x, attention_weights
        else:
            return x


class DualPredictorTransformer(nn.Module):
    """
    Complete transformer model for dual variable prediction
    """
    def __init__(self, 
                 d_model=256,
                 num_layers=6,
                 num_heads=8,
                 d_ff=1024,
                 flight_feature_dim=15,
                 aircraft_feature_dim=10,
                 airport_feature_dim=8,
                 max_flights=200,
                 max_aircraft=30,
                 max_airports=25,
                 dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.num_layers = num_layers
        self.max_flights = max_flights
        self.max_aircraft = max_aircraft
        self.max_airports = max_airports
        
        # Entity embeddings
        self.flight_embedding = EntityEmbedding(flight_feature_dim, d_model, dropout)
        self.aircraft_embedding = EntityEmbedding(aircraft_feature_dim, d_model, dropout)
        self.airport_embedding = EntityEmbedding(airport_feature_dim, d_model, dropout)
        
        # Positional encoding (for flights - temporal ordering)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_flights)
        
        # Transformer encoder layers
        self.flight_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout, use_cross_attention=True)
            for _ in range(num_layers)
        ])
        
        self.aircraft_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout, use_cross_attention=False)
            for _ in range(num_layers)
        ])
        
        self.airport_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout, use_cross_attention=False)
            for _ in range(num_layers)
        ])
        
        # Prediction heads
        self.pi_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
        self.lambda_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
        self.mu_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
        # Statistics for normalization (to be set during training)
        self.register_buffer('pi_mean', torch.tensor(0.0))
        self.register_buffer('pi_std', torch.tensor(1.0))
        self.register_buffer('lambda_mean', torch.tensor(0.0))
        self.register_buffer('lambda_std', torch.tensor(1.0))
        self.register_buffer('mu_mean', torch.tensor(0.0))
        self.register_buffer('mu_std', torch.tensor(1.0))
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        Initialize model weights using Xavier initialization
        """
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def set_normalization_stats(self, pi_mean, pi_std, lambda_mean, lambda_std, mu_mean, mu_std):
        """
        Set normalization statistics from training data
        """
        self.pi_mean = torch.tensor(pi_mean, dtype=torch.float32)
        self.pi_std = torch.tensor(pi_std, dtype=torch.float32)
        self.lambda_mean = torch.tensor(lambda_mean, dtype=torch.float32)
        self.lambda_std = torch.tensor(lambda_std, dtype=torch.float32)
        self.mu_mean = torch.tensor(mu_mean, dtype=torch.float32)
        self.mu_std = torch.tensor(mu_std, dtype=torch.float32)
    
    def forward(self, flight_features, aircraft_features, airport_features, 
                flight_mask=None, aircraft_mask=None, airport_mask=None,
                return_attention=False):
        """
        Forward pass
        
        Args:
            flight_features: (batch_size, max_flights, flight_feature_dim)
            aircraft_features: (batch_size, max_aircraft, aircraft_feature_dim)
            airport_features: (batch_size, max_airports, airport_feature_dim)
            flight_mask: (batch_size, max_flights) - 1 for real flights, 0 for padding
            aircraft_mask: (batch_size, max_aircraft) - 1 for real aircraft, 0 for padding
            airport_mask: (batch_size, max_airports) - 1 for real airports, 0 for padding
            return_attention: bool - whether to return attention weights
            
        Returns:
            pi_pred: (batch_size, max_flights) - predicted flight coverage duals
            lambda_pred: (batch_size, max_aircraft) - predicted aircraft assignment duals
            mu_pred: (batch_size, max_airports) - predicted airport balance duals
            attention_weights: dict (if return_attention=True)
        """
        batch_size = flight_features.size(0)
        
        # Create masks if not provided
        if flight_mask is None:
            flight_mask = torch.ones(batch_size, self.max_flights, device=flight_features.device)
        if aircraft_mask is None:
            aircraft_mask = torch.ones(batch_size, self.max_aircraft, device=aircraft_features.device)
        if airport_mask is None:
            airport_mask = torch.ones(batch_size, self.max_airports, device=airport_features.device)
        
        # Entity embeddings
        flight_emb = self.flight_embedding(flight_features)  # (batch_size, max_flights, d_model)
        aircraft_emb = self.aircraft_embedding(aircraft_features)  # (batch_size, max_aircraft, d_model)
        airport_emb = self.airport_embedding(airport_features)  # (batch_size, max_airports, d_model)
        
        # Add positional encoding to flights (temporal ordering matters)
        flight_emb = self.positional_encoding(flight_emb)
        
        attention_weights_all = {} if return_attention else None
        
        # Process through transformer layers
        for layer_idx in range(self.num_layers):
            # Flight processing with cross-attention to aircraft and airports
            if return_attention:
                flight_emb_new, flight_attn = self.flight_layers[layer_idx](
                    flight_emb, 
                    cross_x=torch.cat([aircraft_emb, airport_emb], dim=1),
                    self_mask=None,
                    return_attention=True
                )
                if f'layer_{layer_idx}' not in attention_weights_all:
                    attention_weights_all[f'layer_{layer_idx}'] = {}
                attention_weights_all[f'layer_{layer_idx}']['flight'] = flight_attn
            else:
                flight_emb_new = self.flight_layers[layer_idx](
                    flight_emb,
                    cross_x=torch.cat([aircraft_emb, airport_emb], dim=1)
                )
            flight_emb = flight_emb_new
            
            # Aircraft processing (self-attention only)
            if return_attention:
                aircraft_emb_new, aircraft_attn = self.aircraft_layers[layer_idx](
                    aircraft_emb,
                    return_attention=True
                )
                attention_weights_all[f'layer_{layer_idx}']['aircraft'] = aircraft_attn
            else:
                aircraft_emb_new = self.aircraft_layers[layer_idx](aircraft_emb)
            aircraft_emb = aircraft_emb_new
            
            # Airport processing (self-attention only)
            if return_attention:
                airport_emb_new, airport_attn = self.airport_layers[layer_idx](
                    airport_emb,
                    return_attention=True
                )
                attention_weights_all[f'layer_{layer_idx}']['airport'] = airport_attn
            else:
                airport_emb_new = self.airport_layers[layer_idx](airport_emb)
            airport_emb = airport_emb_new
        
        # Prediction heads
        pi_pred = self.pi_head(flight_emb).squeeze(-1)  # (batch_size, max_flights)
        lambda_pred = self.lambda_head(aircraft_emb).squeeze(-1)  # (batch_size, max_aircraft)
        mu_pred = self.mu_head(airport_emb).squeeze(-1)  # (batch_size, max_airports)
        
        # Apply masks (set padding positions to zero)
        pi_pred = pi_pred * flight_mask
        lambda_pred = lambda_pred * aircraft_mask
        mu_pred = mu_pred * airport_mask
        
        if return_attention:
            return pi_pred, lambda_pred, mu_pred, attention_weights_all
        else:
            return pi_pred, lambda_pred, mu_pred
    
    def predict_with_denormalization(self, flight_features, aircraft_features, airport_features,
                                     flight_mask=None, aircraft_mask=None, airport_mask=None):
        """
        Predict and denormalize dual variables
        """
        self.eval()
        
        with torch.no_grad():
            pi_pred, lambda_pred, mu_pred = self.forward(
                flight_features, aircraft_features, airport_features,
                flight_mask, aircraft_mask, airport_mask
            )
            
            # Denormalize
            pi_pred = pi_pred * self.pi_std + self.pi_mean
            lambda_pred = lambda_pred * self.lambda_std + self.lambda_mean
            mu_pred = mu_pred * self.mu_std + self.mu_mean
        
        return pi_pred, lambda_pred, mu_pred


# Example usage and testing
if __name__ == '__main__':
    # Create model
    model = DualPredictorTransformer(
        d_model=256,
        num_layers=6,
        num_heads=8,
        d_ff=1024,
        flight_feature_dim=15,
        aircraft_feature_dim=10,
        airport_feature_dim=8
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test forward pass
    batch_size = 4
    flight_features = torch.randn(batch_size, 200, 15)
    aircraft_features = torch.randn(batch_size, 30, 10)
    airport_features = torch.randn(batch_size, 25, 8)
    
    pi, lambda_vals, mu = model(flight_features, aircraft_features, airport_features)
    
    print(f"Flight duals shape: {pi.shape}")
    print(f"Aircraft duals shape: {lambda_vals.shape}")
    print(f"Airport duals shape: {mu.shape}")
    
    # Test with attention
    pi, lambda_vals, mu, attention = model(
        flight_features, aircraft_features, airport_features,
        return_attention=True
    )
    
    print(f"Attention weights collected for {len(attention)} layers")
    print("Model test successful!")
