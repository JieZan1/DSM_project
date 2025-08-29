"""
Part of the code is adapted from the ResNet model (https://arxiv.org/abs/2106.11959)
provided at https://github.com/Yura52/rtdl and also adapted from https://github.com/rotot0/tab-ddpm
The model was modified to integrate Time Embedding.
On Diffusion Modeling for Anomaly Detection - Diffusion Time Estimation
@Author: Victor Livernoche <vlivernoche@gmail.com>
"""

import torch.nn.functional as F
from torch import nn
import torch
import sklearn.metrics as skm
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader
import numpy as np
import scipy
import math
from sklearn.model_selection import KFold
import os
import tqdm
import numpy as np
from sklearn.neighbors import NearestNeighbors
import functools

from adbench.myutils import Utils
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch

from torch import Tensor

import wandb
import random

wandb.login(key=os.environ.get("WANDB_API_KEY"), relogin=True)
utils = Utils()
ModuleType = Union[str, Callable[..., nn.Module]]

def low_density_anomalies(test_log_probs, num_anomalies):
    """ Helper function for the F1-score, selects the num_anomalies lowest values of test_log_prob
    """
    anomaly_indices = np.argpartition(test_log_probs, num_anomalies-1)[:num_anomalies]
    preds = np.zeros(len(test_log_probs))
    # print(f"The model output: {anomaly_indices[:10]}")
    preds[anomaly_indices] = 1
    return preds

class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

def reglu(x: Tensor) -> Tensor:
    """The ReGLU activation function from [1].
    References:
        [1] Noam Shazeer, "GLU Variants Improve Transformer", 2020
    """
    assert x.shape[-1] % 2 == 0
    a, b = x.chunk(2, dim=-1)
    return a * F.relu(b)


def geglu(x: Tensor) -> Tensor:
    """The GEGLU activation function from [1].
    References:
        [1] Noam Shazeer, "GLU Variants Improve Transformer", 2020
    """
    assert x.shape[-1] % 2 == 0
    a, b = x.chunk(2, dim=-1)
    return a * F.gelu(b)

class ReGLU(nn.Module):
    """The ReGLU activation function from [shazeer2020glu].

    Examples:
        .. testcode::

            module = ReGLU()
            x = torch.randn(3, 4)
            assert module(x).shape == (3, 2)

    References:
        * [shazeer2020glu] Noam Shazeer, "GLU Variants Improve Transformer", 2020
    """

    def forward(self, x: Tensor) -> Tensor:
        return reglu(x)


class GEGLU(nn.Module):
    """The GEGLU activation function from [shazeer2020glu].

    Examples:
        .. testcode::

            module = GEGLU()
            x = torch.randn(3, 4)
            assert module(x).shape == (3, 2)

    References:
        * [shazeer2020glu] Noam Shazeer, "GLU Variants Improve Transformer", 2020
    """

    def forward(self, x: Tensor) -> Tensor:
        return geglu(x)

def _make_nn_module(module_type: ModuleType, *args) -> nn.Module:
    return (
        (
            ReGLU()
            if module_type == 'ReGLU'
            else GEGLU()
            if module_type == 'GEGLU'
            else getattr(nn, module_type)(*args)
        )
        if isinstance(module_type, str)
        else module_type(*args)
    )


class ResNet(nn.Module):
    """The ResNet model used in [gorishniy2021revisiting].
    The following scheme describes the architecture:
    .. code-block:: text
        ResNet: (in) -> Linear -> Block -> ... -> Block -> Head -> (out)
                 |-> Norm -> Linear -> Activation -> Dropout -> Linear -> Dropout ->|
                 |                                                                  |
         Block: (in) ------------------------------------------------------------> Add -> (out)
          Head: (in) -> Norm -> Activation -> Linear -> (out)
    Examples:
        .. testcode::
            x = torch.randn(4, 2)
            module = ResNet.make_baseline(
                d_in=x.shape[1],
                n_blocks=2,
                d_main=3,
                d_hidden=4,
                dropout_first=0.25,
                dropout_second=0.0,
                d_out=1
            )
            assert module(x).shape == (len(x), 1)
    References:
        * [gorishniy2021revisiting] Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, Artem Babenko, "Revisiting Deep Learning Models for Tabular Data", 2021
    """

    class Block(nn.Module):
        """The main building block of `ResNet`."""

        def __init__(
            self,
            *,
            d_main: int,
            d_hidden: int,
            bias_first: bool,
            bias_second: bool,
            dropout_first: float,
            dropout_second: float,
            normalization: ModuleType,
            activation: ModuleType,
            skip_connection: bool,
        ) -> None:
            super().__init__()
            self.normalization = _make_nn_module(normalization, d_main)
            self.linear_first = nn.Linear(d_main, d_hidden, bias_first)
            self.activation = _make_nn_module(activation)
            self.dropout_first = nn.Dropout(dropout_first)
            self.linear_second = nn.Linear(d_hidden, d_main, bias_second)
            self.dropout_second = nn.Dropout(dropout_second)
            self.skip_connection = skip_connection

        def forward(self, x: Tensor) -> Tensor:
            x_input = x
            x = self.normalization(x)
            x = self.linear_first(x)
            x = self.activation(x)
            x = self.dropout_first(x)
            x = self.linear_second(x)
            x = self.dropout_second(x)
            if self.skip_connection:
                x = x_input + x
            return x

    class Head(nn.Module):
        """The final module of `ResNet`."""

        def __init__(
            self,
            *,
            d_in: int,
            d_out: int,
            bias: bool,
            normalization: ModuleType,
            activation: ModuleType,
        ) -> None:
            super().__init__()
            self.normalization = _make_nn_module(normalization, d_in)
            self.activation = _make_nn_module(activation)
            self.linear = nn.Linear(d_in, d_out, bias)

        def forward(self, x: Tensor) -> Tensor:
            if self.normalization is not None:
                x = self.normalization(x)
            x = self.activation(x)
            x = self.linear(x)
            return x

    def __init__(
        self,
        *,
        d_in: int,
        d_emb: int,
        n_blocks: int,
        d_main: int,
        d_hidden: int,
        dropout_first: float,
        dropout_second: float,
        normalization: ModuleType,
        activation: ModuleType,
        d_out: int,
    ) -> None:
        """
        Note:
            `make_baseline` is the recommended constructor.
        """
        super().__init__()

        self.first_layer = nn.Linear(d_in, d_main)
        if d_main is None:
            d_main = d_in
        self.blocks = nn.Sequential(
            *[
                ResNet.Block(
                    d_main=d_main,
                    d_hidden=d_hidden,
                    bias_first=True,
                    bias_second=True,
                    dropout_first=dropout_first,
                    dropout_second=dropout_second,
                    normalization=normalization,
                    activation=activation,
                    skip_connection=True,
                )
                for _ in range(n_blocks)
            ]
        )
        self.head = ResNet.Head(
            d_in=d_main,
            d_out=d_out,
            bias=True,
            normalization=normalization,
            activation=activation,
        )
        
        # self._initialize_weights()
        
        
    def _initialize_weights(self):
        # Kaiming initialization for SiLU/ReLU activations
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @classmethod
    def make_baseline(
        cls: Type['ResNet'],
        *,
        d_in: int,
        d_emb: int,
        n_blocks: int,
        d_main: int,
        d_hidden: int,
        dropout_first: float,
        dropout_second: float,
        d_out: int,
    ) -> 'ResNet':
        """Create a "baseline" `ResNet`.
        This variation of ResNet was used in [gorishniy2021revisiting]. Features:
        * :code:`Activation` = :code:`ReLU`
        * :code:`Norm` = :code:`BatchNorm1d`
        Args:
            d_in: the input size
            n_blocks: the number of Blocks
            d_main: the input size (or, equivalently, the output size) of each Block
            d_hidden: the output size of the first linear layer in each Block
            dropout_first: the dropout rate of the first dropout layer in each Block.
            dropout_second: the dropout rate of the second dropout layer in each Block.
        References:
            * [gorishniy2021revisiting] Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, Artem Babenko, "Revisiting Deep Learning Models for Tabular Data", 2021
        """
        return cls(
            d_in=d_in,
            d_emb=d_emb,
            n_blocks=n_blocks,
            d_main=d_main,
            d_hidden=d_hidden,
            dropout_first=dropout_first,
            dropout_second=dropout_second,
            normalization='BatchNorm1d',
            activation='ReLU',
            d_out=d_out,
        )

    def forward(self, x) -> Tensor:
        x = x.float()
        x = self.first_layer(x)
        x = self.blocks(x)
        x = self.head(x)
        return x

class ResNetDiffusion(nn.Module):
    def __init__(self, d_in, num_classes, rtdl_params, sigma=0.1):
        super().__init__()
        self.num_classes = num_classes
        
        #self.sigma = nn.Parameter(torch.tensor(sigma))
        #make self.sigma a vector of size d_in
        self.sigma = sigma

        rtdl_params['d_in'] = d_in
        rtdl_params['d_out'] = d_in
        rtdl_params['d_emb'] = 128
        self.resnet = ResNet.make_baseline(**rtdl_params)
        
    
    def forward(self, x, y=None):
        return self.resnet(x)
    

class FeedForward(nn.Module):
    """A simple feedforward neural network to replace ResNet.
    
    Architecture:
    Input -> Linear -> Norm -> Activation -> Dropout -> Linear -> ... -> Output
    """

    def __init__(
        self,
        *,
        d_in: int,
        d_emb: int,
        n_layers: int,
        d_hidden: int,
        dropout: float,
        normalization: ModuleType,
        activation: ModuleType,
        d_out: int,
    ) -> None:
        """
        Args:
            d_in: Input dimension
            d_emb: Embedding dimension (for time embedding compatibility)
            n_layers: Number of hidden layers
            d_hidden: Hidden layer dimension
            dropout: Dropout rate
            normalization: Normalization module type
            activation: Activation function type
            d_out: Output dimension
        """
        super().__init__()
        
        # Build the feedforward layers
        layers = []
        
        # First layer: input -> hidden
        layers.append(nn.Linear(d_in, d_hidden))
        if normalization is not None:
            layers.append(_make_nn_module(normalization, d_hidden))
        layers.append(_make_nn_module(activation))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        
        # Hidden layers
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(d_hidden, d_hidden))
            if normalization is not None:
                layers.append(_make_nn_module(normalization, d_hidden))
            layers.append(_make_nn_module(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        
        # Output layer
        layers.append(nn.Linear(d_hidden, d_out))
        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self.network = nn.Sequential(*layers)
        self.apply(init_weights)
        
    

    @classmethod
    def make_baseline(
        cls: Type['FeedForward'],
        *,
        d_in: int,
        d_emb: int,
        n_layers: int,
        d_hidden: int,
        dropout: float,
        d_out: int,
    ) -> 'FeedForward':
        """Create a baseline feedforward network.
        
        Args:
            d_in: Input dimension
            d_emb: Embedding dimension
            n_layers: Number of hidden layers
            d_hidden: Hidden layer dimension
            dropout: Dropout rate
            d_out: Output dimension
        """
        return cls(
            d_in=d_in,
            d_emb=d_emb,
            n_layers=n_layers,
            d_hidden=d_hidden,
            dropout=dropout,
            normalization='BatchNorm1d',
            activation='SiLU',
            d_out=d_out,
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x.float()
        return self.network(x)


class FeedForwardDiffusion(nn.Module):
    """Feedforward version of the diffusion model."""
    
    def __init__(self, d_in, num_classes, ff_params, sigma=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.sigma = sigma

        ff_params['d_in'] = d_in
        ff_params['d_out'] = d_in
        ff_params['d_emb'] = 128
        self.feedforward = FeedForward.make_baseline(**ff_params)
    
    def forward(self, x, y=None):
        return self.feedforward(x)

class ScoreMatching_dsm():
    def __init__(self, seed=0, model_name = "ScoreMatching",  dataset="Not_specified", sigma=0.1,
                 epochs = 250, batch_size = 64, lr = 1e-3, weight_decay = 5e-5, n_splits=5, device = None,noise_scale=[2,1.5,1.2,1.0,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]
                 ,annealing_type="exponential"):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_splits = n_splits
        self.dataset = dataset
        
        if device is None:       
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.seed = seed
        self.model = None     
        self.sigma = sigma
        
        self.num_neighbors = 3
        
        # Annealing parameters
        self.initial_sigma = sigma
        self.min_sigma = sigma * 0.01  # Minimum sigma will be 1% of initial
        self.annealing_type = annealing_type # Can be "exponential", "linear", or "cosine"
        self.estimated_epoch = epochs
        self.annealed_sigma_list = [ self.sigma  for i in range(self.epochs)]

    def select_low_knn_density_points(self, X_train_fold,is_low, k=10,n_samples=None):
        """
        Select points with low KNN density from the training set.
        
        Args:
            X_train_fold: Training data array
            k: Number of nearest neighbors for density calculation
        
        Returns:
            indices: Indices of selected low-density points
            samples: The actual selected samples
        """
        if n_samples == None:
            n_samples = min(len(X_train_fold) // 10, 100)
        else:
            n_samples = min(len(X_train_fold) // 10, n_samples)
        # Fit KNN model
        knn = NearestNeighbors(n_neighbors=k+1)  # +1 because first neighbor is the point itself
        knn.fit(X_train_fold)
        
        # Calculate distances to k nearest neighbors for each point
        distances, _ = knn.kneighbors(X_train_fold)
        
        # Calculate density as inverse of mean distance to k nearest neighbors
        # Skip the first distance (distance to self = 0)
        mean_distances = np.mean(distances[:, 1:], axis=1)
        
        # Points with higher mean distances have lower density
        # Select indices of points with highest mean distances (lowest density)
        if is_low:
            low_density_indices = np.argsort(mean_distances)[-n_samples:]
        else:
            low_density_indices = np.argsort(mean_distances)[:n_samples]
        # low_density_indices = np.argsort(mean_distances)[:n_samples]
        return low_density_indices
    
    def select_knn_density_points_with_neighbors(
        self, X_train_fold, k=10, n_samples=300, density="medium"
    ):
        """
        Select KNN density points (low / medium / high) and return their 3 nearest neighbors (excluding self).
        
        Args:
            X_train_fold: Training data array
            k: Number of neighbors used for density estimation
            n_samples: Number of points to return
            density: "low", "medium", or "high" - determines which density group to sample from
        
        Returns:
            selected_indices: Indices of selected points
            neighbors_indices: List of lists containing 3 neighbor indices for each point
        """
        # Fit KNN model
        knn = NearestNeighbors(n_neighbors=k+1)  # +1 includes the point itself
        knn.fit(X_train_fold)

        # Get distances and indices of neighbors
        distances, indices = knn.kneighbors(X_train_fold)
        mean_distances = np.mean(distances[:, 1:], axis=1)  # exclude self-distance (0)

        # Sort points by density (ascending: small mean distance = high density)
        sorted_indices = np.argsort(mean_distances)
        third = len(sorted_indices) // 3

        if density == "low":
            density_range = sorted_indices[-third:][::-1]   # largest mean distance = lowest density
        elif density == "high":
            density_range = sorted_indices[:third]    # smallest mean distance = highest density
        elif density == "medium":
            density_range = sorted_indices[third:2*third]  # middle third
        else:
            raise ValueError("density must be 'low', 'medium', or 'high'")

        # Pick deterministically from the chosen range
        n_samples = min(n_samples, len(density_range))
        selected_indices = density_range[:n_samples]

        # Get 3 nearest neighbors for each selected point
        neighbors_indices = [indices[idx, 1:self.num_neighbors+1] for idx in selected_indices]

        return selected_indices, neighbors_indices
    

    def select_low_density_wrt_training(
            self,
            X_train,                # (N, d) array-like, numpy or torch
            X_query,                # (M, d) array-like (your perturbed samples)
            k=10,
            n_select=None,          # how many query points to keep
            return_scores=False
        ):
            # to numpy
        X_train_np = X_train.detach().cpu().numpy() if isinstance(X_train, torch.Tensor) else np.asarray(X_train)
        X_query_np = X_query.detach().cpu().numpy() if isinstance(X_query, torch.Tensor) else np.asarray(X_query)

        # Fit on training set only
        knn = NearestNeighbors(n_neighbors=k, n_jobs=-1)
        knn.fit(X_train_np)

        # Query neighbors of each perturbed point IN the training set
        dists, _ = knn.kneighbors(X_query_np, n_neighbors=k, return_distance=True)

        # Mean distance to k-NN in training = inverse-density score
        mean_d = dists.mean(axis=1)

        if n_select is None:
            # default: top 10% (at most 500)
            n_select = min(len(mean_d) // 10 if len(mean_d) >= 10 else len(mean_d), 500)

        # Take the highest-mean-distance query points (lowest density wrt training)
        idx = np.argpartition(mean_d, len(mean_d) - n_select)[-n_select:]
        # Optional: sort those selected by decreasing sparsity
        idx = idx[np.argsort(mean_d[idx])[::-1]]

        if return_scores:
            return idx, mean_d
        return idx
    
    def select_core_or_valence_points(self, X_train_fold,is_low, n_samples=None):
        """
        Select points with low/high density based on distance from centroid.
        
        Args:
            X_train_fold: Training data array
            is_low: If True, select points far from centroid (low density/outer points)
                    If False, select points close to centroid (high density/core points)
            k: Parameter kept for signature compatibility (not used)
        
        Returns:
            indices: Indices
            of selected points
        """
        if n_samples == None:
            n_samples = min(len(X_train_fold) // 10, 500)
        
        
        # Calculate centroid
        centroid = np.mean(X_train_fold, axis=0)
        
        # Calculate distances from centroid
        distances = np.linalg.norm(X_train_fold - centroid, axis=1)
        
        # Select based on is_low flag
        if is_low:
            # Select points farthest from centroid (low density/outer points)
            selected_indices = np.argsort(distances)[-n_samples:]
        else:
            # Select points closest to centroid (high density/core points)
            selected_indices = np.argsort(distances)[:n_samples]
            
        return selected_indices
        
    
    def select_medium_knn_density_points_with_neighbors(self,X_train_fold, k=10, n_samples=50):
        """
        Select medium KNN density points and return their 3 nearest neighbors (excluding self).
        
        Args:
            X_train_fold: Training data array
            k: Number of neighbors used for density estimation
            n_samples: Number of medium density points to return
        
        Returns:
            medium_density_indices: Indices of medium-density points
            neighbors_indices: List of lists containing 3 neighbor indices for each medium point
        """
        # Fit KNN model
        knn = NearestNeighbors(n_neighbors=k+1)  # +1 includes the point itself
        knn.fit(X_train_fold)

        # Get distances and indices of neighbors
        distances, indices = knn.kneighbors(X_train_fold)
        mean_distances = np.mean(distances[:, 1:], axis=1)  # exclude self-distance (0)

        # Get sorted indices by density
        sorted_indices = np.argsort(mean_distances)

        # Select middle segment of sorted indices (i.e., medium density)
        third = len(sorted_indices) // 3
        medium_range = sorted_indices[third:-third]  # middle third
        if n_samples > len(medium_range):
            n_samples = len(medium_range)

        medium_density_indices = np.random.choice(medium_range, n_samples, replace=False)

        # For each selected index, find its 3 nearest neighbors (excluding self)
        neighbors_indices = []
        for idx in medium_density_indices:
            neighbor_ids = indices[idx, 1:4]  # skip self (at position 0)
            neighbors_indices.append(neighbor_ids)

        return medium_density_indices, neighbors_indices
        
    def get_annealed_sigma(self, epoch):
        """
        Calculate annealed sigma value based on current epoch (inverted - grows from small to large).
        
        Args:
            epoch: Current epoch number
            total_epochs: Total number of epochs
            
        Returns:
            Annealed sigma value (starts at min_sigma, ends at initial_sigma)
        """

        progress = epoch / self.epochs

        if self.annealing_type == "exponential":
            # Exponential growth
            # growth_rate = math.log(self.initial_sigma / self.min_sigma)
            # current_sigma = self.min_sigma * math.exp(growth_rate * progress)
            decay_rate = math.log(self.initial_sigma / self.min_sigma)
            current_sigma = self.initial_sigma * math.exp(-decay_rate * progress)
            
        elif self.annealing_type == "linear":
            # Linear growth
            # current_sigma = self.min_sigma + (self.initial_sigma - self.min_sigma) * progress
            current_sigma = self.initial_sigma - (self.initial_sigma - self.min_sigma) * progress
            
        elif self.annealing_type == "cosine":
            # Cosine annealing (inverted)
            current_sigma = self.min_sigma + 0.5 * (self.initial_sigma - self.min_sigma) * (1 - math.cos(math.pi * progress))
            
        else:
            # Default to no annealing (starts at min_sigma)
            current_sigma = self.min_sigma
            
        return current_sigma
        
    def old_loss(self, model, x, current_sigma=None):
        """The loss function for training score-based generative models.

        Args:
            model: A PyTorch model instance that represents a 
            time-dependent score-based model.
            x: A mini-batch of training data.    
            current_sigma: Current sigma value (for annealing)
            marginal_prob_std: A function that gives the standard deviation of 
            the perturbation kernel.
            eps: A tolerance value for numerical stability.
        """
        # Use current_sigma if provided (for annealing), otherwise use model.sigma
        sigma_to_use = current_sigma if current_sigma is not None else model.sigma
        
        z = torch.randn_like(x).requires_grad_()
        perturbed_x = x + z * sigma_to_use
        score = model(perturbed_x)
        loss = sigma_to_use**2 * torch.mean(torch.sum((score - z/sigma_to_use**2)**2, dim=1))

        return loss
    
    #def loss_fn(self, scorenet, samples, current_sigma=0.01):
     #   perturbed_samples = samples + torch.randn_like(samples) * current_sigma
      #  target = - 1 / (current_sigma ** 2) * (perturbed_samples - samples)
       # scores = scorenet(perturbed_samples)
        #target = target.view(target.shape[0], -1)
        #scores = scores.view(scores.shape[0], -1)
        #loss = 1 / 2. * ((scores - target) ** 2).sum(dim=-1).mean(dim=0)
        #return loss
    def loss_fn(self, scorenet, samples, current_sigma=0.01, num_noisy_samples=5):
        """
        DSM loss with multiple noisy samples per input.
        Matches loss_fn style but keeps functionality of dsm_loss_multiple_noisy_samples.
        """
        batch_size, dim = samples.shape

        # Expand samples: [batch_size * num_noisy_samples, dim]
        samples_expanded = samples.unsqueeze(1).repeat(1, num_noisy_samples, 1).reshape(-1, dim)

        # Perturb with Gaussian noise
        perturbed_samples = samples_expanded + torch.randn_like(samples_expanded) * current_sigma

        # Targets: - (x_tilde - x) / sigma^2
        samples_repeated = samples.unsqueeze(1).repeat(1, num_noisy_samples, 1).reshape(-1, dim)
        target = -1.0 / (current_sigma ** 2) * (perturbed_samples - samples_repeated)

        # Forward pass
        scores = scorenet(perturbed_samples)

        # Flatten in case scorenet outputs structured tensors
        target = target.view(target.shape[0], -1)
        scores = scores.view(scores.shape[0], -1)

        # DSM loss
        loss = 0.5 * ((scores - target) ** 2).sum(dim=-1).mean(dim=0)
        return loss
    def fit(self, X_train, y_train=None, X_test=None, Y_test=None,selection="low"):
        kfold = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        fold = 0
        train_losses = []
        val_losses = []
        
        density = "low" #"high" or "low"

        run = wandb.init(
            project="dsm small",    # Specify your project
            config={                         # Track hyperparameters and metadata
                "learning_rate": self.lr,
                "epochs": self.epochs,
                "weight_decay": self.weight_decay,
                "sigma": self.sigma,
                "initial_sigma": self.initial_sigma,
                "min_sigma": self.min_sigma,
                "annealing_type": self.annealing_type,
                "batch_size" : self.batch_size,
                "random_point_selection": f"Use {selection} density points (outliers) to compute change in direction",
                "dataset": self.dataset,
                "objective": "Dispersion",
                "density":density,
                "num_neighbor":self.num_neighbors
            },
            name=f"DSM_annealing--dataset:{self.dataset} "
        )

        f1_list = []
        auc_list = []
        dispersion_list = []
        std_dispersion_list = []

        for train_index, val_index in kfold.split(X_train):
            X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
            train_loader = DataLoader(torch.from_numpy(X_train_fold).float(), batch_size=self.batch_size, shuffle=True, drop_last=True)
            val_loader = DataLoader(torch.from_numpy(X_val_fold).float(), batch_size=self.batch_size, shuffle=False, drop_last=False)

            if self.model is None:  # Initialize the model only once
                
                params = {
                    "d_main": 256,
                    "n_blocks": 3,
                    "d_hidden": 256,
                    "dropout_first": 0.2,
                    "dropout_second": 0.1
                }
                self.model = ResNetDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)
                # params = {
                #         "n_layers": 4,        # Number of hidden layers
                #         "d_hidden": 128,      # Hidden dimension
                #         "dropout": 0.01,      # Dropout rate
                # }
                # self.model = FeedForwardDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)

            optimizer = Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            
            # Add warm-up parameters
            warmup_epochs = 2
            warmup_factor = 0.01  # Start at 1% of target learning rate

            # Initialize tracking variables for direction changes
            np.random.seed(42)
            # Get both low and high density indices
            
            low_density_indices = self.select_low_knn_density_points(X_train_fold, True,n_samples=1000,k=20)
            high_density_indices = self.select_low_knn_density_points(X_train_fold, False,n_samples=3000,k=10)
            
            # Create samples for both low and high density points
            low_density_samples = torch.from_numpy(X_train_fold[low_density_indices]).float().to(self.device)
            high_density_samples = torch.from_numpy(X_train_fold[high_density_indices]).float().to(self.device)
            
            medium_density_indices, medium_density_neighbors = self.select_knn_density_points_with_neighbors(
                X_train_fold, k=10, n_samples=500,density=density  # Adjust k and n_samples as needed
            )

            # Convert medium-density points to tensor
            medium_density_samples = torch.from_numpy(X_train_fold[medium_density_indices]).float().to(self.device)

            # Optionally also convert the neighbor samples to tensors (e.g., shape: [n_samples, 3, d])
            neighbor_samples = torch.from_numpy(X_train_fold[np.array(medium_density_neighbors)]).float().to(self.device)
            
            # Initialize previous scores for both types
            prev_scores_low = None
            prev_scores_high = None
            prev_scores_low_perturbed = None
            prev_scores_high_perturbed = None
            prev_scores_low_scaled = None
            prev_scores_high_scaled = None
            prev_scores_low_perturbed_scaled = None
            prev_scores_high_perturbed_scaled = None
            prev_scores_neighbor = None

            current_sigma = 0
            epoch = 0
            number_of_samples = 10

            # Initialize tracking lists for distance metrics
            norm_sum_list_low = []
            norm_sum_list_high = []
            norm_sum_list_low_perturbed = []
            norm_sum_list_high_perturbed = []
            euclidean_temporal_list_low = []
            euclidean_temporal_list_high = []
            euclidean_temporal_list_low_scaled = []
            euclidean_temporal_list_high_scaled = []
            
            euclidean_stats_low_perturbed_scaled_list = []
            euclidean_stats_high_perturbed_scaled_list = []
            euclidean_std_stats_low_perturbed_scaled_list = [] 
            euclidean_std_stats_high_perturbed_scaled_list = []
            euclidean_temporal_list_low_perturbed_scaled = []
            euclidean_temporal_list_high_perturbed_scaled = []
            
            euclidean_stats_low_scaled_list = []
            euclidean_stats_high_scaled_list = []

            euclidean_std_stats_low_scaled_list = []
            euclidean_std_stats_high_scaled_list = []
            
            cosine_mean_list = [] 
            cosine_std_list = [] 
            proj_mean_list = []
            proj_std_list = [] 

            
            # NEW: Initialize Mahalanobis tracking lists
            mahalanobis_temporal_list_low = []
            mahalanobis_temporal_list_high = []
            mahalanobis_distances_history = []  # For tracking overall distribution evolution
            
            neighbor_dist_mean_list = []
            neighbor_dist_std_list = []

            while True:
                epoch += 1

                # Apply warm-up learning rate
                if epoch <= warmup_epochs:
                    warmup_lr = self.lr * (warmup_factor + (1.0 - warmup_factor) * (epoch - 1) / (warmup_epochs - 1))
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = warmup_lr

                if current_sigma == len(self.annealed_sigma_list):
                    break
                
                self.model.train()
                fold_train_loss = []
            
                for x in train_loader:
                    x = x.to(self.device)
                    optimizer.zero_grad()
                    loss = self.loss_fn(self.model, x, current_sigma=self.annealed_sigma_list[current_sigma])
                    loss.backward()
                    optimizer.step()
                    fold_train_loss.append(loss.item())


                # Calculate direction changes for both low and high density points
                self.model.eval()
                with torch.no_grad():
                    # Low density points - original approach
                    current_scores_low = self.model(low_density_samples)
                    # Low density points - perturbed approach
                    perturbed_low_samples = low_density_samples + torch.randn_like(low_density_samples) * self.annealed_sigma_list[current_sigma]
                    current_scores_low_perturbed = self.model(perturbed_low_samples)
                    
                    # High density points - original approach
                    current_scores_high = self.model(high_density_samples)
                    # High density points - perturbed approach
                    perturbed_high_samples = high_density_samples + torch.randn_like(high_density_samples) * self.annealed_sigma_list[current_sigma]
                    
                    
                    
                    low_density_idx = self.select_low_density_wrt_training(
                        X_train_fold,
                        perturbed_high_samples,
                        k=20,
                        n_select=len(low_density_indices),        # e.g., same as len(high_density_samples)//10
                        return_scores=False
                    )
                    perturbed_high_samples = perturbed_high_samples[low_density_idx]
                    
                    current_scores_high_perturbed = self.model(perturbed_high_samples)
                    
                    # Calculate norms
                    current_scores_low_norms = torch.norm(current_scores_low, p=2, dim=1, keepdim=True)
                    current_scores_high_norms = torch.norm(current_scores_high, p=2, dim=1, keepdim=True)
                    current_scores_low_perturbed_norms = torch.norm(current_scores_low_perturbed, p=2, dim=1, keepdim=True)
                    current_scores_high_perturbed_norms = torch.norm(current_scores_high_perturbed, p=2, dim=1, keepdim=True)

                    # Combine all individual norms for scaling
                    all_norms = torch.cat([
                        current_scores_low_norms.flatten(),
                        current_scores_high_norms.flatten(),
                    ], dim=0)
                    
                    all_norms_perturbed = torch.cat([
                        current_scores_low_perturbed_norms.flatten(),
                        current_scores_high_perturbed_norms.flatten()
                    ], dim=0)
                    
                    scaler = MinMaxScaler()
                    all_norms_scaled = scaler.fit_transform(all_norms.cpu().numpy().reshape(-1, 1)).flatten()
                    
                    with torch.no_grad():
                        core_scores = self.model(medium_density_samples)                                  # [n, d]
                        neighbor_scores = self.model(neighbor_samples.view(-1, neighbor_samples.shape[-1]))  # [n*neighbors, d]
                        neighbor_scores = neighbor_scores.view(-1, self.num_neighbors, neighbor_scores.shape[-1])  # [n, neighbors, d]

                    # Step 1: Compute norms
                    core_norms = torch.norm(core_scores, p=2, dim=1, keepdim=True)            # [n, 1]
                    neighbor_norms = torch.norm(neighbor_scores, p=2, dim=2, keepdim=True)    # [n, neighbors, 1]

                    # Step 2: Normalize to directions
                    core_normalized = torch.nn.functional.normalize(core_scores, p=2, dim=1)         # [n, d]
                    neighbor_normalized = torch.nn.functional.normalize(neighbor_scores, p=2, dim=2) # [n, neighbors, d]

                    # Step 3: Rescale
                    eps = 1e-8
                    core_scaled = core_normalized                                                   # cores always norm = 1
                    neighbor_scaled = neighbor_normalized * (neighbor_norms / (core_norms.unsqueeze(1) + eps))  # [n, neighbors, d]

                    # Step 4: Norm ratios (for logging, diffs, etc.)
                    # -> neighbors expressed relative to their core norm
                    neighbor_norms_scaled = (neighbor_norms / (core_norms.unsqueeze(1) + eps)).squeeze(-1)  # [n, neighbors]
                    core_norms_expanded = torch.ones_like(neighbor_norms_scaled)  


                    eps = 1e-8
                    # Compute absolute difference (or raw difference if you want signed)
                    norm_differences = torch.abs(core_norms_expanded - neighbor_norms_scaled)  # [n_samples, 3]
                    
                    norm_differences_pct = (norm_differences / (core_norms_expanded + eps)) * 100.0
                    
                    
                    
                    diff = neighbor_scaled - core_scaled.unsqueeze(1)   # [n, 3, d]

                    # Euclidean distances
                    dists = torch.linalg.norm(diff, dim=2)              # [n, 3]

                    # If you want squared distances (avoids sqrt):
                    sq_dists = (diff * diff).sum(dim=2)                 # [n, 3]
                    
                    
                    relative_dists = dists / (core_norms_expanded + eps)       # [n, 3]

                    # Examples of aggregations:
                    mean_dist_per_core = relative_dists.mean(dim=1)              # [n]
                    
                    neighbor_dist_mean = mean_dist_per_core.mean()
                    neighbor_dist_std = mean_dist_per_core.std()
                    
                    neighbor_dist_mean_list.append(neighbor_dist_mean.item())
                    neighbor_dist_std_list.append(neighbor_dist_std.item())

                    
                    if len(neighbor_dist_mean_list) > number_of_samples:
                        neighbor_dist_mean_list = neighbor_dist_mean_list[1:]
                        neighbor_dist_std_list = neighbor_dist_std_list[1:]
                    

                    scaler_perturbed = MinMaxScaler()
                    all_norms_perturbed_scaled = scaler_perturbed.fit_transform(all_norms_perturbed.cpu().numpy().reshape(-1, 1)).flatten()
                    

                    # Split back and reshape
                    n_low = current_scores_low.shape[0]
                    n_high = current_scores_high.shape[0]

                    low_norms_scaled = all_norms_scaled[:n_low]
                    high_norms_scaled = all_norms_scaled[n_low:n_low+n_high]
                    low_perturbed_norms_scaled = all_norms_perturbed_scaled[:n_low]
                    high_perturbed_norms_scaled = all_norms_perturbed_scaled[n_low:n_low+n_high]
                    
                    current_scores_low_norms = torch.tensor(low_norms_scaled)
                    current_scores_high_norms = torch.tensor(high_norms_scaled)
                    current_scores_low_perturbed_norms = torch.tensor(low_perturbed_norms_scaled)
                    current_scores_high_perturbed_norms = torch.tensor(high_perturbed_norms_scaled)

                    # Normalize and create scaled scores
                    low_normalized = torch.nn.functional.normalize(current_scores_low, p=2, dim=1)
                    high_normalized = torch.nn.functional.normalize(current_scores_high, p=2, dim=1)
                    
                    current_scores_low_scaled = low_normalized * torch.tensor(low_norms_scaled, device=self.device).unsqueeze(1)
                    current_scores_high_scaled = high_normalized * torch.tensor(high_norms_scaled, device=self.device).unsqueeze(1)
                    
                    # Normalize and create scaled scores
                    low_normalized_perturbed = torch.nn.functional.normalize(current_scores_low_perturbed, p=2, dim=1)
                    high_normalized_perturbed = torch.nn.functional.normalize(current_scores_high_perturbed, p=2, dim=1)
                    
                    current_scores_low_perturbed_scaled = low_normalized_perturbed * torch.tensor(low_perturbed_norms_scaled, device=self.device).unsqueeze(1)
                    current_scores_high_perturbed_scaled = high_normalized_perturbed * torch.tensor(high_perturbed_norms_scaled, device=self.device).unsqueeze(1)

                    # ============ DISTANCE METRICS ============
                    
   

                    # Step 2: Normalize score vectors
                    core_scores_normalized = F.normalize(core_scores, p=2, dim=1)         # [n_samples, d]
                    neighbor_scores_normalized = F.normalize(neighbor_scores, p=2, dim=2) # [n_samples, 3, d]

                    # Step 3: Expand core scores to match neighbor shape
                    core_scores_expanded = core_scores_normalized.unsqueeze(1).expand(-1, 3, -1)  # [n_samples, 3, d]

                    # Step 4: Compute cosine similarity
                    cosine_similarities = (core_scores_expanded * neighbor_scores_normalized).sum(dim=2)  # [n_samples, 3]
                    

                    core_scores_expanded = core_scores.unsqueeze(1).expand(-1, 3, -1)             # [n_samples, 3, d]
                    dot_products = (core_scores_expanded * neighbor_scores).sum(dim=2)            # [n_samples, 3]

                    # Step 3: Compute squared norms of core scores (denominator)
                    core_norm_sq = (core_scores ** 2).sum(dim=1, keepdim=True)                    # [n_samples, 1]
                    core_norm_sq_expanded = core_norm_sq.expand(-1, 3)                            # [n_samples, 3]

                    # Step 4: Compute projection ratio
                    projection_ratios = dot_products / (core_norm_sq_expanded + 1e-8)             
                    
                    
                    cosine_mean_list.append(cosine_similarities.mean().item())
                    cosine_std_list.append(cosine_similarities.std().item())
                    proj_mean_list.append(projection_ratios.mean().item())
                    proj_std_list.append(projection_ratios.std().item())
                    
                    for L in [cosine_mean_list, cosine_std_list, proj_mean_list, proj_std_list]:
                        if len(L) > number_of_samples:
                            L.pop(0)
                    
                    
                    # 1. NORM CALCULATIONS
                    # Norm sums for each group
                    norm_sum_low = torch.mean(current_scores_low_norms).item()
                    norm_sum_high = torch.mean(current_scores_high_norms).item()
                    norm_sum_low_perturbed = torch.mean(current_scores_low_perturbed_norms).item()
                    norm_sum_high_perturbed = torch.mean(current_scores_high_perturbed_norms).item()
                    
                    # Track norm sums
                    norm_sum_list_low.append(norm_sum_low)
                    norm_sum_list_high.append(norm_sum_high)
                    norm_sum_list_low_perturbed.append(norm_sum_low_perturbed)
                    norm_sum_list_high_perturbed.append(norm_sum_high_perturbed)
                    
                    # Maintain window size
                    if len(norm_sum_list_low) > number_of_samples:
                        norm_sum_list_low = norm_sum_list_low[1:]
                        norm_sum_list_high = norm_sum_list_high[1:]
                        norm_sum_list_low_perturbed = norm_sum_list_low_perturbed[1:]
                        norm_sum_list_high_perturbed = norm_sum_list_high_perturbed[1:]
                    
                    # Norm ratios
                    norm_ratio = norm_sum_low / norm_sum_high if norm_sum_high != 0 else 0
                    norm_ratio_perturbed = norm_sum_low_perturbed / norm_sum_high_perturbed if norm_sum_high_perturbed != 0 else 0
                    
                    # Average norm sums over window
                    avg_norm_sum_low = np.mean(norm_sum_list_low)
                    avg_norm_sum_high = np.mean(norm_sum_list_high)
                    avg_norm_sum_low_perturbed = np.mean(norm_sum_list_low_perturbed)
                    avg_norm_sum_high_perturbed = np.mean(norm_sum_list_high_perturbed)
                    
                    # Average norm ratios
                    avg_norm_ratio = avg_norm_sum_low / avg_norm_sum_high if avg_norm_sum_high != 0 else 0
                    avg_norm_ratio_perturbed = avg_norm_sum_low_perturbed / avg_norm_sum_high_perturbed if avg_norm_sum_high_perturbed != 0 else 0
                    

                    # 2. EUCLIDEAN DISTANCES (HIGH DIMENSIONAL)
                    
                    # Function to calculate pairwise euclidean distances
                    def calculate_pairwise_euclidean(vectors):
                        distances = torch.cdist(vectors, vectors, p=2)
                        mask = torch.triu(torch.ones(distances.shape[0], distances.shape[0]), diagonal=1).bool()
                        return distances[mask]
                    
                    # Intra-group euclidean distances
                    euclidean_distances_low = calculate_pairwise_euclidean(current_scores_low)
                    euclidean_distances_high = calculate_pairwise_euclidean(current_scores_high)
                    euclidean_distances_low_scaled = calculate_pairwise_euclidean(current_scores_low_scaled)
                    euclidean_distances_high_scaled = calculate_pairwise_euclidean(current_scores_high_scaled)
                    
                    # Inter-group euclidean distances
                    inter_euclidean_distances = torch.cdist(current_scores_low, current_scores_high, p=2)
                    inter_euclidean_distances_scaled = torch.cdist(current_scores_low_scaled, current_scores_high_scaled, p=2)
                    
                    # Euclidean distance statistics
                    euclidean_stats_low = torch.mean(euclidean_distances_low).item() if len(euclidean_distances_low) > 0 else 0
                    euclidean_stats_high = torch.mean(euclidean_distances_high).item() if len(euclidean_distances_high) > 0 else 0
                    
                    euclidean_stats_low_scaled = torch.mean(euclidean_distances_low_scaled).item() if len(euclidean_distances_low_scaled) > 0 else 0
                    euclidean_stats_high_scaled = torch.mean(euclidean_distances_high_scaled).item() if len(euclidean_distances_high_scaled) > 0 else 0
                    euclidean_std_stats_low_scaled = torch.std(euclidean_distances_low_scaled).item() if len(euclidean_distances_low_scaled) > 0 else 0
                    euclidean_std_stats_high_scaled = torch.std(euclidean_distances_high_scaled).item() if len(euclidean_distances_high_scaled) > 0 else 0
                    
                    euclidean_stats_low_scaled_list.append(euclidean_stats_low_scaled)
                    euclidean_stats_high_scaled_list.append(euclidean_stats_high_scaled)
                    euclidean_std_stats_low_scaled_list.append(euclidean_std_stats_low_scaled)
                    euclidean_std_stats_high_scaled_list.append(euclidean_std_stats_high_scaled)
                    
                    if len(euclidean_stats_low_scaled_list) > number_of_samples:
                        euclidean_stats_low_scaled_list = euclidean_stats_low_scaled_list[1:]
                        euclidean_stats_high_scaled_list = euclidean_stats_high_scaled_list[1:]
                        euclidean_std_stats_low_scaled_list = euclidean_std_stats_low_scaled_list[1:]
                        euclidean_std_stats_high_scaled_list = euclidean_std_stats_high_scaled_list[1:]
                    
                    euclidean_stats_inter = torch.mean(inter_euclidean_distances).item()
                    euclidean_stats_inter_scaled = torch.mean(inter_euclidean_distances_scaled).item()
                    
                    # Intra-group euclidean distances (perturbed)
                    euclidean_distances_low_perturbed_scaled = calculate_pairwise_euclidean(current_scores_low_perturbed_scaled)
                    euclidean_distances_high_perturbed_scaled = calculate_pairwise_euclidean(current_scores_high_perturbed_scaled)

                    # Inter-group euclidean distances (perturbed)
                    inter_euclidean_distances_perturbed_scaled = torch.cdist(current_scores_low_perturbed_scaled, current_scores_high_perturbed_scaled, p=2)

                    # Euclidean distance statistics (perturbed)
                    euclidean_stats_low_perturbed_scaled = torch.mean(euclidean_distances_low_perturbed_scaled).item() if len(euclidean_distances_low_perturbed_scaled) > 0 else 0
                    euclidean_stats_high_perturbed_scaled = torch.mean(euclidean_distances_high_perturbed_scaled).item() if len(euclidean_distances_high_perturbed_scaled) > 0 else 0
                    euclidean_std_stats_low_perturbed_scaled = torch.std(euclidean_distances_low_perturbed_scaled).item() if len(euclidean_distances_low_perturbed_scaled) > 0 else 0
                    euclidean_std_stats_high_perturbed_scaled = torch.std(euclidean_distances_high_perturbed_scaled).item() if len(euclidean_distances_high_perturbed_scaled) > 0 else 0

                    # Append to tracking lists
                    euclidean_stats_low_perturbed_scaled_list.append(euclidean_stats_low_perturbed_scaled)
                    euclidean_stats_high_perturbed_scaled_list.append(euclidean_stats_high_perturbed_scaled)
                    euclidean_std_stats_low_perturbed_scaled_list.append(euclidean_std_stats_low_perturbed_scaled)
                    euclidean_std_stats_high_perturbed_scaled_list.append(euclidean_std_stats_high_perturbed_scaled)

                    # Maintain fixed-length history
                    if len(euclidean_stats_low_perturbed_scaled_list) > number_of_samples:
                        euclidean_stats_low_perturbed_scaled_list = euclidean_stats_low_perturbed_scaled_list[1:]
                        euclidean_stats_high_perturbed_scaled_list = euclidean_stats_high_perturbed_scaled_list[1:]
                        euclidean_std_stats_low_perturbed_scaled_list = euclidean_std_stats_low_perturbed_scaled_list[1:]
                        euclidean_std_stats_high_perturbed_scaled_list = euclidean_std_stats_high_perturbed_scaled_list[1:]

                    # Mean of inter-group distances (perturbed)
                    euclidean_stats_inter_perturbed_scaled = torch.mean(inter_euclidean_distances_perturbed_scaled).item()
                    
                    # 4. TEMPORAL EUCLIDEAN DISTANCES (current vs previous)
                    if prev_scores_low is not None:
                        # Calculate euclidean distances between current and previous scores
                        temporal_euclidean_low = []
                        temporal_euclidean_high = []
                        
                        for i in range(current_scores_low.shape[0]):
                            dist = torch.norm(current_scores_low[i] - prev_scores_low[i], p=2).item()
                            temporal_euclidean_low.append(dist)
                        
                        for i in range(current_scores_high.shape[0]):
                            dist = torch.norm(current_scores_high[i] - prev_scores_high[i], p=2).item()
                            temporal_euclidean_high.append(dist)
                        
                        avg_temporal_euclidean_low = np.mean(temporal_euclidean_low)
                        avg_temporal_euclidean_high = np.mean(temporal_euclidean_high)
                        
                        euclidean_temporal_list_low.append(avg_temporal_euclidean_low)
                        euclidean_temporal_list_high.append(avg_temporal_euclidean_high)
                        
                        if len(euclidean_temporal_list_low) > number_of_samples:
                            euclidean_temporal_list_low = euclidean_temporal_list_low[1:]
                            euclidean_temporal_list_high = euclidean_temporal_list_high[1:]
                    
                    # 6. TEMPORAL EUCLIDEAN DISTANCES FOR SCALED SCORES
                    if prev_scores_low_scaled is not None:
                        temporal_euclidean_low_scaled = []
                        temporal_euclidean_high_scaled = []
                        
                        for i in range(current_scores_low_scaled.shape[0]):
                            dist = torch.norm(current_scores_low_scaled[i] - prev_scores_low_scaled[i], p=2).item()
                            temporal_euclidean_low_scaled.append(dist)
                        
                        for i in range(current_scores_high_scaled.shape[0]):
                            dist = torch.norm(current_scores_high_scaled[i] - prev_scores_high_scaled[i], p=2).item()
                            temporal_euclidean_high_scaled.append(dist)
                        
                        avg_temporal_euclidean_low_scaled = np.mean(temporal_euclidean_low_scaled)
                        avg_temporal_euclidean_high_scaled = np.mean(temporal_euclidean_high_scaled)
                        
                        euclidean_temporal_list_low_scaled.append(avg_temporal_euclidean_low_scaled)
                        euclidean_temporal_list_high_scaled.append(avg_temporal_euclidean_high_scaled)
                        
                        if len(euclidean_temporal_list_low_scaled) > number_of_samples:
                            euclidean_temporal_list_low_scaled = euclidean_temporal_list_low_scaled[1:]
                            euclidean_temporal_list_high_scaled = euclidean_temporal_list_high_scaled[1:]
                    else:
                        avg_temporal_euclidean_low_scaled = 0
                        avg_temporal_euclidean_high_scaled = 0
                        
                    if prev_scores_low_perturbed_scaled is not None:
                        temporal_euclidean_low_perturbed_scaled = []
                        temporal_euclidean_high_perturbed_scaled = []

                        for i in range(current_scores_low_perturbed_scaled.shape[0]):
                            dist = torch.norm(current_scores_low_perturbed_scaled[i] - prev_scores_low_perturbed_scaled[i], p=2).item()
                            temporal_euclidean_low_perturbed_scaled.append(dist)

                        for i in range(current_scores_high_perturbed_scaled.shape[0]):
                            dist = torch.norm(current_scores_high_perturbed_scaled[i] - prev_scores_high_perturbed_scaled[i], p=2).item()
                            temporal_euclidean_high_perturbed_scaled.append(dist)

                        avg_temporal_euclidean_low_perturbed_scaled = np.mean(temporal_euclidean_low_perturbed_scaled)
                        avg_temporal_euclidean_high_perturbed_scaled = np.mean(temporal_euclidean_high_perturbed_scaled)

                        euclidean_temporal_list_low_perturbed_scaled.append(avg_temporal_euclidean_low_perturbed_scaled)
                        euclidean_temporal_list_high_perturbed_scaled.append(avg_temporal_euclidean_high_perturbed_scaled)

                        if len(euclidean_temporal_list_low_perturbed_scaled) > number_of_samples:
                            euclidean_temporal_list_low_perturbed_scaled = euclidean_temporal_list_low_perturbed_scaled[1:]
                            euclidean_temporal_list_high_perturbed_scaled = euclidean_temporal_list_high_perturbed_scaled[1:]
                    else:
                        avg_temporal_euclidean_low_perturbed_scaled = 0
                        avg_temporal_euclidean_high_perturbed_scaled = 0
                        
                    if len(neighbor_dist_mean_list)>=2:
                        wandb.log({
                            "neighbor_distance/euclidean_mean_roc": np.gradient(np.array(neighbor_dist_mean_list))[-1],
                            "neighbor_distance/euclidean_std_roc": np.gradient(np.array(neighbor_dist_std_list))[-1],
                        })
                        
                    if len(cosine_mean_list) > 1:
                        wandb.log({
                            "neighbor_cosine/cosine_similarities_mean_roc": np.gradient(np.array(cosine_mean_list))[-1],
                            "neighbor_cosine/cosine_similarities_std_roc": np.gradient(np.array(cosine_std_list))[-1],
                            "neighbor_cosine/projection_ratio_mean_roc": np.gradient(np.array(proj_mean_list))[-1],
                            "neighbor_cosine/projection_ratio_std_roc": np.gradient(np.array(proj_std_list))[-1],
                        })

                    # Log distance metrics including NEW Mahalanobis metrics
                    wandb.log({
                        "temporal_scaled/euclidean_temporal_list_low_scaled": np.mean(euclidean_temporal_list_low_scaled),
                        "temporal_scaled/euclidean_temporal_list_high_scaled": np.mean(euclidean_temporal_list_high_scaled),
                        "temporal_scaled/euclidean_temporal_list_low_scaled_std": np.std(euclidean_temporal_list_low_scaled),
                        "temporal_scaled/euclidean_temporal_list_high_scaled_std": np.std(euclidean_temporal_list_high_scaled),
                        
                        "neighbor_cosine/cosine_similarities_mean":cosine_similarities.mean().item(),
                        "neighbor_cosine/cosine_similarities_std":cosine_similarities.std().item(),
                        "neighbor_cosine/projection_ratio_mean":projection_ratios.mean().item(),
                        "neighbor_cosine/projection_ratio_std":projection_ratios.std().item(),
                        
                        
                        "neighbor_distance/euclidean_mean": np.mean(neighbor_dist_mean_list),
                        "neighbor_distance/euclidean_std": np.mean(neighbor_dist_std_list),
                        "neighbor_norm_diff/mean": norm_differences_pct.mean().item(),
                        "neighbor_norm_diff/std": norm_differences_pct.std().item(),
                        
                        
                        # Norm metrics
                        "norms/mean_low": norm_sum_low,
                        "norms/mean_high": norm_sum_high,
                        "norms/mean_low_perturbed": norm_sum_low_perturbed,
                        "norms/mean_high_perturbed": norm_sum_high_perturbed,
                        "norms/ratio_low_high": norm_ratio,
                        "norms/ratio_low_high_perturbed": norm_ratio_perturbed,
                        "norms/avg_mean_low": avg_norm_sum_low,
                        "norms/avg_mean_high": avg_norm_sum_high,
                        "norms/avg_mean_low_perturbed": avg_norm_sum_low_perturbed,
                        "norms/avg_mean_high_perturbed": avg_norm_sum_high_perturbed,
                        "norms/avg_ratio_low_high": avg_norm_ratio,
                        "norms/avg_ratio_low_high_perturbed": avg_norm_ratio_perturbed,
                        
                        # Euclidean distance metrics
                        "euclidean/intra_low_mean": euclidean_stats_low,
                        "euclidean/intra_high_mean": euclidean_stats_high,
                        "euclidean/intra_low_scaled_mean": np.mean(euclidean_stats_low_scaled_list),
                        "euclidean/intra_high_scaled_mean": np.mean(euclidean_stats_high_scaled_list),
                        "euclidean/intra_low_std_scaled_mean":np.mean(euclidean_std_stats_low_scaled_list),
                        "euclidean/intra_high_std_scaled_mean":np.mean(euclidean_std_stats_high_scaled_list),
                        "euclidean/inter_mean": euclidean_stats_inter,
                        "euclidean/inter_scaled_mean": euclidean_stats_inter_scaled,

                        # Perturbed versions
                        "euclidean_pert/intra_low_perturbed_scaled_mean": np.mean(euclidean_stats_low_perturbed_scaled_list),
                        "euclidean_pert/intra_high_perturbed_scaled_mean": np.mean(euclidean_stats_high_perturbed_scaled_list),
                        "euclidean_pert/intra_low_std_perturbed_scaled_mean": np.mean(euclidean_std_stats_low_perturbed_scaled_list),
                        "euclidean_pert/intra_high_std_perturbed_scaled_mean": np.mean(euclidean_std_stats_high_perturbed_scaled_list),
                        "euclidean_pert/inter_perturbed_scaled_mean": euclidean_stats_inter_perturbed_scaled,

                        # Temporal euclidean distances
                        "euclidean_temporal/low_scaled_mean": avg_temporal_euclidean_low_scaled,
                        "euclidean_temporal/high_scaled_mean": avg_temporal_euclidean_high_scaled,
                        
                        "euclidean_temporal_pert/low_perturbed_scaled_mean": np.mean(euclidean_temporal_list_low_perturbed_scaled),
                        "euclidean_temporal_pert/high_perturbed_scaled_mean": np.mean(euclidean_temporal_list_high_perturbed_scaled),
                        "euclidean_temporal_pert/low_perturbed_scaled_std": np.std(euclidean_temporal_list_low_perturbed_scaled),
                        "euclidean_temporal_pert/high_perturbed_scaled_std": np.std(euclidean_temporal_list_high_perturbed_scaled),
                        
                        # Differences and ratios (including NEW Mahalanobis comparisons)
                        "differences/euclidean_intra_low_vs_high": euclidean_stats_low - euclidean_stats_high,
                        "differences/euclidean_intra_low_vs_high_scaled": np.mean(euclidean_stats_low_scaled_list) - np.mean(euclidean_stats_high_scaled_list),
                        "differences/euclidean_intra_low_vs_high_scaled_std": np.mean(euclidean_std_stats_low_scaled_list) - np.mean(euclidean_std_stats_high_scaled_list),
                        "differences/temporal_euclidean_low_vs_high": np.mean(euclidean_temporal_list_low) - np.mean(euclidean_temporal_list_high),
                        "differences/temporal_euclidean_low_vs_high_scaled": np.mean(euclidean_temporal_list_low_scaled) - np.mean(euclidean_temporal_list_high_scaled),
                        
                        "epoch": epoch,
                        "current_sigma": self.annealed_sigma_list[current_sigma]
                    })
                    
                    # Update previous scores for next iteration
                    prev_scores_low = current_scores_low.clone()
                    prev_scores_low_perturbed = current_scores_low_perturbed.clone()
                    prev_scores_low_perturbed_scaled = current_scores_low_perturbed_scaled.clone()
                    prev_scores_high_perturbed_scaled = current_scores_high_perturbed_scaled.clone()
                    prev_scores_high = current_scores_high.clone()
                    prev_scores_high_perturbed = current_scores_high_perturbed.clone()
                    prev_scores_low_scaled = current_scores_low_scaled.clone()
                    prev_scores_high_scaled = current_scores_high_scaled.clone()

                # Continue with validation loss calculation
                val_loss = []
                self.model.eval()
                for x in val_loader:
                    x = x.to(self.device)
                    with torch.no_grad():
                        loss = self.loss_fn(self.model, x, current_sigma=self.annealed_sigma_list[current_sigma])
                    val_loss.append(loss.item())
                
                train_losses.append(np.mean(fold_train_loss))
                val_losses.append(np.mean(val_loss))

                if epoch % 5 == 0 or epoch == self.epochs - 1:
                    print(f"Epoch {epoch}, Fold {fold}, Train Loss: {np.mean(fold_train_loss)}, Val Loss: {np.mean(val_loss)}, current_sigma: {current_sigma:.6f}")   
                    wandb.log({
                        "epoch": epoch, 
                        "Train Loss": np.mean(fold_train_loss), 
                        "Val Loss": np.mean(val_loss)
                    })
                    if epoch > 100 and val_losses[-1] > min(val_losses[:-20]):
                        break
                    
                if epoch % 5 == 0:
                    score = self.predict_score(X_test)
                    indices = np.arange(len(Y_test))
                    p = low_density_anomalies(-score, len(indices[Y_test==1]))
                    f1_score = skm.f1_score(Y_test, p)
                    print('Sigma: ' + str(self.sigma))
                    print('F1 score: ' + str(f1_score))
                    result = utils.metric(y_true=Y_test, y_score=score)
                    print('AUCROC: ' + str(result['aucroc']))

                    # Add AUC-PR calculation
                    auc_pr = skm.average_precision_score(Y_test, score)
                    print('AUC-PR: ' + str(auc_pr))

                    wandb.log({
                        "f1_score": f1_score, 
                        "auc_roc": result['aucroc'],
                        "auc_pr": auc_pr,
                        'learning_rate': optimizer.param_groups[0]['lr']
                    })
                    

                if epoch % 10 == 0 and epoch > 20:
                    std_dispersion = abs(cosine_similarities.mean().item() - cosine_similarities.std().item())
                    score = self.predict_score(X_test)
                    indices = np.arange(len(Y_test))
                    p = low_density_anomalies(-score, len(indices[Y_test==1]))
                    f1_list.append(skm.f1_score(Y_test, p))
                    auc_list.append(result['aucroc'])
                    std_dispersion_list.append(std_dispersion)               

                current_sigma += 1
            fold += 1  # increment fold number
            break #### Only one fold

        score = self.predict_score(X_test)
        indices = np.arange(len(Y_test))
        p = low_density_anomalies(-score, len(indices[Y_test==1]))
        f1_score = skm.f1_score(Y_test, p)
        print('Sigma: ' + str(self.sigma))
        print('F1 score: ' + str(f1_score))
        result = utils.metric(y_true=Y_test, y_score=score)
        print('AUCROC: ' + str(result['aucroc']))
        wandb.log({"f1_score": f1_score, "auc_roc": result['aucroc'], 'learning_rate': optimizer.param_groups[0]['lr']})
        wandb.finish()

        result_dict = {}
        result_dict["epoch"] = np.argmin(std_dispersion_list)*10
        result_dict["f1"] = f1_list[np.argmin(std_dispersion_list)]
        result_dict["auc"] = auc_list[np.argmin(std_dispersion_list)]

        return self#, result_dict

    @torch.no_grad()
    def predict_score(self, X):
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        preds = []
        self.model.eval()
        for x in test_loader:
            x = x.to(self.device)
            
            pred = torch.norm(self.model(x), dim=-1)
            #pred = torch.mean(pred, dim=1)

            preds.append(pred.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        return preds
    
    @torch.no_grad()
    def predict_score_resiliance(self, X):
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        preds = []
        self.model.eval()
        for x in test_loader:
            x = x.to(self.device)
            z = torch.randn_like(x).requires_grad_()
            perturbed_x = x + z * 0.5
            
            pred = self.model(perturbed_x)
            
            diff = z + pred
            
            MSE = torch.mean(diff ** 2, dim=-1)
            
            #pred = torch.mean(pred, dim=1)

            preds.append(MSE.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        return preds
    
    @torch.no_grad()
    def score_norm(self, X):
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        preds = []
        self.model.eval()
        for x in test_loader:
            x = x.to(self.device)
            # predict the timestep based on x, or the probability of each class for the classification
            pred = torch.norm(self.model(x), dim=-1)
            #pred = torch.mean(pred, dim=1)
            preds.append(pred.detach().cpu().numpy())
        preds = np.mean(np.concatenate(preds, axis=0))
        return preds
