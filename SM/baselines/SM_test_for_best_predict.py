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
from torch.optim import Adam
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
from itertools import product

from adbench.myutils import Utils
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast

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
        
        self.mlp = (nn.Sequential(nn.SiLU(), nn.Linear(d_emb, d_main)))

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
        
        self.network = nn.Sequential(*layers)
        
        # Time embedding MLP (keeping for compatibility with diffusion model)
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(d_emb, d_hidden))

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
            activation='ReLU',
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

class ScoreMatching_test_for_best_predict():
    def __init__(self, seed=0, model_name = "ScoreMatching",  dataset="Not_specified", sigma=0.1,
                 epochs = 2000, batch_size = 128, lr = 1e-3, weight_decay = 0, n_splits=5, device = None,
                 noise_scale=[0.001,0.005,0.01,0.05,0.1,0.2,0.4,0.6,0.9],  # Updated sigma list
                 annealing_type="linear", dispersion_stability_threshold=1.0, min_epochs_per_sigma=100,
                 max_epochs_per_sigma=300):  # New parameter for timeout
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
        
        self.evaluate_sigma = 0.1
        
        # Updated sigma list - use the provided discrete values
        self.sigma_list = noise_scale
        
        # Dispersion stabilization parameters
        self.dispersion_stability_threshold = dispersion_stability_threshold
        self.min_epochs_per_sigma = min_epochs_per_sigma
        self.max_epochs_per_sigma = max_epochs_per_sigma  # New timeout parameter

    def select_low_knn_density_points(self, X_train_fold, k=5):
        """
        Select points with low KNN density from the training set.
        
        Args:
            X_train_fold: Training data array
            k: Number of nearest neighbors for density calculation
        
        Returns:
            indices: Indices of selected low-density points
            samples: The actual selected samples
        """
        n_samples = max(len(X_train_fold), 2000)
        n_samples = min(n_samples, len(X_train_fold))  # Don't exceed dataset size
        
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
        low_density_indices = np.argsort(mean_distances)[-n_samples:]
        
        return low_density_indices
        
    def check_dispersion_stability(self, dispersion_list, min_length=15):
        """
        Check if angular dispersion has stabilized based on variance of recent values.
        
        Args:
            dispersion_list: List of recent angular dispersion values
            min_length: Minimum number of values needed to check stability
            
        Returns:
            bool: True if dispersion is stable, False otherwise
        """
        if len(dispersion_list) < min_length:
            return False
            
        # Calculate coefficient of variation (std/mean) for recent values
        recent_values = dispersion_list[-min_length:]
        mean_val = np.mean(recent_values)
        std_val = np.std(recent_values)
        
        if mean_val == 0:
            return True  # If mean is zero, consider it stable
            
        # coefficient_of_variation = std_val / mean_val
        coefficient_of_variation = np.max(recent_values) - np.min(recent_values)
        # Consider stable if coefficient of variation is below threshold
        return coefficient_of_variation < self.dispersion_stability_threshold
        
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
    
    def loss_fn(self, scorenet, samples, current_sigma=0.01):
        perturbed_samples = samples + torch.randn_like(samples) * current_sigma
        target = - 1 / (current_sigma ** 2) * (perturbed_samples - samples)
        scores = scorenet(perturbed_samples)
        target = target.view(target.shape[0], -1)
        scores = scores.view(scores.shape[0], -1)
        loss = 1 / 2. * ((scores - target) ** 2).sum(dim=-1).mean(dim=0)
        return loss

    def fit(self, X_train, y_train=None, X_test=None, Y_test=None):
        kfold = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        fold = 0
        train_losses = []
        val_losses = []

        run = wandb.init(
            project="best predict_test_with_angular_dispersion",    # Specify your project
            config={                         # Track hyperparameters and metadata
                "learning_rate": self.lr,
                "epochs": self.epochs,
                "weight_decay": self.weight_decay,
                "sigma": self.sigma,
                "sigma_list": self.sigma_list,  # Log the sigma list
                "batch_size" : self.batch_size,
                "random_point_selection": "Use low density points (outliers) to compute change in direction",
                "dataset": self.dataset,
                "objective": "Dispersion with Stability and Timeout",
                "evaluate_sigma": self.evaluate_sigma,
                "dispersion_stability_threshold": self.dispersion_stability_threshold,
                "min_epochs_per_sigma": self.min_epochs_per_sigma,
                "max_epochs_per_sigma": self.max_epochs_per_sigma  # Log the new parameter

            },
            name=f"DSM_sigma_timeout--dataset:{self.dataset} "
        )

        for train_index, val_index in kfold.split(X_train):
            X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
            train_loader = DataLoader(torch.from_numpy(X_train_fold).float(), batch_size=self.batch_size, shuffle=True, drop_last=True)
            val_loader = DataLoader(torch.from_numpy(X_val_fold).float(), batch_size=self.batch_size, shuffle=False, drop_last=False)

            if self.model is None:  # Initialize the model only once
                params = {
                        "n_layers": 3,        # Number of hidden layers
                        "d_hidden": 64,      # Hidden dimension
                        "dropout": 0.0,      # Dropout rate
                }
                self.model = FeedForwardDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)

            optimizer = Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', 0.5, 40)
            
            # Add warm-up parameters
            warmup_epochs = 100
            warmup_factor = 0.01  # Start at 1% of target learning rate

            # Initialize tracking variables for direction changes
            np.random.seed(42)
            random_indices = np.random.choice(len(X_train_fold), size=min(2000,len(X_train_fold)-2), replace=False)
            random_samples = torch.from_numpy(X_train_fold[random_indices]).float().to(self.device)
            prev_scores = None
            prev_scores_perturbed = None

            current_sigma_idx = 0  # Index into sigma_list
            epoch = 0
            epochs_at_current_sigma = 0
            
            # Initialize tracking lists for angular dispersion
            angular_dispersion_list = []
            angular_dispersion_list_perturbed = []
            
            number_of_samples = 20

            while True:
                epoch += 1
                epochs_at_current_sigma += 1

                # Apply warm-up learning rate
                if epoch <= warmup_epochs:
                    warmup_lr = self.lr * (warmup_factor + (1.0 - warmup_factor) * (epoch - 1) / (warmup_epochs - 1))
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = warmup_lr

                # Check if we've gone through all sigma values
                if current_sigma_idx >= len(self.sigma_list):
                    print("Completed training with all sigma values.")
                    break
                
                current_sigma_value = self.sigma_list[current_sigma_idx]
                
                self.model.train()
                fold_train_loss = []
            
                for x in train_loader:
                    x = x.to(self.device)
                    optimizer.zero_grad()
                    loss = self.loss_fn(self.model, x, current_sigma=current_sigma_value)
                    loss.backward()
                    optimizer.step()
                    fold_train_loss.append(loss.item())

                # Calculate direction changes for both original and perturbed samples
                self.model.eval()
                with torch.no_grad():
                    # Original approach
                    current_scores = self.model(random_samples)  # Shape: [N, d_in]
                    
                    # Perturbed approach
                    perturbed_random_samples = random_samples + torch.randn_like(random_samples) * current_sigma_value
                    current_scores_perturbed = self.model(perturbed_random_samples)  # Shape: [N, d_in]
                    
                    # Process original scores for angular dispersion
                    if prev_scores is not None:
                        # Calculate angular dispersion for original scores
                        current_scores_normalized = torch.nn.functional.normalize(current_scores, p=2, dim=1)
                        mean_direction = torch.mean(current_scores_normalized, dim=0)
                        mean_direction_normalized = torch.nn.functional.normalize(mean_direction.unsqueeze(0), p=2, dim=1)
                        
                        # Calculate angles from mean direction for each vector
                        angles_from_mean = []
                        for i in range(current_scores.shape[0]):
                            cos_sim_mean = torch.nn.functional.cosine_similarity(
                                current_scores_normalized[i].unsqueeze(0),
                                mean_direction_normalized,
                                dim=1
                            ).item()
                            angle_from_mean = np.arccos(np.clip(cos_sim_mean, -1, 1)) * 180 / np.pi
                            angles_from_mean.append(angle_from_mean)
                        
                        # Calculate Angular Dispersion for original scores
                        angular_dispersion = np.std(angles_from_mean)
                        angular_dispersion_list.append(angular_dispersion)
                        
                        if len(angular_dispersion_list) > number_of_samples:
                            angular_dispersion_list = angular_dispersion_list[1:]

                    # Process perturbed scores for angular dispersion
                    if prev_scores_perturbed is not None:
                        # Calculate angular dispersion for perturbed scores
                        current_scores_perturbed_normalized = torch.nn.functional.normalize(current_scores_perturbed, p=2, dim=1)
                        mean_direction_perturbed = torch.mean(current_scores_perturbed_normalized, dim=0)
                        mean_direction_perturbed_normalized = torch.nn.functional.normalize(mean_direction_perturbed.unsqueeze(0), p=2, dim=1)
                        
                        angles_from_mean_perturbed = []
                        for i in range(current_scores_perturbed.shape[0]):
                            cos_sim_mean_perturbed = torch.nn.functional.cosine_similarity(
                                current_scores_perturbed_normalized[i].unsqueeze(0),
                                mean_direction_perturbed_normalized,
                                dim=1
                            ).item()
                            angle_from_mean_perturbed = np.arccos(np.clip(cos_sim_mean_perturbed, -1, 1)) * 180 / np.pi
                            angles_from_mean_perturbed.append(angle_from_mean_perturbed)
                        
                        angular_dispersion_perturbed = np.std(angles_from_mean_perturbed)
                        angular_dispersion_list_perturbed.append(angular_dispersion_perturbed)
                        
                        if len(angular_dispersion_list_perturbed) > number_of_samples:
                            angular_dispersion_list_perturbed = angular_dispersion_list_perturbed[1:]

                        # Log angular dispersion metrics when we have enough samples
                        if len(angular_dispersion_list) >= number_of_samples and len(angular_dispersion_list_perturbed) >= number_of_samples:
                            
                            # Calculate difference metrics (perturbed - unperturbed)
                            diff_angular_dispersion = np.mean(angular_dispersion_list_perturbed) - np.mean(angular_dispersion_list)
                            diff_std_angular_dispersion = np.std(angular_dispersion_list_perturbed) - np.std(angular_dispersion_list)
                            
                            # Calculate relative differences (percentage change)
                            rel_diff_angular_dispersion = (diff_angular_dispersion / np.mean(angular_dispersion_list)) * 100 if np.mean(angular_dispersion_list) != 0 else 0
                            rel_diff_std_angular_dispersion = (diff_std_angular_dispersion / np.std(angular_dispersion_list)) * 100 if np.std(angular_dispersion_list) != 0 else 0
                            
                            wandb.log({
                                # Original angular dispersion metrics
                                "direction_change/angular_dispersion": np.mean(angular_dispersion_list),
                                "direction_change/std_angular_dispersion": np.std(angular_dispersion_list),
                                
                                # Perturbed angular dispersion metrics
                                "direction_change_perturbed/angular_dispersion": np.mean(angular_dispersion_list_perturbed),
                                "direction_change_perturbed/std_angular_dispersion": np.std(angular_dispersion_list_perturbed),
                                
                                # Difference metrics
                                "difference_metrics/diff_angular_dispersion": diff_angular_dispersion,
                                "difference_metrics/diff_std_angular_dispersion": diff_std_angular_dispersion,
                                
                                # Relative difference metrics
                                "relative_difference_metrics/rel_diff_angular_dispersion_pct": rel_diff_angular_dispersion,
                                "relative_difference_metrics/rel_diff_std_angular_dispersion_pct": rel_diff_std_angular_dispersion,
                                
                                "epoch": epoch,
                                "current_sigma": current_sigma_value,
                                "current_sigma_idx": current_sigma_idx,
                                "epochs_at_current_sigma": epochs_at_current_sigma
                            })
                    
                    # Update previous scores for next iteration
                    prev_scores = current_scores.clone()
                    prev_scores_perturbed = current_scores_perturbed.clone()

                # Continue with validation loss calculation
                val_loss = []
                self.model.eval()
                for x in val_loader:
                    x = x.to(self.device)
                    with torch.no_grad():
                        loss = self.loss_fn(self.model, x, current_sigma=current_sigma_value)
                    val_loss.append(loss.item())
                
                # Only apply ReduceLROnPlateau scheduler after warm-up is complete
                # if epoch > warmup_epochs:
                #     scheduler.step(np.mean(val_loss))
                
                train_losses.append(np.mean(fold_train_loss))
                val_losses.append(np.mean(val_loss))

                if epoch % 5 == 0 or epoch == self.epochs - 1:
                    print(f"Epoch {epoch}, Fold {fold}, Train Loss: {np.mean(fold_train_loss)}, Val Loss: {np.mean(val_loss)}, current_sigma: {current_sigma_value:.6f}, epochs_at_sigma: {epochs_at_current_sigma}")   
                    wandb.log({
                        "epoch": epoch, 
                        "Train Loss": np.mean(fold_train_loss), 
                        "Val Loss": np.mean(val_loss)
                    })
                    
                if epoch % 5 == 0:
                    score = self.predict_score(X_test)
                    indices = np.arange(len(Y_test))
                    p = low_density_anomalies(-score, len(indices[Y_test==1]))
                    f1_score = skm.f1_score(Y_test, p)
                    print('Sigma: ' + str(current_sigma_value))
                    print('F1 score: ' + str(f1_score))
                    result = utils.metric(y_true=Y_test, y_score=score)
                    print('AUCROC: ' + str(result['aucroc']))

                    # Add AUC-PR calculation
                    auc_pr = skm.average_precision_score(Y_test, score)
                    print('AUC-PR: ' + str(auc_pr))

                    wandb.log({
                        "norm/f1_score": f1_score, 
                        "norm/auc_roc": result['aucroc'],
                        "norm/auc_pr": auc_pr,
                        'norm/learning_rate': optimizer.param_groups[0]['lr']
                    })

                # Check if we should move to next sigma
                should_advance_sigma = False
                advancement_reason = ""
                
                # Check timeout condition first
                if epochs_at_current_sigma >= self.max_epochs_per_sigma:
                    should_advance_sigma = True
                    advancement_reason = "timeout"
                    print(f"Timeout reached for sigma {current_sigma_value:.6f} after {epochs_at_current_sigma} epochs. Moving to next sigma.")
                
                # If not timeout, check stability (only if minimum epochs met and we have enough data)
                elif (epochs_at_current_sigma >= self.min_epochs_per_sigma and 
                      len(angular_dispersion_list) >= 10):
                    
                    # Check if angular dispersion has stabilized
                    is_stable = self.check_dispersion_stability(angular_dispersion_list)
                    
                    # Also check perturbed dispersion stability if available
                    is_perturbed_stable = True
                    if len(angular_dispersion_list_perturbed) >= 10:
                        is_perturbed_stable = self.check_dispersion_stability(angular_dispersion_list_perturbed)
                    
                    if is_stable and is_perturbed_stable:
                        should_advance_sigma = True
                        advancement_reason = "stability"
                        print(f"Angular dispersion stabilized at sigma {current_sigma_value:.6f} after {epochs_at_current_sigma} epochs. Moving to next sigma.")
                
                # Log advancement information
                if should_advance_sigma:
                    wandb.log({
                        "sigma_advancement/advancement_reason": advancement_reason,
                        "sigma_advancement/advanced_at_epoch": epoch,
                        "sigma_advancement/epochs_at_sigma": epochs_at_current_sigma,
                        "sigma_advancement/sigma_value": current_sigma_value,
                        "sigma_advancement/sigma_index": current_sigma_idx,
                        "sigma_advancement/final_dispersion": np.mean(angular_dispersion_list) if angular_dispersion_list else 0,
                        "sigma_advancement/final_dispersion_perturbed": np.mean(angular_dispersion_list_perturbed) if angular_dispersion_list_perturbed else 0
                    })
                
                # Advance to next sigma if conditions are met
                if should_advance_sigma:
                    current_sigma_idx += 1
                    epochs_at_current_sigma = 0
                    # Reset dispersion tracking for new sigma
                    angular_dispersion_list = []
                    angular_dispersion_list_perturbed = []
                    
                # Safety check to prevent infinite loop
                if epoch >= self.epochs:
                    print(f"Reached maximum epochs ({self.epochs}). Stopping training.")
                    break

            fold += 1  # increment fold number
            break #### Only one fold

        score = self.predict_score(X_test)
        indices = np.arange(len(Y_test))
        p = low_density_anomalies(-score, len(indices[Y_test==1]))
        f1_score = skm.f1_score(Y_test, p)
        print('Final Sigma: ' + str(current_sigma_value))
        print('Final F1 score: ' + str(f1_score))
        result = utils.metric(y_true=Y_test, y_score=score)
        print('Final AUCROC: ' + str(result['aucroc']))
        
        wandb.log({
            "final/f1_score": f1_score, 
            "final/auc_roc": result['aucroc'], 
            "final/learning_rate": optimizer.param_groups[0]['lr'],
            "final/total_epochs": epoch,
            "final/final_sigma_index": current_sigma_idx,
            "final/completed_all_sigmas": current_sigma_idx >= len(self.sigma_list)
        })
        wandb.finish()

        return self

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
            perturbed_x = x + z * self.evaluate_sigma
            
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