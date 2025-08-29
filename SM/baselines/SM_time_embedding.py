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

# NEW: Time embedding functions
def get_timestep_embedding(timesteps, embedding_dim):
    """
    Create sinusoidal timestep embeddings.
    
    Args:
        timesteps: a 1-D Tensor of N indices, one per batch element.
                   These may be fractional.
        embedding_dim: the dimension of the output.
        
    Returns:
        an [N x embedding_dim] Tensor of positional embeddings.
    """
    assert len(timesteps.shape) == 1
    
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    
    if embedding_dim % 2 == 1:  # zero pad
        emb = torch.nn.functional.pad(emb, (0, 1))
    
    return emb

def sigma_to_t(sigma, sigma_min=0.01, sigma_max=1.0):
    """
    Convert sigma values to timestep values for embedding.
    
    Args:
        sigma: Current sigma value(s)
        sigma_min: Minimum sigma value
        sigma_max: Maximum sigma value
        
    Returns:
        Normalized timestep values
    """
    # Normalize sigma to [0, 1] range, then scale to [0, 1000] for embedding
    if isinstance(sigma, (int, float)):
        sigma = torch.tensor(sigma)
    
    # Clamp sigma to valid range
    sigma = torch.clamp(sigma, sigma_min, sigma_max)
    
    # Normalize to [0, 1]
    t_normalized = (sigma - sigma_min) / (sigma_max - sigma_min)
    
    # Scale to [0, 1000] for timestep embedding
    t = t_normalized * 1000.0
    
    return t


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
        
        # Time embedding MLP
        self.mlp = nn.Sequential(
            nn.SiLU(), 
            nn.Linear(d_emb, d_main)
        )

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
            d_emb: the time embedding size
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

    def forward(self, x, time_emb) -> Tensor:
        x = x.float()
        x = self.first_layer(x)
        
        # Add time embedding
        time_emb = self.mlp(time_emb)
        x = x + time_emb  # Add time embedding to input
        
        x = self.blocks(x)
        x = self.head(x)
        return x

class ResNetDiffusion(nn.Module):
    def __init__(self, d_in, num_classes, rtdl_params, sigma=0.1, sigma_min=0.01, sigma_max=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.sigma = sigma
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        rtdl_params['d_in'] = d_in
        rtdl_params['d_out'] = d_in
        rtdl_params['d_emb'] = 128
        self.resnet = ResNet.make_baseline(**rtdl_params)
        
    def forward(self, x, current_sigma=None):
        # Use current_sigma if provided, otherwise use self.sigma
        sigma_to_use = current_sigma if current_sigma is not None else self.sigma
        
        # Convert sigma to timestep
        if isinstance(sigma_to_use, (int, float)):
            # Create tensor with same batch size as input
            batch_size = x.shape[0]
            t = torch.full((batch_size,), sigma_to_use, device=x.device, dtype=torch.float32)
        else:
            t = sigma_to_use
        
        # Convert sigma values to timestep values
        timesteps = sigma_to_t(t, self.sigma_min, self.sigma_max)
        
        # Create timestep embeddings
        time_emb = get_timestep_embedding(timesteps, self.resnet.mlp[1].in_features)
        
        return self.resnet(x, time_emb)

class ScoreMatching_time_embedding():
    def __init__(self, seed=0, model_name = "ScoreMatching",  dataset="Not_specified", sigma=0.1,
                 epochs = 500, batch_size = 64, lr = 1e-4, weight_decay = 5e-5, n_splits=5, device = None,noise_scale=[2,1.5,1.2,1.0,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]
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
        
        # Annealing parameters
        self.initial_sigma = sigma
        self.min_sigma = sigma * 0.01  # Minimum sigma will be 1% of initial
        self.annealing_type = annealing_type # Can be "exponential", "linear", or "cosine"
        self.estimated_epoch = epochs
        self.annealed_sigma_list = [ self.get_annealed_sigma(i)  for i in range(self.epochs)]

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
        n_samples = min(len(X_train_fold) // 2, 1000)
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
            growth_rate = math.log(self.initial_sigma / self.min_sigma)
            current_sigma = self.min_sigma * math.exp(growth_rate * progress)
            
        elif self.annealing_type == "linear":
            # Linear growth
            current_sigma = self.min_sigma + (self.initial_sigma - self.min_sigma) * progress
            
        elif self.annealing_type == "cosine":
            # Cosine annealing (inverted)
            current_sigma = self.min_sigma + 0.5 * (self.initial_sigma - self.min_sigma) * (1 - math.cos(math.pi * progress))
            
        else:
            # Default to no annealing (starts at min_sigma)
            current_sigma = self.min_sigma
            
        return current_sigma
        
    def loss_fn(self, model, x, current_sigma=None):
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
        
        # Pass current_sigma to the model for time embedding
        score = model(perturbed_x, current_sigma=sigma_to_use)
        
        loss = sigma_to_use**2 * torch.mean(torch.sum((score - z/sigma_to_use**2)**2, dim=1))

        return loss

    def fit(self, X_train, y_train=None, X_test=None, Y_test=None):
        kfold = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        fold = 0
        train_losses = []
        val_losses = []

        run = wandb.init(
            project=self.__class__.__name__,    # Specify your project
            config={                         # Track hyperparameters and metadata
                "learning_rate": self.lr,
                "epochs": self.epochs,
                "weight_decay": self.weight_decay,
                "sigma": self.sigma,
                "initial_sigma": self.initial_sigma,
                "min_sigma": self.min_sigma,
                "annealing_type": self.annealing_type,
                "Experiment": "Use low density points (outliers) to compute change in direction with TIME EMBEDDING",
                # "Experiment": "Use all points to compute change in direction, with change in angle dispersion",
                "dataset": self.dataset,
                "objective": "DSM_target_real_with_time_embedding"
                

            },
            name=f"DSM_target_TIME_EMB--dataset:{self.dataset} "
        )

        for train_index, val_index in kfold.split(X_train):
            X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
            train_loader = DataLoader(torch.from_numpy(X_train_fold).float(), batch_size=self.batch_size, shuffle=True, drop_last=True)
            val_loader = DataLoader(torch.from_numpy(X_val_fold).float(), batch_size=self.batch_size, shuffle=False, drop_last=False)

            if self.model is None:  # Initialize the model only once
                params = {
                    "d_main": 512,
                    "n_blocks": 6,
                    "d_hidden": 512,
                    "dropout_first": 0.2,
                    "dropout_second": 0.1
                }
                # Pass sigma_min and sigma_max to the model
                self.model = ResNetDiffusion(
                    X_train.shape[-1], 0, params, self.sigma, 
                    sigma_min=self.min_sigma, sigma_max=self.initial_sigma
                ).to(self.device)

            optimizer = Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', 0.5, 40)

            # Initialize tracking variables for direction changes
            np.random.seed(42)
            random_indices = self.select_low_knn_density_points(X_train_fold)
            # random_indices = np.random.choice(len(X_train_fold), size=min(1000,len(X_train_fold)-2), replace=False)
            random_samples = torch.from_numpy(X_train_fold[random_indices]).float().to(self.device)
            prev_scores = None

            current_sigma = 0
            epoch = 0

            mean_cosine_sim_list = []
            std_cosine_sim_list = []
            mean_euclidean_dist_list = []
            std_euclidean_dist_list = []
            
            mean_angle_diff_list = []
            std_angle_diff_list = []

            avg_slope_list_cosine = []
            avg_slope_list_euclidean = []

            number_of_samples = 10

            exit_threshold = 5
            wait = 5

            while True:
                epoch += 1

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

                fold_train_loss_first = fold_train_loss

                # Calculate direction changes for the random sample
                self.model.eval()
                with torch.no_grad():
                    # Pass current_sigma to the model for consistent time embedding
                    current_scores = self.model(random_samples, current_sigma=self.annealed_sigma_list[current_sigma])  # Shape: [100, d_in]

                    
                    
                    if prev_scores is not None:
                        # Calculate cosine similarity between current and previous scores for each sample
                        cosine_similarities = []
                        euclidean_distances = []
                        
                        # NEW: Calculate norm differences and angular velocities
                        norm_differences = []
                        angular_velocities = []
                        
                        # NEW: Calculate percentage changes
                        percentage_changes = []
                        
                        # NEW: Calculate mean direction for angular dispersion
                        # Normalize all score vectors
                        current_scores_normalized = torch.nn.functional.normalize(current_scores, p=2, dim=1)
                        
                        # Calculate mean direction vector
                        mean_direction = torch.mean(current_scores_normalized, dim=0)
                        mean_direction_normalized = torch.nn.functional.normalize(mean_direction.unsqueeze(0), p=2, dim=1)
                        
                        # Calculate angles from mean direction for each vector
                        angles_from_mean = []
                        
                        for i in range(current_scores.shape[0]):
                            # Existing calculations
                            cos_sim = torch.nn.functional.cosine_similarity(
                                current_scores[i].unsqueeze(0), 
                                prev_scores[i].unsqueeze(0), 
                                dim=1
                            ).item()
                            cosine_similarities.append(cos_sim)
                            
                            eucl_dist = torch.norm(current_scores[i] - prev_scores[i]).item()
                            euclidean_distances.append(eucl_dist)
                            
                            # NEW: Calculate norm difference
                            current_norm = torch.norm(current_scores[i]).item()
                            prev_norm = torch.norm(prev_scores[i]).item()
                            norm_diff = abs(current_norm - prev_norm)
                            norm_differences.append(norm_diff)
                            
                            # NEW: Calculate angular velocity
                            # Angular velocity = angle change / time step (assuming time step = 1)
                            angle_change = np.arccos(np.clip(cos_sim, -1, 1))  # in radians
                            angular_velocity = angle_change  # radians per step
                            angular_velocities.append(angular_velocity)
                            
                            # NEW: Calculate percentage change component-wise
                            # Formula: (v₂ᵢ - v₁ᵢ)/v₁ᵢ × 100% for each component
                            current_vec = current_scores[i]
                            prev_vec = prev_scores[i]
                            
                            # Avoid division by zero by adding small epsilon where prev_vec is close to 0
                            epsilon = 1e-8
                            safe_prev_vec = torch.where(torch.abs(prev_vec) < epsilon, 
                                                      torch.sign(prev_vec) * epsilon, 
                                                      prev_vec)
                            
                            component_percentage_changes = ((current_vec - prev_vec) / safe_prev_vec * 100).abs()
                            mean_percentage_change = torch.mean(component_percentage_changes).item()
                            percentage_changes.append(mean_percentage_change)
                            
                            # NEW: Calculate angle from mean direction
                            cos_sim_mean = torch.nn.functional.cosine_similarity(
                                current_scores_normalized[i].unsqueeze(0),
                                mean_direction_normalized,
                                dim=1
                            ).item()
                            
                            # Convert to angle in degrees
                            angle_from_mean = np.arccos(np.clip(cos_sim_mean, -1, 1)) * 180 / np.pi
                            angles_from_mean.append(angle_from_mean)
                        
                        # Calculate existing statistics
                        mean_cosine_sim = np.mean(cosine_similarities)
                        std_cosine_sim = np.std(cosine_similarities)
                        mean_euclidean_dist = np.mean(euclidean_distances)
                        std_euclidean_dist = np.std(euclidean_distances)
                        
                        # NEW: Calculate norm difference statistics
                        mean_norm_diff = np.mean(norm_differences)
                        std_norm_diff = np.std(norm_differences)
                        
                        # NEW: Calculate angular velocity statistics
                        mean_angular_velocity = np.mean(angular_velocities)
                        std_angular_velocity = np.std(angular_velocities)
                        
                        # NEW: Calculate percentage change statistics
                        mean_percentage_change = np.mean(percentage_changes)
                        std_percentage_change = np.std(percentage_changes)
                        
                        # Calculate angle differences (in degrees)
                        angle_differences = [np.arccos(np.clip(cos_sim, -1, 1)) * 180 / np.pi 
                                        for cos_sim in cosine_similarities]
                        mean_angle_diff = np.mean(angle_differences)
                        std_angle_diff = np.std(angle_differences)
                        
                        # NEW: Calculate Angular Dispersion
                        angular_dispersion = np.std(angles_from_mean)  # Standard deviation of angles from mean
                        mean_angle_from_mean = np.mean(angles_from_mean)
                        
                        # Update your tracking lists
                        mean_cosine_sim_list.append(mean_cosine_sim)
                        std_cosine_sim_list.append(std_cosine_sim)
                        mean_euclidean_dist_list.append(mean_euclidean_dist)
                        std_euclidean_dist_list.append(std_euclidean_dist)
                        mean_angle_diff_list.append(mean_angle_diff)
                        std_angle_diff_list.append(std_angle_diff)

                        if len(mean_cosine_sim_list) > number_of_samples:
                            mean_cosine_sim_list = mean_cosine_sim_list[1:]
                            std_cosine_sim_list = std_cosine_sim_list[1:]
                            mean_euclidean_dist_list = mean_euclidean_dist_list[1:]
                            std_euclidean_dist_list = std_euclidean_dist_list[1:]
                            mean_angle_diff_list = mean_angle_diff_list[1:]
                            std_angle_diff_list =  std_angle_diff_list[1:]
                        
                        # NEW: Add norm difference and angular velocity tracking
                        if 'norm_diff_list' not in locals():
                            norm_diff_list = []
                            angular_velocity_list = []
                        
                        norm_diff_list.append(mean_norm_diff)
                        angular_velocity_list.append(mean_angular_velocity)
                        
                        if len(norm_diff_list) > number_of_samples:
                            norm_diff_list = norm_diff_list[1:]
                            angular_velocity_list = angular_velocity_list[1:]
                        
                        # NEW: Add percentage change tracking
                        if 'percentage_change_list' not in locals():
                            percentage_change_list = []
                        
                        percentage_change_list.append(mean_percentage_change)
                        
                        if len(percentage_change_list) > number_of_samples:
                            percentage_change_list = percentage_change_list[1:]
                        
                        # NEW: Add angular dispersion tracking
                        if 'angular_dispersion_list' not in locals():
                            angular_dispersion_list = []
                            mean_angle_from_mean_list = []
                        
                        angular_dispersion_list.append(angular_dispersion)
                        mean_angle_from_mean_list.append(mean_angle_from_mean)
                        
                        if len(angular_dispersion_list) > number_of_samples:
                            angular_dispersion_list = angular_dispersion_list[1:]
                            mean_angle_from_mean_list = mean_angle_from_mean_list[1:]

                    # Then update your wandb.log call to include the angular dispersion metrics:

                    if len(mean_cosine_sim_list) >= number_of_samples:
                        # Your existing slope calculations...
                        diffs = [std_cosine_sim_list[i+1] - std_cosine_sim_list[i] for i in range(len(std_cosine_sim_list)-1)]
                        avg_slope = sum(diffs) / len(diffs)
                        avg_slope_list_cosine.append(avg_slope)
                        
                        if len(avg_slope_list_cosine) >= number_of_samples:
                            avg_slope_list_cosine = avg_slope_list_cosine[1:]
                        
                        diffs = [std_euclidean_dist_list[i+1] - std_euclidean_dist_list[i] for i in range(len(std_euclidean_dist_list)-1)]
                        avg_slope = sum(diffs) / len(diffs)
                        avg_slope_list_euclidean.append(avg_slope)
                        
                        if len(avg_slope_list_euclidean) >= number_of_samples:
                            avg_slope_list_euclidean = avg_slope_list_euclidean[1:]
                        
                        # NEW: Calculate average change in angular dispersion
                        if len(angular_dispersion_list) >= 2:
                            angular_dispersion_diffs = [angular_dispersion_list[i+1] - angular_dispersion_list[i] 
                                                      for i in range(len(angular_dispersion_list)-1)]
                            avg_angular_dispersion_change = sum(angular_dispersion_diffs) / len(angular_dispersion_diffs)
                        else:
                            avg_angular_dispersion_change = 0

                        wandb.log({
                            "direction_change/mean_cosine_similarity": np.mean(mean_cosine_sim_list),
                            "direction_change/std_cosine_similarity": np.mean(std_cosine_sim_list),
                            "direction_change/mean_euclidean_distance": np.mean(mean_euclidean_dist_list),
                            "direction_change/std_euclidean_distance": np.mean(std_euclidean_dist_list),
                            "direction_change/mean_angle_difference_degrees": np.mean(mean_angle_diff_list),
                            "direction_change/std_angle_difference_degrees": np.mean(std_angle_diff_list),
                            "direction_change/second_derivative_cosine": np.mean(avg_slope_list_cosine),
                            "direction_change/second_derivative_euclidean": np.mean(avg_slope_list_euclidean),
                            "direction_change/min_cosine_similarity": np.min(cosine_similarities),
                            "direction_change/max_cosine_similarity": np.max(cosine_similarities),
                            # NEW: Norm difference metrics
                            "direction_change/mean_norm_difference": np.mean(norm_diff_list),
                            "direction_change/std_norm_difference": std_norm_diff,
                            # NEW: Angular velocity metrics
                            "direction_change/mean_angular_velocity_rad_per_step": np.mean(angular_velocity_list),
                            "direction_change/std_angular_velocity_rad_per_step": std_angular_velocity,
                            # NEW: Percentage change metrics
                            "direction_change/mean_percentage_change": np.mean(percentage_change_list) if 'percentage_change_list' in locals() else 0,
                            "direction_change/std_percentage_change": std_percentage_change,
                            # NEW: Angular Dispersion metrics
                            "epoch": epoch,
                            "current_sigma": self.annealed_sigma_list[current_sigma]
                        })
                        wandb.log({
                            "dispersion/angular_dispersion": np.mean(angular_dispersion_list) if 'angular_dispersion_list' in locals() else 0,
                            "dispersion/std_angular_dispersion": np.std(angular_dispersion_list) if 'angular_dispersion_list' in locals() else 0,
                            "dispersion/dispersion_single" : angular_dispersion,
                            "dispersion/mean from mean" : mean_angle_from_mean,
                        })


                    
                    # Update previous scores for next iteration
                    prev_scores = current_scores.clone()

                # Continue with validation loss calculation
                self.model.train()
                val_loss = []
                self.model.eval()
                for x in val_loader:
                    x = x.to(self.device)
                    with torch.no_grad():
                        loss = self.loss_fn(self.model, x, current_sigma=self.annealed_sigma_list[current_sigma])
                    val_loss.append(loss.item())
                
                scheduler.step(np.mean(val_loss))
                train_losses.append(np.mean(fold_train_loss))
                val_losses.append(np.mean(val_loss))

                if epoch % 5 == 0 or epoch == self.epochs - 1:
                    print(f"Epoch {epoch}, Fold {fold}, Train Loss: {np.mean(fold_train_loss)}, Val Loss: {np.mean(val_loss)}, current_sigma: {current_sigma:.6f}")   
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
                    print('Sigma: ' + str(self.annealed_sigma_list[current_sigma]))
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

                    # if epoch > 10 and abs(np.mean(avg_slope_list_cosine)) < 0.005:
                    #     exit_threshold -= 1

                    #     if exit_threshold <= 0:
                    #         if wait <= 0:
                    #             break
                    #         wait -= 1
                    # elif exit_threshold < 5:
                    #     exit_threshold += 1
                    
                    # if epoch > 200 and abs(np.mean(avg_slope_list_euclidean)) < 0.005:
                    #     break


                # if np.mean(fold_train_loss_first) > np.mean(fold_train_loss_second):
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
        return self

    @torch.no_grad()
    def predict_score(self, X):
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        preds = []
        self.model.eval()
        for x in test_loader:
            x = x.to(self.device)
            # Use the current sigma for prediction (could be made configurable)
            pred = torch.norm(self.model(x, current_sigma=self.sigma), dim=-1)
            preds.append(pred.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        return preds
    
    @torch.no_grad()
    def score_norm(self, X):
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        num_samples = len(X)
        anomaly_scores = torch.zeros(num_samples, device=self.device)
        
        self.model.eval()
        sample_idx = 0
        
        for x_batch in test_loader:
            x_batch = x_batch.to(self.device)
            batch_size = x_batch.size(0)
            batch_scores = torch.zeros(batch_size, device=self.device)
            
            # Loop through all time embeddings (similar to your diffusion approach)
            for t in range(1, self.epochs):  # Assuming self.T is your max timesteps
                t_tensor = torch.tensor(self.annealed_sigma_list[t], dtype=torch.float32).repeat(batch_size).to(self.device)
                
                # Get model output for this timestep
                model_output = self.model(x_batch, t_tensor)  # or however your model takes time input
                
                # Compute norm and accumulate
                scores = torch.norm(model_output, dim=-1)
                batch_scores += scores
            
            # Store accumulated scores for this batch
            anomaly_scores[sample_idx:sample_idx + batch_size] = batch_scores
            sample_idx += batch_size
        
        # Normalize by number of timesteps (optional, similar to your diffusion approach)
        anomaly_scores = anomaly_scores / (self.annealed_sigma_list[t] - 1)
        
        return anomaly_scores.cpu().numpy()