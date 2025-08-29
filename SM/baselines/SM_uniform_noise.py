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

class ScoreMatching_uniform_noise():
    def __init__(self, seed=0, model_name = "ScoreMatching",  dataset="Not_specified", sigma=0.1,
                 epochs = 700, batch_size = 512, lr = 1e-3, weight_decay = 0, n_splits=5, device = None,noise_scale=[2,1.5,1.2,1.0,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]
                 ,annealing_type="linear"):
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
        # Truncated normal might be more suitable
        noise = torch.randn_like(samples) * current_sigma
        # Clamp to simulate bounded support
        noise = torch.clamp(noise, -2*current_sigma, 2*current_sigma)
        perturbed_samples = samples + noise
        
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
            project="huge batch size",    # Specify your project
            config={                         # Track hyperparameters and metadata
                "learning_rate": self.lr,
                "epochs": self.epochs,
                "weight_decay": self.weight_decay,
                "sigma": self.sigma,
                "initial_sigma": self.initial_sigma,
                "min_sigma": self.min_sigma,
                "annealing_type": self.annealing_type,
                "batch_size" : self.batch_size,
                "random_point_selection": "Use low density points (outliers) to compute change in direction",
                # "random_point_selection": "Use all points to compute change in direction",
                "dataset": self.dataset,
                "objective": "Dispersion"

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
                # params = {
                #     "d_main": 512,
                #     "n_blocks": 6,
                #     "d_hidden": 512,
                #     "dropout_first": 0.02,
                #     "dropout_second": 0.01
                # }
                # self.model = ResNetDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)
                
                params = {
                        "n_layers": 12,        # Number of hidden layers
                        "d_hidden": 512,      # Hidden dimension
                        "dropout": 0.0,      # Dropout rate
                }
                self.model = FeedForwardDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)

            optimizer = Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', 0.5, 40)
            
            # Add warm-up parameters
            warmup_epochs = 100
            warmup_factor = 0.01  # Start at 1% of target learning rate

            # Initialize tracking variables for direction changes
            np.random.seed(42)
            # random_indices = self.select_low_knn_density_points(X_train_fold)
            random_indices = np.random.choice(len(X_test), size=min(2000,len(X_test)-2), replace=False)
            random_samples = torch.from_numpy(X_test[random_indices]).float().to(self.device)
            prev_scores = None
            prev_scores_perturbed = None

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

            # Additional tracking lists for perturbed metrics
            mean_cosine_sim_list_perturbed = []
            std_cosine_sim_list_perturbed = []
            mean_angle_diff_list_perturbed = []
            std_angle_diff_list_perturbed = []
            
            mean_euclidean_dist_list = []
            std_euclidean_dist_list = []
            mean_norm_diff_list = []
            std_norm_diff_list = []
            
            mean_euclidean_dist_list_perturbed = []
            std_euclidean_dist_list_perturbed = []
            mean_norm_diff_list_perturbed = []
            std_norm_diff_list_perturbed = []
            
            mean_manhattan_dist_list_perturbed = []
            std_manhattan_dist_list_perturbed = []
            mean_chebyshev_dist_list_perturbed = []
            std_chebyshev_dist_list_perturbed = []
            mean_relative_euclidean_dist_list_perturbed = []
            std_relative_euclidean_dist_list_perturbed = []
            
            norm_sum_list = []
            norm_sum_list_perturbed = []

            number_of_samples = 10

            check_point_len = 50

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

                fold_train_loss_first = fold_train_loss

                # Calculate direction changes for both original and perturbed samples
                self.model.eval()
                with torch.no_grad():
                    # Original approach
                    current_scores = self.model(random_samples)  # Shape: [100, d_in]
                    
                    # Perturbed approach
                    perturbed_random_samples = random_samples + torch.randn_like(random_samples) * self.annealed_sigma_list[current_sigma]
                    current_scores_perturbed = self.model(perturbed_random_samples)  # Shape: [100, d_in]
                    
                    # Process original scores
                    if prev_scores is not None:
                        # Calculate cosine similarities between consecutive score vectors
                        cosine_similarities = []
                        angle_differences = []
                        
                        sum_of_all_vectors = torch.sum(current_scores, dim=0)  # Sum across all samples
                        norm_sum = torch.norm(sum_of_all_vectors, p=2).item()  # L2 norm of the sum
                        norm_sum_list.append(norm_sum)
                        
                        if len(norm_sum_list) > number_of_samples:
                            norm_sum_list = norm_sum_list[1:]
                        
                        sum_of_all_vectors_perturbed = torch.sum(current_scores_perturbed, dim=0)  # Sum across all samples
                        norm_sum_perturbed = torch.norm(sum_of_all_vectors_perturbed, p=2).item()  # L2 norm of the sum
                        norm_sum_list_perturbed.append(norm_sum_perturbed)

                        # Maintain window size
                        if len(norm_sum_list_perturbed) > number_of_samples:
                            norm_sum_list_perturbed = norm_sum_list_perturbed[1:]
                        
                        for i in range(current_scores.shape[0]):
                            # Cosine similarity
                            cos_sim = torch.nn.functional.cosine_similarity(
                                prev_scores[i].unsqueeze(0), 
                                current_scores[i].unsqueeze(0), 
                                dim=1
                            ).item()
                            cosine_similarities.append(cos_sim)
                            
                            # Angle difference (in degrees)
                            angle_diff = np.arccos(np.clip(cos_sim, -1, 1)) * 180 / np.pi
                            angle_differences.append(angle_diff)
                        
                        # Track statistics
                        mean_cosine_sim_list.append(np.mean(cosine_similarities))
                        std_cosine_sim_list.append(np.std(cosine_similarities))
                        mean_angle_diff_list.append(np.mean(angle_differences))
                        std_angle_diff_list.append(np.std(angle_differences))
                        
                        # Maintain window size
                        if len(mean_cosine_sim_list) > number_of_samples:
                            mean_cosine_sim_list = mean_cosine_sim_list[1:]
                            std_cosine_sim_list = std_cosine_sim_list[1:]
                            mean_angle_diff_list = mean_angle_diff_list[1:]
                            std_angle_diff_list = std_angle_diff_list[1:]

                        # Calculate mean direction for angular dispersion (original approach)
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
                        
                        # Calculate Angular Dispersion
                        angular_dispersion = np.std(angles_from_mean)
                        mean_angle_from_mean = np.mean(angles_from_mean)
                        
                        # Initialize tracking lists if they don't exist
                        if 'angular_dispersion_list' not in locals():
                            angular_dispersion_list = []
                            mean_angle_from_mean_list = []
                        
                        angular_dispersion_list.append(angular_dispersion)
                        dispersion_list.append(angular_dispersion)
                        mean_angle_from_mean_list.append(mean_angle_from_mean)
                        
                        if len(angular_dispersion_list) > number_of_samples:
                            angular_dispersion_list = angular_dispersion_list[1:]
                            mean_angle_from_mean_list = mean_angle_from_mean_list[1:]
                        if len(dispersion_list) > check_point_len:
                            dispersion_list = dispersion_list[1:]

                        # Calculate average change in angular dispersion (first derivative)
                        if len(angular_dispersion_list) >= 2:
                            angular_dispersion_diffs = [angular_dispersion_list[i+1] - angular_dispersion_list[i] 
                                                    for i in range(len(angular_dispersion_list)-1)]
                            avg_angular_dispersion_change = sum(angular_dispersion_diffs) / len(angular_dispersion_diffs)
                        else:
                            avg_angular_dispersion_change = 0

                        # Initialize and track first derivative for second derivative calculation
                        if 'avg_angular_dispersion_change_list' not in locals():
                            avg_angular_dispersion_change_list = []
                        
                        avg_angular_dispersion_change_list.append(avg_angular_dispersion_change)
                        
                        if len(avg_angular_dispersion_change_list) > number_of_samples:
                            avg_angular_dispersion_change_list = avg_angular_dispersion_change_list[1:]
                        
                        # Calculate second derivative of angular dispersion
                        if len(avg_angular_dispersion_change_list) >= 2:
                            second_derivative_diffs = [avg_angular_dispersion_change_list[i+1] - avg_angular_dispersion_change_list[i] 
                                                    for i in range(len(avg_angular_dispersion_change_list)-1)]
                            second_derivative_angular_dispersion = sum(second_derivative_diffs) / len(second_derivative_diffs)
                        else:
                            second_derivative_angular_dispersion = 0

                        # Euclidean distance metrics (original)
                        euclidean_distances = []
                        norm_differences = []
                        
                        for i in range(current_scores.shape[0]):
                            # Euclidean distance between consecutive score vectors
                            euclidean_dist = torch.norm(current_scores[i] - prev_scores[i], p=2).item()
                            euclidean_distances.append(euclidean_dist)
                            
                            # Norm difference (L2 norms)
                            current_norm = torch.norm(current_scores[i], p=2).item()
                            prev_norm = torch.norm(prev_scores[i], p=2).item()
                            norm_diff = abs(current_norm - prev_norm)
                            norm_differences.append(norm_diff)
                        
                        # Track euclidean distance statistics (original)
                        if 'mean_euclidean_dist_list' not in locals():
                            mean_euclidean_dist_list = []
                            std_euclidean_dist_list = []
                            mean_norm_diff_list = []
                            std_norm_diff_list = []
                        
                        mean_euclidean_dist_list.append(np.mean(euclidean_distances))
                        std_euclidean_dist_list.append(np.std(euclidean_distances))
                        mean_norm_diff_list.append(np.mean(norm_differences))
                        std_norm_diff_list.append(np.std(norm_differences))
                        
                        # Maintain window size
                        if len(mean_euclidean_dist_list) > number_of_samples:
                            mean_euclidean_dist_list = mean_euclidean_dist_list[1:]
                            std_euclidean_dist_list = std_euclidean_dist_list[1:]
                            mean_norm_diff_list = mean_norm_diff_list[1:]
                            std_norm_diff_list = std_norm_diff_list[1:]
                        
                        # High-dimensional specific metrics (original)
                        # Manhattan distance (L1 norm)
                        manhattan_distances = []
                        # Chebyshev distance (L∞ norm)
                        chebyshev_distances = []
                        # Relative euclidean distance (normalized by magnitude)
                        relative_euclidean_distances = []
                        
                        for i in range(current_scores.shape[0]):
                            # Manhattan distance
                            manhattan_dist = torch.norm(current_scores[i] - prev_scores[i], p=1).item()
                            manhattan_distances.append(manhattan_dist)
                            
                            # Chebyshev distance
                            chebyshev_dist = torch.norm(current_scores[i] - prev_scores[i], p=float('inf')).item()
                            chebyshev_distances.append(chebyshev_dist)
                            
                            # Relative euclidean distance
                            euclidean_dist = torch.norm(current_scores[i] - prev_scores[i], p=2).item()
                            current_magnitude = torch.norm(current_scores[i], p=2).item()
                            if current_magnitude > 1e-8:  # Avoid division by zero
                                relative_euclidean_dist = euclidean_dist / current_magnitude
                            else:
                                relative_euclidean_dist = euclidean_dist
                            relative_euclidean_distances.append(relative_euclidean_dist)
                        
                        # Track high-dimensional distance statistics (original)
                        if 'mean_manhattan_dist_list' not in locals():
                            mean_manhattan_dist_list = []
                            std_manhattan_dist_list = []
                            mean_chebyshev_dist_list = []
                            std_chebyshev_dist_list = []
                            mean_relative_euclidean_dist_list = []
                            std_relative_euclidean_dist_list = []
                        
                        mean_manhattan_dist_list.append(np.mean(manhattan_distances))
                        std_manhattan_dist_list.append(np.std(manhattan_distances))
                        mean_chebyshev_dist_list.append(np.mean(chebyshev_distances))
                        std_chebyshev_dist_list.append(np.std(chebyshev_distances))
                        mean_relative_euclidean_dist_list.append(np.mean(relative_euclidean_distances))
                        std_relative_euclidean_dist_list.append(np.std(relative_euclidean_distances))
                        
                        # Maintain window size
                        if len(mean_manhattan_dist_list) > number_of_samples:
                            mean_manhattan_dist_list = mean_manhattan_dist_list[1:]
                            std_manhattan_dist_list = std_manhattan_dist_list[1:]
                            mean_chebyshev_dist_list = mean_chebyshev_dist_list[1:]
                            std_chebyshev_dist_list = std_chebyshev_dist_list[1:]
                            mean_relative_euclidean_dist_list = mean_relative_euclidean_dist_list[1:]
                            std_relative_euclidean_dist_list = std_relative_euclidean_dist_list[1:]

                    # Process perturbed scores
                    if prev_scores_perturbed is not None:
                        # Calculate cosine similarities and angle differences for perturbed scores
                        cosine_similarities_perturbed = []
                        angle_differences_perturbed = []
                        
                        for i in range(current_scores_perturbed.shape[0]):
                            # Cosine similarity
                            cos_sim_perturbed = torch.nn.functional.cosine_similarity(
                                prev_scores_perturbed[i].unsqueeze(0), 
                                current_scores_perturbed[i].unsqueeze(0), 
                                dim=1
                            ).item()
                            cosine_similarities_perturbed.append(cos_sim_perturbed)
                            
                            # Angle difference (in degrees)
                            angle_diff_perturbed = np.arccos(np.clip(cos_sim_perturbed, -1, 1)) * 180 / np.pi
                            angle_differences_perturbed.append(angle_diff_perturbed)
                        
                        # Track perturbed statistics
                        mean_cosine_sim_list_perturbed.append(np.mean(cosine_similarities_perturbed))
                        std_cosine_sim_list_perturbed.append(np.std(cosine_similarities_perturbed))
                        mean_angle_diff_list_perturbed.append(np.mean(angle_differences_perturbed))
                        std_angle_diff_list_perturbed.append(np.std(angle_differences_perturbed))
                        
                        # Maintain window size for perturbed metrics
                        if len(mean_cosine_sim_list_perturbed) > number_of_samples:
                            mean_cosine_sim_list_perturbed = mean_cosine_sim_list_perturbed[1:]
                            std_cosine_sim_list_perturbed = std_cosine_sim_list_perturbed[1:]
                            mean_angle_diff_list_perturbed = mean_angle_diff_list_perturbed[1:]
                            std_angle_diff_list_perturbed = std_angle_diff_list_perturbed[1:]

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
                        mean_angle_from_mean_perturbed = np.mean(angles_from_mean_perturbed)
                        
                        # Initialize perturbed tracking lists if they don't exist
                        if 'angular_dispersion_list_perturbed' not in locals():
                            angular_dispersion_list_perturbed = []
                            mean_angle_from_mean_list_perturbed = []
                        
                        angular_dispersion_list_perturbed.append(angular_dispersion_perturbed)
                        mean_angle_from_mean_list_perturbed.append(mean_angle_from_mean_perturbed)
                        
                        if len(angular_dispersion_list_perturbed) > number_of_samples:
                            angular_dispersion_list_perturbed = angular_dispersion_list_perturbed[1:]
                            mean_angle_from_mean_list_perturbed = mean_angle_from_mean_list_perturbed[1:]

                        # Calculate average change in angular dispersion for perturbed (first derivative)
                        if len(angular_dispersion_list_perturbed) >= 2:
                            angular_dispersion_diffs_perturbed = [angular_dispersion_list_perturbed[i+1] - angular_dispersion_list_perturbed[i] 
                                                                for i in range(len(angular_dispersion_list_perturbed)-1)]
                            avg_angular_dispersion_change_perturbed = sum(angular_dispersion_diffs_perturbed) / len(angular_dispersion_diffs_perturbed)
                        else:
                            avg_angular_dispersion_change_perturbed = 0

                        # Initialize and track first derivative for second derivative calculation (perturbed)
                        if 'avg_angular_dispersion_change_list_perturbed' not in locals():
                            avg_angular_dispersion_change_list_perturbed = []

                        avg_angular_dispersion_change_list_perturbed.append(avg_angular_dispersion_change_perturbed)

                        if len(avg_angular_dispersion_change_list_perturbed) > number_of_samples:
                            avg_angular_dispersion_change_list_perturbed = avg_angular_dispersion_change_list_perturbed[1:]

                        # Calculate second derivative of angular dispersion (perturbed)
                        if len(avg_angular_dispersion_change_list_perturbed) >= 2:
                            second_derivative_diffs_perturbed = [avg_angular_dispersion_change_list_perturbed[i+1] - avg_angular_dispersion_change_list_perturbed[i] 
                                                            for i in range(len(avg_angular_dispersion_change_list_perturbed)-1)]
                            second_derivative_angular_dispersion_perturbed = sum(second_derivative_diffs_perturbed) / len(second_derivative_diffs_perturbed)
                        else:
                            second_derivative_angular_dispersion_perturbed = 0

                        # Euclidean distance metrics (perturbed)
                        euclidean_distances_perturbed = []
                        norm_differences_perturbed = []
                        
                        for i in range(current_scores_perturbed.shape[0]):
                            # Euclidean distance between consecutive score vectors
                            euclidean_dist_perturbed = torch.norm(current_scores_perturbed[i] - prev_scores_perturbed[i], p=2).item()
                            euclidean_distances_perturbed.append(euclidean_dist_perturbed)
                            
                            # Norm difference (L2 norms)
                            current_norm_perturbed = torch.norm(current_scores_perturbed[i], p=2).item()
                            prev_norm_perturbed = torch.norm(prev_scores_perturbed[i], p=2).item()
                            norm_diff_perturbed = abs(current_norm_perturbed - prev_norm_perturbed)
                            norm_differences_perturbed.append(norm_diff_perturbed)
                        
                        # Track euclidean distance statistics (perturbed)
                        if 'mean_euclidean_dist_list_perturbed' not in locals():
                            mean_euclidean_dist_list_perturbed = []
                            std_euclidean_dist_list_perturbed = []
                            mean_norm_diff_list_perturbed = []
                            std_norm_diff_list_perturbed = []
                        
                        mean_euclidean_dist_list_perturbed.append(np.mean(euclidean_distances_perturbed))
                        std_euclidean_dist_list_perturbed.append(np.std(euclidean_distances_perturbed))
                        mean_norm_diff_list_perturbed.append(np.mean(norm_differences_perturbed))
                        std_norm_diff_list_perturbed.append(np.std(norm_differences_perturbed))
                        
                        # Maintain window size
                        if len(mean_euclidean_dist_list_perturbed) > number_of_samples:
                            mean_euclidean_dist_list_perturbed = mean_euclidean_dist_list_perturbed[1:]
                            std_euclidean_dist_list_perturbed = std_euclidean_dist_list_perturbed[1:]
                            mean_norm_diff_list_perturbed = mean_norm_diff_list_perturbed[1:]
                            std_norm_diff_list_perturbed = std_norm_diff_list_perturbed[1:]
                        
                        # High-dimensional specific metrics (perturbed)
                        manhattan_distances_perturbed = []
                        chebyshev_distances_perturbed = []
                        relative_euclidean_distances_perturbed = []
                        
                        for i in range(current_scores_perturbed.shape[0]):
                            # Manhattan distance
                            manhattan_dist_perturbed = torch.norm(current_scores_perturbed[i] - prev_scores_perturbed[i], p=1).item()
                            manhattan_distances_perturbed.append(manhattan_dist_perturbed)
                            
                            # Chebyshev distance
                            chebyshev_dist_perturbed = torch.norm(current_scores_perturbed[i] - prev_scores_perturbed[i], p=float('inf')).item()
                            chebyshev_distances_perturbed.append(chebyshev_dist_perturbed)
                            
                            # Relative euclidean distance
                            euclidean_dist_perturbed = torch.norm(current_scores_perturbed[i] - prev_scores_perturbed[i], p=2).item()
                            current_magnitude_perturbed = torch.norm(current_scores_perturbed[i], p=2).item()
                            if current_magnitude_perturbed > 1e-8:  # Avoid division by zero
                                relative_euclidean_dist_perturbed = euclidean_dist_perturbed / current_magnitude_perturbed
                            else:
                                relative_euclidean_dist_perturbed = euclidean_dist_perturbed
                            relative_euclidean_distances_perturbed.append(relative_euclidean_dist_perturbed)
                        
                        # Track high-dimensional distance statistics (perturbed)
                        if 'mean_manhattan_dist_list_perturbed' not in locals():
                            mean_manhattan_dist_list_perturbed = []
                            std_manhattan_dist_list_perturbed = []
                            mean_chebyshev_dist_list_perturbed = []
                            std_chebyshev_dist_list_perturbed = []
                            mean_relative_euclidean_dist_list_perturbed = []
                            std_relative_euclidean_dist_list_perturbed = []
                        
                        mean_manhattan_dist_list_perturbed.append(np.mean(manhattan_distances_perturbed))
                        std_manhattan_dist_list_perturbed.append(np.std(manhattan_distances_perturbed))
                        mean_chebyshev_dist_list_perturbed.append(np.mean(chebyshev_distances_perturbed))
                        std_chebyshev_dist_list_perturbed.append(np.std(chebyshev_distances_perturbed))
                        mean_relative_euclidean_dist_list_perturbed.append(np.mean(relative_euclidean_distances_perturbed))
                        std_relative_euclidean_dist_list_perturbed.append(np.std(relative_euclidean_distances_perturbed))
                        
                        # Maintain window size
                        if len(mean_manhattan_dist_list_perturbed) > number_of_samples:
                            mean_manhattan_dist_list_perturbed = mean_manhattan_dist_list_perturbed[1:]
                            std_manhattan_dist_list_perturbed = std_manhattan_dist_list_perturbed[1:]
                            mean_chebyshev_dist_list_perturbed = mean_chebyshev_dist_list_perturbed[1:]
                            std_chebyshev_dist_list_perturbed = std_chebyshev_dist_list_perturbed[1:]
                            mean_relative_euclidean_dist_list_perturbed = mean_relative_euclidean_dist_list_perturbed[1:]
                            std_relative_euclidean_dist_list_perturbed = std_relative_euclidean_dist_list_perturbed[1:]

                        # Calculate differences between perturbed and unperturbed metrics
                        if (len(mean_cosine_sim_list) >= number_of_samples and 
                            len(angular_dispersion_list) >= number_of_samples and
                            len(mean_cosine_sim_list_perturbed) >= number_of_samples and
                            len(angular_dispersion_list_perturbed) >= number_of_samples and
                            len(mean_euclidean_dist_list) >= number_of_samples and
                            len(mean_euclidean_dist_list_perturbed) >= number_of_samples):
                            
                            # Calculate difference metrics (perturbed - unperturbed)
                            # Angular metrics differences
                            diff_mean_cosine_similarity = np.mean(mean_cosine_sim_list_perturbed) - np.mean(mean_cosine_sim_list)
                            diff_std_cosine_similarity = np.mean(std_cosine_sim_list_perturbed) - np.mean(std_cosine_sim_list)
                            diff_mean_angle_difference = np.mean(mean_angle_diff_list_perturbed) - np.mean(mean_angle_diff_list)
                            diff_std_angle_difference = np.mean(std_angle_diff_list_perturbed) - np.mean(std_angle_diff_list)
                            diff_angular_dispersion = np.mean(angular_dispersion_list_perturbed) - np.mean(angular_dispersion_list)
                            diff_std_angular_dispersion = np.std(angular_dispersion_list_perturbed) - np.std(angular_dispersion_list)
                            diff_mean_angle_from_mean_direction = np.mean(mean_angle_from_mean_list_perturbed) - np.mean(mean_angle_from_mean_list)
                            diff_avg_angular_dispersion_change = avg_angular_dispersion_change_perturbed - avg_angular_dispersion_change
                            diff_second_derivative_angular_dispersion = second_derivative_angular_dispersion_perturbed - second_derivative_angular_dispersion
                            
                            # Distance metrics differences
                            diff_mean_euclidean_distance = np.mean(mean_euclidean_dist_list_perturbed) - np.mean(mean_euclidean_dist_list)
                            diff_std_euclidean_distance = np.mean(std_euclidean_dist_list_perturbed) - np.mean(std_euclidean_dist_list)
                            diff_mean_norm_difference = np.mean(mean_norm_diff_list_perturbed) - np.mean(mean_norm_diff_list)
                            diff_std_norm_difference = np.mean(std_norm_diff_list_perturbed) - np.mean(std_norm_diff_list)
                            diff_mean_manhattan_distance = np.mean(mean_manhattan_dist_list_perturbed) - np.mean(mean_manhattan_dist_list)
                            diff_std_manhattan_distance = np.mean(std_manhattan_dist_list_perturbed) - np.mean(std_manhattan_dist_list)
                            diff_mean_chebyshev_distance = np.mean(mean_chebyshev_dist_list_perturbed) - np.mean(mean_chebyshev_dist_list)
                            diff_std_chebyshev_distance = np.mean(std_chebyshev_dist_list_perturbed) - np.mean(std_chebyshev_dist_list)
                            diff_mean_relative_euclidean_distance = np.mean(mean_relative_euclidean_dist_list_perturbed) - np.mean(mean_relative_euclidean_dist_list)
                            diff_std_relative_euclidean_distance = np.mean(std_relative_euclidean_dist_list_perturbed) - np.mean(std_relative_euclidean_dist_list)
                            
                            # Calculate relative differences (percentage change)
                            # Angular metrics relative differences (avoid division by zero)
                            rel_diff_mean_cosine_similarity = (diff_mean_cosine_similarity / np.mean(mean_cosine_sim_list)) * 100 if np.mean(mean_cosine_sim_list) != 0 else 0
                            rel_diff_std_cosine_similarity = (diff_std_cosine_similarity / np.mean(std_cosine_sim_list)) * 100 if np.mean(std_cosine_sim_list) != 0 else 0
                            rel_diff_mean_angle_difference = (diff_mean_angle_difference / np.mean(mean_angle_diff_list)) * 100 if np.mean(mean_angle_diff_list) != 0 else 0
                            rel_diff_std_angle_difference = (diff_std_angle_difference / np.mean(std_angle_diff_list)) * 100 if np.mean(std_angle_diff_list) != 0 else 0
                            rel_diff_angular_dispersion = (diff_angular_dispersion / np.mean(angular_dispersion_list)) * 100 if np.mean(angular_dispersion_list) != 0 else 0
                            rel_diff_std_angular_dispersion = (diff_std_angular_dispersion / np.std(angular_dispersion_list)) * 100 if np.std(angular_dispersion_list) != 0 else 0
                            rel_diff_mean_angle_from_mean_direction = (diff_mean_angle_from_mean_direction / np.mean(mean_angle_from_mean_list)) * 100 if np.mean(mean_angle_from_mean_list) != 0 else 0
                            rel_diff_avg_angular_dispersion_change = (diff_avg_angular_dispersion_change / avg_angular_dispersion_change) * 100 if avg_angular_dispersion_change != 0 else 0
                            rel_diff_second_derivative_angular_dispersion = (diff_second_derivative_angular_dispersion / second_derivative_angular_dispersion) * 100 if second_derivative_angular_dispersion != 0 else 0
                            
                            # Distance metrics relative differences
                            rel_diff_mean_euclidean_distance = (diff_mean_euclidean_distance / np.mean(mean_euclidean_dist_list)) * 100 if np.mean(mean_euclidean_dist_list) != 0 else 0
                            rel_diff_std_euclidean_distance = (diff_std_euclidean_distance / np.mean(std_euclidean_dist_list)) * 100 if np.mean(std_euclidean_dist_list) != 0 else 0
                            rel_diff_mean_norm_difference = (diff_mean_norm_difference / np.mean(mean_norm_diff_list)) * 100 if np.mean(mean_norm_diff_list) != 0 else 0
                            rel_diff_std_norm_difference = (diff_std_norm_difference / np.mean(std_norm_diff_list)) * 100 if np.mean(std_norm_diff_list) != 0 else 0
                            rel_diff_mean_manhattan_distance = (diff_mean_manhattan_distance / np.mean(mean_manhattan_dist_list)) * 100 if np.mean(mean_manhattan_dist_list) != 0 else 0
                            rel_diff_std_manhattan_distance = (diff_std_manhattan_distance / np.mean(std_manhattan_dist_list)) * 100 if np.mean(std_manhattan_dist_list) != 0 else 0
                            rel_diff_mean_chebyshev_distance = (diff_mean_chebyshev_distance / np.mean(mean_chebyshev_dist_list)) * 100 if np.mean(mean_chebyshev_dist_list) != 0 else 0
                            rel_diff_std_chebyshev_distance = (diff_std_chebyshev_distance / np.mean(std_chebyshev_dist_list)) * 100 if np.mean(std_chebyshev_dist_list) != 0 else 0
                            rel_diff_mean_relative_euclidean_distance = (diff_mean_relative_euclidean_distance / np.mean(mean_relative_euclidean_dist_list)) * 100 if np.mean(mean_relative_euclidean_dist_list) != 0 else 0
                            rel_diff_std_relative_euclidean_distance = (diff_std_relative_euclidean_distance / np.mean(std_relative_euclidean_dist_list)) * 100 if np.mean(std_relative_euclidean_dist_list) != 0 else 0

                            # Log all metrics when we have enough samples
                            wandb.log({
                                # Original metrics
                                "direction_change/norm_sum": np.mean(norm_sum_list),
                                "direction_change/std_norm_sum": np.std(norm_sum_list),
                                "direction_change/mean_cosine_similarity": np.mean(mean_cosine_sim_list),
                                "direction_change/std_cosine_similarity": np.mean(std_cosine_sim_list),
                                "direction_change/mean_angle_difference": np.mean(mean_angle_diff_list),
                                "direction_change/std_angle_difference": np.mean(std_angle_diff_list),
                                "direction_change/std_angular_dispersion": np.std(angular_dispersion_list),
                                "direction_change/angular_dispersion": np.mean(angular_dispersion_list),
                                "direction_change/mean_angle_from_mean_direction": np.mean(mean_angle_from_mean_list),
                                "direction_change/avg_angular_dispersion_change": avg_angular_dispersion_change,
                                "direction_change/second_derivative_angular_dispersion": second_derivative_angular_dispersion,
                                
                                # Original distance metrics
                                "direction_change/mean_euclidean_distance": np.mean(mean_euclidean_dist_list),
                                "direction_change/std_euclidean_distance": np.mean(std_euclidean_dist_list),
                                "direction_change/mean_norm_difference": np.mean(mean_norm_diff_list),
                                "direction_change/std_norm_difference": np.mean(std_norm_diff_list),
                                "direction_change/mean_manhattan_distance": np.mean(mean_manhattan_dist_list),
                                "direction_change/std_manhattan_distance": np.mean(std_manhattan_dist_list),
                                "direction_change/mean_chebyshev_distance": np.mean(mean_chebyshev_dist_list),
                                "direction_change/std_chebyshev_distance": np.mean(std_chebyshev_dist_list),
                                "direction_change/mean_relative_euclidean_distance": np.mean(mean_relative_euclidean_dist_list),
                                "direction_change/std_relative_euclidean_distance": np.mean(std_relative_euclidean_dist_list),
                                
                                # Perturbed metrics (now complete)
                                "direction_change_perturbed/mean_cosine_similarity": np.mean(mean_cosine_sim_list_perturbed),
                                "direction_change_perturbed/std_cosine_similarity": np.mean(std_cosine_sim_list_perturbed),
                                "direction_change_perturbed/mean_angle_difference": np.mean(mean_angle_diff_list_perturbed),
                                "direction_change_perturbed/std_angle_difference": np.mean(std_angle_diff_list_perturbed),
                                "direction_change_perturbed/angular_dispersion": np.mean(angular_dispersion_list_perturbed),
                                "direction_change_perturbed/std_angular_dispersion": np.std(angular_dispersion_list_perturbed),
                                "direction_change_perturbed/mean_angle_from_mean_direction": np.mean(mean_angle_from_mean_list_perturbed),
                                "direction_change_perturbed/avg_angular_dispersion_change": avg_angular_dispersion_change_perturbed,
                                "direction_change_perturbed/second_derivative_angular_dispersion": second_derivative_angular_dispersion_perturbed,
                                
                                # Perturbed distance metrics
                                "direction_change_perturbed/norm_sum": np.mean(norm_sum_list_perturbed),
                                "direction_change_perturbed/std_norm_sum": np.std(norm_sum_list_perturbed),
                                "direction_change_perturbed/mean_euclidean_distance": np.mean(mean_euclidean_dist_list_perturbed),
                                "direction_change_perturbed/std_euclidean_distance": np.mean(std_euclidean_dist_list_perturbed),
                                "direction_change_perturbed/mean_norm_difference": np.mean(mean_norm_diff_list_perturbed),
                                "direction_change_perturbed/std_norm_difference": np.mean(std_norm_diff_list_perturbed),
                                "direction_change_perturbed/mean_manhattan_distance": np.mean(mean_manhattan_dist_list_perturbed),
                                "direction_change_perturbed/std_manhattan_distance": np.mean(std_manhattan_dist_list_perturbed),
                                "direction_change_perturbed/mean_chebyshev_distance": np.mean(mean_chebyshev_dist_list_perturbed),
                                "direction_change_perturbed/std_chebyshev_distance": np.mean(std_chebyshev_dist_list_perturbed),
                                "direction_change_perturbed/mean_relative_euclidean_distance": np.mean(mean_relative_euclidean_dist_list_perturbed),
                                "direction_change_perturbed/std_relative_euclidean_distance": np.mean(std_relative_euclidean_dist_list_perturbed),
                                
                                # Absolute differences between perturbed and unperturbed (perturbed - unperturbed)
                                "difference_metrics/diff_mean_cosine_similarity": diff_mean_cosine_similarity,
                                "difference_metrics/diff_std_cosine_similarity": diff_std_cosine_similarity,
                                "difference_metrics/diff_mean_angle_difference": diff_mean_angle_difference,
                                "difference_metrics/diff_std_angle_difference": diff_std_angle_difference,
                                "difference_metrics/diff_angular_dispersion": diff_angular_dispersion,
                                "difference_metrics/diff_std_angular_dispersion": diff_std_angular_dispersion,
                                "difference_metrics/diff_mean_angle_from_mean_direction": diff_mean_angle_from_mean_direction,
                                "difference_metrics/diff_avg_angular_dispersion_change": diff_avg_angular_dispersion_change,
                                "difference_metrics/diff_second_derivative_angular_dispersion": diff_second_derivative_angular_dispersion,
                                "difference_metrics/diff_mean_euclidean_distance": diff_mean_euclidean_distance,
                                "difference_metrics/diff_std_euclidean_distance": diff_std_euclidean_distance,
                                "difference_metrics/diff_mean_norm_difference": diff_mean_norm_difference,
                                "difference_metrics/diff_std_norm_difference": diff_std_norm_difference,
                                "difference_metrics/diff_mean_manhattan_distance": diff_mean_manhattan_distance,
                                "difference_metrics/diff_std_manhattan_distance": diff_std_manhattan_distance,
                                "difference_metrics/diff_mean_chebyshev_distance": diff_mean_chebyshev_distance,
                                "difference_metrics/diff_std_chebyshev_distance": diff_std_chebyshev_distance,
                                "difference_metrics/diff_mean_relative_euclidean_distance": diff_mean_relative_euclidean_distance,
                                "difference_metrics/diff_std_relative_euclidean_distance": diff_std_relative_euclidean_distance,
                                
                                # Relative differences (percentage change from unperturbed to perturbed)
                                "relative_difference_metrics/rel_diff_mean_cosine_similarity_pct": rel_diff_mean_cosine_similarity,
                                "relative_difference_metrics/rel_diff_std_cosine_similarity_pct": rel_diff_std_cosine_similarity,
                                "relative_difference_metrics/rel_diff_mean_angle_difference_pct": rel_diff_mean_angle_difference,
                                "relative_difference_metrics/rel_diff_std_angle_difference_pct": rel_diff_std_angle_difference,
                                "relative_difference_metrics/rel_diff_angular_dispersion_pct": rel_diff_angular_dispersion,
                                "relative_difference_metrics/rel_diff_std_angular_dispersion_pct": rel_diff_std_angular_dispersion,
                                "relative_difference_metrics/rel_diff_mean_angle_from_mean_direction_pct": rel_diff_mean_angle_from_mean_direction,
                                "relative_difference_metrics/rel_diff_avg_angular_dispersion_change_pct": rel_diff_avg_angular_dispersion_change,
                                "relative_difference_metrics/rel_diff_second_derivative_angular_dispersion_pct": rel_diff_second_derivative_angular_dispersion,
                                "relative_difference_metrics/rel_diff_mean_euclidean_distance_pct": rel_diff_mean_euclidean_distance,
                                "relative_difference_metrics/rel_diff_std_euclidean_distance_pct": rel_diff_std_euclidean_distance,
                                "relative_difference_metrics/rel_diff_mean_norm_difference_pct": rel_diff_mean_norm_difference,
                                "relative_difference_metrics/rel_diff_std_norm_difference_pct": rel_diff_std_norm_difference,
                                "relative_difference_metrics/rel_diff_mean_manhattan_distance_pct": rel_diff_mean_manhattan_distance,
                                "relative_difference_metrics/rel_diff_std_manhattan_distance_pct": rel_diff_std_manhattan_distance,
                                "relative_difference_metrics/rel_diff_mean_chebyshev_distance_pct": rel_diff_mean_chebyshev_distance,
                                "relative_difference_metrics/rel_diff_std_chebyshev_distance_pct": rel_diff_std_chebyshev_distance,
                                "relative_difference_metrics/rel_diff_mean_relative_euclidean_distance_pct": rel_diff_mean_relative_euclidean_distance,
                                "relative_difference_metrics/rel_diff_std_relative_euclidean_distance_pct": rel_diff_std_relative_euclidean_distance,
                                
                                "epoch": epoch,
                                "current_sigma": self.annealed_sigma_list[current_sigma]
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
                        loss = self.loss_fn(self.model, x, current_sigma=self.annealed_sigma_list[current_sigma])
                    val_loss.append(loss.item())
                
                # Only apply ReduceLROnPlateau scheduler after warm-up is complete
                if epoch > warmup_epochs:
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
                
                if epoch % 20 == 0 and epoch > 1:
                    std_dispersion = np.mean(angular_dispersion_list)
                    score = self.predict_score(X_test)
                    indices = np.arange(len(Y_test))
                    p = low_density_anomalies(-score, len(indices[Y_test==1]))
                    f1_list.append(skm.f1_score(Y_test, p))
                    auc_list.append(result['aucroc'])
                    std_dispersion_list.append(std_dispersion)               

                # if np.mean(fold_train_loss_first) > np.mean(fold_train_loss_second):
                # if epoch <= warmup_epochs:
                #     current_sigma += 1
                # elif epoch % 10:
                #     current_sigma += 1
                # else:
                #     continue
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
        result_dict["epoch"] = np.argmin(std_dispersion_list)*20
        result_dict["f1"] = f1_list[np.argmin(std_dispersion_list)]
        result_dict["auc"] = auc_list[np.argmin(std_dispersion_list)]

        return self, result_dict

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