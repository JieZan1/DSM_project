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
from sklearn.svm import OneClassSVM
from adbench.myutils import Utils
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.covariance import EllipticEnvelope
import torch
from sklearn.metrics import precision_score
from torch import Tensor
from sklearn.neighbors import NearestNeighbors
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

class ScoreMatching_knn():
    def __init__(self, seed=0, model_name = "ScoreMatching",  dataset="Not_specified", sigma=0.1,
                 epochs = 500, batch_size = 128, lr = 1e-3, weight_decay = 5e-5, n_splits=5, device = None,noise_scale=[2,1.5,1.2,1.0,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]
                 ,annealing_type="linear",contamination=0.01):  # Changed from nu to contamination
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
        
        self.knn = None  # Changed from svm to knn
        
        self.seed = seed
        self.model = None     
        self.sigma = sigma
        self.contamination = contamination  # Changed from nu to contamination
        # Annealing parameters
        self.initial_sigma = sigma
        self.min_sigma = sigma * 0.01
        self.annealing_type = annealing_type
        self.estimated_epoch = epochs
        self.annealed_sigma_list = [self.get_annealed_sigma(i) for i in range(self.epochs)]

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
            n_samples = min(len(X_train_fold) // 10, 500)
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
        else:
            n_samples = min(len(X_train_fold) // 10, n_samples)
        
        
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
            # current_sigma = self.min_sigma + (self.initial_sigma - self.min_sigma) * progress
            current_sigma = self.initial_sigma - (self.initial_sigma - self.min_sigma) * progress
            
        elif self.annealing_type == "cosine":
            # Cosine annealing (inverted)
            current_sigma = self.min_sigma + 0.5 * (self.initial_sigma - self.min_sigma) * (1 - math.cos(math.pi * progress))
            
        else:
            # Default to no annealing (starts at min_sigma)
            current_sigma = self.min_sigma
            
        return current_sigma
        
    
    def loss_fn(self, scorenet, samples, current_sigma=0.01):
        perturbed_samples = samples + torch.randn_like(samples) * current_sigma
        target = - 1 / (current_sigma ** 2) * (perturbed_samples - samples)
        scores = scorenet(perturbed_samples)
        target = target.view(target.shape[0], -1)
        scores = scores.view(scores.shape[0], -1)
        loss = 1 / 2. * ((scores - target) ** 2).sum(dim=-1).mean(dim=0)
        return loss

    def fit(self, X_train, y_train=None, X_test=None, Y_test=None,selection="low"):
        kfold = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        fold = 0
        train_losses = []
        val_losses = []

        run = wandb.init(
            project="decreasing knn with enhanced metrics",  # Updated project name
            config={
                "learning_rate": self.lr,
                "epochs": self.epochs,
                "weight_decay": self.weight_decay,
                "sigma": self.sigma,
                "initial_sigma": self.initial_sigma,
                "min_sigma": self.min_sigma,
                "annealing_type": self.annealing_type,
                "batch_size": self.batch_size,
                "random_point_selection": f"Use {selection} density points (outliers) to compute change in direction",
                "dataset": self.dataset,
                "objective": "Dispersion",
                "knn_contamination": self.contamination  # Updated config
            },
            name=f"DSM_annealing_enhanced--dataset:{self.dataset}"
        )

        f1_list = []
        auc_list = []
        pr_list = []

        dispersion_list = []

        std_dispersion_list = []

        for train_index, val_index in kfold.split(X_train):
            X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
            train_loader = DataLoader(torch.from_numpy(X_train_fold).float(), batch_size=self.batch_size, shuffle=True, drop_last=True)
            val_loader = DataLoader(torch.from_numpy(X_val_fold).float(), batch_size=self.batch_size, shuffle=False, drop_last=False)

            if self.model is None:  # Initialize the model only once
                # params = {
                #     "d_main": 256,
                #     "n_blocks": 3,
                #     "d_hidden": 256,
                #     "dropout_first": 0.2,
                #     "dropout_second": 0.1
                # }
                # self.model = ResNetDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)
                
                params = {
                        "n_layers": 3,        # Number of hidden layers
                        "d_hidden": 128,      # Hidden dimension
                        "dropout": 0.01,      # Dropout rate
                }
                self.model = FeedForwardDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)

            optimizer = Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', 0.5, 40)
            
            # Add warm-up parameters
            warmup_epochs = 2
            warmup_factor = 0.01  # Start at 1% of target learning rate

            # Initialize tracking variables for direction changes
            np.random.seed(42)
            # Get both low and high density indices
            
            # low_density_indices = np.where(Y_test == 1)[0]
            low_density_indices = self.select_low_knn_density_points(X_train_fold, True,n_samples=50)
            high_density_indices = self.select_low_knn_density_points(X_train_fold, False,n_samples=5000)#[:len(low_density_indices)]
            
            # Create samples for both low and high density points
            low_density_samples = torch.from_numpy(X_train_fold[low_density_indices]).float().to(self.device)
            high_density_samples = torch.from_numpy(X_train_fold[high_density_indices]).float().to(self.device)
            
            # Initialize previous scores for both types
            prev_scores_low = None
            prev_scores_high = None
            prev_scores_low_perturbed = None
            prev_scores_high_perturbed = None
            
            knn_precision = 0.0
            if self.contamination < 0.5:
                self.knn = NearestNeighbors(n_neighbors=2)  # Use 5 nearest neighbors
                self.knn.fit(X_train)
                
                # Get distances to k-th nearest neighbor for training data
                train_distances, _ = self.knn.kneighbors(X_train)
                train_knn_distances = train_distances[:, -1]  # Distance to k-th neighbor
                
                # Find the maximum kNN distance in training data
                self.max_train_distance = np.max(train_knn_distances)
                
                # Get distances for test data
                test_distances, _ = self.knn.kneighbors(X_test)
                test_knn_distances = test_distances[:, -1]  # Distance to k-th neighbor
                
                # Label points with distance > max_train_distance as anomalies
                svm_predictions = np.where(test_knn_distances > self.max_train_distance*0.5, -1, 1)
                abnormal_indices = np.where(svm_predictions==-1)[0]
                
                decision_scores = -test_knn_distances  # Negative so more negative = more anomalous
                
                anomaly_mask = np.zeros(len(X_test))
                anomaly_mask[svm_predictions == -1] = decision_scores[svm_predictions == -1]
                
                svm_predictions_binary = np.where(svm_predictions == -1, 1, 0)
                knn_precision = precision_score(Y_test, svm_predictions_binary)
            else:
                abnormal_indices = np.array([])
                anomaly_mask = np.zeros(len(X_test))

            current_sigma = 0
            epoch = 0

            # Tracking lists for low density points
            mean_cosine_sim_list_low = []
            std_cosine_sim_list_low = []
            mean_angle_diff_list_low = []
            std_angle_diff_list_low = []
            mean_cosine_sim_list_low_perturbed = []
            std_cosine_sim_list_low_perturbed = []
            mean_angle_diff_list_low_perturbed = []
            std_angle_diff_list_low_perturbed = []
            norm_sum_list_low = []
            norm_sum_list_low_perturbed = []
            
            # Tracking lists for high density points
            mean_cosine_sim_list_high = []
            std_cosine_sim_list_high = []
            mean_angle_diff_list_high = []
            std_angle_diff_list_high = []
            mean_cosine_sim_list_high_perturbed = []
            std_cosine_sim_list_high_perturbed = []
            mean_angle_diff_list_high_perturbed = []
            std_angle_diff_list_high_perturbed = []
            norm_sum_list_high = []
            norm_sum_list_high_perturbed = []
            
            # Additional tracking lists for rate of change calculations
            # Low density
            angular_dispersion_list_low = []
            mean_angle_from_mean_list_low = []
            avg_angular_dispersion_change_list_low = []
            angular_dispersion_list_low_perturbed = []
            mean_angle_from_mean_list_low_perturbed = []
            avg_angular_dispersion_change_list_low_perturbed = []
            
            # High density
            angular_dispersion_list_high = []
            mean_angle_from_mean_list_high = []
            avg_angular_dispersion_change_list_high = []
            angular_dispersion_list_high_perturbed = []
            mean_angle_from_mean_list_high_perturbed = []
            avg_angular_dispersion_change_list_high_perturbed = []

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
                    current_scores_high_perturbed = self.model(perturbed_high_samples)
                    
                    # Option 1: Scale each score vector's norms individually, then compute group norms
                    current_scores_low_norms = torch.norm(current_scores_low, p=2, dim=1, keepdim=True)
                    current_scores_high_norms = torch.norm(current_scores_high, p=2, dim=1, keepdim=True)
                    current_scores_low_perturbed_norms = torch.norm(current_scores_low_perturbed, p=2, dim=1, keepdim=True)
                    current_scores_high_perturbed_norms = torch.norm(current_scores_high_perturbed, p=2, dim=1, keepdim=True)

                    # Combine all individual norms for scaling
                    all_norms = torch.cat([
                        current_scores_low_norms.flatten(),
                        current_scores_high_norms.flatten(),
                        current_scores_low_perturbed_norms.flatten(),
                        current_scores_high_perturbed_norms.flatten()
                    ], dim=0)
                    

                    # Min-max scale all individual norms together
                    scaler = MinMaxScaler()
                    all_norms_scaled = scaler.fit_transform(all_norms.cpu().numpy().reshape(-1, 1)).flatten()

                    # Split back and reshape
                    n_low = current_scores_low.shape[0]
                    n_high = current_scores_high.shape[0]

                    low_norms_scaled = all_norms_scaled[:n_low]
                    high_norms_scaled = all_norms_scaled[n_low:n_low+n_high]
                    low_perturbed_norms_scaled = all_norms_scaled[n_low+n_high:n_low+n_high+n_low]
                    high_perturbed_norms_scaled = all_norms_scaled[n_low+n_high+n_low:]

                    # Calculate group means of scaled norms
                    norm_low_scaled = np.mean(low_norms_scaled)
                    norm_high_scaled = np.mean(high_norms_scaled)
                    norm_low_perturbed_scaled = np.mean(low_perturbed_norms_scaled)
                    norm_high_perturbed_scaled = np.mean(high_perturbed_norms_scaled)
                    std_norm_low_scaled = np.std(low_norms_scaled)
                    std_norm_high_scaled = np.std(high_norms_scaled)
                    std_norm_low_perturbed_scaled = np.std(low_perturbed_norms_scaled)
                    std_norm_high_perturbed_scaled = np.std(high_perturbed_norms_scaled)

                    # Calculate differences in scaled norms (low - high)
                    diff_norm_scaled = norm_low_scaled - norm_high_scaled
                    diff_norm_perturbed_scaled = norm_low_perturbed_scaled - norm_high_perturbed_scaled

                    ratio_norm_scaled = norm_low_scaled / norm_high_scaled if norm_high_scaled != 0 else 0
                    ratio_norm_perturbed_scaled = norm_low_perturbed_scaled / norm_high_perturbed_scaled if norm_high_perturbed_scaled != 0 else 0

                    # Calculate relative differences in scaled norms
                    rel_diff_norm_scaled = (diff_norm_scaled / norm_high_scaled) * 100 if norm_high_scaled != 0 else 0
                    rel_diff_norm_perturbed_scaled = (diff_norm_perturbed_scaled / norm_high_perturbed_scaled) * 100 if norm_high_perturbed_scaled != 0 else 0
                    
                    if prev_scores_low is not None:
                        # Calculate cosine similarities between consecutive score vectors
                        cosine_similarities_low = []
                        angle_differences_low = []
                        
                        sum_of_all_vectors_low = torch.sum(current_scores_low, dim=0)
                        norm_sum_low = torch.norm(sum_of_all_vectors_low, p=2).item()
                        norm_sum_list_low.append(norm_sum_low)
                        
                        if len(norm_sum_list_low) > number_of_samples:
                            norm_sum_list_low = norm_sum_list_low[1:]
                        
                        for i in range(current_scores_low.shape[0]):
                            # Cosine similarity
                            cos_sim = torch.nn.functional.cosine_similarity(
                                prev_scores_low[i].unsqueeze(0), 
                                current_scores_low[i].unsqueeze(0), 
                                dim=1
                            ).item()
                            cosine_similarities_low.append(cos_sim)
                            
                            # Angle difference (in degrees)
                            angle_diff = np.arccos(np.clip(cos_sim, -1, 1)) * 180 / np.pi
                            angle_differences_low.append(angle_diff)
                        
                        # Track statistics
                        mean_cosine_sim_list_low.append(np.mean(cosine_similarities_low))
                        std_cosine_sim_list_low.append(np.std(cosine_similarities_low))
                        mean_angle_diff_list_low.append(np.mean(angle_differences_low))
                        std_angle_diff_list_low.append(np.std(angle_differences_low))
                        
                        # Maintain window size
                        if len(mean_cosine_sim_list_low) > number_of_samples:
                            mean_cosine_sim_list_low = mean_cosine_sim_list_low[1:]
                            std_cosine_sim_list_low = std_cosine_sim_list_low[1:]
                            mean_angle_diff_list_low = mean_angle_diff_list_low[1:]
                            std_angle_diff_list_low = std_angle_diff_list_low[1:]

                        # Calculate angular dispersion for low density points
                        current_scores_low_normalized = torch.nn.functional.normalize(current_scores_low, p=2, dim=1)
                        mean_direction_low = torch.mean(current_scores_low_normalized, dim=0)
                        mean_direction_low_normalized = torch.nn.functional.normalize(mean_direction_low.unsqueeze(0), p=2, dim=1)
                        
                        angles_from_mean_low = []
                        for i in range(current_scores_low.shape[0]):
                            cos_sim_mean = torch.nn.functional.cosine_similarity(
                                current_scores_low_normalized[i].unsqueeze(0),
                                mean_direction_low_normalized,
                                dim=1
                            ).item()
                            angle_from_mean = np.arccos(np.clip(cos_sim_mean, -1, 1)) * 180 / np.pi
                            angles_from_mean_low.append(angle_from_mean)
                        
                        angular_dispersion_low = np.std(angles_from_mean_low)
                        mean_angle_from_mean_low = np.mean(angles_from_mean_low)
                        
                        # Track angular dispersion
                        angular_dispersion_list_low.append(angular_dispersion_low)
                        dispersion_list.append(angular_dispersion_low)
                        mean_angle_from_mean_list_low.append(mean_angle_from_mean_low)
                        
                        if len(angular_dispersion_list_low) > number_of_samples:
                            angular_dispersion_list_low = angular_dispersion_list_low[1:]
                            mean_angle_from_mean_list_low = mean_angle_from_mean_list_low[1:]
                        if len(dispersion_list) > check_point_len:
                            dispersion_list = dispersion_list[1:]

                        # Calculate rate of change of angular dispersion (first derivative)
                        if len(angular_dispersion_list_low) >= 2:
                            angular_dispersion_diffs_low = [angular_dispersion_list_low[i+1] - angular_dispersion_list_low[i] 
                                                    for i in range(len(angular_dispersion_list_low)-1)]
                            avg_angular_dispersion_change_low = sum(angular_dispersion_diffs_low) / len(angular_dispersion_diffs_low)
                        else:
                            avg_angular_dispersion_change_low = 0

                        # Track first derivative for second derivative calculation
                        avg_angular_dispersion_change_list_low.append(avg_angular_dispersion_change_low)
                        
                        if len(avg_angular_dispersion_change_list_low) > number_of_samples:
                            avg_angular_dispersion_change_list_low = avg_angular_dispersion_change_list_low[1:]
                        
                        # Calculate rate of change of rate of change (second derivative)
                        if len(avg_angular_dispersion_change_list_low) >= 2:
                            second_derivative_diffs_low = [avg_angular_dispersion_change_list_low[i+1] - avg_angular_dispersion_change_list_low[i] 
                                                    for i in range(len(avg_angular_dispersion_change_list_low)-1)]
                            second_derivative_angular_dispersion_low = sum(second_derivative_diffs_low) / len(second_derivative_diffs_low)
                        else:
                            second_derivative_angular_dispersion_low = 0
                            
                        # Calculate rate of change of std cosine similarity
                        if len(std_cosine_sim_list_low) >= 2:
                            std_cosine_sim_diffs_low = [std_cosine_sim_list_low[i+1] - std_cosine_sim_list_low[i] 
                                                for i in range(len(std_cosine_sim_list_low)-1)]
                            rate_of_change_std_cosine_sim_low = sum(std_cosine_sim_diffs_low) / len(std_cosine_sim_diffs_low)
                        else:
                            rate_of_change_std_cosine_sim_low = 0

                    # Process LOW DENSITY scores (perturbed)
                    if prev_scores_low_perturbed is not None:
                        # Calculate cosine similarities and angle differences for perturbed scores
                        cosine_similarities_low_perturbed = []
                        angle_differences_low_perturbed = []
                        
                        sum_of_all_vectors_low_perturbed = torch.sum(current_scores_low_perturbed, dim=0)
                        norm_sum_low_perturbed = torch.norm(sum_of_all_vectors_low_perturbed, p=2).item()
                        norm_sum_list_low_perturbed.append(norm_sum_low_perturbed)

                        if len(norm_sum_list_low_perturbed) > number_of_samples:
                            norm_sum_list_low_perturbed = norm_sum_list_low_perturbed[1:]
                        
                        for i in range(current_scores_low_perturbed.shape[0]):
                            # Cosine similarity
                            cos_sim_perturbed = torch.nn.functional.cosine_similarity(
                                prev_scores_low_perturbed[i].unsqueeze(0), 
                                current_scores_low_perturbed[i].unsqueeze(0), 
                                dim=1
                            ).item()
                            cosine_similarities_low_perturbed.append(cos_sim_perturbed)
                            
                            # Angle difference (in degrees)
                            angle_diff_perturbed = np.arccos(np.clip(cos_sim_perturbed, -1, 1)) * 180 / np.pi
                            angle_differences_low_perturbed.append(angle_diff_perturbed)
                        
                        # Track perturbed statistics
                        mean_cosine_sim_list_low_perturbed.append(np.mean(cosine_similarities_low_perturbed))
                        std_cosine_sim_list_low_perturbed.append(np.std(cosine_similarities_low_perturbed))
                        mean_angle_diff_list_low_perturbed.append(np.mean(angle_differences_low_perturbed))
                        std_angle_diff_list_low_perturbed.append(np.std(angle_differences_low_perturbed))
                        
                        # Maintain window size for perturbed metrics
                        if len(mean_cosine_sim_list_low_perturbed) > number_of_samples:
                            mean_cosine_sim_list_low_perturbed = mean_cosine_sim_list_low_perturbed[1:]
                            std_cosine_sim_list_low_perturbed = std_cosine_sim_list_low_perturbed[1:]
                            mean_angle_diff_list_low_perturbed = mean_angle_diff_list_low_perturbed[1:]
                            std_angle_diff_list_low_perturbed = std_angle_diff_list_low_perturbed[1:]

                        # Calculate angular dispersion for perturbed low density scores
                        current_scores_low_perturbed_normalized = torch.nn.functional.normalize(current_scores_low_perturbed, p=2, dim=1)
                        mean_direction_low_perturbed = torch.mean(current_scores_low_perturbed_normalized, dim=0)
                        mean_direction_low_perturbed_normalized = torch.nn.functional.normalize(mean_direction_low_perturbed.unsqueeze(0), p=2, dim=1)
                        
                        angles_from_mean_low_perturbed = []
                        for i in range(current_scores_low_perturbed.shape[0]):
                            cos_sim_mean_perturbed = torch.nn.functional.cosine_similarity(
                                current_scores_low_perturbed_normalized[i].unsqueeze(0),
                                mean_direction_low_perturbed_normalized,
                                dim=1
                            ).item()
                            angle_from_mean_perturbed = np.arccos(np.clip(cos_sim_mean_perturbed, -1, 1)) * 180 / np.pi
                            angles_from_mean_low_perturbed.append(angle_from_mean_perturbed)
                        
                        angular_dispersion_low_perturbed = np.std(angles_from_mean_low_perturbed)
                        mean_angle_from_mean_low_perturbed = np.mean(angles_from_mean_low_perturbed)
                        
                        # Track angular dispersion for perturbed
                        angular_dispersion_list_low_perturbed.append(angular_dispersion_low_perturbed)
                        mean_angle_from_mean_list_low_perturbed.append(mean_angle_from_mean_low_perturbed)
                        
                        if len(angular_dispersion_list_low_perturbed) > number_of_samples:
                            angular_dispersion_list_low_perturbed = angular_dispersion_list_low_perturbed[1:]
                            mean_angle_from_mean_list_low_perturbed = mean_angle_from_mean_list_low_perturbed[1:]

                        # Calculate rate of change of angular dispersion for perturbed (first derivative)
                        if len(angular_dispersion_list_low_perturbed) >= 2:
                            angular_dispersion_diffs_low_perturbed = [angular_dispersion_list_low_perturbed[i+1] - angular_dispersion_list_low_perturbed[i] 
                                                                for i in range(len(angular_dispersion_list_low_perturbed)-1)]
                            avg_angular_dispersion_change_low_perturbed = sum(angular_dispersion_diffs_low_perturbed) / len(angular_dispersion_diffs_low_perturbed)
                        else:
                            avg_angular_dispersion_change_low_perturbed = 0

                        # Track first derivative for second derivative calculation (perturbed)
                        avg_angular_dispersion_change_list_low_perturbed.append(avg_angular_dispersion_change_low_perturbed)

                        if len(avg_angular_dispersion_change_list_low_perturbed) > number_of_samples:
                            avg_angular_dispersion_change_list_low_perturbed = avg_angular_dispersion_change_list_low_perturbed[1:]

                        # Calculate rate of change of rate of change (second derivative) for perturbed
                        if len(avg_angular_dispersion_change_list_low_perturbed) >= 2:
                            second_derivative_diffs_low_perturbed = [avg_angular_dispersion_change_list_low_perturbed[i+1] - avg_angular_dispersion_change_list_low_perturbed[i] 
                                                            for i in range(len(avg_angular_dispersion_change_list_low_perturbed)-1)]
                            second_derivative_angular_dispersion_low_perturbed = sum(second_derivative_diffs_low_perturbed) / len(second_derivative_diffs_low_perturbed)
                        else:
                            second_derivative_angular_dispersion_low_perturbed = 0
                            
                        # Calculate rate of change of std cosine similarity for perturbed
                        if len(std_cosine_sim_list_low_perturbed) >= 2:
                            std_cosine_sim_diffs_low_perturbed = [std_cosine_sim_list_low_perturbed[i+1] - std_cosine_sim_list_low_perturbed[i] 
                                                        for i in range(len(std_cosine_sim_list_low_perturbed)-1)]
                            rate_of_change_std_cosine_sim_low_perturbed = sum(std_cosine_sim_diffs_low_perturbed) / len(std_cosine_sim_diffs_low_perturbed)
                        else:
                            rate_of_change_std_cosine_sim_low_perturbed = 0

                    # Process HIGH DENSITY scores (original)
                    if prev_scores_high is not None:
                        # Calculate cosine similarities between consecutive score vectors
                        cosine_similarities_high = []
                        angle_differences_high = []
                        
                        sum_of_all_vectors_high = torch.sum(current_scores_high, dim=0)
                        norm_sum_high = torch.norm(sum_of_all_vectors_high, p=2).item()
                        norm_sum_list_high.append(norm_sum_high)
                        
                        if len(norm_sum_list_high) > number_of_samples:
                            norm_sum_list_high = norm_sum_list_high[1:]
                        
                        for i in range(current_scores_high.shape[0]):
                            # Cosine similarity
                            cos_sim = torch.nn.functional.cosine_similarity(
                                prev_scores_high[i].unsqueeze(0), 
                                current_scores_high[i].unsqueeze(0), 
                                dim=1
                            ).item()
                            cosine_similarities_high.append(cos_sim)
                            
                            # Angle difference (in degrees)
                            angle_diff = np.arccos(np.clip(cos_sim, -1, 1)) * 180 / np.pi
                            angle_differences_high.append(angle_diff)
                        
                        # Track statistics
                        mean_cosine_sim_list_high.append(np.mean(cosine_similarities_high))
                        std_cosine_sim_list_high.append(np.std(cosine_similarities_high))
                        mean_angle_diff_list_high.append(np.mean(angle_differences_high))
                        std_angle_diff_list_high.append(np.std(angle_differences_high))
                        
                        # Maintain window size
                        if len(mean_cosine_sim_list_high) > number_of_samples:
                            mean_cosine_sim_list_high = mean_cosine_sim_list_high[1:]
                            std_cosine_sim_list_high = std_cosine_sim_list_high[1:]
                            mean_angle_diff_list_high = mean_angle_diff_list_high[1:]
                            std_angle_diff_list_high = std_angle_diff_list_high[1:]

                        # Calculate angular dispersion for high density points
                        current_scores_high_normalized = torch.nn.functional.normalize(current_scores_high, p=2, dim=1)
                        mean_direction_high = torch.mean(current_scores_high_normalized, dim=0)
                        mean_direction_high_normalized = torch.nn.functional.normalize(mean_direction_high.unsqueeze(0), p=2, dim=1)
                        
                        angles_from_mean_high = []
                        for i in range(current_scores_high.shape[0]):
                            cos_sim_mean = torch.nn.functional.cosine_similarity(
                                current_scores_high_normalized[i].unsqueeze(0),
                                mean_direction_high_normalized,
                                dim=1
                            ).item()
                            angle_from_mean = np.arccos(np.clip(cos_sim_mean, -1, 1)) * 180 / np.pi
                            angles_from_mean_high.append(angle_from_mean)
                        
                        angular_dispersion_high = np.std(angles_from_mean_high)
                        mean_angle_from_mean_high = np.mean(angles_from_mean_high)
                        
                        # Track angular dispersion
                        angular_dispersion_list_high.append(angular_dispersion_high)
                        mean_angle_from_mean_list_high.append(mean_angle_from_mean_high)
                        
                        if len(angular_dispersion_list_high) > number_of_samples:
                            angular_dispersion_list_high = angular_dispersion_list_high[1:]
                            mean_angle_from_mean_list_high = mean_angle_from_mean_list_high[1:]

                        # Calculate rate of change of angular dispersion (first derivative)
                        if len(angular_dispersion_list_high) >= 2:
                            angular_dispersion_diffs_high = [angular_dispersion_list_high[i+1] - angular_dispersion_list_high[i] 
                                                    for i in range(len(angular_dispersion_list_high)-1)]
                            avg_angular_dispersion_change_high = sum(angular_dispersion_diffs_high) / len(angular_dispersion_diffs_high)
                        else:
                            avg_angular_dispersion_change_high = 0

                        # Track first derivative for second derivative calculation
                        avg_angular_dispersion_change_list_high.append(avg_angular_dispersion_change_high)
                        
                        if len(avg_angular_dispersion_change_list_high) > number_of_samples:
                            avg_angular_dispersion_change_list_high = avg_angular_dispersion_change_list_high[1:]
                        
                        # Calculate rate of change of rate of change (second derivative)
                        if len(avg_angular_dispersion_change_list_high) >= 2:
                            second_derivative_diffs_high = [avg_angular_dispersion_change_list_high[i+1] - avg_angular_dispersion_change_list_high[i] 
                                                    for i in range(len(avg_angular_dispersion_change_list_high)-1)]
                            second_derivative_angular_dispersion_high = sum(second_derivative_diffs_high) / len(second_derivative_diffs_high)
                        else:
                            second_derivative_angular_dispersion_high = 0
                            
                        # Calculate rate of change of std cosine similarity
                        if len(std_cosine_sim_list_high) >= 2:
                            std_cosine_sim_diffs_high = [std_cosine_sim_list_high[i+1] - std_cosine_sim_list_high[i] 
                                                for i in range(len(std_cosine_sim_list_high)-1)]
                            rate_of_change_std_cosine_sim_high = sum(std_cosine_sim_diffs_high) / len(std_cosine_sim_diffs_high)
                        else:
                            rate_of_change_std_cosine_sim_high = 0

                    # Process HIGH DENSITY scores (perturbed)
                    if prev_scores_high_perturbed is not None:
                        # Calculate cosine similarities and angle differences for perturbed scores
                        cosine_similarities_high_perturbed = []
                        angle_differences_high_perturbed = []
                        
                        sum_of_all_vectors_high_perturbed = torch.sum(current_scores_high_perturbed, dim=0)
                        norm_sum_high_perturbed = torch.norm(sum_of_all_vectors_high_perturbed, p=2).item()
                        norm_sum_list_high_perturbed.append(norm_sum_high_perturbed)

                        if len(norm_sum_list_high_perturbed) > number_of_samples:
                            norm_sum_list_high_perturbed = norm_sum_list_high_perturbed[1:]
                        
                        for i in range(current_scores_high_perturbed.shape[0]):
                            # Cosine similarity
                            cos_sim_perturbed = torch.nn.functional.cosine_similarity(
                                prev_scores_high_perturbed[i].unsqueeze(0), 
                                current_scores_high_perturbed[i].unsqueeze(0), 
                                dim=1
                            ).item()
                            cosine_similarities_high_perturbed.append(cos_sim_perturbed)
                            
                            # Angle difference (in degrees)
                            angle_diff_perturbed = np.arccos(np.clip(cos_sim_perturbed, -1, 1)) * 180 / np.pi
                            angle_differences_high_perturbed.append(angle_diff_perturbed)
                        
                        # Track perturbed statistics
                        mean_cosine_sim_list_high_perturbed.append(np.mean(cosine_similarities_high_perturbed))
                        std_cosine_sim_list_high_perturbed.append(np.std(cosine_similarities_high_perturbed))
                        mean_angle_diff_list_high_perturbed.append(np.mean(angle_differences_high_perturbed))
                        std_angle_diff_list_high_perturbed.append(np.std(angle_differences_high_perturbed))
                        
                        # Maintain window size for perturbed metrics
                        if len(mean_cosine_sim_list_high_perturbed) > number_of_samples:
                            mean_cosine_sim_list_high_perturbed = mean_cosine_sim_list_high_perturbed[1:]
                            std_cosine_sim_list_high_perturbed = std_cosine_sim_list_high_perturbed[1:]
                            mean_angle_diff_list_high_perturbed = mean_angle_diff_list_high_perturbed[1:]
                            std_angle_diff_list_high_perturbed = std_angle_diff_list_high_perturbed[1:]

                        # Calculate angular dispersion for perturbed high density scores
                        current_scores_high_perturbed_normalized = torch.nn.functional.normalize(current_scores_high_perturbed, p=2, dim=1)
                        mean_direction_high_perturbed = torch.mean(current_scores_high_perturbed_normalized, dim=0)
                        mean_direction_high_perturbed_normalized = torch.nn.functional.normalize(mean_direction_high_perturbed.unsqueeze(0), p=2, dim=1)
                        
                        angles_from_mean_high_perturbed = []
                        for i in range(current_scores_high_perturbed.shape[0]):
                            cos_sim_mean_perturbed = torch.nn.functional.cosine_similarity(
                                current_scores_high_perturbed_normalized[i].unsqueeze(0),
                                mean_direction_high_perturbed_normalized,
                                dim=1
                            ).item()
                            angle_from_mean_perturbed = np.arccos(np.clip(cos_sim_mean_perturbed, -1, 1)) * 180 / np.pi
                            angles_from_mean_high_perturbed.append(angle_from_mean_perturbed)
                        
                        angular_dispersion_high_perturbed = np.std(angles_from_mean_high_perturbed)
                        mean_angle_from_mean_high_perturbed = np.mean(angles_from_mean_high_perturbed)
                        
                        # Track angular dispersion for perturbed
                        angular_dispersion_list_high_perturbed.append(angular_dispersion_high_perturbed)
                        mean_angle_from_mean_list_high_perturbed.append(mean_angle_from_mean_high_perturbed)
                        
                        if len(angular_dispersion_list_high_perturbed) > number_of_samples:
                            angular_dispersion_list_high_perturbed = angular_dispersion_list_high_perturbed[1:]
                            mean_angle_from_mean_list_high_perturbed = mean_angle_from_mean_list_high_perturbed[1:]

                        # Calculate rate of change of angular dispersion for perturbed (first derivative)
                        if len(angular_dispersion_list_high_perturbed) >= 2:
                            angular_dispersion_diffs_high_perturbed = [angular_dispersion_list_high_perturbed[i+1] - angular_dispersion_list_high_perturbed[i] 
                                                                for i in range(len(angular_dispersion_list_high_perturbed)-1)]
                            avg_angular_dispersion_change_high_perturbed = sum(angular_dispersion_diffs_high_perturbed) / len(angular_dispersion_diffs_high_perturbed)
                        else:
                            avg_angular_dispersion_change_high_perturbed = 0

                        # Track first derivative for second derivative calculation (perturbed)
                        avg_angular_dispersion_change_list_high_perturbed.append(avg_angular_dispersion_change_high_perturbed)

                        if len(avg_angular_dispersion_change_list_high_perturbed) > number_of_samples:
                            avg_angular_dispersion_change_list_high_perturbed = avg_angular_dispersion_change_list_high_perturbed[1:]

                        # Calculate rate of change of rate of change (second derivative) for perturbed
                        if len(avg_angular_dispersion_change_list_high_perturbed) >= 2:
                            second_derivative_diffs_high_perturbed = [avg_angular_dispersion_change_list_high_perturbed[i+1] - avg_angular_dispersion_change_list_high_perturbed[i] 
                                                            for i in range(len(avg_angular_dispersion_change_list_high_perturbed)-1)]
                            second_derivative_angular_dispersion_high_perturbed = sum(second_derivative_diffs_high_perturbed) / len(second_derivative_diffs_high_perturbed)
                        else:
                            second_derivative_angular_dispersion_high_perturbed = 0
                            
                        # Calculate rate of change of std cosine similarity for perturbed
                        if len(std_cosine_sim_list_high_perturbed) >= 2:
                            std_cosine_sim_diffs_high_perturbed = [std_cosine_sim_list_high_perturbed[i+1] - std_cosine_sim_list_high_perturbed[i] 
                                                        for i in range(len(std_cosine_sim_list_high_perturbed)-1)]
                            rate_of_change_std_cosine_sim_high_perturbed = sum(std_cosine_sim_diffs_high_perturbed) / len(std_cosine_sim_diffs_high_perturbed)
                        else:
                            rate_of_change_std_cosine_sim_high_perturbed = 0

                        # Calculate differences between low and high density metrics when we have enough samples
                        if (len(mean_cosine_sim_list_low) >= number_of_samples and 
                            len(angular_dispersion_list_low) >= number_of_samples and
                            len(mean_cosine_sim_list_low_perturbed) >= number_of_samples and
                            len(angular_dispersion_list_low_perturbed) >= number_of_samples and
                            len(mean_cosine_sim_list_high) >= number_of_samples and 
                            len(angular_dispersion_list_high) >= number_of_samples and
                            len(mean_cosine_sim_list_high_perturbed) >= number_of_samples and
                            len(angular_dispersion_list_high_perturbed) >= number_of_samples):
                            
                            # Calculate difference metrics (low - high)
                            # Angular metrics differences (original)
                            diff_mean_cosine_similarity_low_vs_high = np.mean(mean_cosine_sim_list_low) - np.mean(mean_cosine_sim_list_high)
                            diff_std_cosine_similarity_low_vs_high = np.mean(std_cosine_sim_list_low) - np.mean(std_cosine_sim_list_high)
                            diff_mean_angle_difference_low_vs_high = np.mean(mean_angle_diff_list_low) - np.mean(mean_angle_diff_list_high)
                            diff_std_angle_difference_low_vs_high = np.mean(std_angle_diff_list_low) - np.mean(std_angle_diff_list_high)
                            diff_angular_dispersion_low_vs_high = np.mean(angular_dispersion_list_low) - np.mean(angular_dispersion_list_high)
                            diff_std_angular_dispersion_low_vs_high = np.std(angular_dispersion_list_low) - np.std(angular_dispersion_list_high)
                            diff_mean_angle_from_mean_direction_low_vs_high = np.mean(mean_angle_from_mean_list_low) - np.mean(mean_angle_from_mean_list_high)
                            diff_avg_angular_dispersion_change_low_vs_high = avg_angular_dispersion_change_low - avg_angular_dispersion_change_high
                            diff_second_derivative_angular_dispersion_low_vs_high = second_derivative_angular_dispersion_low - second_derivative_angular_dispersion_high
                            diff_rate_of_change_std_cosine_sim_low_vs_high = rate_of_change_std_cosine_sim_low - rate_of_change_std_cosine_sim_high
                            
                            # Angular metrics differences (perturbed)
                            diff_mean_cosine_similarity_low_vs_high_perturbed = np.mean(mean_cosine_sim_list_low_perturbed) - np.mean(mean_cosine_sim_list_high_perturbed)
                            diff_std_cosine_similarity_low_vs_high_perturbed = np.mean(std_cosine_sim_list_low_perturbed) - np.mean(std_cosine_sim_list_high_perturbed)
                            diff_mean_angle_difference_low_vs_high_perturbed = np.mean(mean_angle_diff_list_low_perturbed) - np.mean(mean_angle_diff_list_high_perturbed)
                            diff_std_angle_difference_low_vs_high_perturbed = np.mean(std_angle_diff_list_low_perturbed) - np.mean(std_angle_diff_list_high_perturbed)
                            diff_angular_dispersion_low_vs_high_perturbed = np.mean(angular_dispersion_list_low_perturbed) - np.mean(angular_dispersion_list_high_perturbed)
                            diff_std_angular_dispersion_low_vs_high_perturbed = np.std(angular_dispersion_list_low_perturbed) - np.std(angular_dispersion_list_high_perturbed)
                            diff_mean_angle_from_mean_direction_low_vs_high_perturbed = np.mean(mean_angle_from_mean_list_low_perturbed) - np.mean(mean_angle_from_mean_list_high_perturbed)
                            diff_avg_angular_dispersion_change_low_vs_high_perturbed = avg_angular_dispersion_change_low_perturbed - avg_angular_dispersion_change_high_perturbed
                            diff_second_derivative_angular_dispersion_low_vs_high_perturbed = second_derivative_angular_dispersion_low_perturbed - second_derivative_angular_dispersion_high_perturbed
                            diff_rate_of_change_std_cosine_sim_low_vs_high_perturbed = rate_of_change_std_cosine_sim_low_perturbed - rate_of_change_std_cosine_sim_high_perturbed
                            
                            # Norm sum differences
                            diff_norm_sum_low_vs_high = np.mean(norm_sum_list_low) - np.mean(norm_sum_list_high)
                            diff_norm_sum_low_vs_high_perturbed = np.mean(norm_sum_list_low_perturbed) - np.mean(norm_sum_list_high_perturbed)
                            
                            # Calculate relative differences (percentage change from high to low)
                            # Angular metrics relative differences (original)
                            rel_diff_mean_cosine_similarity_low_vs_high = (diff_mean_cosine_similarity_low_vs_high / np.mean(mean_cosine_sim_list_high)) * 100 if np.mean(mean_cosine_sim_list_high) != 0 else 0
                            rel_diff_std_cosine_similarity_low_vs_high = (diff_std_cosine_similarity_low_vs_high / np.mean(std_cosine_sim_list_high)) * 100 if np.mean(std_cosine_sim_list_high) != 0 else 0
                            rel_diff_mean_angle_difference_low_vs_high = (diff_mean_angle_difference_low_vs_high / np.mean(mean_angle_diff_list_high)) * 100 if np.mean(mean_angle_diff_list_high) != 0 else 0
                            rel_diff_std_angle_difference_low_vs_high = (diff_std_angle_difference_low_vs_high / np.mean(std_angle_diff_list_high)) * 100 if np.mean(std_angle_diff_list_high) != 0 else 0
                            rel_diff_angular_dispersion_low_vs_high = (diff_angular_dispersion_low_vs_high / np.mean(angular_dispersion_list_high)) * 100 if np.mean(angular_dispersion_list_high) != 0 else 0
                            rel_diff_std_angular_dispersion_low_vs_high = (diff_std_angular_dispersion_low_vs_high / np.std(angular_dispersion_list_high)) * 100 if np.std(angular_dispersion_list_high) != 0 else 0
                            rel_diff_mean_angle_from_mean_direction_low_vs_high = (diff_mean_angle_from_mean_direction_low_vs_high / np.mean(mean_angle_from_mean_list_high)) * 100 if np.mean(mean_angle_from_mean_list_high) != 0 else 0
                            rel_diff_avg_angular_dispersion_change_low_vs_high = (diff_avg_angular_dispersion_change_low_vs_high / avg_angular_dispersion_change_high) * 100 if avg_angular_dispersion_change_high != 0 else 0
                            rel_diff_second_derivative_angular_dispersion_low_vs_high = (diff_second_derivative_angular_dispersion_low_vs_high / second_derivative_angular_dispersion_high) * 100 if second_derivative_angular_dispersion_high != 0 else 0
                            rel_diff_rate_of_change_std_cosine_sim_low_vs_high = (diff_rate_of_change_std_cosine_sim_low_vs_high / rate_of_change_std_cosine_sim_high) * 100 if rate_of_change_std_cosine_sim_high != 0 else 0
                            
                            # Angular metrics relative differences (perturbed)
                            rel_diff_mean_cosine_similarity_low_vs_high_perturbed = (diff_mean_cosine_similarity_low_vs_high_perturbed / np.mean(mean_cosine_sim_list_high_perturbed)) * 100 if np.mean(mean_cosine_sim_list_high_perturbed) != 0 else 0
                            rel_diff_std_cosine_similarity_low_vs_high_perturbed = (diff_std_cosine_similarity_low_vs_high_perturbed / np.mean(std_cosine_sim_list_high_perturbed)) * 100 if np.mean(std_cosine_sim_list_high_perturbed) != 0 else 0
                            rel_diff_mean_angle_difference_low_vs_high_perturbed = (diff_mean_angle_difference_low_vs_high_perturbed / np.mean(mean_angle_diff_list_high_perturbed)) * 100 if np.mean(mean_angle_diff_list_high_perturbed) != 0 else 0
                            rel_diff_std_angle_difference_low_vs_high_perturbed = (diff_std_angle_difference_low_vs_high_perturbed / np.mean(std_angle_diff_list_high_perturbed)) * 100 if np.mean(std_angle_diff_list_high_perturbed) != 0 else 0
                            rel_diff_angular_dispersion_low_vs_high_perturbed = (diff_angular_dispersion_low_vs_high_perturbed / np.mean(angular_dispersion_list_high_perturbed)) * 100 if np.mean(angular_dispersion_list_high_perturbed) != 0 else 0
                            rel_diff_std_angular_dispersion_low_vs_high_perturbed = (diff_std_angular_dispersion_low_vs_high_perturbed / np.std(angular_dispersion_list_high_perturbed)) * 100 if np.std(angular_dispersion_list_high_perturbed) != 0 else 0
                            rel_diff_mean_angle_from_mean_direction_low_vs_high_perturbed = (diff_mean_angle_from_mean_direction_low_vs_high_perturbed / np.mean(mean_angle_from_mean_list_high_perturbed)) * 100 if np.mean(mean_angle_from_mean_list_high_perturbed) != 0 else 0
                            rel_diff_avg_angular_dispersion_change_low_vs_high_perturbed = (diff_avg_angular_dispersion_change_low_vs_high_perturbed / avg_angular_dispersion_change_high_perturbed) * 100 if avg_angular_dispersion_change_high_perturbed != 0 else 0
                            rel_diff_second_derivative_angular_dispersion_low_vs_high_perturbed = (diff_second_derivative_angular_dispersion_low_vs_high_perturbed / second_derivative_angular_dispersion_high_perturbed) * 100 if second_derivative_angular_dispersion_high_perturbed != 0 else 0
                            rel_diff_rate_of_change_std_cosine_sim_low_vs_high_perturbed = (diff_rate_of_change_std_cosine_sim_low_vs_high_perturbed / rate_of_change_std_cosine_sim_high_perturbed) * 100 if rate_of_change_std_cosine_sim_high_perturbed != 0 else 0
                            
                            # Norm sum relative differences
                            rel_diff_norm_sum_low_vs_high = (diff_norm_sum_low_vs_high / np.mean(norm_sum_list_high)) * 100 if np.mean(norm_sum_list_high) != 0 else 0
                            rel_diff_norm_sum_low_vs_high_perturbed = (diff_norm_sum_low_vs_high_perturbed / np.mean(norm_sum_list_high_perturbed)) * 100 if np.mean(norm_sum_list_high_perturbed) != 0 else 0

                            # Log all metrics when we have enough samples
                            wandb.log({
                                # Low density metrics (original)
                                "low_density/norm_sum": np.mean(norm_sum_list_low),
                                "low_density/std_norm_sum": np.std(norm_sum_list_low),
                                "low_density/mean_cosine_similarity": np.mean(mean_cosine_sim_list_low),
                                "low_density/std_cosine_similarity": np.mean(std_cosine_sim_list_low),
                                "low_density/mean_angle_difference": np.mean(mean_angle_diff_list_low),
                                "low_density/std_angle_difference": np.mean(std_angle_diff_list_low),
                                "low_density/angular_dispersion": np.mean(angular_dispersion_list_low),
                                "low_density/std_angular_dispersion": np.std(angular_dispersion_list_low),
                                "low_density/mean_angle_from_mean_direction": np.mean(mean_angle_from_mean_list_low),
                                "low_density/avg_angular_dispersion_change": avg_angular_dispersion_change_low,
                                "low_density/second_derivative_angular_dispersion": second_derivative_angular_dispersion_low,
                                "low_density/rate_of_change_std_cosine_similarity": rate_of_change_std_cosine_sim_low,
                                
                                # Low density metrics (perturbed)
                                "low_density_perturbed/norm_sum": np.mean(norm_sum_list_low_perturbed),
                                "low_density_perturbed/std_norm_sum": np.std(norm_sum_list_low_perturbed),
                                "low_density_perturbed/mean_cosine_similarity": np.mean(mean_cosine_sim_list_low_perturbed),
                                "low_density_perturbed/std_cosine_similarity": np.mean(std_cosine_sim_list_low_perturbed),
                                "low_density_perturbed/mean_angle_difference": np.mean(mean_angle_diff_list_low_perturbed),
                                "low_density_perturbed/std_angle_difference": np.mean(std_angle_diff_list_low_perturbed),
                                "low_density_perturbed/angular_dispersion": np.mean(angular_dispersion_list_low_perturbed),
                                "low_density_perturbed/std_angular_dispersion": np.std(angular_dispersion_list_low_perturbed),
                                "low_density_perturbed/mean_angle_from_mean_direction": np.mean(mean_angle_from_mean_list_low_perturbed),
                                "low_density_perturbed/avg_angular_dispersion_change": avg_angular_dispersion_change_low_perturbed,
                                "low_density_perturbed/second_derivative_angular_dispersion": second_derivative_angular_dispersion_low_perturbed,
                                "low_density_perturbed/rate_of_change_std_cosine_similarity": rate_of_change_std_cosine_sim_low_perturbed,
                                
                                # High density metrics (original)
                                "high_density/norm_sum": np.mean(norm_sum_list_high),
                                "high_density/std_norm_sum": np.std(norm_sum_list_high),
                                "high_density/mean_cosine_similarity": np.mean(mean_cosine_sim_list_high),
                                "high_density/std_cosine_similarity": np.mean(std_cosine_sim_list_high),
                                "high_density/mean_angle_difference": np.mean(mean_angle_diff_list_high),
                                "high_density/std_angle_difference": np.mean(std_angle_diff_list_high),
                                "high_density/angular_dispersion": np.mean(angular_dispersion_list_high),
                                "high_density/std_angular_dispersion": np.std(angular_dispersion_list_high),
                                "high_density/mean_angle_from_mean_direction": np.mean(mean_angle_from_mean_list_high),
                                "high_density/avg_angular_dispersion_change": avg_angular_dispersion_change_high,
                                "high_density/second_derivative_angular_dispersion": second_derivative_angular_dispersion_high,
                                "high_density/rate_of_change_std_cosine_similarity": rate_of_change_std_cosine_sim_high,
                                
                                # High density metrics (perturbed)
                                "high_density_perturbed/norm_sum": np.mean(norm_sum_list_high_perturbed),
                                "high_density_perturbed/std_norm_sum": np.std(norm_sum_list_high_perturbed),
                                "high_density_perturbed/mean_cosine_similarity": np.mean(mean_cosine_sim_list_high_perturbed),
                                "high_density_perturbed/std_cosine_similarity": np.mean(std_cosine_sim_list_high_perturbed),
                                "high_density_perturbed/mean_angle_difference": np.mean(mean_angle_diff_list_high_perturbed),
                                "high_density_perturbed/std_angle_difference": np.mean(std_angle_diff_list_high_perturbed),
                                "high_density_perturbed/angular_dispersion": np.mean(angular_dispersion_list_high_perturbed),
                                "high_density_perturbed/std_angular_dispersion": np.std(angular_dispersion_list_high_perturbed),
                                "high_density_perturbed/mean_angle_from_mean_direction": np.mean(mean_angle_from_mean_list_high_perturbed),
                                "high_density_perturbed/avg_angular_dispersion_change": avg_angular_dispersion_change_high_perturbed,
                                "high_density_perturbed/second_derivative_angular_dispersion": second_derivative_angular_dispersion_high_perturbed,
                                "high_density_perturbed/rate_of_change_std_cosine_similarity": rate_of_change_std_cosine_sim_high_perturbed,
                                
                                # Absolute differences between low and high density (low - high)
                                "difference_low_vs_high/diff_norm_sum": diff_norm_sum_low_vs_high,
                                "difference_low_vs_high/diff_mean_cosine_similarity": diff_mean_cosine_similarity_low_vs_high,
                                "difference_low_vs_high/diff_std_cosine_similarity": diff_std_cosine_similarity_low_vs_high,
                                "difference_low_vs_high/diff_mean_angle_difference": diff_mean_angle_difference_low_vs_high,
                                "difference_low_vs_high/diff_std_angle_difference": diff_std_angle_difference_low_vs_high,
                                "difference_low_vs_high/diff_angular_dispersion": diff_angular_dispersion_low_vs_high,
                                "difference_low_vs_high/diff_std_angular_dispersion": diff_std_angular_dispersion_low_vs_high,
                                "difference_low_vs_high/diff_mean_angle_from_mean_direction": diff_mean_angle_from_mean_direction_low_vs_high,
                                "difference_low_vs_high/diff_avg_angular_dispersion_change": diff_avg_angular_dispersion_change_low_vs_high,
                                "difference_low_vs_high/diff_second_derivative_angular_dispersion": diff_second_derivative_angular_dispersion_low_vs_high,
                                "difference_low_vs_high/diff_rate_of_change_std_cosine_similarity": diff_rate_of_change_std_cosine_sim_low_vs_high,
                                
                                # Absolute differences between low and high density (perturbed)
                                "difference_low_vs_high_perturbed/diff_norm_sum": diff_norm_sum_low_vs_high_perturbed,
                                "difference_low_vs_high_perturbed/diff_mean_cosine_similarity": diff_mean_cosine_similarity_low_vs_high_perturbed,
                                "difference_low_vs_high_perturbed/diff_std_cosine_similarity": diff_std_cosine_similarity_low_vs_high_perturbed,
                                "difference_low_vs_high_perturbed/diff_mean_angle_difference": diff_mean_angle_difference_low_vs_high_perturbed,
                                "difference_low_vs_high_perturbed/diff_std_angle_difference": diff_std_angle_difference_low_vs_high_perturbed,
                                "difference_low_vs_high_perturbed/diff_angular_dispersion": diff_angular_dispersion_low_vs_high_perturbed,
                                "difference_low_vs_high_perturbed/diff_std_angular_dispersion": diff_std_angular_dispersion_low_vs_high_perturbed,
                                "difference_low_vs_high_perturbed/diff_mean_angle_from_mean_direction": diff_mean_angle_from_mean_direction_low_vs_high_perturbed,
                                "difference_low_vs_high_perturbed/diff_avg_angular_dispersion_change": diff_avg_angular_dispersion_change_low_vs_high_perturbed,
                                "difference_low_vs_high_perturbed/diff_second_derivative_angular_dispersion": diff_second_derivative_angular_dispersion_low_vs_high_perturbed,
                                
                                # Relative differences (percentage change from high to low)
                                "relative_difference_low_vs_high/rel_diff_norm_sum_pct": rel_diff_norm_sum_low_vs_high,
                                "relative_difference_low_vs_high/rel_diff_mean_cosine_similarity_pct": rel_diff_mean_cosine_similarity_low_vs_high,
                                "relative_difference_low_vs_high/rel_diff_std_cosine_similarity_pct": rel_diff_std_cosine_similarity_low_vs_high,
                                "relative_difference_low_vs_high/rel_diff_mean_angle_difference_pct": rel_diff_mean_angle_difference_low_vs_high,
                                "relative_difference_low_vs_high/rel_diff_std_angle_difference_pct": rel_diff_std_angle_difference_low_vs_high,
                                "relative_difference_low_vs_high/rel_diff_angular_dispersion_pct": rel_diff_angular_dispersion_low_vs_high,
                                "relative_difference_low_vs_high/rel_diff_std_angular_dispersion_pct": rel_diff_std_angular_dispersion_low_vs_high,
                                "relative_difference_low_vs_high/rel_diff_mean_angle_from_mean_direction_pct": rel_diff_mean_angle_from_mean_direction_low_vs_high,
                                "relative_difference_low_vs_high/rel_diff_avg_angular_dispersion_change_pct": rel_diff_avg_angular_dispersion_change_low_vs_high,
                                "relative_difference_low_vs_high/rel_diff_second_derivative_angular_dispersion_pct": rel_diff_second_derivative_angular_dispersion_low_vs_high,
                                
                                # Relative differences (perturbed)
                                "relative_difference_low_vs_high_perturbed/rel_diff_norm_sum_pct": rel_diff_norm_sum_low_vs_high_perturbed,
                                "relative_difference_low_vs_high_perturbed/rel_diff_mean_cosine_similarity_pct": rel_diff_mean_cosine_similarity_low_vs_high_perturbed,
                                "relative_difference_low_vs_high_perturbed/rel_diff_std_cosine_similarity_pct": rel_diff_std_cosine_similarity_low_vs_high_perturbed,
                                "relative_difference_low_vs_high_perturbed/rel_diff_mean_angle_difference_pct": rel_diff_mean_angle_difference_low_vs_high_perturbed,
                                "relative_difference_low_vs_high_perturbed/rel_diff_std_angle_difference_pct": rel_diff_std_angle_difference_low_vs_high_perturbed,
                                "relative_difference_low_vs_high_perturbed/rel_diff_angular_dispersion_pct": rel_diff_angular_dispersion_low_vs_high_perturbed,
                                "relative_difference_low_vs_high_perturbed/rel_diff_std_angular_dispersion_pct": rel_diff_std_angular_dispersion_low_vs_high_perturbed,
                                "relative_difference_low_vs_high_perturbed/rel_diff_mean_angle_from_mean_direction_pct": rel_diff_mean_angle_from_mean_direction_low_vs_high_perturbed,
                                "relative_difference_low_vs_high_perturbed/rel_diff_avg_angular_dispersion_change_pct": rel_diff_avg_angular_dispersion_change_low_vs_high_perturbed,
                                "relative_difference_low_vs_high_perturbed/rel_diff_second_derivative_angular_dispersion_pct": rel_diff_second_derivative_angular_dispersion_low_vs_high_perturbed,
                                
                                "minmax_scaled_norms/norm_low_scaled": norm_low_scaled,
                                "minmax_scaled_norms/norm_high_scaled": norm_high_scaled,
                                "minmax_scaled_norms/norm_low_perturbed_scaled": norm_low_perturbed_scaled,
                                "minmax_scaled_norms/norm_high_perturbed_scaled": norm_high_perturbed_scaled,
                                "minmax_scaled_norms/ratio_norm": ratio_norm_scaled,
                                "minmax_scaled_norms/ratio_norm_perturbed": ratio_norm_perturbed_scaled,
                                "minmax_scaled_norms/diff_norm_scaled": diff_norm_scaled,
                                "minmax_scaled_norms/diff_norm_perturbed_scaled": diff_norm_perturbed_scaled,
                                "minmax_scaled_norms/rel_diff_norm_scaled_pct": rel_diff_norm_scaled,
                                "minmax_scaled_norms/rel_diff_norm_perturbed_scaled_pct": rel_diff_norm_perturbed_scaled,
                                "minmax_scaled_norms/std_norm_low_scaled": std_norm_low_scaled,
                                "minmax_scaled_norms/std_norm_high_scaled": std_norm_high_scaled,
                                "minmax_scaled_norms/std_norm_low_perturbed_scaled": std_norm_low_perturbed_scaled, 
                                "minmax_scaled_norms/std_norm_high_perturbed_scaled": std_norm_high_perturbed_scaled, 
                                
                                "epoch": epoch,
                                "current_sigma": self.annealed_sigma_list[current_sigma]
                            })
                    
                    # Update previous scores for next iteration
                    prev_scores_low = current_scores_low.clone()
                    prev_scores_low_perturbed = current_scores_low_perturbed.clone()
                    prev_scores_high = current_scores_high.clone()
                    prev_scores_high_perturbed = current_scores_high_perturbed.clone()

                # Continue with validation loss calculation
                val_loss = []
                self.model.eval()
                for x in val_loader:
                    x = x.to(self.device)
                    with torch.no_grad():
                        loss = self.loss_fn(self.model, x, current_sigma=self.annealed_sigma_list[current_sigma])
                    val_loss.append(loss.item())
                
                # Only apply ReduceLROnPlateau scheduler after warm-up is complete
                # if epoch > warmup_epochs:
                #     scheduler.step(np.mean(val_loss))
                
                train_losses.append(np.mean(fold_train_loss))
                val_losses.append(np.mean(val_loss))

                if epoch % 5 == 0 or epoch == self.epochs - 1:
                    print(f"Epoch {epoch}, Fold {fold}, Train Loss: {np.mean(fold_train_loss)}, Val Loss: {np.mean(val_loss)}, current_sigma: {current_sigma:.6f}")   
                    wandb.log({
                        "epoch": epoch, 
                        "Train Loss": np.mean(fold_train_loss), 
                        "Val Loss": np.mean(val_loss),
                        "current_sigma": self.annealed_sigma_list[current_sigma],
                    })
                    
                if epoch % 5 == 0:
                    score = self.predict_score(X_test)
                    
                    # SVM anomalies get the most negative scores (highest anomaly priority)
                    max_score = np.max(score) if len(score) > 0 else -1
                    if len(abnormal_indices)>0:
                        score[abnormal_indices] = max_score  
                        score += anomaly_mask
                    
                    # Create combined predictions for the whole test set using combined scores
                    indices_full = np.arange(len(Y_test))
                    combined_predictions = low_density_anomalies(-score, len(indices_full[Y_test==1]))
                    
                    # Evaluate F1, AUC-ROC, and AUC-PR on the whole test set
                    f1_score = skm.f1_score(Y_test, combined_predictions)
                    result = utils.metric(y_true=Y_test, y_score=score)
                    auc_pr = skm.average_precision_score(Y_test, score)
                    
                    print('Sigma: ' + str(self.sigma))
                    print('F1 score: ' + str(f1_score))
                    print('AUCROC: ' + str(result['aucroc']))
                    print('AUC-PR: ' + str(auc_pr))

                    wandb.log({
                        "f1_score": f1_score, 
                        "auc_roc": result['aucroc'],
                        "auc_pr": auc_pr,
                        'learning_rate': optimizer.param_groups[0]['lr'],
                        'knn/percentage': len(abnormal_indices) / len(X_test),  # Updated
                        'knn/number': len(abnormal_indices),  # Updated
                        'knn/precision': knn_precision,  # Updated
                    })
                    
                if epoch % 5 == 0:
                    # low_density_indices = self.select_low_knn_density_points(X_train_fold, True)
                    # high_density_indices = self.select_low_knn_density_points(X_train_fold, False)#[:len(low_density_indices)]
                    
                    # low_density_samples = X_train_fold[low_density_indices]
                    # high_density_samples = X_train_fold[high_density_indices]
                    
                    whole_set = np.concatenate([X_train_fold[low_density_indices],X_train_fold[high_density_indices]])
                    # Density-based evaluation
                    score = self.predict_score(whole_set)
                    density_y_true = np.zeros(len(low_density_indices) + len(high_density_indices))
                    density_y_true[:len(low_density_indices)] = 1  # Low density = anomaly
                    density_pred = low_density_anomalies(-score, len(low_density_indices))
                    
                    density_f1 = skm.f1_score(density_y_true, density_pred)
                    result_train = utils.metric(y_true=density_y_true, y_score=score)
                    auc_pr_train = skm.average_precision_score(density_y_true, score)
                    wandb.log({
                        "train-eval/f1_score": density_f1, 
                        "train-eval/auc_roc": result_train['aucroc'],
                        "train-eval/auc_pr": auc_pr_train
                    })
                
                if epoch % 20 == 0 and epoch > 10:
                    auc_roc = result_train['aucroc']
                    score = self.predict_score_output(X_test)
                    indices = np.arange(len(Y_test))
                    p = low_density_anomalies(-score, len(indices[Y_test==1]))
                    auc_pr = skm.average_precision_score(Y_test, score)
                    f1_list.append(skm.f1_score(Y_test, p))
                    auc_list.append(result['aucroc'])
                    pr_list.append(auc_pr)
                    std_dispersion_list.append(auc_roc)               

                current_sigma += 1
            fold += 1  # increment fold number
            break #### Only one fold

        wandb.finish()

        result_dict = {}
        result_dict["epoch"] = np.argmax(std_dispersion_list)*20
        result_dict["f1"] = f1_list[np.argmax(std_dispersion_list)]
        result_dict["auc"] = auc_list[np.argmax(std_dispersion_list)]
        result_dict["pr"] = pr_list[np.argmax(std_dispersion_list)]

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
    def predict_score_output(self, X):
        if self.contamination < 0.5:
            # Get distances for test data
            test_distances, _ = self.knn.kneighbors(X)
            test_knn_distances = test_distances[:, -1]  # Distance to k-th neighbor
            
            # Label points with distance > max_train_distance as anomalies
            svm_predictions = np.where(test_knn_distances > self.max_train_distance*1.5, -1, 1)
            abnormal_indices = np.where(svm_predictions==-1)[0]
            
            decision_scores = -test_knn_distances  # Negative so more negative = more anomalous
            
            anomaly_mask = np.zeros(len(X))
            anomaly_mask[svm_predictions == -1] = decision_scores[svm_predictions == -1]
            
            # Convert to anomaly scores (more positive = more anomalous)
            anomaly_scores = -decision_scores

            # Create output array: 0 for normal, anomaly score for anomalous
            anomaly_mask = np.zeros(len(X))
            anomaly_mask[svm_predictions == -1] = anomaly_scores[svm_predictions == -1]
        else:
            abnormal_indices = np.array([])
            anomaly_mask = np.zeros(len(X))
        
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        preds = []
        self.model.eval()
        for x in test_loader:
            x = x.to(self.device)
            pred = torch.norm(self.model(x), dim=-1)
            preds.append(pred.detach().cpu().numpy())

        score = np.concatenate(preds, axis=0)
        
        max_score = np.max(score) if len(score) > 0 else -1
        if len(abnormal_indices) > 0:
            score[abnormal_indices] = max_score  
            score += anomaly_mask
        
        return score