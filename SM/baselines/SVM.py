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
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
import random
from sklearn.neighbors import LocalOutlierFactor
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

class SVM():
    def __init__(self, seed=0, model_name = "ScoreMatching",  dataset="Not_specified", sigma=0.1,
                 epochs = 500, batch_size = 128, lr = 1e-3, weight_decay = 5e-5, n_splits=5, device = None,noise_scale=[2,1.5,1.2,1.0,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]
                 ,annealing_type="exponential",nu=0.01):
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
        
        self.svm = None
        
        self.seed = seed
        self.model = None     
        self.sigma = sigma
        self.nu = nu
        # Annealing parameters
        self.initial_sigma = sigma
        self.min_sigma = sigma * 0.01  # Minimum sigma will be 1% of initial
        self.annealing_type = annealing_type # Can be "exponential", "linear", or "cosine"
        self.estimated_epoch = epochs
        self.annealed_sigma_list = [ self.get_annealed_sigma(i)  for i in range(self.epochs)]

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
            current_sigma = self.min_sigma + (self.initial_sigma - self.min_sigma) * progress
            # current_sigma = self.initial_sigma - (self.initial_sigma - self.min_sigma) * progress
            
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

    def fit(self, X_train, y_train=None, X_test=None, Y_test=None, selection="low"):
        # Find k nearest neighbors
        knn = NearestNeighbors(n_neighbors=3)  # Use 10 nearest neighbors
        knn.fit(X_train)

        # Get distances to k-th nearest neighbor for training data
        train_distances, _ = knn.kneighbors(X_train)
        train_knn_distances = train_distances[:, -1]  # Distance to k-th neighbor

        # Find the maximum kNN distance in training data
        max_train_distance = np.max(train_knn_distances)

        # Get distances for test data
        test_distances, _ = knn.kneighbors(X_test)
        test_knn_distances = test_distances[:, -1]  # Distance to k-th neighbor

        # Label points with distance > max_train_distance as anomalies
        svm_predictions = np.where(test_knn_distances > max_train_distance*1.5, -1, 1)
        abnormal_indices = np.where(svm_predictions == -1)[0]

        decision_scores = -test_knn_distances  # Negative so more negative = more anomalous

        # Convert to binary (1 = anomaly, 0 = normal)
        svm_predictions_binary = np.where(svm_predictions == -1, 1, 0)

        # Precision
        svm_precision = precision_score(Y_test, svm_predictions_binary)

        # Save results
        with open("result_SVM", "a") as FILE:
            FILE.write(f"{self.dataset},{svm_precision},{len(abnormal_indices)/len(X_test)}\n")

        return self, {}

    @torch.no_grad()
    def predict_score_output(self, X):
        if self.nu < 0.5:
            svm_predictions = self.svm.predict(X)
            abnormal_indices = np.where(svm_predictions == -1)[0]
            decision_scores = self.svm.decision_function(X)

            # Convert to anomaly scores (more positive = more anomalous)
            anomaly_scores = -decision_scores

            # Create output array: 0 for normal, anomaly score for anomalous
            anomaly_mask = np.zeros(len(X))
            anomaly_mask[svm_predictions == -1] = anomaly_scores[svm_predictions == -1]
        else:
            abnormal_indices = np.array([])
            anomaly_mask = np.zeros(len(X))

        # Neural model scoring
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        preds = []
        self.model.eval()
        for x in test_loader:
            x = x.to(self.device)
            pred = torch.norm(self.model(x), dim=-1)
            # pred = torch.mean(pred, dim=1)
            preds.append(pred.detach().cpu().numpy())

        score = np.concatenate(preds, axis=0)

        max_score = np.max(score) if len(score) > 0 else -1
        if len(abnormal_indices) > 0:
            score[abnormal_indices] = max_score
            score += anomaly_mask

        return score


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
    
    
