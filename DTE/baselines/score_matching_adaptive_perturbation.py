"""
Part of the code is adapted from the ResNet model (https://arxiv.org/abs/2106.11959)
provided at https://github.com/Yura52/rtdl and also adapted from https://github.com/rotot0/tab-ddpm
The model was modified to integrate Time Embedding.
On Diffusion Modeling for Anomaly Detection - Diffusion Time Estimation
@Author: Victor Livernoche <vlivernoche@gmail.com>
"""
from sklearn.neighbors import NearestNeighbors
import torch.nn.functional as F
from torch import nn
import torch
import sklearn.metrics as skm
from torch.optim import Adam
from torch.utils.data import DataLoader
import numpy as np
import scipy
from scipy.stats import gaussian_kde
import math
from sklearn.model_selection import KFold
import os
import tqdm

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import functools

import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast

import torch

from torch import Tensor


import wandb
import random

wandb.login(key=os.environ.get("WANDB_API_KEY"), relogin=True)

ModuleType = Union[str, Callable[..., nn.Module]]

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

class ScoreMatching_pert():
    def __init__(self, seed=0, model_name="ScoreMatching_KDE", dataset="Not_specified", 
                 sigma=0.1, epochs=400, batch_size=64, lr=1e-4, weight_decay=5e-5, 
                 n_splits=5, device=None, kde_bandwidth='scott'):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_splits = n_splits
        self.dataset = dataset
        self.kde_bandwidth = kde_bandwidth
        
        if device is None:       
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.seed = seed
        self.model = None     
        self.sigma = sigma
        self.kde_noise_cache = {}  # Cache for KDE gradient computations



    def compute_kde_gradient_noise(self, data, bandwidth='scott', min_variance_ratio=0.95, regularization=1e-6):
        """
        Compute KDE density gradient to use as structured noise.
        Returns noise that pushes points toward lower density regions.
        
        Args:
            data: Input data (torch.Tensor or numpy array)
            bandwidth: KDE bandwidth method
            min_variance_ratio: Minimum cumulative variance to retain in PCA
            regularization: Small value added to covariance diagonal for numerical stability
        """
        if torch.is_tensor(data):
            data_np = data.detach().cpu().numpy()
            return_tensor = True
            device = data.device
        else:
            data_np = data.copy()
            return_tensor = False
        
        n_samples, n_features = data_np.shape
        
        # Check if we have enough samples
        if n_samples < 2:
            # Return random noise if we don't have enough samples
            noise = np.random.randn(*data_np.shape) * 0.1
            if return_tensor:
                return torch.from_numpy(noise).float().to(device)
            return noise
        
        # Standardize the data to improve numerical stability
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data_np)
        
        # Check for rank deficiency and apply PCA if needed
        cov_matrix = np.cov(data_scaled.T)
        
        # Add small regularization to diagonal for numerical stability
        cov_matrix += regularization * np.eye(n_features)
        
        # Compute eigenvalues to check rank
        eigenvals = np.linalg.eigvals(cov_matrix)
        rank = np.sum(eigenvals > 1e-10)
        
        if rank < n_features:
            print(f"Data appears to be rank deficient (rank={rank}, features={n_features}). Applying PCA...")
            
            # Apply PCA to reduce dimensionality
            pca = PCA()
            data_pca = pca.fit_transform(data_scaled)
            
            # Keep components that explain min_variance_ratio of variance
            cumsum_var = np.cumsum(pca.explained_variance_ratio_)
            n_components = np.argmax(cumsum_var >= min_variance_ratio) + 1
            n_components = max(n_components, 1)  # Keep at least 1 component
            
            # Use only the first n_components
            data_reduced = data_pca[:, :n_components]
            print(f"Reduced dimensionality from {n_features} to {n_components} (explains {cumsum_var[n_components-1]:.3f} of variance)")
            
            # Compute KDE on reduced data
            try:
                kde = gaussian_kde(data_reduced.T, bw_method=bandwidth)
            except np.linalg.LinAlgError:
                try:
                    kde = gaussian_kde(data_reduced.T, bw_method=0.1)
                except np.linalg.LinAlgError:
                    # Last resort: use a very simple bandwidth
                    kde = gaussian_kde(data_reduced.T, bw_method='scott')
            
            # Compute gradient in reduced space
            h = 1e-5  # Small perturbation for numerical gradient
            gradient_reduced = np.zeros_like(data_reduced)
            
            for i in range(n_components):
                data_plus = data_reduced.copy()
                data_minus = data_reduced.copy()
                data_plus[:, i] += h
                data_minus[:, i] -= h
                
                try:
                    density_plus = kde(data_plus.T)
                    density_minus = kde(data_minus.T)
                    gradient_reduced[:, i] = (density_plus - density_minus) / (2 * h)
                except:
                    # If gradient computation fails, use random direction
                    gradient_reduced[:, i] = np.random.randn(n_samples) * 0.01
            
            # Transform gradient back to original space
            gradient_full = np.zeros((n_samples, n_features))
            gradient_full[:, :n_components] = gradient_reduced
            
            # Transform back through PCA
            gradient_original = pca.inverse_transform(gradient_full)
            
            # Transform back through scaling
            gradient = gradient_original * scaler.scale_
            
            # Compute density for scaling
            density = kde(data_reduced.T)
            
        else:
            # Original approach if data is full rank
            try:
                kde = gaussian_kde(data_scaled.T, bw_method=bandwidth)
            except np.linalg.LinAlgError:
                try:
                    kde = gaussian_kde(data_scaled.T, bw_method=0.1)
                except np.linalg.LinAlgError:
                    # Fallback: add more regularization and try again
                    data_regularized = data_scaled + np.random.randn(*data_scaled.shape) * 1e-6
                    kde = gaussian_kde(data_regularized.T, bw_method=0.1)
            
            # Compute gradient numerically
            h = 1e-5
            gradient = np.zeros_like(data_scaled)
            
            for i in range(n_features):
                data_plus = data_scaled.copy()
                data_minus = data_scaled.copy()
                data_plus[:, i] += h
                data_minus[:, i] -= h
                
                try:
                    density_plus = kde(data_plus.T)
                    density_minus = kde(data_minus.T)
                    gradient[:, i] = (density_plus - density_minus) / (2 * h)
                except:
                    # If gradient computation fails, use random direction
                    gradient[:, i] = np.random.randn(n_samples) * 0.01
            
            # Transform gradient back to original scale
            gradient = gradient * scaler.scale_
            
            # Compute density
            density = kde(data_scaled.T)
        
        # Normalize gradient to use as structured noise
        gradient_norm = np.linalg.norm(gradient, axis=1, keepdims=True)
        gradient_norm = np.where(gradient_norm > 1e-8, gradient_norm, 1e-8)
        
        # Use negative gradient (toward lower density) as noise direction
        structured_noise = -gradient / gradient_norm
        
        # Scale by density - higher density regions get more perturbation
        if len(density) > 0:
            density_normalized = density / (np.max(density) + 1e-8)
            noise_magnitude = np.sqrt(density_normalized + 1e-8).reshape(-1, 1)
        else:
            noise_magnitude = np.ones((n_samples, 1)) * 0.1
        
        kde_noise = structured_noise * noise_magnitude
        
        # Add small random component for robustness
        random_noise = np.random.randn(*kde_noise.shape) * 0.01
        kde_noise += random_noise
        
        # Convert back to tensor if input was tensor
        if return_tensor:
            return torch.from_numpy(kde_noise).float().to(device)
        
        return kde_noise

   

    def loss_fn(self, model, x, kde_noise):
        """
        The loss function using KDE gradient-based structured noise.
        
        Args:
            model: A PyTorch model instance
            x: A mini-batch of training data
            kde_noise: Pre-computed KDE gradient noise for this batch
        """
        # Standard random noise
        z = torch.randn_like(x)
        
        
        
        # Apply noise with sigma scaling
        perturbed_x = x +  kde_noise * z
        
        # Get score prediction
        score = model(perturbed_x)
        
        # Target is the negative of the applied noise divided by sigma^2
        target = -z / (kde_noise ** 2)
        
        loss = torch.mean(torch.sum((score - target)**2, dim=1))
        return loss

    def fit(self, X_train, y_train=None):
        """
        Fit the model using KDE gradient-based noise perturbation.
        """
        kfold = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        fold = 0
        train_losses = []
        val_losses = []

        run = wandb.init(
            project="KDE_Gradient_Noise_DSM",
            config={
                "learning_rate": self.lr,
                "epochs": self.epochs,
                "weight_decay": self.weight_decay,
                "sigma": self.sigma,
                "kde_bandwidth": self.kde_bandwidth,
                "objective": "DSM_KDE_Gradient"
            },
            name=f"KDE_DSM--dataset:{self.dataset}    sigma: {self.sigma}"
        )

        for train_index, val_index in kfold.split(X_train):
            X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
            
            # Pre-compute KDE noise for training and validation sets
            print("Computing KDE gradient noise for training set...")
            kde_noise_train = self.compute_kde_gradient_noise(X_train_fold, self.kde_bandwidth)
            print("Computing KDE gradient noise for validation set...")
            kde_noise_val = self.compute_kde_gradient_noise(X_val_fold, self.kde_bandwidth)
            
            # Create datasets with both data and KDE noise
            train_dataset = list(zip(
                torch.from_numpy(X_train_fold).float(), 
                kde_noise_train if torch.is_tensor(kde_noise_train) else torch.from_numpy(kde_noise_train).float()
            ))
            val_dataset = list(zip(
                torch.from_numpy(X_val_fold).float(), 
                kde_noise_val if torch.is_tensor(kde_noise_val) else torch.from_numpy(kde_noise_val).float()
            ))
            
            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=True)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, drop_last=False)

            if self.model is None:
                params = {
                    "d_main": 256,
                    "n_blocks": 3,
                    "d_hidden": 256,
                    "dropout_first": 0.2,
                    "dropout_second": 0.1
                }
                self.model = ResNetDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)

            optimizer = Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', 0.5, 40)
            
            for epoch in range(self.epochs):
                self.model.train()
                fold_train_loss = []
                
                for x, kde_noise in train_loader:
                    x = x.to(self.device)
                    kde_noise = kde_noise.to(self.device)
                    
                    optimizer.zero_grad()
                    loss = self.loss_fn(self.model, x, kde_noise)
                    loss.backward()
                    optimizer.step()
                    fold_train_loss.append(loss.item())
                
                # Validation
                val_loss = []
                self.model.eval()
                for x, kde_noise in val_loader:
                    x = x.to(self.device)
                    kde_noise = kde_noise.to(self.device)
                    with torch.no_grad():
                        loss = self.loss_fn(self.model, x, kde_noise)
                    val_loss.append(loss.item())
                
                scheduler.step(np.mean(val_loss))
                train_losses.append(np.mean(fold_train_loss))
                val_losses.append(np.mean(val_loss))

                if epoch % 5 == 0 or epoch == self.epochs - 1:
                    print(f"Epoch {epoch}, Fold {fold}, Train Loss: {np.mean(fold_train_loss):.6f}, Val Loss: {np.mean(val_loss):.6f}")
                    wandb.log({
                        "epoch": epoch, 
                        "Train Loss": np.mean(fold_train_loss), 
                        "Val Loss": np.mean(val_loss)
                    })
                    
                    # Early stopping
                    if epoch > 100 and val_losses[-1] > min(val_losses[:-20]):
                        print("Early stopping triggered")
                        break
            
            fold += 1
            break  # Only one fold for now
            
        wandb.finish()
        return self

    @torch.no_grad()
    def predict_score(self, X):
        """
        Predict anomaly scores using the trained model.
        """
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        preds = []
        self.model.eval()
        
        for x in test_loader:
            x = x.to(self.device)
            # Compute score norm as anomaly measure
            pred = torch.norm(self.model(x), dim=-1)
            preds.append(pred.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        return preds

    def predict_kde_alignment(self, X):
        """
        Additional method to predict based on alignment with KDE gradients.
        Points that move against the KDE gradient (toward higher density) are more anomalous.
        """
        kde_noise = self.compute_kde_gradient_noise(X, self.kde_bandwidth)
        
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        kde_loader = DataLoader(kde_noise if torch.is_tensor(kde_noise) else torch.from_numpy(kde_noise).float(), 
                               batch_size=1000, shuffle=False, drop_last=False)
        
        alignment_scores = []
        self.model.eval()
        
        for x, kde_grad in zip(test_loader, kde_loader):
            x = x.to(self.device)
            kde_grad = kde_grad.to(self.device)
            
            with torch.no_grad():
                predicted_score = self.model(x)
                # Compute alignment between predicted score and KDE gradient
                alignment = torch.sum(predicted_score * kde_grad, dim=1)
                alignment_scores.append(alignment.detach().cpu().numpy())
        
        alignment_scores = np.concatenate(alignment_scores, axis=0)
        # Return negative alignment as anomaly score (less aligned = more anomalous)
        return -alignment_scores