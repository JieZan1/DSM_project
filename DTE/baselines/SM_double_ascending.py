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

class ScoreMatching_ascending():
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
        score = model(perturbed_x)
        loss = sigma_to_use**3 * torch.mean(torch.sum((score - z/sigma_to_use**2)**2, dim=1))

        return loss

    def fit(self, X_train, y_train=None, X_test=None, Y_test=None):
        kfold = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        fold = 0
        train_losses = []
        val_losses = []

        run = wandb.init(
            project="Anneal_sigma_no_val",    # Specify your project
            config={                         # Track hyperparameters and metadata
                "learning_rate": self.lr,
                "epochs": self.epochs,
                "weight_decay": self.weight_decay,
                "sigma": self.sigma,
                "initial_sigma": self.initial_sigma,
                "min_sigma": self.min_sigma,
                "annealing_type": self.annealing_type,
                "objective": "DSM_with_annealing_double_ascending"
            },
            name=f"DSM_annealed_double_ascending--dataset:{self.dataset} "
        )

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

            optimizer = Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', 0.5, 40)

            # Initialize tracking variables for direction changes
            np.random.seed(42)
            random_indices = np.random.choice(len(X_train_fold), size=100, replace=False)
            random_samples = torch.from_numpy(X_train_fold[random_indices]).float().to(self.device)
            prev_scores = None

            current_sigma = 0
            epoch = 0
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

                fold_train_loss_second = []
                for x in train_loader:
                    x = x.to(self.device)
                    optimizer.zero_grad()
                    loss = self.loss_fn(self.model, x, current_sigma=self.annealed_sigma_list[current_sigma])
                    loss.backward()
                    optimizer.step()
                    fold_train_loss_second.append(loss.item())
                
                

                # Calculate direction changes for the random sample
                self.model.eval()
                with torch.no_grad():
                    current_scores = self.model(random_samples)  # Shape: [100, d_in]
                    
                    if prev_scores is not None:
                        # Calculate cosine similarity between current and previous scores for each sample
                        cosine_similarities = []
                        euclidean_distances = []
                        
                        for i in range(current_scores.shape[0]):
                            # Cosine similarity
                            cos_sim = torch.nn.functional.cosine_similarity(
                                current_scores[i].unsqueeze(0), 
                                prev_scores[i].unsqueeze(0), 
                                dim=1
                            ).item()
                            cosine_similarities.append(cos_sim)
                            
                            # Euclidean distance between score vectors
                            eucl_dist = torch.norm(current_scores[i] - prev_scores[i]).item()
                            euclidean_distances.append(eucl_dist)
                        
                        # Calculate statistics
                        mean_cosine_sim = np.mean(cosine_similarities)
                        std_cosine_sim = np.std(cosine_similarities)
                        mean_euclidean_dist = np.mean(euclidean_distances)
                        std_euclidean_dist = np.std(euclidean_distances)
                        
                        # Calculate angle differences (in degrees)
                        angle_differences = [np.arccos(np.clip(cos_sim, -1, 1)) * 180 / np.pi 
                                        for cos_sim in cosine_similarities]
                        mean_angle_diff = np.mean(angle_differences)
                        std_angle_diff = np.std(angle_differences)
                        
                        # Log direction change metrics
                        wandb.log({
                            "direction_change/mean_cosine_similarity": mean_cosine_sim,
                            "direction_change/std_cosine_similarity": std_cosine_sim,
                            "direction_change/mean_euclidean_distance": mean_euclidean_dist,
                            "direction_change/std_euclidean_distance": std_euclidean_dist,
                            "direction_change/mean_angle_difference_degrees": mean_angle_diff,
                            "direction_change/std_angle_difference_degrees": std_angle_diff,
                            "direction_change/min_cosine_similarity": np.min(cosine_similarities),
                            "direction_change/max_cosine_similarity": np.max(cosine_similarities),
                            "epoch": epoch,
                            "current_sigma": self.annealed_sigma_list[current_sigma]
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
                    print('Sigma: ' + str(self.sigma))
                    print('F1 score: ' + str(f1_score))
                    result = utils.metric(y_true=Y_test, y_score=score)
                    print('AUCROC: ' + str(result['aucroc']))
                    wandb.log({
                        "f1_score": f1_score, 
                        "auc_roc": result['aucroc'], 
                        'learning_rate': optimizer.param_groups[0]['lr']
                    })
                if np.mean(fold_train_loss_first) > np.mean(fold_train_loss_second):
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
            # predict the timestep based on x, or the probability of each class for the classification
            t = torch.zeros(x.shape[0], device=x.device)
            pred = torch.norm(self.model(x, t), dim=-1)
            #pred = torch.mean(pred, dim=1)

            preds.append(pred.detach().cpu().numpy())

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