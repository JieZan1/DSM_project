"""
Part of the code is adapted from the ResNet model (https://arxiv.org/abs/2106.11959)
provided at https://github.com/Yura52/rtdl and also adapted from https://github.com/rotot0/tab-ddpm
The model was modified to integrate Time Embedding.
On Diffusion Modeling for Anomaly Detection - Sliced Score Matching Implementation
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
import sklearn.metrics as skm

import functools
from adbench.myutils import Utils
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast

import torch

from torch import Tensor, autograd

import wandb
import random

wandb.login(key=os.environ.get("WANDB_API_KEY"), relogin=True)

ModuleType = Union[str, Callable[..., nn.Module]]
utils = Utils()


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
        ResNet: (in) -> Linear -> Block -> ... -> Block -> Head -> Final Head -> (out)
                 |-> Norm -> Linear -> Activation -> Dropout -> Linear -> Dropout ->|
                 |                                                                  |
         Block: (in) ------------------------------------------------------------> Add -> (out)
          Head: (in) -> Norm -> Activation -> Linear -> (out)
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
            self.normalization = nn.LayerNorm(d_main)#_make_nn_module(normalization, d_main)
            
            # Check if activation is GEGLU or ReGLU (which halve the input)
            self.uses_glu = activation in ['GEGLU', 'ReGLU'] or (
                hasattr(activation, '__name__') and activation.__name__ in ['GEGLU', 'ReGLU']
            )
            
            # If using GLU activation, double the hidden dimension to compensate for halving
            actual_d_hidden = d_hidden * 2 if self.uses_glu else d_hidden
            
            self.linear_first = nn.Linear(d_main, actual_d_hidden, bias_first)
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
        """The intermediate head module of `ResNet`."""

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
            self.normalization = nn.LayerNorm(d_in)#_make_nn_module(normalization, d_in)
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
            d_out=d_main,  # Changed to d_main instead of d_out
            bias=True,
            normalization=normalization,
            activation=activation,
        )
        
        # Add final head similar to TabResNet
        self.final_head = nn.Sequential(
            nn.LayerNorm(d_main),
            nn.LeakyReLU(),
            nn.Linear(d_main, d_out),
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
        """Create a "baseline" `ResNet` with final head.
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
        x = self.final_head(x)  # Add final head to forward pass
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

class ScoreMatching_SSM():
    def __init__(self, seed=0, model_name="SlicedScoreMatching", dataset="Not_specified", sigma=0.1,
                 epochs=1500, batch_size=128, lr=1e-6, weight_decay=0.0, n_splits=5, device=None):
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
        
    def sliced_score_matching_loss(self, score_net, samples, n_particles=2):
        """
        Sliced Score Matching loss function with noise perturbation.
        
        Args:
            score_net: Score network
            samples: Input data
            n_particles: Number of particles for sliced estimation
            
        Returns:
            SSM loss
        """
        #noise = torch.randn_like(samples) * self.sigma
        perturbed_samples = samples# + noise

        dup_samples = perturbed_samples.unsqueeze(0).expand(n_particles, *perturbed_samples.shape).contiguous().view(-1, *perturbed_samples.shape[1:])
        dup_samples.requires_grad_(True)

        vectors = torch.randn_like(dup_samples)
        #vectors.sign()

        grad1 = score_net(dup_samples)
        gradv = torch.sum(grad1 * vectors)
        loss1 = torch.sum(grad1 * grad1, dim=-1) / 2.
        grad2 = autograd.grad(gradv, dup_samples, create_graph=True)[0]
        loss2 = torch.sum(vectors * grad2, dim=-1)

        loss1 = loss1.view(n_particles, -1).mean(dim=0)
        loss2 = loss2.view(n_particles, -1).mean(dim=0)

        loss = loss1 + loss2
        return loss.mean()

    def fit(self, X_train, y_train=None, X_test=None, Y_test=None):
        kfold = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        fold = 0
        train_losses = []
        val_losses = []

        run = wandb.init(
            project="Single_sigma_SSM_vs_DSM",
            config={
                "learning_rate": self.lr,
                "epochs": self.epochs,
                "weight_decay": self.weight_decay,
                "sigma": self.sigma,
                "objective": "SSM"
            },
            name=f"SSM--dataset:{self.dataset} sigma: {self.sigma}"
        )
        

        for train_index, val_index in kfold.split(X_train):
            X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
            train_loader = DataLoader(torch.from_numpy(X_train_fold).float(), batch_size=self.batch_size, shuffle=True, drop_last=True)
            val_loader = DataLoader(torch.from_numpy(X_val_fold).float(), batch_size=self.batch_size, shuffle=False, drop_last=False)

            if self.model is None:  # Initialize the model only once
                params = {
                    "d_main": 512,
                    "n_blocks": 8,
                    "d_hidden": 512,
                    "dropout_first": 0.01,
                    "dropout_second": 0.01
                }
                self.model = ResNetDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)

            optimizer = Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', 0.5, 20)
            
            for epoch in range(self.epochs):
                self.model.train()
                fold_train_loss = []
                for i, x in enumerate(train_loader):
                    x = x.to(self.device)
                    optimizer.zero_grad()
                    loss = self.sliced_score_matching_loss(self.model, x)
                    loss.backward()
                    optimizer.step()
                    fold_train_loss.append(loss.item())
                
                val_loss = []
                self.model.eval()
                for x in val_loader:
                    x = x.to(self.device)
                    loss = self.sliced_score_matching_loss(self.model, x)
                    val_loss.append(loss.item())
                
                scheduler.step(np.mean(val_loss))
                train_losses.append(np.mean(fold_train_loss))
                val_losses.append(np.mean(val_loss))

                if epoch % 5 == 0 or epoch == self.epochs - 1:
                    print(f"Epoch {epoch}, Fold {fold}, Train Loss: {np.mean(fold_train_loss)}, Val Loss: {np.mean(val_loss)}, learning_rate: {optimizer.param_groups[0]['lr']}") 

                    wandb.log({"epoch": epoch, "Train Loss": np.mean(fold_train_loss), "Val Loss": np.mean(val_loss)})
                    if epoch > 200 and val_losses[-1] > min(val_losses[:-10]):
                        break
                if epoch % 20 == 0:
                        score = self.predict_score(X_test)
                        indices = np.arange(len(Y_test))
                        p = low_density_anomalies(-score, len(indices[Y_test==1]))
                        f1_score = skm.f1_score(Y_test, p)
                        print('Sigma: ' + str(self.sigma))
                        print('F1 score: ' + str(f1_score))
                        result = utils.metric(y_true=Y_test, y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        wandb.log({"f1_score": f1_score, "auc_roc": result['aucroc'], 'learning_rate': optimizer.param_groups[0]['lr']})

            fold += 1
            break  # Only one fold
        wandb.finish()
        return self

    @torch.no_grad()
    def predict_score(self, X):
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        preds = []
        self.model.eval()
        for x in test_loader:
            x = x.to(self.device)
            t = torch.zeros(x.shape[0], device=x.device)
            pred = torch.norm(self.model(x, t), dim=-1)
            preds.append(pred.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        return preds
