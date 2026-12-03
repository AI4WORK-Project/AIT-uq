"""Shared, ID-aware and mixture-of-experts quantile networks for tabular data.

The final packed input column is the integer user code expected by the MCCP
regression ``prediction`` interface. Training supports an ID-balanced loss
and an optional expert-balancing penalty.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .dnn import LinearDropout, _training_options


EMBEDDING_DIM = 4


class QuantileAdapter(nn.Module):
    """Adapt predictors followed by one integer ID column to MCCP sampling."""

    def __init__(self, center=0.0, scale=1.0):
        super().__init__()
        self.center, self.scale = float(center), float(scale)

    @torch.no_grad()
    def prediction(self, packed):
        """Return ordered native-unit bounds, preserving MC dropout state."""
        data = torch.as_tensor(packed, dtype=torch.float32)
        bounds = self(data[:, :-1], data[:, -1].long()).cpu().numpy()
        return np.sort(bounds * self.scale + self.center, axis=1)


class SharedDNN(QuantileAdapter):
    """The 64/32/16 quantile network, with no access to the packed identity."""

    def __init__(self, n_features, n_users, center=0.0, scale=1.0, **network_kwargs):
        super().__init__(center, scale)
        self.network = LinearDropout(n_features, **network_kwargs)

    def forward(self, x, users):
        return self.network(x)


class IDAwareDNN(QuantileAdapter):
    """One shared quantile DNN with a learned four-dimensional user embedding."""

    def __init__(self, n_features, n_users, center=0.0, scale=1.0, *,
                 embedding_dim=EMBEDDING_DIM, **network_kwargs):
        super().__init__(center, scale)
        self.embedding = nn.Embedding(n_users, embedding_dim)
        self.network = LinearDropout(n_features + embedding_dim, **network_kwargs)

    def forward(self, x, users):
        return self.network(torch.cat([x, self.embedding(users)], dim=1))


class PersonalizedMoE(QuantileAdapter):
    """Convex mixture of small expert heads with an ID-conditioned soft router.

    Defaults are a 64/32 shared trunk, sixteen-unit expert and router hidden
    layers, four-dimensional identity embeddings and 0.1 dropout.  Expert labels
    are local to a fit; the router never receives questionnaire targets.
    """

    def __init__(self, n_features, n_users, n_experts, center=0.0, scale=1.0, *,
                 embedding_dim=EMBEDDING_DIM, trunk_widths=(64, 32),
                 expert_width=16, router_width=16, dropout=0.1):
        super().__init__(center, scale)
        if not 1 <= n_experts <= n_users:
            raise ValueError("Need 1 <= n_experts <= n_users")
        if len(trunk_widths) != 2 or min(*trunk_widths, expert_width, router_width, embedding_dim) < 1:
            raise ValueError("Need two positive trunk widths and positive head/embedding dimensions")
        if not math.isfinite(float(dropout)) or not 0 <= dropout < 1:
            raise ValueError("dropout must be finite and in [0,1)")
        self.n_experts = n_experts
        self.embedding = nn.Embedding(n_users, embedding_dim)
        self.router = nn.Sequential(
            nn.Linear(n_features + embedding_dim, router_width), nn.ReLU(),
            nn.Linear(router_width, n_experts),
        )
        self.trunk = nn.Sequential(
            nn.Linear(n_features, trunk_widths[0]), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(trunk_widths[0], trunk_widths[1]), nn.ReLU(), nn.Dropout(dropout),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(trunk_widths[1], expert_width), nn.ReLU(),
                          nn.Dropout(dropout), nn.Linear(expert_width, 2))
            for _ in range(n_experts)
        ])

    def routing_weights(self, x, users):
        inputs = torch.cat([x, self.embedding(users)], dim=1)
        return self.router(inputs).softmax(dim=1)

    def forward(self, x, users):
        hidden = self.trunk(x)
        predictions = torch.stack([expert(hidden) for expert in self.experts], dim=1)
        return (predictions * self.routing_weights(x, users).unsqueeze(-1)).sum(dim=1)


def _kind(value):
    key = value.lower().replace("_", "").replace("-", "").replace(" ", "")
    kinds = {"shareddnn": "shared_dnn", "iddnn": "id_dnn", "idawarednn": "id_dnn",
             "moe": "moe", "personalisedmoe": "moe", "personalizedmoe": "moe"}
    if key not in kinds:
        raise ValueError("kind must identify Shared DNN, ID-aware DNN or Personalised MoE")
    return kinds[key]


def make_personalized_model(kind, n_features, n_users, n_experts=4,
                            center=0.0, scale=1.0, **model_kwargs):
    """Construct one identity-input network using canonical or CLI model names."""
    kind = _kind(kind)
    model_class = {"shared_dnn": SharedDNN, "id_dnn": IDAwareDNN, "moe": PersonalizedMoE}[kind]
    options = {"n_experts": n_experts} if kind == "moe" else {}
    return model_class(n_features, n_users, center=center, scale=scale, **options, **model_kwargs)


def fit_personalized(kind, x_train, y_train, users_train, n_users, n_experts,
                     args=None, seed=42, *, epochs=None, alpha=None,
                     learning_rate=None, balance_weight=None, model_kwargs=None):
    """Fit the original equal-ID-weighted pinball loss and optional MoE balance.

    ``args`` keeps the previous ``fit_fold`` calling convention.  Explicit
    keywords let new workflows tune the same models without importing a runner.
    Target scaling uses proper-training labels only; preprocessing stays with
    the calling dataset workflow.
    """
    kind = _kind(kind)
    epochs, alpha, learning_rate = _training_options(
        args, epochs=epochs, alpha=alpha, learning_rate=learning_rate)
    balance_weight = getattr(args, "balance_weight", .01) if balance_weight is None else balance_weight
    if not math.isfinite(float(balance_weight)) or balance_weight < 0:
        raise ValueError("balance_weight must be finite and nonnegative")
    x_train, y_train, users_train = map(np.asarray, (x_train, y_train, users_train))
    if (x_train.ndim != 2 or y_train.ndim != 1 or users_train.ndim != 1
            or len(x_train) != len(y_train) or len(y_train) != len(users_train) or not len(y_train)):
        raise ValueError("Need matching nonempty feature, target and identity arrays")
    if not np.isfinite(x_train).all() or not np.isfinite(y_train).all():
        raise ValueError("Impute nonfinite features before personalized DNN training")
    if (not np.issubdtype(users_train.dtype, np.integer) or users_train.min() < 0
            or users_train.max() >= n_users):
        raise ValueError("Training user codes must be integers in [0,n_users)")
    torch.manual_seed(int(seed))
    center, scale = y_train.mean(), max(y_train.std(), 1e-8)
    model = make_personalized_model(kind, x_train.shape[1], n_users, n_experts,
        center=center, scale=scale, **(model_kwargs or {}))
    x = torch.as_tensor(x_train, dtype=torch.float32)
    users = torch.as_tensor(users_train, dtype=torch.long)
    targets = torch.as_tensor((y_train - center) / scale, dtype=torch.float32)[:, None]
    quantiles = torch.tensor([alpha / 2, 1 - alpha / 2])
    counts = np.bincount(users_train, minlength=n_users)
    weights = torch.as_tensor(1 / counts[users_train], dtype=torch.float32)
    weights /= weights.sum()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    initial_loss = None
    for _ in range(epochs):
        error = targets - model(x, users)
        pinball = torch.maximum(quantiles * error, (quantiles - 1) * error).mean(dim=1)
        prediction_loss = (pinball * weights).sum()
        balance = torch.tensor(0.0)
        if kind == "moe":
            usage = (model.routing_weights(x, users) * weights[:, None]).sum(dim=0)
            balance = n_experts * usage.square().sum() - 1
        loss = prediction_loss + balance_weight * balance
        if initial_loss is None:
            initial_loss = float(prediction_loss.detach())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return model, {
        "initial_pinball": initial_loss,
        "final_pinball": float(prediction_loss.detach()),
        "final_load_balance_penalty": float(balance.detach()),
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "target_center": float(center),
        "target_scale": float(scale),
    }


# Legacy runner call sites can migrate by replacing the import only.
fit_fold = fit_personalized


__all__ = ["EMBEDDING_DIM", "QuantileAdapter", "SharedDNN", "IDAwareDNN",
           "PersonalizedMoE", "make_personalized_model", "fit_personalized", "fit_fold"]
