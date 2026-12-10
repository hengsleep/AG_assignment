"""Task 3 - the Action Chunking Transformer (ACT).

ACT is a conditional variational autoencoder (CVAE) whose decoder is a
transformer. It predicts a **chunk** of the next ``K`` actions at once::

    training:   CVAE encoder([CLS], state, a_t ... a_{t+K-1})  ->  mu, log_var
                z = mu + exp(log_var / 2) * eps                  (reparameterisation)
    inference:  z = 0                                            (mean of the prior)

    memory  = transformer encoder ([latent token, state token, LiDAR tokens, image tokens])
    actions = linear (transformer decoder (K query embeddings, memory ))      (B, K, 2)

The latent ``z`` lets the model represent demonstrations that differ for the
same observation (pass an obstacle left or right) instead of averaging them.

Everything here works in the **normalised** units of your Task 2
:class:`~magni_il.dataset.normalization.Preprocessor`: inputs are the ``"act"``
batch tensors and the predicted actions are normalised actions. Converting raw
sensor data and actions is the job of :mod:`magni_il.policies.act.policy`.

From ``layers.py``: your :func:`build_image_backbone`, and the provided
:func:`sinusoidal_2d` and :func:`conv1d_output_length`. Use ``torch.nn``
building blocks (``nn.TransformerEncoder``, ``nn.TransformerDecoder``, ...).
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import torch
from torch import nn

from ...config import ACTModelConfig
from .goals import GOAL_COLORS, emphasize_target
from .layers import build_image_backbone, conv1d_output_length,sinusoidal_1d, sinusoidal_2d


class ACTOutput(NamedTuple):
    actions: torch.Tensor  # (B, K, action_dim) normalised actions
    mu: torch.Tensor | None  # (B, latent_dim) posterior mean, None at inference (z = 0)
    log_var: torch.Tensor | None  # (B, latent_dim) posterior log-variance, None at inference


class _CircularConv1d(nn.Conv1d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Modular indexing supports repeated wraparound for very small scans.
        indices = torch.arange(-2, x.shape[-1] + 2, device=x.device) % x.shape[-1]
        return torch.nn.functional.conv1d(x.index_select(-1, indices), self.weight,
                                         self.bias, self.stride, 0, self.dilation, self.groups)


class LidarEncoder(nn.Module):
    """Normalised LiDAR ``(B, N)`` -> tokens ``(B, L, d_model)``.

    Build a sequence of 1D convolutional layers to extract features from the LiDAR input, progressively increasing the number of channels according to channels.
    Use GELU activations between convolutional layers.
    Account for whether the scan is circular when handling its boundaries.
    Project the resulting features to d_model to obtain the output tokens.
    Each token should represent a local region of the LiDAR scan, preserving spatial information so that the decoder can distinguish the locations of obstacles.
    Set num_tokens to the number of tokens produced by the encoder.
    """

    def __init__(self, num_beams: int, d_model: int, channels: Sequence[int] = (32, 64, 128),
                 circular: bool = True) -> None:
        super().__init__()
        if num_beams < 1 or not channels:
            raise ValueError("num_beams must be >= 1 and channels must not be empty")
        self.num_tokens = conv1d_output_length(num_beams, len(channels))

        if num_beams < 1 or not channels:
            raise ValueError("LiDAR needs positive beam and channel counts")
        layers = []
        cin = 1
        for cout in channels:
            layers.extend([(_CircularConv1d if circular else nn.Conv1d)(cin, cout, 5, stride=2, padding=2), nn.GELU()])
            cin = cout
        self.convs = nn.Sequential(*layers)
        self.projection = nn.Conv1d(cin, d_model, 1)
        self.position = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * .02)

    def forward(self, lidar: torch.Tensor) -> torch.Tensor:

        return self.projection(self.convs(lidar.unsqueeze(1))).transpose(1, 2) + self.position


class ImageEncoder(nn.Module):
    """Preprocessed image ``(B, 3, H, W)`` -> tokens ``(B, P, d_model)``.

    Use build_image_backbone(cfg.backbone, image_size) to extract spatial features from the input images.
    Project the resulting feature maps to d_model dimensions.
    Convert each spatial position into one token, preserving the spatial ordering of the feature map.
    Add a fixed 2D positional encoding to the tokens so that spatial information is retained.
    Set num_tokens to the total number of spatial tokens produced by the backbone.
    """

    def __init__(self, cfg: ACTModelConfig, image_size: Sequence[int]) -> None:
        super().__init__()
        self.backbone, channels, (h, w) = build_image_backbone(cfg.backbone, image_size)
        self.num_tokens = h * w

        self.projection = nn.Conv2d(channels, cfg.d_model, 1)
        self.register_buffer("position", sinusoidal_2d(h, w, cfg.d_model).unsqueeze(0))

    def forward(self, image: torch.Tensor) -> torch.Tensor:

        return self.projection(self.backbone(image)).flatten(2).transpose(1, 2) + self.position

class ACTModel(nn.Module):
    """ACT for the Magni: image + LiDAR + measured velocity -> chunk of ``K`` actions.

    Parameters:
        cfg: Model architecture configuration (see configs/act.yaml, section model).
        chunk_size: Number of actions predicted per sequence (must be at least 1).
        image_size: Height and width of the preprocessed input image, (H, W).
        lidar_beams: Number of LiDAR beams after preprocessing.
        lidar_circular: Whether the LiDAR scan covers 360°.
        state_dim, action_dim: Dimensions of the robot state and action, respectively (both 2, representing [v, w]).
        
    Implementation guidelines:
        Store the constructor arguments as instance attributes using the same names. Keep image_size as a tuple and store cfg as self.cfg.
        Build a multimodal architecture that combines the latent variable, robot state, LiDAR, and image features using transformer-based encoders.
        Use learned embeddings to distinguish the different input modalities and, where appropriate, their positions.
        Use a transformer decoder with chunk_size learned queries to predict a sequence of actions.
        During training, use an additional transformer encoder to obtain the latent distribution parameters (mu and log_var) from the robot state and action sequence. Ensure padded actions are properly handled.
        The architecture should follow the dimensions and layer counts specified in cfg.
        You are free to choose other architectural details, such as pre-normalization or post-normalization.
    """

    def __init__(self, cfg: ACTModelConfig, *, chunk_size: int, image_size: Sequence[int], lidar_beams: int,
                 lidar_circular: bool = True, state_dim: int = 2, action_dim: int = 2) -> None:
        super().__init__()

        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.cfg, self.chunk_size = cfg, int(chunk_size)
        self.image_size, self.lidar_beams = tuple(image_size), int(lidar_beams)
        self.lidar_circular, self.state_dim, self.action_dim = lidar_circular, state_dim, action_dim
        d = cfg.d_model
        self.image_encoder = ImageEncoder(cfg, self.image_size)
        self.lidar_encoder = LidarEncoder(lidar_beams, d, cfg.lidar_channels, lidar_circular)
        self.goal_embedding = nn.Embedding(len(GOAL_COLORS), d) if cfg.goal_color_input else None
        self.state_projection = nn.Linear(state_dim, d)
        self.latent_projection = nn.Linear(cfg.latent_dim, d)
        self.modality = nn.Embedding(4, d)
        def encoder(n):
            layer = nn.TransformerEncoderLayer(d, cfg.nhead, cfg.ff_dim, cfg.dropout, activation="gelu", batch_first=True)
            return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)
        self.encoder = encoder(cfg.enc_layers)
        self.posterior = encoder(cfg.cvae_layers)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, cfg.nhead, cfg.ff_dim, cfg.dropout,
                                            activation="gelu", batch_first=True), cfg.dec_layers)
        self.queries = nn.Embedding(chunk_size, d)
        self.action_head = nn.Linear(d, action_dim)
        self.posterior_state = nn.Linear(state_dim, d)
        self.posterior_action = nn.Linear(action_dim, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * .02)
        self.posterior_position = nn.Embedding(chunk_size + 2, d)
        self.posterior_head = nn.Linear(d, 2 * cfg.latent_dim)

    def encode_posterior(self, state: torch.Tensor, actions: torch.Tensor,
                         action_is_pad: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """CVAE encoder: ``state (B, 2)``, ``actions (B, K, 2)`` -> ``(mu, log_var)``, each ``(B, latent_dim)``.

        Positions with ``action_is_pad`` ``True`` (``(B, K)`` bool, ``None`` = no
        padding) must not influence the result.
        """

        B = state.shape[0]
        pad = torch.zeros(actions.shape[:2], dtype=torch.bool, device=actions.device) if action_is_pad is None else action_is_pad.bool()
        clean = actions.masked_fill(pad.unsqueeze(-1), 0)
        tokens = torch.cat([self.cls.expand(B, -1, -1), self.posterior_state(state).unsqueeze(1), self.posterior_action(clean)], dim=1)
        tokens = tokens + self.posterior_position.weight.unsqueeze(0)
        mask = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=pad.device), pad], dim=1)
        encoded = self.posterior(tokens, src_key_padding_mask=mask)[:, 0]
        return self.posterior_head(encoded).chunk(2, dim=-1)

    def forward(self, image: torch.Tensor, lidar: torch.Tensor, state: torch.Tensor,
                actions: torch.Tensor | None = None, action_is_pad: torch.Tensor | None = None,
                goal_color: torch.Tensor | None = None) -> ACTOutput:
        """Predict a chunk.

        Inputs:
            The input is a batch of tensors containing:
                image: Input images of shape (B, 3, H, W).
                lidar: LiDAR scans of shape (B, N).
                state: Robot states of shape (B, 2).
                actions: Action sequences of shape (B, K, 2) (training only).
                action_is_pad: Padding indicators of shape (B, K) (training only).
        
        Implementation guidelines:
            Support both inference and training, depending on whether actions are provided.
            During inference, use a zero latent vector and do not compute posterior distribution parameters.
            During training, obtain the latent distribution parameters from the action sequence and sample a latent vector during training. Use the mean as the latent vector in evaluation mode.
            Combine the input modalities to predict an action sequence.
            
        Returns:
            An ACTOutput containing:
            actions: Predicted action sequence of shape (B, K, action_dim).
            mu, log_var: Latent distribution parameters when available, otherwise None.

        Each sample's prediction must be independent of the other samples in the batch during evaluation.
        """

        B = state.shape[0]
        mu = log_var = None
        if actions is None:
            z = state.new_zeros(B, self.cfg.latent_dim)
        else:
            mu, log_var = self.encode_posterior(state, actions, action_is_pad)
            z = mu + torch.exp(.5 * log_var) * torch.randn_like(mu) if self.training else mu
        if self.goal_embedding is not None and goal_color is None:
            raise ValueError("This checkpoint requires a target color")
        if self.cfg.goal_image_normalization is not None:
            image = emphasize_target(image, goal_color, self.cfg.goal_image_normalization)
        parts = [self.latent_projection(z).unsqueeze(1), self.state_projection(state).unsqueeze(1),
                 self.lidar_encoder(lidar), self.image_encoder(image)]
        if self.goal_embedding is not None:
            parts[1] = parts[1] + self.goal_embedding(goal_color).unsqueeze(1)
        memory = self.encoder(torch.cat([part + self.modality.weight[i] for i, part in enumerate(parts)], dim=1))
        queries = self.queries.weight.unsqueeze(0).expand(B, -1, -1)
        return ACTOutput(self.action_head(self.decoder(queries, memory)), mu, log_var)

def kl_divergence(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """``KL( N(mu, diag(exp(log_var))) || N(0, I) )`` summed over the latent
    dimensions and averaged over the batch (closed form); a scalar tensor."""

    return -.5 * (1 + log_var - mu.square() - log_var.exp()).sum(dim=-1).mean()

def act_loss(out: ACTOutput, target: torch.Tensor, action_is_pad: torch.Tensor | None,
             kl_weight: float) -> dict[str, torch.Tensor]:
    """The ACT objective (all scalar tensors).

    * ``"l1"``: mean absolute error between ``out.actions`` and ``target``
      (``(B, K, 2)`` normalised actions) over all **non-padded** ``(b, k)``
      positions and both action dimensions (``action_is_pad`` ``(B, K)`` bool,
      ``None`` = nothing padded).  Padded positions must not influence the loss
      or its gradient;
    * ``"kl"``: :func:`kl_divergence` of ``out.mu``, ``out.log_var`` (zero if they
      are ``None``);
    * ``"loss"``: ``l1 + kl_weight * kl``.
    """

    valid = torch.ones(target.shape[:2], dtype=torch.bool, device=target.device) if action_is_pad is None else ~action_is_pad.bool()
    # Select before subtraction: padded NaNs must not enter the loss or gradient.
    l1 = (out.actions[valid] - target[valid]).abs().sum() / (valid.sum() * target.shape[-1]).clamp_min(1)
    kl = out.actions.new_zeros(()) if out.mu is None or out.log_var is None else kl_divergence(out.mu, out.log_var)
    return {"l1": l1, "kl": kl, "loss": l1 + kl_weight * kl}

