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
from .layers import build_image_backbone, conv1d_output_length,sinusoidal_1d, sinusoidal_2d


class ACTOutput(NamedTuple):
    actions: torch.Tensor  # (B, K, action_dim) normalised actions
    mu: torch.Tensor | None  # (B, latent_dim) posterior mean, None at inference (z = 0)
    log_var: torch.Tensor | None  # (B, latent_dim) posterior log-variance, None at inference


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
        # conv stack and projection
        padding_mode = "circular" if circular else "zeros"
        layers: list[nn.Module] = []
        in_ch = 1
        for i, out_ch in enumerate(channels):
            if i > 0:
                layers.append(nn.GELU())
            layers.append(
                nn.Conv1d(
                    in_ch,
                    int(out_ch),
                    kernel_size=5,
                    stride=2,
                    padding=2,
                    padding_mode=padding_mode,
                )
            )
            in_ch = int(out_ch)
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(in_ch, d_model)

    def forward(self, lidar: torch.Tensor) -> torch.Tensor:
        # (B, N) -> (B, L, d)
        x = self.conv(lidar.unsqueeze(1))  # (B, C, L)
        return self.proj(x.transpose(1, 2))  # (B, L, d_model)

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
        # projection and position encoding
        self.proj = nn.Conv2d(channels, cfg.d_model, kernel_size=1)
        self.register_buffer("pos_embed", sinusoidal_2d(h, w, cfg.d_model).unsqueeze(0), persistent=False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        #backbone, 1x1 conv, flatten, positions
        feat = self.proj(self.backbone(image))  # (B, d_model, h, w)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, h * w, d_model)
        return tokens + self.pos_embed

def _make_encoder(d_model: int, nhead: int, num_layers: int, ff_dim: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=ff_dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=num_layers, norm=nn.LayerNorm(d_model),
                                     enable_nested_tensor=False)

def _make_decoder(d_model: int, nhead: int, num_layers: int, ff_dim: int, dropout: float) -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=ff_dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerDecoder(layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))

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
        # store the arguments, build all sub-modules
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.cfg = cfg
        self.chunk_size = int(chunk_size)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.lidar_beams = int(lidar_beams)
        self.lidar_circular = bool(lidar_circular)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)

        d_model = cfg.d_model
        self.image_encoder = ImageEncoder(cfg, self.image_size)
        self.lidar_encoder = LidarEncoder(self.lidar_beams, d_model, cfg.lidar_channels, circular=self.lidar_circular)
        self.state_proj = nn.Linear(self.state_dim, d_model)
        self.latent_proj = nn.Linear(cfg.latent_dim, d_model)

        # Learned modality / position embeddings for memory tokens
        self.latent_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.state_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.lidar_pos_embed = nn.Parameter(torch.randn(1, self.lidar_encoder.num_tokens, d_model) * 0.02)
        self.image_mod_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # CVAE posterior encoder: [CLS], state, a_0 ... a_{K-1}
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cvae_state_proj = nn.Linear(self.state_dim, d_model)
        self.cvae_action_proj = nn.Linear(self.action_dim, d_model)
        self.register_buffer(
            "cvae_pos_embed",
            sinusoidal_1d(self.chunk_size + 2, d_model).unsqueeze(0),
            persistent=False,
        )
        self.cvae_encoder = _make_encoder(d_model, cfg.nhead, cfg.cvae_layers, cfg.ff_dim, cfg.dropout)
        self.posterior_head = nn.Linear(d_model, 2 * cfg.latent_dim)

        # Multimodal encoder + action chunk decoder
        self.encoder = _make_encoder(d_model, cfg.nhead, cfg.enc_layers, cfg.ff_dim, cfg.dropout)
        self.decoder = _make_decoder(d_model, cfg.nhead, cfg.dec_layers, cfg.ff_dim, cfg.dropout)
        self.query_embed = nn.Parameter(torch.randn(1, self.chunk_size, d_model) * 0.02)
        self.action_head = nn.Linear(d_model, self.action_dim)
    def encode_posterior(self, state: torch.Tensor, actions: torch.Tensor,
                         action_is_pad: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """CVAE encoder: ``state (B, 2)``, ``actions (B, K, 2)`` -> ``(mu, log_var)``, each ``(B, latent_dim)``.

        Positions with ``action_is_pad`` ``True`` (``(B, K)`` bool, ``None`` = no
        padding) must not influence the result.
        """
        # CLS + state + action tokens, masked encoder, CLS -> mu, log_var
        bsz, k, _ = actions.shape
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        state_tok = self.cvae_state_proj(state).unsqueeze(1)
        act_tok = self.cvae_action_proj(actions)
        tokens = torch.cat([cls_tok, state_tok, act_tok], dim=1) + self.cvae_pos_embed[:, : k + 2]

        key_padding_mask = None
        if action_is_pad is not None:
            prefix_mask = torch.zeros((bsz, 2), dtype=torch.bool, device=actions.device)
            key_padding_mask = torch.cat([prefix_mask, action_is_pad.bool()], dim=1)

        encoded = self.cvae_encoder(tokens, src_key_padding_mask=key_padding_mask)
        mu, log_var = self.posterior_head(encoded[:, 0]).chunk(2, dim=-1)
        return mu, log_var
    def forward(self, image: torch.Tensor, lidar: torch.Tensor, state: torch.Tensor,
                actions: torch.Tensor | None = None, action_is_pad: torch.Tensor | None = None) -> ACTOutput:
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
        # latent, memory tokens, encoder, decoder, head
        bsz = image.shape[0]
        if actions is None:
            mu, log_var = None, None
            z = torch.zeros((bsz, self.cfg.latent_dim), dtype=state.dtype, device=state.device)
        else:
            mu, log_var = self.encode_posterior(state, actions, action_is_pad)
            if self.training:
                z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
            else:
                z = mu

        latent_tok = self.latent_proj(z).unsqueeze(1) + self.latent_embed
        state_tok = self.state_proj(state).unsqueeze(1) + self.state_embed
        lidar_tok = self.lidar_encoder(lidar) + self.lidar_pos_embed
        image_tok = self.image_encoder(image) + self.image_mod_embed

        memory = self.encoder(torch.cat([latent_tok, state_tok, lidar_tok, image_tok], dim=1))
        queries = self.query_embed.expand(bsz, -1, -1)
        decoded = self.decoder(queries, memory)
        pred_actions = self.action_head(decoded)
        return ACTOutput(actions=pred_actions, mu=mu, log_var=log_var)

def kl_divergence(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """``KL( N(mu, diag(exp(log_var))) || N(0, I) )`` summed over the latent
    dimensions and averaged over the batch (closed form); a scalar tensor."""
    #closed-form KL
    kl_per_sample = -0.5 * torch.sum(1.0 + log_var - mu.pow(2) - log_var.exp(), dim=-1)
    return kl_per_sample.mean()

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
    # masked L1 + weighted KL
    diff = (out.actions - target).abs()
    if action_is_pad is None:
        l1 = diff.mean()
    else:
        valid = (~action_is_pad.bool()).unsqueeze(-1)  # (B, K, 1)
        denom = (valid.sum() * target.shape[-1]).clamp_min(1)
        l1 = (diff * valid).sum() / denom

    if out.mu is None or out.log_var is None:
        kl = torch.zeros((), dtype=l1.dtype, device=l1.device)
    else:
        kl = kl_divergence(out.mu, out.log_var)

    loss = l1 + float(kl_weight) * kl
    return {"loss": loss, "l1": l1, "kl": kl}