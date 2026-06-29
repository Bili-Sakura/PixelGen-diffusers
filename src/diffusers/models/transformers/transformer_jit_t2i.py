from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import RMSNorm


PIXELGEN_T2I_PRESET_CONFIGS: Dict[str, Dict[str, object]] = {
    "PixelGen-XXL/16-T2I": {
        "sample_size": 512,
        "patch_size": 16,
        "in_channels": 3,
        "hidden_size": 1536,
        "num_layers": 16,
        "num_attention_heads": 24,
        "num_text_layers": 4,
        "text_embed_dim": 2048,
        "text_max_length": 128,
        "bottleneck_dim": 256,
    },
}


def remap_t2i_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    remapped: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in ("transformer.", "denoiser.", "ema_denoiser."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
                break
        new_key = new_key.replace(".adaLN_modulation.1.", ".adaLN_modulation.")
        new_key = new_key.replace(".adaLN_modulation.0.", ".adaLN_modulation.")
        remapped[new_key] = value
    return remapped


def modulate(x, shift, scale, unsqueeze=True):
    if unsqueeze:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    return x * (1 + scale) + shift


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def precompute_freqs_cis_2d(dim: int, height: int, width: int, theta: float = 10000.0, scale=1.0):
    if isinstance(scale, float):
        scale = (scale, scale)
    x_pos = torch.linspace(0, height * scale[0], width)
    y_pos = torch.linspace(0, width * scale[1], height)
    y_pos, x_pos = torch.meshgrid(y_pos, x_pos, indexing="ij")
    y_pos = y_pos.reshape(-1)
    x_pos = x_pos.reshape(-1)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
    x_freqs = torch.outer(x_pos, freqs).float()
    y_freqs = torch.outer(y_pos, freqs).float()
    x_cis = torch.polar(torch.ones_like(x_freqs), x_freqs)
    y_cis = torch.polar(torch.ones_like(y_freqs), y_freqs)
    freqs_cis = torch.cat([x_cis.unsqueeze(dim=-1), y_cis.unsqueeze(dim=-1)], dim=-1)
    return freqs_cis.reshape(height * width, -1)


def apply_rotary_emb(q, k, freqs_cis):
    freqs_cis = freqs_cis[None, None, :, :]
    q_ = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    k_ = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    q_out = torch.view_as_real(q_ * freqs_cis).flatten(3)
    k_out = torch.view_as_real(k_ * freqs_cis).flatten(3)
    return q_out.type_as(q), k_out.type_as(k)


class JiTT2ITimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[..., None].float() * freqs[None, ...]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(dtype=t.dtype)

    def forward(self, t, dtype=None):
        t_freq = self.timestep_embedding(t.reshape(-1), self.frequency_embedding_size)
        if dtype is not None:
            t_freq = t_freq.to(dtype=dtype)
        return self.mlp(t_freq)


class JiTT2ITextEmbedder(nn.Module):
    def __init__(self, text_embed_dim, hidden_size, bias=True):
        super().__init__()
        self.proj = nn.Linear(text_embed_dim, hidden_size, bias=bias)
        self.norm = RMSNorm(hidden_size, eps=1e-6)

    def forward(self, y):
        return self.norm(self.proj(y))


class JiTT2IBottleneckEmbed(nn.Module):
    def __init__(self, in_chans, embed_dim, bottleneck_dim, bias=True):
        super().__init__()
        self.proj1 = nn.Linear(in_chans, bottleneck_dim, bias=False)
        self.proj2 = nn.Linear(bottleneck_dim, embed_dim, bias=bias)

    def forward(self, x):
        return self.proj2(self.proj1(x))


class JiTT2IAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv_x = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.kv_y = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, y, pos):
        batch_size, num_tokens, channels = x.shape
        qkv_x = self.qkv_x(x).reshape(batch_size, num_tokens, 3, self.num_heads, channels // self.num_heads).permute(2, 0, 3, 1, 4)
        q, kx, vx = qkv_x[0], qkv_x[1], qkv_x[2]
        q = self.q_norm(q.contiguous())
        kx = self.k_norm(kx.contiguous())
        q, kx = apply_rotary_emb(q, kx, freqs_cis=pos)
        kv_y = self.kv_y(y).reshape(batch_size, -1, 2, self.num_heads, channels // self.num_heads).permute(2, 0, 3, 1, 4)
        ky, vy = kv_y[0], kv_y[1]
        ky = self.k_norm(ky.contiguous())
        k = torch.cat([kx, ky], dim=2)
        v = torch.cat([vx, vy], dim=2)
        dropout_p = self.attn_drop if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        out = out.transpose(1, 2).reshape(batch_size, num_tokens, channels)
        return self.proj_drop(self.proj(out))


class JiTT2ITextRefineAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        batch_size, num_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch_size, num_tokens, 3, self.num_heads, channels // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)
        dropout_p = self.attn_drop if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        out = out.transpose(1, 2).reshape(batch_size, num_tokens, channels)
        return self.proj_drop(self.proj(out))


class JiTT2ISwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim, drop=0.0, bias=False):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        return self.w3(self.ffn_dropout(F.silu(x1) * x2))


class JiTT2IBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, eps=1e-6):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=eps)
        self.attn = JiTT2IAttention(hidden_size, num_heads=num_heads, eps=eps)
        self.norm2 = RMSNorm(hidden_size, eps=eps)
        self.mlp = JiTT2ISwiGLU(hidden_size, int(hidden_size * mlp_ratio))
        self.adaLN_modulation = nn.Linear(hidden_size, 6 * hidden_size, bias=True)

    def forward(self, x, y, c, pos):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa, unsqueeze=False), y, pos)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp, unsqueeze=False))
        return x


class JiTT2ITextRefineBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, eps=1e-6):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=eps)
        self.attn = JiTT2ITextRefineAttention(hidden_size, num_heads=num_heads, eps=eps)
        self.norm2 = RMSNorm(hidden_size, eps=eps)
        self.mlp = JiTT2ISwiGLU(hidden_size, int(hidden_size * mlp_ratio))
        self.adaLN_modulation = nn.Linear(hidden_size, 6 * hidden_size, bias=True)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa, unsqueeze=False))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp, unsqueeze=False))
        return x


class JiTT2IFinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

    def forward(self, x):
        return self.linear(self.norm_final(x))


class JiTTransformer2DT2IModel(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        sample_size: int = 512,
        patch_size: int = 16,
        in_channels: int = 3,
        hidden_size: int = 1536,
        num_layers: int = 16,
        num_attention_heads: int = 24,
        num_text_layers: int = 4,
        text_embed_dim: int = 2048,
        text_max_length: int = 128,
        bottleneck_dim: int = 256,
        mlp_ratio: float = 4.0,
        model_type: str | None = None,
    ):
        super().__init__()
        if model_type in PIXELGEN_T2I_PRESET_CONFIGS:
            preset = PIXELGEN_T2I_PRESET_CONFIGS[model_type]
            sample_size = int(preset["sample_size"])
            patch_size = int(preset["patch_size"])
            in_channels = int(preset["in_channels"])
            hidden_size = int(preset["hidden_size"])
            num_layers = int(preset["num_layers"])
            num_attention_heads = int(preset["num_attention_heads"])
            num_text_layers = int(preset["num_text_layers"])
            text_embed_dim = int(preset["text_embed_dim"])
            text_max_length = int(preset["text_max_length"])
            bottleneck_dim = int(preset["bottleneck_dim"])

        self.sample_size = sample_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.hidden_size = hidden_size
        self.gradient_checkpointing = False

        patch_dim = in_channels * patch_size * patch_size
        self.x_embedder = JiTT2IBottleneckEmbed(patch_dim, hidden_size, bottleneck_dim)
        self.t_embedder = JiTT2ITimestepEmbedder(hidden_size)
        self.y_embedder = JiTT2ITextEmbedder(text_embed_dim, hidden_size)

        self.num_patches = (sample_size // patch_size) ** 2
        pos_embed = get_2d_sincos_pos_embed(hidden_size, int(self.num_patches**0.5))
        self.register_buffer("pos_embed", torch.from_numpy(pos_embed).float().unsqueeze(0), persistent=True)
        self.y_pos_embedding = nn.Parameter(torch.randn(1, text_max_length, hidden_size) * 0.02)

        self.blocks = nn.ModuleList(
            [JiTT2IBlock(hidden_size, num_attention_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.text_refine_blocks = nn.ModuleList(
            [JiTT2ITextRefineBlock(hidden_size, num_attention_heads, mlp_ratio=mlp_ratio) for _ in range(num_text_layers)]
        )
        self.final_layer = JiTT2IFinalLayer(hidden_size, patch_dim)
        self._pos_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    def _fetch_pos(self, height: int, width: int, device: torch.device, scale_h: float = 1.0, scale_w: float = 1.0):
        key = (height, width, scale_h, scale_w)
        if key not in self._pos_cache:
            self._pos_cache[key] = precompute_freqs_cis_2d(
                self.hidden_size // self.config.num_attention_heads,
                height,
                width,
                scale=(scale_h, scale_w),
            )
        return self._pos_cache[key].to(device)

    def unpatchify(self, x, height, width):
        return F.fold(
            x.transpose(1, 2).contiguous(),
            output_size=(height, width),
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        scale_h: float = 1.0,
        scale_w: float = 1.0,
        return_dict: bool = True,
    ):
        batch_size, _, height, width = sample.shape
        x = F.unfold(sample, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)
        xpos = self._fetch_pos(height // self.patch_size, width // self.patch_size, sample.device, scale_h, scale_w)

        t = self.t_embedder(timestep.reshape(-1), dtype=sample.dtype).view(batch_size, -1, self.hidden_size)
        y = self.y_embedder(encoder_hidden_states) + self.y_pos_embedding.to(encoder_hidden_states.dtype)
        condition = F.silu(t)

        for block in self.text_refine_blocks:
            y = block(y, condition)

        x = self.x_embedder(x) + self.pos_embed.to(x.dtype)
        for block in self.blocks:
            if self.training and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(block, x, y, condition, xpos, use_reentrant=False)
            else:
                x = block(x, y, condition, xpos)

        x = self.final_layer(x)
        output = self.unpatchify(x, height, width)

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    @classmethod
    def from_pixelgen_checkpoint(
        cls,
        checkpoint_path: str,
        weights_prefix: str = "ema_denoiser.",
        model_type: str = "PixelGen-XXL/16-T2I",
        map_location: str = "cpu",
        strict: bool = False,
    ) -> Tuple["JiTTransformer2DT2IModel", Dict[str, object]]:
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)
        filtered = {k[len(weights_prefix) :]: v for k, v in state_dict.items() if k.startswith(weights_prefix)}
        if not filtered:
            raise ValueError(f"No parameters found with prefix '{weights_prefix}' in checkpoint.")

        config = dict(PIXELGEN_T2I_PRESET_CONFIGS[model_type])
        config["model_type"] = model_type
        model = cls(**config)
        remapped = remap_t2i_state_dict(filtered)
        model.load_state_dict(remapped, strict=strict)
        return model, {"checkpoint_path": checkpoint_path, "model_type": model_type}
