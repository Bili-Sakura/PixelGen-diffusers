from __future__ import annotations

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin


class PixelAutoencoder(ModelMixin, ConfigMixin):
    """Identity pixel autoencoder used by PixelGen (no latent compression)."""

    @register_to_config
    def __init__(self, scale: float = 1.0, shift: float = 0.0):
        super().__init__()
        self.scale = scale
        self.shift = shift

    def encode(self, x):
        return x / self.scale + self.shift

    def decode(self, x):
        return (x - self.shift) * self.scale

    def forward(self, x):
        return self.decode(self.encode(x))
