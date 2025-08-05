from dataclasses import dataclass

import jax.numpy as jnp
from hydra.core.config_store import ConfigStore


@dataclass
class Config:
  tag: str = 'default'
  n_modes: int = 128
  n_timesteps: int = 2000
  timestep: float = 2 * jnp.pi * 1e-3
  outfile: str = 'transport.h5'
  plot_every: int = 50


cs = ConfigStore.instance()
cs.store(name='config', node=Config)
