from dataclasses import dataclass, field

import jax.numpy as jnp
from hydra.core.config_store import ConfigStore


@dataclass
class Storage:
  store_flat: bool = False
  split_trajectory: int = -1


@dataclass
class Config:
  tag: str = 'default'
  n_modes: int = 128
  n_timesteps: int = 2000
  timestep: float = 2 * jnp.pi * 1e-3
  outfile: str = 'transport.h5'
  plot_every: int = 0
  initial_sharpness: float = 80.0
  initial_radius: float = 1.0
  storage: Storage = field(default_factory=Storage)


cs = ConfigStore.instance()
cs.store(name='config', node=Config)
