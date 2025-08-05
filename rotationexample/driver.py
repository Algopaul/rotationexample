import logging
import time
from pathlib import Path

import h5py
import humanize
import hydra
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from rotationexample.config import Config
from rotationexample.derivs import periodic_ddx, periodic_ddy
from rotationexample.metadata import get_git_info

jax.config.update('jax_enable_x64', True)


def get_rhs(cfg: Config):
  x = jnp.linspace(-jnp.pi, jnp.pi, cfg.n_modes, endpoint=False)
  X, Y = jnp.meshgrid(x, x, indexing='ij')
  stepsize = x[1] - x[0]
  ddx = periodic_ddx(cfg.n_modes, stepsize)
  ddy = periodic_ddy(cfg.n_modes, stepsize)

  def rhs(field):
    return X * ddy(field) - Y * ddx(field)

  return rhs


def get_rk(rhs, dt):

  @jax.jit
  def rk4_mod(i, field):
    del i
    k1 = rhs(field)
    k2 = rhs(field + 0.5 * dt * k1)
    k3 = rhs(field + 0.5 * dt * k2)
    k4 = rhs(field + dt * k3)
    f = field + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return f

  return rk4_mod


@hydra.main(version_base=None, config_name='config', config_path='../conf')
def main(cfg: Config) -> None:
  print(get_git_info())
  t0 = time.time()
  logging.info("\n%s", OmegaConf.to_yaml(cfg))
  rhs = get_rhs(cfg)
  step = get_rk(rhs, cfg.timestep)

  def body_fun(carry, t):
    del t
    cnew = step(0, carry)
    return cnew, cnew

  # Initialization
  x = jnp.linspace(-jnp.pi, jnp.pi, cfg.n_modes, endpoint=False)
  X, Y = jnp.meshgrid(x, x, indexing='ij')
  field = jnp.exp(-cfg.initial_sharpness * ((X - cfg.initial_radius)**2 + Y**2))

  # Simulation
  _, fields = jax.lax.scan(body_fun, field, jnp.arange(cfg.n_timesteps))

  # Storage
  if cfg.storage.store_flat:
    fields = jnp.permute_dims(fields, (1, 2, 0))
    fields = jnp.reshape(fields, (-1, cfg.n_timesteps))
  else:
    if cfg.storage.split_trajectory > 0:
      fields = jnp.stack(jnp.array_split(fields, cfg.storage.split_trajectory))

  Path(cfg.outfile).parent.mkdir(parents=True, exist_ok=True)
  with h5py.File(cfg.outfile, 'w') as f:
    f.create_dataset('data', data=fields)

    git_info = get_git_info()
    for k, v in git_info.items():
      f.attrs[k] = str(v)

    f.attrs['hydra_config'] = OmegaConf.to_yaml(cfg)

  if cfg.plot_every > 0:
    for i in range(0, cfg.n_timesteps, cfg.plot_every):
      plt.imshow(
          fields[:, i].reshape((cfg.n_modes, cfg.n_modes)), vmin=-0.1, vmax=0.1)
      plt.savefig(f'field_{i:04d}.png')
  logging.info(
      'Driver complete. Took %s',
      humanize.naturaldelta(time.time() - t0, minimum_unit='microseconds'),
  )


if __name__ == "__main__":
  main()
