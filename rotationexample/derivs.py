import jax.numpy as jnp


def get_central_deriv(stepsize, axis):

  def deriv(field):
    fp = jnp.roll(field, -1, axis=axis)
    fm = jnp.roll(field, 1, axis=axis)
    return (fp - fm) / (2 * stepsize)

  return deriv


def wave_numbers(n, dx):
  return 2 * jnp.pi * jnp.fft.fftfreq(n, d=dx)


def periodic_ddx(n, dx):
  K = wave_numbers(n, dx)

  def ddx(field):
    fh = jnp.fft.fft(field, axis=0)
    return jnp.real(jnp.fft.ifft(1j * K[:, None] * fh, axis=0))

  return ddx


def periodic_ddy(n, dx):
  K = wave_numbers(n, dx)

  def ddy(field):
    fh = jnp.fft.fft(field, axis=1)
    return jnp.real(jnp.fft.ifft(1j * K[None, :] * fh, axis=1))

  return ddy
