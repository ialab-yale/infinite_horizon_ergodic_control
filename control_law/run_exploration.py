import jax
import jax.numpy as jnp
from jax import vmap, random
import numpy as np
import time
import gc
import pickle
import os

jax.config.update("jax_enable_x64", True)

def rbf_kernel(x1, x2, lengthscale=1., variance=1.0):
    return variance * jnp.exp(-0.5 * jnp.sum((x1 - x2) ** 2) / (lengthscale ** 2))

vectorized_rbf_kernel = vmap(rbf_kernel, in_axes=(None, 0))
grammian_matrix = vmap(vectorized_rbf_kernel, in_axes=(0, None))

@jax.jit
def error_dyn(x, e_t, mu_q, samples, dt):
    edot = vectorized_rbf_kernel(x, samples) - mu_q
    return e_t + edot * dt

@jax.jit
def ergodic_ctrl(x, e_t, samples):
    _grad_k = jax.jacfwd(vectorized_rbf_kernel, argnums=0)(x, samples)
    return -e_t @ _grad_k

@jax.jit
def dyn(x, u, dt):
    return x + dt * u

@jax.jit
def step(x, e_t, mu_q, samples, dt, u_max):
    u = ergodic_ctrl(x, e_t, samples)
    norm_u = jnp.linalg.norm(u)
    u = jnp.where(norm_u > u_max, u / norm_u * u_max, u)

    return dyn(x, u, dt), error_dyn(x, e_t, mu_q, samples, dt)


def run_timed(step, x_t, e_t, T, warm=20000, reps=5):
    x_w, e_w = x_t, e_t

    for _ in range(warm):
        x_w, e_w = step(x_w, e_w)
        jax.block_until_ready((x_w, e_w))
        np.asarray(x_w)

    traj = np.zeros((T + 1, x_t.shape[0]))
    all_times = np.zeros((reps, T))
    gc.disable()

    for r in range(reps):
        x, e = x_t, e_t
        traj[0] = np.asarray(x)

        for t in range(T):
            start_time = time.perf_counter()

            x, e = step(x, e)
            jax.block_until_ready((x, e))

            all_times[r, t] = time.perf_counter() - start_time
            traj[t + 1] = np.asarray(x)

            if (t + 1) % 50000 == 0:
                print(f'[{r+1}/{reps}] Step {t+1}/{T}')

    gc.enable()
    return traj, np.median(all_times, axis=0), all_times


if __name__ == '__main__':
    tf = 2000
    dt = 0.01

    folder = 'outputs/'
    if not os.path.exists(folder):
        os.makedirs(folder)

    key = random.PRNGKey(0) #42
    means = jnp.array([[-2.0, -1.5], [1.8, 2.2], [2.2, -2.0], [-1.5, 2.0]])
    covs = jnp.array([jnp.eye(2) for _ in range(4)])
    weights = jnp.array([0.25, 0.30, 0.20, 0.25])

    k1, k2, _ = random.split(key, 3)
    comp_idx = random.categorical(k1, jnp.log(weights), shape=(500,))
    eps = random.normal(k2, shape=(500, 2))
    L = vmap(jnp.linalg.cholesky)(covs)
    samples = means[comp_idx] + jnp.einsum("nij,nj->ni", L[comp_idx], eps)

    x_t = jnp.array([-4., 4.1], dtype=samples.dtype)
    mu_q = jnp.mean(grammian_matrix(samples, samples), axis=0)
    e_t = jnp.zeros_like(mu_q)

    T = int(tf / dt)
    traj, step_times, all_times = run_timed(lambda x, e: step(x, e, mu_q, samples, dt, 10.), x_t, e_t, T, reps=5)

    results = {
        'traj': traj,
        'samples': np.asarray(samples),

        'step_times': step_times,
        'all_times': all_times,

        'means': np.asarray(means),
        'covs': np.asarray(covs),
        'weights': np.asarray(weights),
    }

    with open(f'{folder}control_law.pkl', 'wb') as f:
        pickle.dump(results, f)