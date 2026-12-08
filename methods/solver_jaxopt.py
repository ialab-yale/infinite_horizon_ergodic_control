import jax
import jax.numpy as jnp
from jax import jit, value_and_grad
from jax.flatten_util import ravel_pytree
import jaxopt
import sys

jax.config.update('jax_enable_x64', True)

class AugmentedLagrangeSolver:
    def __init__(self, loss_fn, eq_fn, ineq_fn, c=1.0):
        self.loss_fn = loss_fn
        self.eq_fn = eq_fn
        self.ineq_fn = ineq_fn
        self.c_init = c
        
        def lagrangian(params, duals, args, c):
            lam, mu = duals['lam'], duals['mu']
            _eq = self.eq_fn(params, args)
            _ineq = self.ineq_fn(params, args)
            a = jnp.sum(lam * _eq + c * 0.5 * (_eq)**2)
            b = (1.0/c) * 0.5 * jnp.sum(jnp.maximum(0., mu + c * _ineq)**2 - mu**2)
            return self.loss_fn(params, args) + a + b

        self._unc_solver = jaxopt.GradientDescent(fun=lagrangian)
        
        self._val_grad_lagrangian = jit(value_and_grad(lagrangian))
        
        @jit
        def compiled_step(params, state, duals, args, c):
            params, state = self._unc_solver.update(
                params=params,
                state=state,
                duals=duals,
                args=args,
                c=c
            )
            val, dldx = self._val_grad_lagrangian(params, duals, args, c)
            
            new_lam = duals['lam'] + c * self.eq_fn(params, args)
            new_mu  = jnp.maximum(0, duals['mu'] + c * self.ineq_fn(params, args))
            
            return params, {'lam': new_lam, 'mu': new_mu}, state, dldx

        self._compiled_step = compiled_step
        self.solution = None

    def update_progress(self, k, grad_total):
        sys.stdout.write('\033[1A') 
        sys.stdout.write('\033[K')   
        sys.stdout.write(f"{k}, {grad_total}\n")
        sys.stdout.flush()

    def solve(self, params, args, max_iter=1000, eps=1e-4, alpha=1.00001):
        print(' ')
        
        _eq_sh = self.eq_fn(params, args).shape
        _ineq_sh = self.ineq_fn(params, args).shape
        duals = {'lam': jnp.zeros(_eq_sh), 'mu': jnp.zeros(_ineq_sh)}
        state = self._unc_solver.init_state(params, duals, args, self.c_init)
        
        params = params
        c = self.c_init

        for k in range(max_iter):
            params, duals, state, dldx = self._compiled_step(
                params, state, duals, args, c
            )
            
            c = jnp.clip(alpha * c, 0, 10000)
            
            grad_total = jnp.linalg.norm(ravel_pytree(dldx)[0])
            
            self.update_progress(k, grad_total)

            if grad_total < eps:
                # print(f'done in {k} iterations, {grad_total}')
                self.solution = params
                return params
        
        # print(f'unsuccessful, tol: {grad_total}')
        self.solution = params
        return params