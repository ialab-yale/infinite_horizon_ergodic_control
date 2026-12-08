import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import trimesh
import jax.numpy as jnp
from jax import vmap, random
import jax
import pickle
import time
import sys

try:
    from solver_jaxopt import AugmentedLagrangeSolver
    from kme_comp import KME
except:
    from methods.solver_jaxopt import AugmentedLagrangeSolver
    from methods.kme_comp import KME

class RT_EMMD:
    def __init__(self, input_args, x_0=None):
        self.info_dist = input_args.get('info_dist', lambda x: 1.0)
        self.dim = input_args.get('dim', 2)

        if x_0 is not None:
            self.x_0 = x_0
        else:
            if self.dim == 2:
                self.x_0 = np.array([-1.0, -1.0])
            else:
                self.x_0 = np.array([-1.0, -1.0, -1.0])
        
        self.T = input_args.get('T', 200)
        self.h = input_args.get('h', 0.01)
        self.max_dx = input_args.get('max_dx', 0.05)
        self.num_pts = input_args.get('num_pts', 1000)
        self.method = input_args.get('method', 'kme')

        self.horizon = input_args.get('horizon', 200)
        self.toc = input_args.get('toc', 1)
        self.hist = input_args.get('hist', None)

        # KME Initialization Terms
        self.kme_wrap = None
        self.bandwidth = 0.01

        self.points = np.empty((0, self.dim))
        self.trajectory = jnp.array(self.x_0).reshape(1, -1)
        self.tic = 0

        self.trajectories = []
        # self.losses = []
        # self.mmds = []

    def load_mesh(self, mesh_path="bunny.obj"):
        print('Loading mesh...')

        try:
            self.mesh = o3d.io.read_triangle_mesh(mesh_path)
        except Exception as e:
            print(f"Open3D load failed ({e}), trying trimesh")
            tri = trimesh.load(mesh_path)
            if isinstance(tri, trimesh.Scene):
                tri = trimesh.util.concatenate(tuple(tri.geometry.values()))
            self.mesh = o3d.geometry.TriangleMesh(
                vertices=o3d.utility.Vector3dVector(np.asarray(tri.vertices)),
                triangles=o3d.utility.Vector3iVector(np.asarray(tri.faces))
            )

        print('Processing mesh...')

        mesh_verts = np.asarray(self.mesh.vertices)
        centroid   = mesh_verts.mean(axis=0)
        mesh_verts = mesh_verts - centroid

        max_dim = np.max(mesh_verts.max(axis=0) - mesh_verts.min(axis=0))
        mesh_verts = mesh_verts / max_dim

        self.mesh.vertices = o3d.utility.Vector3dVector(mesh_verts)
        self.mesh.compute_vertex_normals()

        print('Downsampling...')

        try:
            pcd = self.mesh.sample_points_uniformly(number_of_points=self.num_pts)
        except AttributeError:
            pcd = o3d.geometry.PointCloud(self.mesh.vertices)
            if len(pcd.points) > self.num_pts:
                pcd = pcd.random_down_sample(self.num_pts/len(pcd.points))

        if not pcd.has_normals():
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
            )
        pcd.normalize_normals()

        self.points  = np.asarray(pcd.points, dtype=np.float64)
        self.normals = np.asarray(pcd.normals)

        print('Mesh Loaded.')

    def load_pts(self, mesh_path=None, points=None):
        if points is not None:
            self.points = points
        else:
            if self.dim == 3:
                self.load_mesh(mesh_path)
            elif self.dim == 2:
                self.points = np.random.uniform(-1, 1, size=(self.num_pts, 2))
            else:
                raise NotImplementedError
            
        self.extent = np.max(np.abs(self.points))
        
        if self.dim == 2:
            self.x_f = np.array([0.4, 0.4])
        else:
            self.x_f = np.array([1.0, 1.0, 1.0])
        
        self.X = jnp.linspace(self.x_0, self.x_f, num=self.T)
        
        self.P_XI = vmap(self.info_dist, in_axes=(0,))(self.points)
        self.P_XI = self.P_XI / jnp.sum(self.P_XI) 

        print('Loaded', len(self.points[0]), 'dimensional points.')

    def update_pts(self, points=None):
        if points is None:
            return None
        
        self.points = np.array(points)

    def update_visitation(self, location):
        if self.kme_wrap is None:
            self.kme_wrap = KME(self.points, h=self.bandwidth)

        self.kme_wrap.build_kme(location)

    ## REAL TIME EMMD ______________________________________________________________________________________________________________

    def RBF_kernel(self, x, xp, h=0.01):
        return jnp.exp(
            -jnp.sum((x-xp)**2)/h
        )

    def create_rbf_matrix(self, kernel_func, args=0):
        return vmap(vmap(kernel_func, in_axes=(0, None, None)), in_axes=(None, 0, None))
    
    def log_RBF_kernel(self, x, xp, h=0.01):
        return -jnp.sum((x-xp)**2)/h
    
    def create_kernel_matrix(self, kernel_func, args=0):
        return lambda X1, X2, h: vmap(lambda x1: vmap(lambda x2: kernel_func(x1, x2, h))(X2))(X1)
    
    def solve_long(self, X=None):
        if X is None:
            X = self.X
            trajectory = np.empty((0, self.dim))

        if self.tic % self.toc == 0:

            P_XI = vmap(lambda x : 1, in_axes=(0,))(self.points)
            P_XI = P_XI / jnp.sum(P_XI)

            for _ in range(self.toc):
                X = np.concatenate([X, X[-1, :].reshape(1, -1)])

            args = {'h' : self.h, 'points' : self.points, 'P_XI' : P_XI, 'horizon' : len(X), 'been_to': self.full_hist, 'last_pt': jnp.array(self.trajectory[-1]), 'max_dx': self.max_dx, 'T': self.T, 'tic': self.tic} # +0.05*self.normals
            params = {'X': X}
            
        
            if not hasattr(self, 'solver'):
                KernelMatrix = self.create_kernel_matrix(self.log_RBF_kernel)

                def emmd_loss(params, args):

                    mask = jnp.where(jnp.arange(args['been_to'].shape[0]) < args['tic'], 1., 0.)

                    all_traj = jnp.vstack([args['been_to'], params['X']])

                    K_SS = KernelMatrix(all_traj, all_traj, args['h']) # First term in loss
                    K_CS = KernelMatrix(all_traj, args['points'], args['h']) # Second term in loss

                    full_mask = jnp.concatenate([mask, jnp.ones(params['X'].shape[0])])

                    log_mask = jnp.log(full_mask + 1e-10)

                    mask_K_SS = K_SS + log_mask[None, :] + log_mask[:, None]
                    mask_K_CS = K_CS + log_mask[:, None]

                    loss = (
                        jax.nn.logsumexp(mask_K_SS) #- 2 * jnp.log(args['T'])
                        - 2 * jax.nn.logsumexp(mask_K_CS + jnp.log(args['P_XI'][None, :])) #- jnp.log(args['T'])
                        + 3 * jnp.mean(jnp.square(params['X'][1:] - params['X'][:-1]))
                    )

                    return loss

                eq_constr = lambda params, args: jnp.array(params['X'][0] - args['last_pt'])

                ineq_constr = lambda params, args: jnp.sum(jnp.square(params['X'][1:] - params['X'][:-1]), axis=1) - args['max_dx']**2

                self.solver = AugmentedLagrangeSolver(emmd_loss, eq_constr, ineq_constr)

            start = time.time()
            if self.tic == 0:
                soln = self.solver.solve(params=params, args=args, max_iter=1000) # should be solver.solve(max_iter=1000,eps=1e-8) 
            else:
                soln = self.solver.solve(params=params, args=args, max_iter=40)

            trajectory = jax.block_until_ready(soln['X'])
            self.times.append(time.time() - start)

        trajectory = trajectory[1:]

        self.trajectory = np.append(self.trajectory, trajectory[0].reshape(1, -1), axis=0)
        self.full_hist = self.full_hist.at[self.tic].set(self.trajectory[-1])

        self.tic += 1

        return trajectory
    
    def solve_forget(self, X=None, remember=10):
        if X is None:
            X = self.X
            trajectory = np.empty((0, self.dim))

        if self.tic % self.toc == 0:

            P_XI = vmap(lambda x : 1, in_axes=(0,))(self.points)
            P_XI = P_XI / jnp.sum(P_XI)

            for _ in range(self.toc):
                X = np.concatenate([X, X[-1, :].reshape(1, -1)])

            args = {'h' : self.h, 'points' : self.points, 'P_XI' : P_XI, 'horizon' : len(X), 'been_to': self.full_hist, 'last_pt': jnp.array(self.trajectory[-1]), 'max_dx': self.max_dx, 'tic': self.tic} # +0.05*self.normals
            params = {'X': X}
            
        
            if not hasattr(self, 'solver'):
                KernelMatrix = self.create_kernel_matrix(self.log_RBF_kernel)

                def emmd_loss(params, args):
                    mask = jnp.where(jnp.arange(args['been_to'].shape[0]) < jnp.minimum(args['tic'], args['been_to'].shape[0]), 1., 0.)
                    
                    all_traj = jnp.vstack([args['been_to'], params['X']])
                    K_SS = KernelMatrix(all_traj, all_traj, args['h'])
                    K_CS = KernelMatrix(all_traj, args['points'], args['h'])

                    full_mask = jnp.concatenate([mask, jnp.ones(params['X'].shape[0])])
                    log_mask = jnp.log(full_mask + 1e-10)

                    mask_K_SS = K_SS + log_mask[None, :] + log_mask[:, None]
                    mask_K_CS = K_CS + log_mask[:, None]

                    loss = (
                        jax.nn.logsumexp(mask_K_SS)
                        - 2 * jax.nn.logsumexp(mask_K_CS + jnp.log(args['P_XI'][None, :]))
                        + 3 * jnp.mean(jnp.square(params['X'][1:] - params['X'][:-1]))
                    )
                    return loss

                eq_constr = lambda params, args: jnp.array(params['X'][0] - args['last_pt'])

                ineq_constr = lambda params, args: jnp.sum(jnp.square(params['X'][1:] - params['X'][:-1]), axis=1) - args['max_dx']**2

                self.solver = AugmentedLagrangeSolver(emmd_loss, eq_constr, ineq_constr)

            start = time.time()
            if self.tic == 0:
                soln = self.solver.solve(params=params, args=args, max_iter=1000)
            else:
                soln = self.solver.solve(params=params, args=args, max_iter=40)

            trajectory = jax.block_until_ready(soln['X'])
            self.times.append(time.time() - start)

        trajectory = trajectory[1:]

        self.trajectory = np.append(self.trajectory, trajectory[0].reshape(1, -1), axis=0)
        self.full_hist = self.full_hist.at[self.tic % remember].set(jnp.array(trajectory[0].flatten()))

        if len(self.trajectory) > remember:
            self.trajectory = self.trajectory[-remember:]

        self.tic += 1

        return trajectory
    
    def solve_sample(self, X=None, sample=10):
        if X is None:
            X = self.X
            trajectory = np.empty((0, self.dim))

        if self.tic % self.toc == 0:

            P_XI = vmap(lambda x : 1, in_axes=(0,))(self.points)
            P_XI = P_XI / jnp.sum(P_XI)

            for _ in range(self.toc):
                X = np.concatenate([X, X[-1, :].reshape(1, -1)])

            if self.tic < sample:
                pass 
            else:
                sample_idx = np.random.choice(len(self.trajectory), sample, replace=False)
                self.full_hist = jnp.array(self.trajectory[sample_idx])

            args = {'h' : self.h, 'points' : self.points, 'P_XI' : P_XI, 'horizon' : len(X), 'been_to': self.full_hist, 'last_pt': jnp.array(self.trajectory[-1]), 'max_dx': self.max_dx, 'tic': self.tic} # +0.05*self.normals
            params = {'X': X}
        
            if not hasattr(self, 'solver'):
                KernelMatrix = self.create_kernel_matrix(self.log_RBF_kernel)

                def emmd_loss(params, args):
                    mask = jnp.where(jnp.arange(args['been_to'].shape[0]) < jnp.minimum(args['tic'], args['been_to'].shape[0]), 1., 0.)
                    
                    all_traj = jnp.vstack([args['been_to'], params['X']])
                    K_SS = KernelMatrix(all_traj, all_traj, args['h'])
                    K_CS = KernelMatrix(all_traj, args['points'], args['h'])

                    full_mask = jnp.concatenate([mask, jnp.ones(params['X'].shape[0])])
                    log_mask = jnp.log(full_mask + 1e-10)

                    mask_K_SS = K_SS + log_mask[None, :] + log_mask[:, None]
                    mask_K_CS = K_CS + log_mask[:, None]

                    return (
                        jax.nn.logsumexp(mask_K_SS)
                        - 2 * jax.nn.logsumexp(mask_K_CS + jnp.log(args['P_XI'][None, :]))
                        + 3 * jnp.mean(jnp.square(params['X'][1:] - params['X'][:-1]))
                    )

                eq_constr = lambda params, args: jnp.array(params['X'][0] - args['last_pt'])

                ineq_constr = lambda params, args: jnp.sum(jnp.square(params['X'][1:] - params['X'][:-1]), axis=1) - args['max_dx']**2

                self.solver = AugmentedLagrangeSolver(emmd_loss, eq_constr, ineq_constr)

            start = time.time()
            if self.tic == 0:
                soln = self.solver.solve(params=params, args=args, max_iter=1000) # should be solver.solve(max_iter=1000,eps=1e-8) 
            else:
                soln = self.solver.solve(params=params, args=args, max_iter=40)

            trajectory = jax.block_until_ready(soln['X'])
            self.times.append(time.time() - start)

        trajectory = trajectory[1:]

        self.trajectory = np.append(self.trajectory, trajectory[0].reshape(1, -1), axis=0)

        if self.tic < sample:
            self.full_hist = self.full_hist.at[self.tic].set(jnp.array(trajectory[0].flatten()))

        self.tic += 1

        return trajectory
    
    def solve_kme(self, X=None):
        if X is None:
            X = self.X
            trajectory = np.empty((0, self.dim))

        if self.tic % self.toc == 0:

            P_XI = vmap(self.info_dist, in_axes=(0,))(self.points)
            P_XI = P_XI / jnp.sum(P_XI)

            for _ in range(self.toc):
                X = np.concatenate([X, X[-1, :].reshape(1, -1)])

            args = {'h' : self.h, 'points' : self.points, 'P_XI' : P_XI, 'horizon' : len(X), 'kme': self.kme_wrap.kme, 'n_kme': self.kme_wrap.n_kme, 'last_pt': jnp.array(self.trajectory[-1]), 'max_dx': self.max_dx} # +0.05*self.normals
            params = {'X': jnp.array(X)}
            
            if not hasattr(self, 'solver'):
                
                def emmd_loss(params, args):
                    KernelMatrix = self.create_kernel_matrix(self.log_RBF_kernel)

                    w_kme = args['n_kme'] / (args['n_kme'] + args['horizon'])
                    w_X = args['horizon'] / (args['n_kme'] + args['horizon'])

                    return (
                        jnp.exp(jax.nn.logsumexp(KernelMatrix(params['X'], params['X'], args['h'])) + 2 * jnp.log(w_X) - 2 * jnp.log(args['horizon'])) # Self-similarity
                        + jnp.exp(jax.nn.logsumexp(KernelMatrix(params['X'], args['points'], args['h']) + (jnp.log(args['kme'] + 1e-12))[None, :]) + jnp.log(2 * w_kme * w_X) - jnp.log(args['horizon'])) # Traj vs KME
                        - jnp.exp(jax.nn.logsumexp(KernelMatrix(params['X'], args['points'], args['h']) + jnp.log(args['P_XI'][None, :])) + jnp.log(2 * w_X) - jnp.log(args['horizon'])) # Traj vs Utility
                        + 2 * jnp.mean(jnp.sum(jnp.square(params['X'][1:] - params['X'][:-1]), axis=-1))

                    )  / w_X 
                
                eq_constr = lambda params, args: jnp.array(params['X'][0] - args['last_pt'])

                if self.dim == 2:
                    ineq_constr = lambda params, args: jnp.hstack([
                        (jnp.sum(jnp.square(params['X'][1:] - params['X'][:-1]), axis=1) - args['max_dx']**2),
                        params['X'][:, 0] - 1,
                        params['X'][:, 1] - 1,
                        -1 - params['X'][:, 0],
                        -1 - params['X'][:, 1]
                    ])
                else:
                    ineq_constr = lambda params, args: jnp.sum(jnp.square(params['X'][1:] - params['X'][:-1]), axis=1) - args['max_dx']**2
                
                self.solver = AugmentedLagrangeSolver(emmd_loss, eq_constr, ineq_constr)

            start = time.time()
            if self.tic == 0:
                soln = self.solver.solve(params=params, args=args, max_iter=1000)
            else:
                soln = self.solver.solve(params=params, args=args, max_iter=40)

            trajectory = jax.block_until_ready(soln['X'])
            self.times.append(time.time() - start)

        trajectory = trajectory[1:]

        self.trajectory = np.append(self.trajectory, trajectory[0].reshape(1, -1), axis=0)

        self.tic += 1

        return trajectory
    
    # _____________________________________________________________________________________________________________________________

    def run_explore(self, thresh=25):
        self.times = []
        if self.hist is None:
            self.hist = self.T

        print('Exploring with method:', self.method)

        if self.method == 'sample' or self.method == 'forget':
            length = min(thresh, self.hist)
            self.full_hist = jnp.zeros((length, self.dim))
        elif self.method == 'long':
            self.full_hist = jnp.zeros((self.hist, self.dim))

        X = self.initialize()
        
        for _ in range(self.T):
            self.update_pts()
            
            X, pos = self.step(X, thresh=thresh)

    def initialize(self):
        x0 = self.points[np.argmin(np.linalg.norm(self.points, axis=1))]
        xf = self.points[np.argmax(np.linalg.norm(self.points, axis=1))]
        X = np.linspace(x0, xf, self.horizon)
        self.trajectory = X[0].reshape((1, -1))

        if self.kme_wrap is None:
            self.kme_wrap = KME(self.points, h=self.bandwidth)

        return X

    def step(self, X, thresh):
        # thresh = 38

        if self.method == 'long':
            X = self.solve_long(X)
        elif self.method == 'kme':
            X = self.solve_kme(X)
        elif self.method == 'sample':
            X = self.solve_sample(X, sample=thresh)
        elif self.method == 'forget':
            X = self.solve_forget(X, remember=thresh)

        self.update_visitation(X[0].reshape(1, -1))

        self.trajectories.append(X)

        if self.tic < self.T+1:
            sys.stdout.write('\033[1A')
            sys.stdout.write('\033[K')
        else:
            print('Tick:', self.tic)

        return X, X[0].reshape(1, -1)

    def plot_2d(self):
        x = np.linspace(-self.extent, self.extent, 400)
        y = np.linspace(-self.extent, self.extent, 400)
        X, Y = np.meshgrid(x, y)
        grid_points = np.column_stack((X.ravel(), Y.ravel()))
        
        P_XI_grid = vmap(self.info_dist)(grid_points)
        P_XI_grid = P_XI_grid.reshape(X.shape)
        
        plt.figure(figsize=(10, 8))
        
        mesh = plt.pcolormesh(X, Y, P_XI_grid, shading='auto', cmap='gray', vmin=0, vmax=2)
        
        plt.contour(X, Y, P_XI_grid, levels=6, colors='grey', linewidths=0.8, linestyles='-')
        
        plt.colorbar(mesh, label='Utility')
        
        plt.plot(self.trajectory[:, 0], self.trajectory[:, 1], 'r-', linewidth=2, label='Trajectory')
        plt.scatter(self.trajectory[-1, 0], self.trajectory[-1, 1], color='r', marker='^', s=100, label='End')
        
        plt.xlabel('x')
        plt.ylabel('y')
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.tight_layout()
        plt.show()

    def plot_3d(self):
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        if hasattr(self, 'mesh') and self.mesh:
            mesh_verts = np.asarray(self.mesh.vertices)
            ax.plot_trisurf(
                mesh_verts[:, 0], mesh_verts[:, 1], mesh_verts[:, 2],
                triangles=np.asarray(self.mesh.triangles),
                color='gray', alpha=0.3, label='True Mesh'
            )
        
        ax.plot(self.trajectory[:, 0], self.trajectory[:, 1], self.trajectory[:, 2], 'b-o', alpha=0.7, linewidth=2, markersize=4, label='Trajectory')
        
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_zlim(-1.0, 1.0)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        ax.legend(loc='upper left', fontsize=8)
        plt.tight_layout()
        plt.show()

    def plot_system(self):
        if self.dim == 2:
            self.plot_2d()
        else:
            self.plot_3d()

    def plot_animation(self, filename=None):
        traj_list = self.trajectories

        fig = plt.figure(figsize=(10, 8))
        if self.dim == 2:
            ax = fig.add_subplot(111)
        else:
            ax = fig.add_subplot(111, projection='3d')
            ax.view_init(elev=59, azim=129, roll=-138)

        if self.dim == 2:
            x = np.linspace(-self.extent, self.extent, 400)
            y = np.linspace(-self.extent, self.extent, 400)
            X, Y = np.meshgrid(x, y)
            grid_points = np.column_stack((X.ravel(), Y.ravel()))
            
            P_XI_grid = np.array([self.info_dist(p) for p in jnp.array(grid_points)])
            P_XI_grid = P_XI_grid.reshape(X.shape)

            ax.pcolormesh(X, Y, P_XI_grid, shading='auto', cmap='gray', alpha=0.7)
            ax.contour(X, Y, P_XI_grid, levels=6, colors='k', linewidths=0.5, alpha=0.5)
            ax.set_xlim(-self.extent, self.extent)
            ax.set_ylim(-self.extent, self.extent)
            ax.set_aspect('equal')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.grid(True, alpha=0.3)

        else:
            if hasattr(self, 'mesh') and self.mesh:
                mesh_verts = np.asarray(self.mesh.vertices)
                ax.plot_trisurf(
                    mesh_verts[:, 0], mesh_verts[:, 1], mesh_verts[:, 2],
                    triangles=np.asarray(self.mesh.triangles),
                    color='gray', alpha=0.3
                )
            else:
                points_np = self.points
                ax.scatter(
                    points_np[:, 0],
                    points_np[:, 1],
                    points_np[:, 2],
                    c='gray', alpha=0.3, s=1
                )

            ax.set_xlim(-0.6, 0.6)
            ax.set_ylim(-0.6, 0.6)
            ax.set_zlim(-0.6, 0.6)
            ax.set_box_aspect([1, 1, 1])
            ax.axis('off')

        if self.dim == 2:
            line, = ax.plot([], [], 'b-', linewidth=2, alpha=0.7)
            marker, = ax.plot([], [], 'ro', markersize=8)
        else:
            line, = ax.plot([], [], [], 'b-', linewidth=2, alpha=0.7)
            marker, = ax.plot([], [], [], 'ro', markersize=8)

        if self.dim == 2:
            iteration_text = ax.text(
                0.02, 0.98, '',
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )
        else:
            iteration_text = ax.text(
                0.02, 0.98, 0, '',
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )

        def update(frame):
            traj = traj_list[frame]

            iteration_text.set_text(f'Iteration: {frame+1}/{len(traj_list)}')

            if self.dim == 2:
                if traj.shape[0] > 1:
                    line.set_data(traj[:, 0], traj[:, 1])
                else:
                    line.set_data([], [])

                marker.set_data([traj[0, 0]], [traj[0, 1]])
            else:
                if traj.shape[0] > 1:
                    line.set_data(traj[:, 0], traj[:, 1])
                    line.set_3d_properties(traj[:, 2])
                else:
                    line.set_data([], [])
                    line.set_3d_properties([])

                marker.set_data([traj[0, 0]], [traj[0, 1]])
                marker.set_3d_properties([traj[0, 2]])

            return line, marker, iteration_text

        anim = animation.FuncAnimation(
            fig, update, frames=len(traj_list),
            interval=100, blit=True
        )

        if filename:
            anim.save(filename, writer='ffmpeg', fps=10, dpi=400)
        else:
            plt.tight_layout()
            plt.show()

        return anim
    
    def save_run(self, folder='pickle_files', name=None):
        args = {
            'trajectories': self.trajectories,
            'times': self.times,
            'hor': self.horizon,
            'T': self.T,
            'M': self.num_pts
        }

        if name is None:
            with open(f'{folder}/rt_{self.method}_hor_{self.horizon}_T_{self.T}.pkl', 'wb') as f:
                pickle.dump(args, f)
        else:
            with open(f'{folder}/{name}', 'wb') as f:
                pickle.dump(args, f)

    def plot_loss(self):

        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(15, 6))

        init_y = np.array(self.losses[0]['loss'])
        init_x = np.arange(len(init_y))

        ax1.plot(init_x, init_y)
        ax1.set_ylabel('Initial Loss')
        
        for i in range(1, self.T-1):
            y = np.array(self.losses[i]['loss'])
            x = np.arange(len(y))

            ax2.plot(x, y, label=i)
        ax2.set_ylabel('Losses')
        ax2.legend()

        init_eq = np.array(self.losses[0]['eq_error'])
        init_ineq = np.array(self.losses[0]['ineq_error'])

        x = np.arange(len(init_eq))

        ax3.plot(x, init_eq, label='eq')
        ax3.plot(x, init_ineq, label='ineq')

        ax3.set_ylabel('Constraint Errors')
        ax3.legend()

        for i in range(1, self.T-1):
            y = np.array(self.losses[i]['grad_norm'])
            x = np.arange(len(y))

            ax4.plot(x, y, label=i)
        ax4.set_ylabel('Grad Norms')
        ax4.legend()
        
        plt.show()

    def plot_time(self):
        plt.figure()
        x_vals = np.arange(len(self.times))
        plt.plot(x_vals, self.times)
        plt.xlabel('Iteration')
        plt.ylabel('Time (s)')
        plt.show()


if __name__ == '__main__':
    # ## 2D =======================================================================================
    # # Define utility distribution
    # centers = jnp.array([
    #     [0.3, 0.3],
    #     [0.0, -0.3],
    #     [0.0, 0.0],
    #     [-0.3, 0.3],
    #     [0.15, 0.15],
    #     [-0.15, 0.15],
    #     [0, -0.15]
    # ])

    # bw = 0.02

    # # Define args
    # args = {
    #     'dim': 2,
    #     'num_points': 1000,
    #     'T': 50,
    #     'h': 0.01,
    #     'horizon': 50,
    #     'max_dx': 0.05,
    #     'info_dist': lambda x: jnp.sum(jnp.exp(-jnp.sum((x - centers)**2, axis=1) / bw))
    # }

    # emmd = RT_EMMD(args)

    # emmd.load_pts()

    ## 3D =======================================================================================
    mesh_path='../obj_files/bunny_mesh.obj'

    args = {'mesh_path': mesh_path, 
            'dim': 3, 
            'h': 0.005, # 0.005 is good
            'T': 200,
            'horizon': 50, 
            'max_dx': 0.015,
            'method': 'kme', # Options: kme, long, forget, sample
        }

    emmd = RT_EMMD(args)

    emmd.load_pts(mesh_path=mesh_path)

    emmd.run_explore()

    emmd.plot_animation(filename='presentation.mp4')