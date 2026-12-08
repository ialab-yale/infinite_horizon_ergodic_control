import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
import jax
import jax.numpy as jnp

class KME:
    def __init__(self, grid, P_XI=None,h=0.1, kernel='rbf'):
        if P_XI is None:
            self.P_XI = np.zeros((len(grid),))
        else:
            self.P_XI = P_XI

        self.points = grid
        self.res = np.sqrt(len(grid)).astype(int)

        self.bandwidth = h
        
        self.kme_samples = jnp.empty((0, len(grid[0])), dtype=jnp.float32)
        self.kme = np.zeros((len(grid),))
        self.n_kme = 0

        if kernel == 'rbf':
            self.kernel = self.rbf_kernel
        elif kernel == 'laplace':
            self.kernel = self.laplace_kernel
        elif kernel == 'rq':
            self.kernel = self.rational_quadratic_kernel

    ## Kernel Mean Embedding _____________________________________________________________________________________________

    def rbf_kernel(self, X, Y, bandwidth):
        X = X[:, None] if X.ndim == 1 else X
        Y = Y[:, None] if Y.ndim == 1 else Y
        dists = jnp.sum((X[:, None, :] - Y[None, :, :])**2, axis=2)
        return jnp.exp(-dists / (2 * bandwidth**2))
    
    def laplace_kernel(self, X, Y, bandwidth):
        X = X[:, None] if X.ndim == 1 else X
        Y = Y[:, None] if Y.ndim == 1 else Y
        dists = jnp.sqrt(jnp.sum((X[:, None, :] - Y[None, :, :])**2, axis=2) + 1e-8)
        return jnp.exp(-dists / bandwidth)
    
    def rational_quadratic_kernel(self, X, Y, bandwidth, alpha=1.0):
        X = X[:, None] if X.ndim == 1 else X
        Y = Y[:, None] if Y.ndim == 1 else Y
        dists = jnp.sum((X[:, None, :] - Y[None, :, :])**2, axis=2)
        return (1 + dists / (2 * alpha * bandwidth**2))**(-alpha)

    def compute_kme(self, samples, grid, bandwidth):
        kernel_matrix = self.kernel(grid, samples, bandwidth)
        kme = jnp.mean(kernel_matrix, axis=1)
        return kme

    def invert_kme(self, kme_target, grid, bandwidth, n_samples=100):
        selected = []
        kme_acc = jnp.zeros_like(kme_target)
        kernel_grid = self.kernel(grid, grid, bandwidth)

        for _ in range(n_samples):
            gains = kernel_grid @ (kme_target - kme_acc)
            best_idx = jnp.argmax(gains)
            selected.append(grid[best_idx])
            kme_acc += self.kernel(grid, grid[best_idx:best_idx+1], bandwidth).flatten() / n_samples

        return np.array(selected)

    def update_kme(self, kme_1, n_1, kme_2, n_2):
        return (kme_1 * n_1 + kme_2 * n_2) / (n_1 + n_2)
    
    def build_kme(self, points, setting=None):
        self.kme_samples = jnp.vstack((self.kme_samples, points))

        if self.kme is None or setting == 'fresh':
            self.kme = self.compute_kme(points, self.points, self.bandwidth)
            self.n_kme = len(points)
        else:
            new_kme = self.compute_kme(points, self.points, self.bandwidth)
            n_new_kme = len(points)

            self.kme = self.update_kme(self.kme, self.n_kme, new_kme, n_new_kme)
            self.n_kme += n_new_kme

        return self.kme, self.n_kme

    def load_pts_kme(self, new_pts):
        if self.kme is None:
            kme = np.zeros((len(self.points),))
        else:
            kme = self.kme

        old_old = self.kernel(self.points, self.points, self.bandwidth)
        old_new = self.kernel(new_pts, self.points, self.bandwidth)

        alpha = jnp.linalg.lstsq(old_old, kme, rcond=None)[0]

        self.kme = old_new @ alpha
        self.points = new_pts

    def diffs_samples(self, num_pts=50):
        kme = self.kme / jnp.sum(self.kme)

        discrepancy_values = (self.P_XI - kme)**2

        if jnp.sum(discrepancy_values) == 0:
            print("MMD = 0")
            random_indices = np.random.choice(len(self.points), num_pts, replace=False)
            return self.points[random_indices]

        discrepancy_pdf = discrepancy_values / jnp.sum(discrepancy_values)

        expressive_samples = self.invert_kme(discrepancy_pdf, self.points, 0.01, n_samples=num_pts)

        return expressive_samples

    ## Plotters __________________________________________________________________________________________________________

    def plot_full(self, levels=20):
        kme = self.kme / jnp.sum(self.kme)

        X_mesh = self.points[:, 0].reshape(self.res, self.res)
        Y_mesh = self.points[:, 1].reshape(self.res, self.res)

        P_XI_2D = self.P_XI.reshape(self.res, self.res)
        kme_2D = kme.reshape(self.res, self.res)

        self.discr = (self.P_XI - kme)**2
        discr_2D = self.discr.reshape(self.res, self.res)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        cf1 = ax1.contourf(X_mesh, Y_mesh, P_XI_2D, levels=levels, cmap='Greens', alpha=0.7)
        fig.colorbar(cf1, ax=ax1, label='P_XI Density')

        ax1.contour(X_mesh, Y_mesh, kme_2D, levels=levels, colors='red', linestyles='dashed', linewidths=1.5)
        ax1.plot(np.array(self.kme_samples[:, 0]), np.array(self.kme_samples[:, 1]), linewidth=1.5, color='blue', linestyle='-')
        # ax1.legend()
        ax1.set_title("KME (and samples) vs. Utility")
        ax1.axis('equal')

        cf2 = ax2.contourf(X_mesh, Y_mesh, discr_2D, levels=levels, cmap='Greens', alpha=0.7)
        fig.colorbar(cf2, ax=ax2, label='Discrepancy')

        # ax2.legend()
        ax2.set_title("|Utility - KME|^2")
        ax2.axis('equal')

        plt.tight_layout()
        plt.show()

    def plot_contours(self, levels=20):
        kme = self.kme / jnp.sum(self.kme)

        X_mesh = self.points[:, 0].reshape(self.res, self.res)
        Y_mesh = self.points[:, 1].reshape(self.res, self.res)

        P_XI_2D = self.P_XI.reshape(self.res, self.res)
        kme_2D = kme.reshape(self.res, self.res)
        discr = (self.P_XI - kme)
        discr_2D = discr.reshape(self.res, self.res)

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 6))

        cf1 = ax1.contourf(X_mesh, Y_mesh, P_XI_2D, levels=levels, cmap='Greens', alpha=0.7)
        fig.colorbar(cf1, ax=ax1, label='Utility Density')
        ax1.set_title("Utility Density")
        ax1.axis('equal')

        cf2 = ax2.contourf(X_mesh, Y_mesh, kme_2D, levels=levels, cmap='Greens', alpha=0.7)
        fig.colorbar(cf2, ax=ax2, label='KME Density')
        ax2.set_title("KME Density")
        ax2.axis('equal')

        cf3 = ax3.contourf(X_mesh, Y_mesh, discr_2D, levels=levels, cmap='Greens', alpha=0.7)
        fig.colorbar(cf3, ax=ax3, label='Utility - KME')
        ax3.set_title("Utility - KME")
        ax3.axis('equal')

        plt.tight_layout()
        plt.show()

    def plot_diffs(self):
        kme = self.kme / jnp.sum(self.kme)

        X_mesh = self.points[:, 0].reshape(self.res, self.res)
        Y_mesh = self.points[:, 1].reshape(self.res, self.res)

        discr = (self.P_XI - kme)**2
        discr_2D = discr.reshape(self.res, self.res)

        diff_samples = self.diffs_samples()

        fig, ax = plt.subplots(figsize=(6, 6))
        cf = ax.contourf(X_mesh, Y_mesh, discr_2D, levels=20, cmap='Greens', alpha=0.7)
        fig.colorbar(cf, ax=ax, label='|Utility - KME|^2')

        ax.scatter(diff_samples[:, 0], diff_samples[:, 1], s=10, color='blue')
        ax.set_title("|Utility - KME|^2")
        ax.axis('equal')

        plt.tight_layout()
        plt.show()

    def plot_long(self, goals, levels=20):
        kme = self.kme / jnp.sum(self.kme)

        X_mesh = self.points[:, 0].reshape(self.res, self.res)
        Y_mesh = self.points[:, 1].reshape(self.res, self.res)

        P_XI_2D = self.P_XI.reshape(self.res, self.res)
        kme_2D = kme.reshape(self.res, self.res)

        self.discr = (self.P_XI - kme)**2
        discr_2D = self.discr.reshape(self.res, self.res)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        cf1 = ax1.contourf(X_mesh, Y_mesh, P_XI_2D, levels=levels, cmap='Greens', alpha=0.7)
        fig.colorbar(cf1, ax=ax1, label='P_XI Density')

        ax1.contour(X_mesh, Y_mesh, kme_2D, levels=levels, colors='red', linestyles='dashed', linewidths=1.5)
        ax1.plot(np.array(self.kme_samples[:, 0]), np.array(self.kme_samples[:, 1]), linewidth=1.5, color='blue', linestyle='-')
        ax1.scatter(goals[:, 0], goals[:, 1], s=100, color='orange', marker='^')
        # ax1.legend()
        ax1.set_title("KME (and samples) vs. Utility")
        ax1.axis('equal')

        cf2 = ax2.contourf(X_mesh, Y_mesh, discr_2D, levels=levels, cmap='Greens', alpha=0.7)
        fig.colorbar(cf2, ax=ax2, label='Discrepancy')
        ax2.scatter(goals[:, 0], goals[:, 1], s=100, color='orange', marker='^')
        # ax2.legend()
        ax2.set_title("|Utility - KME|^2")
        ax2.axis('equal')

        plt.tight_layout()
        plt.show()

if __name__ == '__main__':

    bounds = [[0, 1], [0, 1]]
    resolution = 50

    x_coords = np.linspace(bounds[0][0], bounds[0][1], resolution)
    y_coords = np.linspace(bounds[1][0], bounds[1][1], resolution)
    X_mesh, Y_mesh = np.meshgrid(x_coords, y_coords)

    grid = np.vstack([X_mesh.ravel(), Y_mesh.ravel()]).T


    mean_P_XI = np.array([0.5, 0.5])
    cov_P_XI = np.array([[0.02, 0.01],
                         [0.01, 0.02]])
    
    rv = multivariate_normal(mean_P_XI, cov_P_XI)
    
    P_XI_values = rv.pdf(grid)
    P_XI_values = P_XI_values / np.sum(P_XI_values)

    kme = KME(grid, P_XI_values, h=0.05)

    # Example pts
    num_samples = 100
    samples = np.random.rand(num_samples, 2) * 0.4 + 0.3

    kme.build_kme(samples)

    kme.plot_full()
    kme.plot_contours()
    kme.plot_diffs()
