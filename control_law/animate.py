import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pickle
import os

plt.rcParams.update({'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'font.size': 14, 'font.family': 'Nimbus Roman'})

def mixture_pdf(x, means, covs, weights):
    density = np.zeros(x.shape[:-1])

    for mean, cov, weight in zip(means, covs, weights):
        d = x - mean
        inv_cov = np.linalg.inv(cov)
        norm = 1.0 / (2.0 * np.pi * np.sqrt(np.linalg.det(cov)))
        density += weight * norm * np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, inv_cov, d))

    return density

def get_faster(T, num_frames, start_steps):
    lo, hi = 1.0 + 1e-9, 2.0

    for _ in range(200):
        g = (lo + hi) / 2
        total = start_steps * (g ** num_frames - 1) / (g - 1)
        if total < T:
            lo = g
        else:
            hi = g

    k = np.arange(1, num_frames + 1)
    frame_idxs = np.round(start_steps * (g ** k - 1) / (g - 1)).astype(int)
    frame_idxs[-1] = T

    return frame_idxs

def video_writer(fps):
    return animation.FFMpegWriter(fps=fps, extra_args=['-crf', '10', '-preset', 'slow', '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv'])

if __name__ == '__main__':
    folder = 'videos/'
    if not os.path.exists(folder):
        os.makedirs(folder)

    with open('outputs/control_law.pkl', 'rb') as f:
        results = pickle.load(f)

    traj = results['traj']
    T = len(traj) - 1

    xx, yy = np.meshgrid(np.linspace(-6, 6, 220), np.linspace(-6, 6, 220))
    density = mixture_pdf(np.stack([xx, yy], axis=-1), results['means'], results['covs'], results['weights'])

    frame_idxs = get_faster(T, 7*30, 2)

    print('Rendering video...')
    plt.figure(figsize=(8, 8))

    levels = np.linspace(0.02 * density.max(), density.max(), 6)
    plt.contourf(xx, yy, density, levels=levels, cmap='cividis')

    plt.xlim(-6, 6)
    plt.ylim(-6, 6)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.axis('off')
    plt.tight_layout()

    line, = plt.plot([], [], '-', color='red', linewidth=2, alpha=0.35, label='traj', zorder=2)
    plt.plot(traj[0, 0], traj[0, 1], 'o', color='c', markersize=16, label='start', zorder=3)
    marker, = plt.plot([], [], 'o', color='m', markersize=16, label='end', zorder=4)

    def update(frame):
        idx = frame_idxs[frame]
        line.set_data(traj[:idx, 0], traj[:idx, 1])
        marker.set_data([traj[idx - 1, 0]], [traj[idx - 1, 1]])
        return line, marker

    anim = animation.FuncAnimation(plt.gcf(), update, frames=len(frame_idxs), interval=1000/30, blit=True)
    anim.save(f'{folder}control_law.mp4', writer=video_writer(30), dpi=300)
    plt.close()
