import os
import sys
import pickle
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import cmocean

matplotlib.use('Agg')

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.insert(0, parent_dir)

from methods.kme_comp import KME

plt.rcParams.update({'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'font.family': 'Nimbus Roman'})

def setup_axes(ax):
    ax.cla()

    ax.set_facecolor('white')
    ax.set_axis_off()
    ax.view_init(70, 77, 162)

    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.6, 0.6)
    ax.set_zlim(-0.6, 0.6)

    ax.set_box_aspect([1, 1, 1])

if __name__ == '__main__':
    hold_frames = 20

    folder = 'videos/'
    if not os.path.exists(folder):
        os.makedirs(folder)

    with open('outputs/two_step.pkl', 'rb') as f:
        results = pickle.load(f)

    traj1 = results['traj1']
    traj2 = results['traj2']

    disp_pts = results['disp_pts']
    xs, ys, zs = disp_pts[:, 0], disp_pts[:, 1], disp_pts[:, 2]

    # Build KME ---
    kme_wrap = KME(disp_pts, h=0.05)
    kme_steps = []

    for pt in traj1:
        kme_wrap.build_kme(pt.reshape(1, -1))
        kme = np.array(kme_wrap.kme)
        kme_steps.append((kme - kme.min()) / (kme.max() - kme.min() + 1e-12))

    kme_final = kme_steps[-1]

    T1 = len(traj1)
    T2 = len(traj2)
    num_frames = T1 + hold_frames + T2

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    sm = plt.cm.ScalarMappable(cmap=cmocean.cm.ice_r, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, cax=fig.add_axes([0.78, 0.35, 0.018, 0.28]))
    cbar.set_ticks([])
    cbar.set_label('Visitation', labelpad=9, fontsize=28)

    def update(frame):
        if frame % 10 == 0:
            print(f'{frame}/{num_frames}')
        setup_axes(ax)

        if frame < T1:
            ax.scatter(xs, ys, zs, c=kme_steps[frame], cmap=cmocean.cm.ice_r, s=10, vmin=0, vmax=1, zorder=2)
            path = traj1[:frame + 1]
            ax.plot(path[:, 0], path[:, 1], path[:, 2], color='red', lw=3, alpha=0.95, zorder=5)
            ax.plot([path[-1, 0]], [path[-1, 1]], [path[-1, 2]], marker='^', color='red', markersize=9, linestyle='none', zorder=6)

        elif frame < T1 + hold_frames:
            fade = 1 - (frame - T1) / hold_frames
            ax.scatter(xs, ys, zs, c=kme_final, cmap=cmocean.cm.ice_r, s=10, vmin=0, vmax=1, zorder=2)
            ax.plot(traj1[:, 0], traj1[:, 1], traj1[:, 2], color='red', lw=3, alpha=0.5 * fade, zorder=4)

        else:
            ax.scatter(xs, ys, zs, c=kme_final, cmap=cmocean.cm.ice_r, s=10, vmin=0, vmax=1, zorder=2)
            ax.plot(traj1[:, 0], traj1[:, 1], traj1[:, 2], color='gray', lw=2, alpha=0.3, zorder=3)

            path = traj2[:frame - T1 - hold_frames + 1]
            ax.plot(path[:, 0], path[:, 1], path[:, 2], color='orange', lw=4, zorder=5)
            ax.plot([path[-1, 0]], [path[-1, 1]], [path[-1, 2]], marker='^', color='orange', markersize=9, linestyle='none', zorder=6)
        
        return []

    anim = animation.FuncAnimation(fig, update, frames=num_frames, interval=1000/15, blit=False)
    writer = animation.FFMpegWriter(fps=15, bitrate=3000, extra_args=['-pix_fmt', 'yuv420p'])

    anim.save(f'{folder}two_step.mp4', writer=writer, dpi=200)

    plt.close()