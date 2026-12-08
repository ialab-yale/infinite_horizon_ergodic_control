import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import cmocean

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.insert(0, parent_dir)

from methods.kme_comp import KME

plt.rcParams.update({'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'font.family': 'Nimbus Roman'})

def video_writer(fps):
    return animation.FFMpegWriter(fps=fps, extra_args=['-crf', '10', '-preset', 'slow', '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv'])

if __name__ == '__main__':
    stride = 5
    color_robot = '#FF6B6B'

    folder = 'videos/'
    if not os.path.exists(folder):
        os.makedirs(folder)

    with open('outputs/long_horizon.pkl', 'rb') as f:
        results = pickle.load(f)

    traj = results['traj']
    plans = results['plans']
    disp_pts = results['disp_pts']
    T = len(plans)
    frame_idxs = np.arange(0, T + 1, stride)

    # Build KME ---
    kme_obj = KME(disp_pts, h=0.04)
    kme_frames = []

    for t in range(T + 1):
        kme_obj.build_kme(traj[t].reshape(1, -1))

        if t % stride == 0:
            kme = np.array(kme_obj.kme)
            kme_frames.append((kme - kme.min()) / (kme.max() - kme.min() + 1e-12))

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
    ax.view_init(elev=15, azim=-20, vertical_axis='y')
    
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(-0.5, 0.5)
    ax.set_box_aspect([1, 1, 1], zoom=1.5)
    ax.axis('off')

    ax.scatter(disp_pts[:, 0], disp_pts[:, 1], disp_pts[:, 2], c='#CCCCCC', s=6, alpha=0.5, zorder=1)
    field = ax.scatter(disp_pts[:, 0], disp_pts[:, 1], disp_pts[:, 2], c=kme_frames[0], cmap=cmocean.cm.ice_r, s=8, alpha=0.85, vmin=0, vmax=1, zorder=2)
    past, = ax.plot([], [], [], '-', color=color_robot, lw=1, alpha=0.6, label='past', zorder=3)
    plan, = ax.plot([], [], [], '--', color='k', lw=1.5, label='plan', zorder=4)
    robot, = ax.plot([], [], [], 'o', color=color_robot, markersize=10, markeredgecolor='k', label='robot', zorder=5)

    sm = plt.cm.ScalarMappable(cmap=cmocean.cm.ice_r, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, cax=fig.add_axes([0.86, 0.35, 0.018, 0.28]))
    cbar.set_ticks([])
    cbar.set_label('Visitation', labelpad=9, fontsize=28)

    def update(frame):
        if frame % 100 == 0:
            print(f'frame={frame}/{len(frame_idxs)}')
        idx = frame_idxs[frame]

        field.set_array(kme_frames[frame])
        past.set_data_3d(traj[:idx + 1, 0], traj[:idx + 1, 1], traj[:idx + 1, 2])
        robot.set_data_3d([traj[idx, 0]], [traj[idx, 1]], [traj[idx, 2]])

        X = plans[max(idx - 1, 0)]
        plan.set_data_3d(X[:, 0], X[:, 1], X[:, 2])
        return field, past, plan, robot

    anim = animation.FuncAnimation(fig, update, frames=len(frame_idxs), interval=1000/30, blit=False)
    anim.save(f'{folder}long_horizon.mp4', writer=video_writer(30), dpi=200)
    plt.close()