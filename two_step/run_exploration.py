import os
import sys
import numpy as np
import open3d as o3d
import trimesh
import pickle

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.insert(0, parent_dir)

from methods.rt_emmd_lib import RT_EMMD
from methods.kme_comp import KME

def load_pts(mesh_path, num_pts):
    try:
        mesh = o3d.io.read_triangle_mesh(mesh_path)

    except Exception as e:
        print(f'Open3D load failed ({e}), trying trimesh')
        tri = trimesh.load(mesh_path)

        if isinstance(tri, trimesh.Scene):
            tri = trimesh.util.concatenate(tuple(tri.geometry.values()))

        mesh = o3d.geometry.TriangleMesh(
            vertices=o3d.utility.Vector3dVector(np.asarray(tri.vertices)),
            triangles=o3d.utility.Vector3iVector(np.asarray(tri.faces)),
        )

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    verts -= verts.mean(axis=0)
    verts /= np.max(verts.max(axis=0) - verts.min(axis=0))
    mesh.vertices = o3d.utility.Vector3dVector(verts)

    pcd = mesh.sample_points_uniformly(number_of_points=num_pts)
    return np.asarray(pcd.points, dtype=np.float64)

def run_traj(ctrl_pts, args, bw, kme=None, n_kme=None):
    emmd = RT_EMMD(args)
    emmd.load_pts(points=ctrl_pts)
    emmd.bandwidth = bw

    if seed_kme is not None:
        kme_wrap = KME(ctrl_pts, h=bw)
        kme_wrap.kme = kme
        kme_wrap.n_kme = int(n_kme)
        kme_wrap.kme_samples = np.zeros((0, 3), dtype=np.float32)
        emmd.kme_wrap = kme_wrap

    emmd.run_explore()
    return np.array(emmd.trajectory), emmd.kme_wrap

if __name__ == '__main__':
    args = {
        'dim': 3,
        'h': 0.005,
        'T': 90,
        'horizon': 80,
        'max_dx': 0.04,
        'method': 'kme', # Options: kme, long, forget, sample
    }

    bw = 0.02

    folder = 'outputs/'
    if not os.path.exists(folder):
        os.makedirs(folder)

    o3d.utility.random.seed(0)

    print('Loading mesh...')
    ctrl_pts = load_pts('../obj_files/bunny_mesh.obj', 2000)
    disp_pts = load_pts('../obj_files/bunny_mesh.obj', 3000)
    print('Mesh loaded.')

    print('\nFirst Trajectory...')
    traj1, kme_wrap = run_traj(ctrl_pts, args, bw)

    print('\nSecond Trajectory...')
    traj2, _ = run_traj(ctrl_pts, args, bw, kme=np.array(kme_wrap.kme), n_kme=kme_wrap.n_kme)

    print('Trajectories done.')

    results = {
        'traj1': traj1,
        'traj2': traj2,
        'kme': np.array(kme_wrap.kme),
        'ctrl_pts': ctrl_pts,
        'disp_pts': disp_pts,
        'args': args,
        'bw': bw,
    }

    with open(f'{folder}two_step.pkl', 'wb') as f:
        pickle.dump(results, f)