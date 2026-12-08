import os
import sys
import numpy as np
import open3d as o3d
import trimesh
import time
import pickle

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.insert(0, parent_dir)

from methods.rt_emmd_lib import RT_EMMD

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

if __name__ == '__main__':
    args = {
        'dim': 3,
        'h': 0.005,
        'T': 5000,
        'horizon': 50,
        'max_dx': 0.015,
        'method': 'kme', # Options: kme, long, forget, sample
    }

    folder = 'outputs/'
    if not os.path.exists(folder):
        os.makedirs(folder)

    o3d.utility.random.seed(0)

    print('Loading mesh...')
    ctrl_pts = load_pts('../obj_files/dragon.ply', 500)
    disp_pts = load_pts('../obj_files/dragon.ply', 4000)
    print('Mesh loaded.')

    emmd = RT_EMMD(args)
    emmd.load_pts(points=ctrl_pts)
    emmd.bandwidth = 0.02

    emmd.run_explore()

    results = {
        'traj': traj,
        'plans': np.array([np.array(X) for X in emmd.trajectories]),
        'times': np.array(emmd.times),
        'ctrl_pts': ctrl_pts,
        'disp_pts': disp_pts,
        'args': args,
        'bw': emmd.bandwidth,
    }

    with open(f'{folder}long_horizon.pkl', 'wb') as f:
        pickle.dump(results, f)