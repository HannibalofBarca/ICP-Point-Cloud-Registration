import os
import numpy as np
import open3d as o3d

# ---------- RANSAC helpers ----------

def fit_plane_from_points(p1, p2, p3):
    v1 = p2 - p1
    v2 = p3 - p1
    n = np.cross(v1, v2)
    if np.linalg.norm(n) < 1e-6:
        return None
    n = n / np.linalg.norm(n)
    a, b, c = n
    d = -np.dot(n, p1)
    return np.array([a, b, c, d])

def compute_point_distances(points, plane):
    a, b, c, d = plane
    num = np.abs(points @ np.array([a, b, c]) + d)
    return num  # normal already unit length

def ransac_plane(points, num_iterations=2000, threshold=0.01):
    N = points.shape[0]
    best_plane = None
    best_inliers = np.zeros(0, dtype=int)
    for _ in range(num_iterations):
        idx = np.random.choice(N, 3, replace=False)
        p1, p2, p3 = points[idx]
        plane = fit_plane_from_points(p1, p2, p3)
        if plane is None:
            continue
        dists = compute_point_distances(points, plane)
        inliers = np.where(dists < threshold)[0]
        if inliers.size > best_inliers.size:
            best_inliers = inliers
            best_plane = plane
    return best_plane, best_inliers

# ---------- Load demo point cloud ----------
pcd_path = o3d.data.PCDPointCloud().path
pcd = o3d.io.read_point_cloud(pcd_path)
points = np.asarray(pcd.points)

plane, inliers = ransac_plane(points)
print("Plane:", plane)
print("Inliers:", len(inliers))

# Color plane green
colors = np.ones_like(points) * 0.7
colors[inliers] = [0.0, 1.0, 0.0]
pcd.colors = o3d.utility.Vector3dVector(colors)

# function to visualize the point cloud
o3d.visualization.draw_geometries([pcd],
                                zoom=1,
                                front=[0.4257, -0.2125, -0.8795],
                                lookat=[2.6172, 2.0475, 1.532],
                                up=[-0.0694, -0.9768, 0.2024])