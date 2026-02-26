import open3d as o3d
import numpy as np
import copy
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.transform import Rotation

def compute_transform(source_points, target_points):
    centroid_source = np.mean(source_points, axis=0)
    centroid_target = np.mean(target_points, axis=0)

    source_centered = source_points - centroid_source
    target_centered = target_points - centroid_target

    covar = source_centered.T @ target_centered
    trace = np.trace(covar)

    Q = np.empty((4, 4))
    Q[0, 0] = trace
    Q[0, 1] = covar[1, 2] - covar[2, 1]
    Q[0, 2] = covar[2, 0] - covar[0, 2]
    Q[0, 3] = covar[0, 1] - covar[1, 0]

    Q[1, 0] = Q[0, 1]
    Q[1, 1] = covar[0, 0] - covar[1, 1] - covar[2, 2]
    Q[1, 2] = covar[0, 1] + covar[1, 0]
    Q[1, 3] = covar[0, 2] + covar[2, 0]

    Q[2, 0] = Q[0, 2]
    Q[2, 1] = Q[1, 2]
    Q[2, 2] = -covar[0, 0] + covar[1, 1] - covar[2, 2]
    Q[2, 3] = covar[1, 2] + covar[2, 1]

    Q[3, 0] = Q[0, 3]
    Q[3, 1] = Q[1, 3]
    Q[3, 2] = Q[2, 3]
    Q[3, 3] = -covar[0, 0] - covar[1, 1] + covar[2, 2]
    
    eigval, eigvec = np.linalg.eigh(Q)
    q = eigvec[:, np.argmax(eigval)]

    r = Rotation.from_quat([q[1], q[2], q[3], q[0]])
    R = r.as_matrix()

    t = centroid_target - R @ centroid_source

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

def ICP(source, target, max_iter = 64, tol = 1e-6):
    source_points = np.asarray(source.points)
    target_points = np.asarray(target.points)

    final_iter = 0
    error = np.inf
    zero = np.zeros((4,4)); zero[:3, 3] = 1
    transformation = np.eye(4) + zero

    for i in range(max_iter):
        final_iter = i

        # finding nearest neighbour
        neigbour = NearestNeighbors(n_neighbors= 1, algorithm= 'ball_tree')
        neigbour.fit(target_points)
        distance_k, indices_k = neigbour.kneighbors(source_points, return_distance= True)
        distance = distance_k.ravel(); indices = indices_k.ravel()

        # compute error
        mean_error = np.linalg.norm(distance)

        print(f"running...{i}: {error - mean_error}")

        if np.abs(error - mean_error) < tol:
            print(f"Converged at iteration {i} with mean error: {mean_error:.6f}")
            break

        error = mean_error

        # compute transformation
        target_corr = target_points[indices]
        transformation_step = compute_transform(source_points, target_corr)

        # applying transformation
        source_homogeneous = np.hstack([source_points, np.ones((source_points.shape[0], 1))])
        source_points = (source_homogeneous @ transformation_step.T)[:, :3]

        # accumulative transformation
        transformation = transformation_step @ transformation

    return transformation, error, final_iter

########################################################

demo_icp_pcds = o3d.data.DemoICPPointClouds()
source = o3d.io.read_point_cloud(demo_icp_pcds.paths[0])
target = o3d.io.read_point_cloud(demo_icp_pcds.paths[1])

transformation, error, iterations = ICP(source, target, max_iter= 30, tol= 1e-6)

print(f"\nFinal transformation matrix:\n{transformation}")
print(f"Final mean error: {error:.6f}")
print(f"Total iterations: {iterations}")

########################################################

def draw_registration_result(source, target, transformation):
    """
    param: source - source point cloud
    param: target - target point cloud
    param: transformation - 4 X 4 homogeneous transformation matrix
    """
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    source_temp.transform(transformation)
    o3d.visualization.draw_geometries([source_temp, target_temp],
    zoom=0.4459,
    front=[0.9288, -0.2951, -0.2242],
    lookat=[1.6784, 2.0612, 1.4451],
    up=[-0.3402, -0.9189, -0.1996])

# Visualize result
draw_registration_result(source, target, transformation)
