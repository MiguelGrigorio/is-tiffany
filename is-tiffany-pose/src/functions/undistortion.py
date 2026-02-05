import numpy as np
import cv2

def undistortPoints(parameters: dict, points: np.ndarray):
    """
    Undistorts image points using camera calibration parameters.

    Args:
        parameters (dict): Dictionary containing camera calibration data:
            - 'mtx': Camera intrinsic matrix.
            - 'rt': Rotation-translation matrix.
            - 'dist': Distortion coefficients.
        points (np.ndarray): Array of image points to undistort, shape (N,2) or (1,N,2).

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - Projection matrix (3x4) combining intrinsic and extrinsic parameters.
            - Undistorted image points.
    """
    mtxK = parameters['mtx'].astype(np.float64)
    Rtcw = parameters['rt'].astype(np.float64)
    dis = parameters['dist'].astype(np.float64)

    resolution = (1280, 720)
    newK, roi = cv2.getOptimalNewCameraMatrix(mtxK, dis, resolution, 1, resolution)

    x, y, _, _ = roi
    newK[0, 2] -= x
    newK[1, 2] -= y

    undistorted = cv2.undistortPoints(points, mtxK, dis, None, newK).squeeze(axis=0)
    mtxP = newK @ Rtcw

    return mtxP, undistorted


def point2world(parameters: dict,
                points: dict,
                reproj_threshold: float = 3.0,
                min_cams: int = 2) -> np.ndarray:
    """
    Triangulates a 3D point using multiple cameras with reprojection error rejection.

    Args:
        parameters (dict): Camera calibration parameters.
        points (dict): Undistorted 2D points per camera.
        reproj_threshold (float): Maximum allowed reprojection error (pixels).
        min_cams (int): Minimum number of cameras required.

    Returns:
        np.ndarray: Reconstructed 3D point (3,).
    """

    # First pass triangulation (use all cameras)
    A = []
    cam_data = []

    for cam_id, pts in points.items():
        P, unds = undistortPoints(parameters[cam_id], pts)

        unds = unds.reshape(-1).astype(np.float64)
        u, v = unds[0], unds[1]

        P = P.astype(np.float64)

        A.append(u * P[2, :] - P[0, :])
        A.append(v * P[2, :] - P[1, :])

        cam_data.append((cam_id, P, np.array([u, v])))

    A = np.asarray(A, dtype=np.float64)

    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    X = Vt[-1]
    X = X / X[3]
    X = X[:3]

    # Reprojection error evaluation
    inliers = []

    for cam_id, P, uv in cam_data:
        uv_proj = reproject_point(P, X)
        err = np.linalg.norm(uv - uv_proj)

        if err < reproj_threshold:
            inliers.append((cam_id, uv))

    # Re-triangulate using inliers only
    if len(inliers) < min_cams:
        # Not enough valid cameras, return original estimate
        return X

    A = []
    for cam_id, uv in inliers:
        P, _ = undistortPoints(parameters[cam_id], points[cam_id])
        u, v = uv

        A.append(u * P[2, :] - P[0, :])
        A.append(v * P[2, :] - P[1, :])

    A = np.asarray(A, dtype=np.float64)

    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    X = Vt[-1]
    X = X / X[3]

    return X[:3]


def reproject_point(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Projects a 3D world point into the image plane.

    Args:
        P (np.ndarray): Projection matrix (3x4).
        X (np.ndarray): 3D point in world coordinates (3,).

    Returns:
        np.ndarray: Reprojected 2D point (u, v).
    """
    X_h = np.hstack([X, 1.0])  # homogeneous
    x = P @ X_h
    x = x[:2] / x[2]
    return x