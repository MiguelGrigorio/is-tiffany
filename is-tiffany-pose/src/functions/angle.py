import numpy as np

def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Computes the signed 2D angle between two vectors using atan2.

    The angle is measured from v1 to v2, counter-clockwise positive.

    Args:
        v1 (np.ndarray): Reference 2D vector.
        v2 (np.ndarray): Target 2D vector.

    Returns:
        float: Angle in radians in the range (-pi, pi].
    """
    v1 = v1.astype(np.float64)
    v2 = v2.astype(np.float64)

    dot = np.dot(v1, v2)
    det = v1[0] * v2[1] - v1[1] * v2[0]

    return np.arctan2(det, dot)


def angle_between_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Computes the signed 2D angle between two vectors in degrees.

    Returns:
        float: Angle in degrees in the range [0, 360).
    """
    theta = angle_between(v1, v2)
    theta_deg = np.degrees(theta)

    return theta_deg % 360.0