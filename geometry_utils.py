import numpy as np
from itertools import combinations

def to_cartesian(ra, dec):
    """Convert celestial spherical coordinates (RA, Dec in degrees) to Cartesian unit vectors."""
    ra_rad = np.deg2rad(ra)
    dec_rad = np.deg2rad(dec)
    cos_dec = np.cos(dec_rad)
    return np.array([
        np.cos(ra_rad) * cos_dec,
        np.sin(ra_rad) * cos_dec,
        np.sin(dec_rad)
    ])

def get_internal_angular_distances(quad_vectors):
    """Calculates the 6 unique internal angular distances between 4 vectors (length-3 np arrays)."""
    if len(quad_vectors) != 4:
        raise ValueError("quad_vectors must contain exactly 4 vectors.")
    # Efficient dot-products as matrix
    mat = np.array(quad_vectors)
    dots = np.dot(mat, mat.T)
    upper = np.triu_indices(4, 1)
    dists = np.arccos(np.clip(dots[upper], -1.0, 1.0))
    return np.sort(dists)

def calculate_robust_hash(quad_vectors):
    """Calculates a robust geometric hash from 4 vectors."""
    try:
        distances = get_internal_angular_distances(quad_vectors)
    except ValueError:
        return None
    if len(distances) != 6:
        return None
    largest_dist = distances[-1]
    if largest_dist < 1e-9:
        return None
    ratios = distances[:-1]/largest_dist  # last one is 1 by definition
    return tuple(ratios)