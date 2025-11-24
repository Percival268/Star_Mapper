import time
import numpy as np
from itertools import combinations
from scipy.spatial import KDTree
from astroquery.gaia import Gaia
import pickle
import sqlite3 as sqlite
import astropy.units as u
from astropy.coordinates import SkyCoord, get_constellation
import os
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from geometry_utils import to_cartesian, calculate_robust_hash

# --- Configuration Parameters ---
DB_FILE = 'star_catalog_robust.db'
SUPPLEMENTARY_FILE = 'supplementary_data.pkl'
BUILD_CATALOG_ON_START = True

# Catalog Building Parameters
CATALOG_QUERY_RA_CENTER = 266.4
CATALOG_QUERY_DEC_CENTER = -29.0
CATALOG_QUERY_RADIUS_DEG = 0.5
CATALOG_MAG_LIMIT = 16
NUM_NEIGHBORS_TO_CONSIDER = 10
HASH_BATCH_SIZE = 10000

HASH_TOLERANCE = 5e-3
GEOMETRIC_DIST_TOLERANCE = 0.005

def query_gaia_safe(ra_center, dec_center, radius_deg, mag_limit):
    """Safe Gaia query with fallback for small test regions."""
    try:
        # Initial broader query with a timeout
        query = f"""
        SELECT TOP 1000
            source_id, ra, dec, phot_g_mean_mag
        FROM gaiadr3.gaia_source
        WHERE
            ra BETWEEN {ra_center - radius_deg} AND {ra_center + radius_deg}
            AND dec BETWEEN {dec_center - radius_deg} AND {dec_center + radius_deg}
            AND phot_g_mean_mag < {mag_limit}
        ORDER BY phot_g_mean_mag
        """
        job = Gaia.launch_job_async(query, background=True, verbose=False)
        results = job.get_results() # Increased timeout to 60s
        if len(results) > 100:
            print(f"Initial Gaia query successful: {len(results)} stars")
            return results
        else:
            print(f"Initial Gaia query returned {len(results)} stars, attempting fallback for more.")
    except Exception as e:
        print(f"Initial Gaia query failed or timed out: {e}. Attempting fallback...")

    # Fallback 1: Slightly smaller region, higher magnitude limit
    try:
        query = f"""
        SELECT TOP 1000
            source_id, ra, dec, phot_g_mean_mag
        FROM gaiadr3.gaia_source
        WHERE
            ra BETWEEN {ra_center - radius_deg/2} AND {ra_center + radius_deg/2}
            AND dec BETWEEN {dec_center - radius_deg/2} AND {dec_center + radius_deg/2}
            AND phot_g_mean_mag < {mag_limit + 1}
        ORDER BY phot_g_mean_mag
        """
        job = Gaia.launch_job_async(query, background=True, verbose=False)
        results = job.get_results()
        if len(results) > 50:
            print(f"Fallback 1 query successful: {len(results)} stars")
            return results
        else:
            print(f"Fallback 1 query returned {len(results)} stars, attempting second fallback.")
    except Exception as e:
        print(f"Fallback 1 query failed or timed out: {e}. Attempting second fallback...")

    # Fallback 2: Smallest region, brightest stars (guaranteed to find something if Gaia is up)
    try:
        query = f"""
        SELECT TOP 500
            source_id, ra, dec, phot_g_mean_mag
        FROM gaiadr3.gaia_source
        WHERE
            ra BETWEEN {ra_center - 0.1} AND {ra_center + 0.1}
            AND dec BETWEEN {dec_center - 0.1} AND {dec_center + 0.1}
            AND phot_g_mean_mag < 15
        ORDER BY phot_g_mean_mag
        """
        job = Gaia.launch_job_async(query, background=True, verbose=False)
        results = job.get_results()
        print(f"Fallback 2 query found {len(results)} stars")
        if len(results) == 0:
            raise Exception("No stars found even with the smallest fallback query.")
        return results
    except Exception as e:
        print(f"All Gaia queries failed: {e}")
        raise Exception("Could not retrieve data from Gaia. Check internet connection and try again.")


def process_star_indices(args):
    """Worker for multiprocessing: generates hashes for a chunk of star indices."""
    star_indices, gaia_stars, all_neighbors = args # MODIFIED ARGS
    hashes = []
    for idx in star_indices:
        star = gaia_stars[idx]
        neighbor_idxs = all_neighbors[idx] # Use pre-calculated neighbors
        
        # Ensure we have enough neighbors for a combination of 3
        if len(neighbor_idxs) < 3:
            continue

        for combo in combinations(neighbor_idxs, 3):
            quad_indices = [idx] + list(combo)
            quad_indices_sorted = sorted(quad_indices)
            quad_vectors = [gaia_stars[i]['vector'] for i in quad_indices_sorted]
            h = calculate_robust_hash(quad_vectors)
            if h is None:
                continue
            
            # Get constellation for the primary star of the quad
            primary_star = gaia_stars[idx]
            coords = SkyCoord(ra=primary_star['ra']*u.degree, dec=primary_star['dec']*u.degree)
            constellation_abbr = get_constellation(coords)
            
            source_ids = [int(gaia_stars[i]['source_id']) for i in quad_indices_sorted]
            hashes.append((*source_ids, *h, constellation_abbr))
    return hashes

def create_database_and_tables(conn):
    """Initializes SQLite DB and tables with a new constellation column."""
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS hashes;")
    cursor.execute("""
        CREATE TABLE hashes (
            id1 INTEGER NOT NULL,
            id2 INTEGER NOT NULL,
            id3 INTEGER NOT NULL,
            id4 INTEGER NOT NULL,
            h1 REAL,
            h2 REAL,
            h3 REAL,
            h4 REAL,
            h5 REAL,
            constellation TEXT NOT NULL
        );
    """)
    # Add indexes for hash values to speed up searches
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_h1 ON hashes(h1);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_h2 ON hashes(h2);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_h3 ON hashes(h3);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_h4 ON hashes(h4);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_h5 ON hashes(h5);")
    
    # Add an index on the constellation column for faster searching
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_constellation ON hashes(constellation);")
    conn.commit()

def build_catalog():
    print("--- Building Star Catalog from Gaia DR3 ---")
    start_time = time.time()

    print(f"Querying Gaia DR3 for stars up to magnitude {CATALOG_MAG_LIMIT}...")
    try:
        gaia_results = query_gaia_safe(
            CATALOG_QUERY_RA_CENTER,
            CATALOG_QUERY_DEC_CENTER,
            CATALOG_QUERY_RADIUS_DEG,
            CATALOG_MAG_LIMIT
        )
    except Exception as e:
        print(f"Fatal error during Gaia query: {e}")
        return

    print(f"Found {len(gaia_results)} stars in the catalog region.")
    if len(gaia_results) < 20:
        print("Warning: Very few stars found. The catalog may not work well for identification.")
        if len(gaia_results) < 4: # Need at least 4 stars to form a quad
            print("Error: Less than 4 stars found, cannot generate hashes. Aborting catalog build.")
            return

    gaia_stars = []
    star_lookup = {}
    for row in gaia_results:
        vec = to_cartesian(row['ra'], row['dec'])
        int_id = int(row['source_id'])
        d = dict(source_id=int_id, ra=row['ra'], dec=row['dec'], mag=row['phot_g_mean_mag'], vector=vec)
        gaia_stars.append(d)
        star_lookup[int_id] = d

    vectors = np.array([s['vector'] for s in gaia_stars])
    nstars = len(gaia_stars)

    print("Building KDTree and finding initial neighbors...")
    kdtree = KDTree(vectors)
    all_neighbors = []
    for idx in tqdm(range(nstars), desc="Pre-calculating neighbors"):
        _, neighbor_idxs = kdtree.query(gaia_stars[idx]['vector'], k=NUM_NEIGHBORS_TO_CONSIDER)
        # Filter out the star itself and convert to list of indices
        all_neighbors.append([i for i in neighbor_idxs if i != idx and i < nstars]) # Ensure index is within bounds

    print(f"Starting parallel hash generation using {min(cpu_count(), 4)} cores...")
    n_cores = min(cpu_count(), 4)
    indices = np.arange(nstars)
    index_chunks = np.array_split(indices, n_cores)
    
    # MODIFIED: Pass pre-calculated neighbors to workers
    worker_args = [(list(chunk), gaia_stars, all_neighbors) for chunk in index_chunks]
    
    all_hashes = []
    try:
        with Pool(n_cores) as pool:
            for result in tqdm(pool.imap_unordered(process_star_indices, worker_args), total=n_cores, desc="Generating hashes"):
                all_hashes.extend(result)
    except Exception as e:
        print(f"Parallel processing failed: {e}")
        print("Falling back to sequential processing...")
        for args in worker_args:
            all_hashes.extend(process_star_indices(args))

    print(f"\nGenerated {len(all_hashes)} hashes in total.")
    if len(all_hashes) == 0:
        print("Warning: No hashes were generated. Check your data and parameters.")
        return

    print("Inserting hashes into database...")
    conn = sqlite.connect(DB_FILE)
    create_database_and_tables(conn) # Ensure tables are correctly created/dropped
    cursor = conn.cursor()
    total_hashes = len(all_hashes)
    for i in tqdm(range(0, total_hashes, HASH_BATCH_SIZE), desc="Inserting into database"):
        batch = all_hashes[i:i + HASH_BATCH_SIZE]
        try:
            # The INSERT statement now has 10 placeholders for the 10 columns
            cursor.executemany("INSERT INTO hashes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", batch)
            conn.commit()
        except Exception as e:
            print(f"Error inserting batch {i}: {e}")
            conn.rollback()
    conn.close()

    supplementary_data = {
        'gaia_stars': gaia_stars,
        'kdtree': kdtree, # Still store the KDTree for potential future use (e.g., in star_mapper for other searches)
        'star_lookup': star_lookup
    }
    with open(SUPPLEMENTARY_FILE, 'wb') as f:
        pickle.dump(supplementary_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    end_time = time.time()
    print(f"\nCatalog building completed in {(end_time - start_time) / 60:.2f} minutes.")
    print(f"Database saved to: {DB_FILE}")
    print(f"Supplementary data saved to: {SUPPLEMENTARY_FILE}")

if __name__ == "__main__":
    if BUILD_CATALOG_ON_START or not os.path.exists(DB_FILE):
        print("Starting catalog build process...")
        build_catalog()
    else:
        print("Using existing catalog. Set BUILD_CATALOG_ON_START = True to rebuild.")

    print("\n--- Catalog process complete. You can now use this database with star_mapper.py ---")