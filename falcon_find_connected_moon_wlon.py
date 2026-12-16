"""find_connected_moon_wlon.py

For each PJ in PJ_LIST: find, for each observed Io footprint spot (MAW / RAW / TEB) in
IFP_info_v900km_fixed.sav, the nearest point on the FALCON instantaneous-footprint
curve (Io_<HEMISPHERE>_900km.nc) and the moon SIII west longitude connected to it.
The results of all PJs are written to one CSV file (OUT_CSV).

Method
  - Io's MLT at the observation time (MIDTIME_ET) is computed with SPICE, and the
    nearest MLT on the table grid is used (MLT fixed).
  - At that MLT the table is a curve on the 900 km surface, parameterised by the
    moon SIII west longitude. Between grid points the curve is given by the chord
    between the two neighbouring footprints (Cartesian), pushed back along the
    ellipsoid normal to 900 km.
  - The point of the curve nearest to the observed spot (3-D distance) is found:
    first on the chords, then refined on the pushed-back curve.

Uncertainty of the connected moon longitude W0
  - Four extra mappings: (lat, lon +/- LON_*_ERROR) and (lat +/- LAT_*_ERROR, lon).
    d1, d2 = W(lon+) - W0, W(lon-) - W0 ;  d3, d4 = W(lat+) - W0, W(lat-) - W0
    (each wrapped to (-180, 180] deg).
  - Upper / lower errors, split by the sign of the resulting shift of W (not of the
    input perturbation), latitude and longitude errors assumed independent:
        sig_p = sqrt( max(d1, d2, 0)^2 + max(d3, d4, 0)^2 )
        sig_m = sqrt( min(d1, d2, 0)^2 + min(d3, d4, 0)^2 )
  - flag = 1 if d1, d2 (or d3, d4) have the same sign, i.e. opposite input
    perturbations shift W in the same direction (non-linear mapping, or the nearest
    point jumped to another part of the curve).

Equatorial lead angle
  - delta_eq = SIII_LON - W0, wrapped to (-180, 180] deg, where SIII_LON is the moon's
    SIII west longitude at the observation time, computed with SPICE from MIDTIME_ET
    (moon_siii_wlon). SIII_LON in the .sav file is not used: it is 0 in some entries.
  - A larger W0 gives a smaller delta_eq, so its errors are swapped with respect to W0:
        upper error of delta_eq = sig_m,  lower error of delta_eq = sig_p.
  - The error of SIII_LON (ephemeris) is not included.

Inputs: observed LAT_* (planetocentric) and LON_* (SIII west) and their *_ERROR,
fill value -999.
Requires numpy, scipy, xarray, netCDF4, spiceypy.
"""
import csv
import os

import numpy as np
import xarray as xr
import spiceypy as spice
from scipy.io import readsav
from scipy.optimize import minimize_scalar


# ===========================================================
# SETTINGS
# ===========================================================
PJ_LIST = range(1, 68+1)        # PJ01-PJ68
target_moon = 'Io'
MOON = target_moon[:2]          # short name for column names: Io, Eu, Ga, Ca
SAV_DIR = '/Users/shin/Documents/Research/Juno/UVS/Codes2/data/Output_v2_PJ01_PJ68'
SMALL_TEST = False              # True: use the coarse test tables
TABLE_DIR = 'results/fp_table_test' if SMALL_TEST else 'results/fp_table'
OUT_CSV = TABLE_DIR+(f'/{target_moon[0:2]}_connected_moon_wlon'
                     + ('_test' if SMALL_TEST else '') + '.csv')
ALT_KM = 900.0
SPOTS = ('MAW', 'RAW', 'TEB')
KERNEL = '/Users/shin/Documents/Research/Jupiter/Codes/HST/kernel/cassMetaK.txt'

RJ_KM = 71492.0                 # equatorial radius [km]
RP_KM = 66854.0                 # polar radius [km]
E2 = 1.0 - (RP_KM/RJ_KM)**2


def sav_path(PJnum):
    return (f'{SAV_DIR}/PJ{str(PJnum).zfill(2)}/'
            f'{target_moon[0]}FP_info_v900km_fixed.sav')


# ===========================================================
# Coordinate helpers (oblate reference ellipsoid, SIII right-handed, [km])
# ===========================================================
def cart_to_geodetic(x, y, z, n_iter=6):
    """(x, y, z) [km] -> geodetic latitude [rad], east longitude [rad], altitude [km]."""
    p = np.hypot(x, y)
    lat = np.arctan2(z, p*(1.0 - E2))
    for _ in range(n_iter):
        s = np.sin(lat)
        N = RJ_KM/np.sqrt(1.0 - E2*s*s)
        h = p*np.cos(lat) + z*s - RJ_KM*np.sqrt(1.0 - E2*s*s)
        lat = np.arctan2(z, p*(1.0 - E2*N/(N + h)))
    s = np.sin(lat)
    h = p*np.cos(lat) + z*s - RJ_KM*np.sqrt(1.0 - E2*s*s)
    return lat, np.arctan2(y, x), h


def geodetic_to_cart(lat, elon, h):
    """geodetic latitude [rad], east longitude [rad], altitude [km] -> (x, y, z) [km]."""
    s, c = np.sin(lat), np.cos(lat)
    N = RJ_KM/np.sqrt(1.0 - E2*s*s)
    return np.stack([(N + h)*c*np.cos(elon), (N + h)*c*np.sin(elon),
                     (N*(1.0 - E2) + h)*s], axis=-1)


def pc_to_cart(lat_pc_deg, wlon_deg, h, n_iter=10):
    """Planetocentric latitude [deg], SIII west longitude [deg] of a point at geodetic
    altitude h [km] -> (..., 3) Cartesian [km]."""
    lat, elon = np.radians(lat_pc_deg), -np.radians(wlon_deg)
    u = np.stack([np.cos(lat)*np.cos(elon), np.cos(lat)
                 * np.sin(elon), np.sin(lat)], axis=-1)
    r = 1.0/np.sqrt((u[..., 0]**2 + u[..., 1]**2) /
                    RJ_KM**2 + u[..., 2]**2/RP_KM**2) + h
    for _ in range(n_iter):
        r = r + (h - cart_to_geodetic(*(r[..., None]*u).T)[2].T)
    return r[..., None]*u


def cart_to_pc(P):
    """(..., 3) Cartesian [km] -> planetocentric latitude [deg], SIII west longitude [deg]."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    return (np.degrees(np.arctan2(z, np.hypot(x, y))),
            (-np.degrees(np.arctan2(y, x))) % 360.0)


def push_back(P, h):
    """Move Cartesian point(s) along the ellipsoid normal to geodetic altitude h [km]."""
    glat, elon, _ = cart_to_geodetic(P[..., 0], P[..., 1], P[..., 2])
    return geodetic_to_cart(glat, elon, h)


# ===========================================================
# Moon MLT with SPICE
# ===========================================================
def moon_mlt(et, moon='IO'):
    """Local time [hr] of the moon at ET: angle between the moon and the Sun around
    Jupiter's spin axis (IAU_JUPITER frame, geometric positions), 12 hr = toward Sun."""
    pm, _ = spice.spkpos(moon, et, 'IAU_JUPITER', 'NONE', 'JUPITER')
    ps, _ = spice.spkpos('SUN', et, 'IAU_JUPITER', 'NONE', 'JUPITER')
    dphi = np.arctan2(pm[1], pm[0]) - np.arctan2(ps[1],
                                                 ps[0])   # east longitude difference
    return (12.0 + np.degrees(dphi)/15.0) % 24.0


def moon_siii_wlon(et, moon='IO'):
    """SIII west longitude [deg] of the moon at ET (IAU_JUPITER frame, geometric
    position, same as moon_mlt)."""
    pm, _ = spice.spkpos(moon, et, 'IAU_JUPITER', 'NONE', 'JUPITER')
    return (-np.degrees(np.arctan2(pm[1], pm[0]))) % 360.0


# ===========================================================
# Observations
# ===========================================================
def load_fp_info(path):
    """Filled entries of fp_info as a dict of arrays; -999 -> NaN."""
    s = readsav(path, verbose=False)['fp_info'][0]
    n = int(s['COUNTER'])
    def dec(a): return np.array(
        [x.decode() if isinstance(x, bytes) else str(x) for x in a[:n]])
    obs = {'HEMISPHERE': dec(s['HEMISPHERE']), 'SPIN_NUMBER': dec(s['SPIN_NUMBER']),
           'MIDTIME_ET': np.asarray(s['MIDTIME_ET'][:n], float),
           'SIII_LON': np.asarray(s['SIII_LON'][:n], float)}
    for spot in SPOTS:
        for q in ('LAT', 'LON', 'LAT_ERR', 'LON_ERR'):
            key = f'{q[:3]}_{spot}' + ('_ERROR' if q.endswith('ERR') else '')
            a = np.asarray(s[key][:n], float)
            obs[f'{q}_{spot}'] = np.where(a == -999.0, np.nan, a)
    return obs


# ===========================================================
# Nearest point on the footprint curve
# ===========================================================
def nearest_on_curve(lat_tab, wlon_tab, lon_grid, lat_obs, wlon_obs, h):
    """Nearest point to the observed spot on the table curve at fixed MLT.

    lat_tab, wlon_tab : footprints on the moon-longitude grid lon_grid (incl. 360) [deg]
    Returns moon SIII west longitude [deg], distance [km], nearest footprint
    (lat_pc [deg], wlon [deg]).
    """
    P = pc_to_cart(lat_tab, wlon_tab, h)                 # (n, 3)
    Q = pc_to_cart(np.array(lat_obs), np.array(wlon_obs), h)
    P0, d = P[:-1], P[1:] - P[:-1]                       # segments
    nseg = len(P0)

    # 1) nearest point on each chord
    t = np.clip(np.einsum('ij,ij->i', Q - P0, d) /
                np.einsum('ij,ij->i', d, d), 0.0, 1.0)
    dist = np.linalg.norm(P0 + t[:, None]*d - Q, axis=1)
    dist = np.where(np.isfinite(dist), dist, np.inf)
    i = int(np.argmin(dist))

    # 2) refine on the pushed-back curve, best chord and its neighbours (periodic)
    best = (np.inf, None, None)
    for j in ((i - 1) % nseg, i, (i + 1) % nseg):
        def f(tt, j=j): return np.linalg.norm(
            push_back(P0[j] + tt*d[j], h) - Q)
        r = minimize_scalar(f, bounds=(0.0, 1.0), method='bounded',
                            options={'xatol': 1e-10})
        if r.fun < best[0]:
            best = (r.fun, j, r.x)
    dmin, j, tj = best
    moon_wlon = (lon_grid[j] + tj*(lon_grid[j + 1] - lon_grid[j])) % 360.0
    lat_fp, wlon_fp = cart_to_pc(push_back(P0[j] + tj*d[j], h))
    return moon_wlon, dmin, float(lat_fp), float(wlon_fp)


# ===========================================================
# Uncertainty of the connected moon longitude
# ===========================================================
def wrap180(x):
    """Angle difference [deg] -> (-180, 180]."""
    return -((-np.asarray(x) + 180.0) % 360.0 - 180.0)


def connected_wlon_with_error(lat_tab, wlon_tab, lon_grid, lat_o, wlon_o,
                              slat, slon, h):
    """Connected moon longitude W0 [deg], distance [km], upper / lower errors
    sig_p, sig_m [deg] and the same-sign flag (see the module docstring).
    sig_p, sig_m are NaN if LAT_*_ERROR or LON_*_ERROR is missing."""
    W0, dist, _, _ = nearest_on_curve(
        lat_tab, wlon_tab, lon_grid, lat_o, wlon_o, h)
    if not (np.isfinite(slat) and np.isfinite(slon)):
        return W0, dist, np.nan, np.nan, 0
    pert = ((lat_o, wlon_o + slon), (lat_o, wlon_o - slon),
            (lat_o + slat, wlon_o), (lat_o - slat, wlon_o))
    d1, d2, d3, d4 = (wrap180(nearest_on_curve(lat_tab, wlon_tab, lon_grid,
                                               la, (wl % 360.0), h)[0] - W0)
                      for la, wl in pert)
    sig_p = np.sqrt(max(d1, d2, 0.0)**2 + max(d3, d4, 0.0)**2)
    sig_m = np.sqrt(min(d1, d2, 0.0)**2 + min(d3, d4, 0.0)**2)
    flag = int(d1*d2 > 0 or d3*d4 > 0)
    return W0, dist, sig_p, sig_m, flag


def equatorial_lead_angle(moon_wlon_obs, W0):
    """Equatorial lead angle delta_eq = moon_wlon_obs - W0 [deg], wrapped to (-180, 180].
    Its upper / lower errors are sig_m / sig_p of W0."""
    return float(wrap180(moon_wlon_obs - W0))


# ===========================================================
# MAIN
# ===========================================================
COLUMNS = ['PJnum', 'hemi', 'spin', f'{MOON}_wlon[deg]', f'{MOON}_MLT[hr]', 'tab_MLT[hr]',
           'spot', 'obs_lat[deg]', 'obs_wlon[deg]', 'conn_wlon[deg]',
           'sig_p[deg]', 'sig_m[deg]', 'flag', 'dist[km]', 'delta_eq[deg]']

spice.furnsh(KERNEL)
tables = {}
rows = []

print(f'{"PJnum":>5s} {"hemi":5s} {"spin":10s} {MOON+"_wlon":>8s} {MOON+"_MLT":>7s} {"tab_MLT":>7s} '
      f'{"spot":4s} {"obs_lat":>9s} {"obs_wlon":>9s} {"conn_wlon":>9s} '
      f'{"sig_p":>7s} {"sig_m":>7s} {"flag":>4s} {"dist_km":>8s} {"delta_eq":>8s}')
for PJnum in PJ_LIST:
    path = sav_path(PJnum)
    if not os.path.exists(path):
        print(f'PJ{PJnum:02d}: no file ({path}), skipped')
        continue
    obs = load_fp_info(path)

    for k in range(len(obs['MIDTIME_ET'])):
        hemi = obs['HEMISPHERE'][k]
        if hemi not in ('North', 'South'):
            continue
        if hemi not in tables:
            tables[hemi] = xr.open_dataset(
                f'{TABLE_DIR}/{target_moon}_{hemi}_{ALT_KM:.0f}km.nc')
        ds = tables[hemi]
        lon_grid = ds['moon_wlon'].values
        mlt_grid = ds['moon_MLT'].values

        mlt = moon_mlt(obs['MIDTIME_ET'][k], target_moon.upper())
        # moon SIII west longitude at the observation time (not SIII_LON of the .sav)
        moon_wlon_obs = moon_siii_wlon(
            obs['MIDTIME_ET'][k], target_moon.upper())
        # nearest MLT on the grid
        kk = int(np.argmin(np.abs(mlt_grid - mlt)))
        lat_tab = ds['footprint_lat_pc'].values[:, kk]
        wlon_tab = ds['footprint_wlon'].values[:, kk]

        for spot in SPOTS:
            lat_o, wlon_o = obs[f'LAT_{spot}'][k], obs[f'LON_{spot}'][k]
            if not (np.isfinite(lat_o) and np.isfinite(wlon_o)):
                continue
            slat, slon = obs[f'LAT_ERR_{spot}'][k], obs[f'LON_ERR_{spot}'][k]
            conn, dist, sig_p, sig_m, flag = connected_wlon_with_error(
                lat_tab, wlon_tab, lon_grid, lat_o, wlon_o, slat, slon, ALT_KM)
            delta_eq = equatorial_lead_angle(moon_wlon_obs, conn)
            print(f'{PJnum:5d} {hemi:5s} {obs["SPIN_NUMBER"][k]:10s} {moon_wlon_obs:8.3f} '
                  f'{mlt:7.3f} {mlt_grid[kk]:7.2f} {spot:4s} {lat_o:9.4f} {wlon_o:9.4f} '
                  f'{conn:9.4f} {sig_p:7.3f} {sig_m:7.3f} {flag:4d} {dist:8.1f} '
                  f'{delta_eq:8.3f}')
            rows.append([PJnum, hemi, obs['SPIN_NUMBER'][k],
                         f'{moon_wlon_obs:.4f}', f'{mlt:.4f}', f'{mlt_grid[kk]:.2f}',
                         spot, f'{lat_o:.4f}', f'{wlon_o:.4f}', f'{conn:.4f}',
                         f'{sig_p:.4f}', f'{sig_m:.4f}', flag, f'{dist:.1f}',
                         f'{delta_eq:.4f}'])

for ds in tables.values():
    ds.close()
spice.kclear()

os.makedirs(os.path.dirname(OUT_CSV) or '.', exist_ok=True)
with open(OUT_CSV, 'w', newline='') as fcsv:
    w = csv.writer(fcsv)
    w.writerow(COLUMNS)
    w.writerows(rows)
print(f'{len(rows)} rows -> {OUT_CSV}')
