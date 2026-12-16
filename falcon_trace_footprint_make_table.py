"""falcon_trace_footprint_make_table.py

Instantaneous footprint table of one Galilean moon (JRM33 + FALCON), as a function of
the moon's SIII west longitude and MLT.

Output: 6 NetCDF files per moon = 2 hemispheres x 3 altitudes (900, 400, 0 km), e.g.
    <OUT_DIR>/Io_North_900km.nc
Each file holds
    footprint_lat_pc(moon_wlon, moon_MLT)  [deg]  planetocentric latitude
    footprint_wlon(moon_wlon, moon_MLT)    [deg]  SIII west longitude
    r_max(moon_wlon, moon_MLT)             [RJ]   maximum radial distance along the
                                                  field line (same in the 3 altitude
                                                  files of one hemisphere)
The grid includes the periodic end points (360 deg, 24 hr), whose values are copied
from 0 deg and 0 hr.

Requires xarray and netCDF4.
"""
import math
import os
import time

import numpy as np
import xarray as xr
import JupiterMag as jm
from CSField import CSField
from falcon_trace import CSFieldVec, make_total_field, trace_footprints


# ===========================================================
# SETTINGS
# ===========================================================
TARGET_MOON = 'Callisto'      # 'Io', 'Europa', 'Ganymede', 'Callisto'
SMALL_TEST = False           # True: coarse grid for timing / checks
OUT_DIR = 'results/fp_table_test' if SMALL_TEST else 'results/fp_table'

R_MOON = {'Io': 5.9, 'Europa': 9.4,
          'Ganymede': 15.0, 'Callisto': 26.3}   # [RJ]
r_moon = R_MOON[TARGET_MOON]

ALTS_KM = (900.0, 400.0, 0.0)                    # descending
HEMIS = (('North', -1.0), ('South', +1.0))       # ns: -1 against B, +1 along B

if SMALL_TEST:
    DLON, DMLT = 10.0, 0.5
else:
    DLON, DMLT = 0.5, 0.5
assert (360.0/DLON).is_integer() and (24.0/DMLT).is_integer()
# moon SIII west longitude [deg], incl. 360
lon_grid = np.arange(0.0, 360.0 + 0.5*DLON, DLON)
mlt_grid = np.arange(0.0, 24.0 + 0.5*DMLT, DMLT)    # moon MLT [hr], incl. 24
# traced points (end points are copies)
lon_tr, mlt_tr = lon_grid[:-1], mlt_grid[:-1]


# ===========================================================
# FALCON PARAMETERS
# ===========================================================
jm.Internal.Config(Model='jrm33', Degree=18,
                   CartesianIn=True, CartesianOut=True)
csfield = CSField()
csfield.config(
)
total = make_total_field(jm.Internal.Field, CSFieldVec(csfield))   # [T]


# ===========================================================
# HELPERS
# ===========================================================
def wrap(a):
    """(n_lon, n_mlt) on the traced grid -> (n_lon+1, n_mlt+1) with periodic end points."""
    a = np.concatenate([a, a[:1, :]], axis=0)
    return np.concatenate([a, a[:, :1]], axis=1)


def write_nc(path, lat, wlon, rmax):
    ds = xr.Dataset(
        data_vars={
            'footprint_lat_pc': (('moon_wlon', 'moon_MLT'), lat,
                                 {'long_name': 'planetocentric latitude of the footprint',
                                  'units': 'deg'}),
            'footprint_wlon': (('moon_wlon', 'moon_MLT'), wlon,
                               {'long_name': 'SIII west longitude of the footprint',
                                'units': 'deg'}),
            'r_max': (('moon_wlon', 'moon_MLT'), rmax,
                      {'long_name': 'maximum radial distance along the field line '
                                    '(sampled at the RK4 step ends)',
                       'units': 'RJ'}),
        },
        coords={
            'moon_wlon': ('moon_wlon', lon_grid,
                          {'long_name': 'SIII west longitude of the moon', 'units': 'deg'}),
            'moon_MLT': ('moon_MLT', mlt_grid,
                         {'long_name': 'magnetic local time of the moon', 'units': 'hr'}),
        },
    )
    enc = {v: {'zlib': True, 'complevel': 4} for v in ds.data_vars}
    ds.to_netcdf(path, engine='netcdf4', encoding=enc)


# ===========================================================
# TRACE AND SAVE
# ===========================================================
os.makedirs(OUT_DIR, exist_ok=True)
LON, MLT = np.meshgrid(lon_tr, mlt_tr, indexing='ij')
shape = LON.shape
LON, MLT = LON.ravel(), MLT.ravel()
# east longitude = -west longitude
x0 = r_moon*np.cos(np.radians(-LON))
y0 = r_moon*np.sin(np.radians(-LON))
z0 = np.zeros_like(x0)

print(f'{TARGET_MOON}: r = {r_moon} RJ, grid {lon_grid.size} lon x {mlt_grid.size} MLT '
      f'(traced {LON.size} lines per hemisphere)')
t_all = 0.0
for hemi, ns in HEMIS:
    t0 = time.time()
    out, nsteps, rmax = trace_footprints(x0, y0, z0, MLT, ns, total,
                                         alts_km=ALTS_KM, ds0_km=20000.0,
                                         return_rmax=True)
    dt = time.time() - t0
    t_all += dt
    rmax_g = wrap(rmax.reshape(shape))

    for alt in ALTS_KM:
        x, y, z = out[alt].T
        lat = np.degrees(np.arctan2(z, np.hypot(x, y)))        # planetocentric
        # SIII west longitude
        wlon = (-np.degrees(np.arctan2(y, x))) % 360.0
        path = os.path.join(OUT_DIR, f'{TARGET_MOON}_{hemi}_{alt:.0f}km.nc')
        write_nc(path, wrap(lat.reshape(shape)),
                 wrap(wlon.reshape(shape)), rmax_g)

        ok = np.isfinite(lat)
        n_wrong = int(np.sum(((lat > 0) != (hemi == 'North')) & ok))
        print(f'  {hemi:5s} {alt:5.0f} km -> {path}: NaN {int((~ok).sum())}/{lat.size}, '
              f'wrong hemisphere {n_wrong}')
    print(f'  {hemi}: {dt:.1f} s ({1e3*dt/LON.size:.1f} ms/line), '
          f'r_max {np.nanmin(rmax):.2f}-{np.nanmax(rmax):.2f} RJ, '
          f'lines with r_max > 36 RJ: {int(np.sum(rmax > 36.0))}/{rmax.size}')

if SMALL_TEST:
    n_full = 360*24*2
    print(f'Total {t_all:.1f} s. Full grid (1 deg x 1 hr, {n_full} lines): roughly '
          f'{t_all/(2*LON.size)*n_full/60:.0f} min if time scales linearly with lines')
