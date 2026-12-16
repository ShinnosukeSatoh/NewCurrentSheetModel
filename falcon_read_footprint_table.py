"""read_footprint_table.py

Sample script for reading the footprint tables written by
falcon_trace_footprint_make_table.py (e.g. footprint_table/Io_North_900km.nc).

Each file holds
    footprint_lat_pc(moon_wlon, moon_MLT)  [deg]  planetocentric latitude
    footprint_wlon(moon_wlon, moon_MLT)    [deg]  SIII west longitude
on the grid moon_wlon = 0..360 deg, moon_MLT = 0..24 hr (end points included).

Requires xarray and netCDF4.
"""
import numpy as np
import xarray as xr

SMALL_TEST = True               # True: read the coarse test tables
TABLE_DIR = 'results/fp_table_test' if SMALL_TEST else 'results/fp_table'
MOON, HEMI = 'Io', 'North'
# geodetic altitude of the footprints [km]: 900, 400 or 0
ALT_KM = 900.0
PATH = f'{TABLE_DIR}/{MOON}_{HEMI}_{ALT_KM:.0f}km.nc'

RJ_KM = 71492.0                 # equatorial radius [km]
RP_KM = 66854.0                 # polar radius [km]


# ===========================================================
# Coordinate helpers (oblate reference ellipsoid, SIII right-handed, [km])
# ===========================================================
E2 = 1.0 - (RP_KM/RJ_KM)**2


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
    return (N + h)*c*np.cos(elon), (N + h)*c*np.sin(elon), (N*(1.0 - E2) + h)*s


def pc_to_cart(lat_pc_deg, wlon_deg, h, n_iter=10):
    """Planetocentric latitude [deg] and SIII west longitude [deg] of a point at
    geodetic altitude h [km] -> (x, y, z) [km]. The radius along the direction is
    found by fixed-point iteration on the geodetic altitude."""
    lat, elon = np.radians(lat_pc_deg), -np.radians(wlon_deg)
    ux, uy, uz = np.cos(lat)*np.cos(elon), np.cos(lat) * \
        np.sin(elon), np.sin(lat)
    r = 1.0/np.sqrt((ux*ux + uy*uy)/RJ_KM**2 + uz*uz /
                    RP_KM**2) + h   # start: ellipsoid + h
    for _ in range(n_iter):
        r = r + (h - cart_to_geodetic(r*ux, r*uy, r*uz)[2])
    return r*ux, r*uy, r*uz


def cart_to_pc(x, y, z):
    """(x, y, z) [km] -> planetocentric latitude [deg], SIII west longitude [deg]."""
    return (np.degrees(np.arctan2(z, np.hypot(x, y))),
            (-np.degrees(np.arctan2(y, x))) % 360.0)


# ===========================================================
# Interpolation along the moon's SIII west longitude (MLT fixed on the grid)
# ===========================================================
def footprint_at(ds, moon_wlon, moon_MLT, alt_km):
    """Footprint (lat_pc [deg], wlon [deg]) at any moon SIII west longitude [deg]
    (scalar or array) for a moon MLT [hr] that is on the table's MLT grid.

    The two neighbouring grid footprints are converted to Cartesian coordinates,
    joined by a straight line, divided internally at the moon-longitude fraction,
    and the point is moved back along the ellipsoid normal to the altitude alt_km.
    """
    mlt_grid = ds['moon_MLT'].values
    k = np.nonzero(np.isclose(mlt_grid, moon_MLT))[0]
    if k.size == 0:
        raise ValueError(
            f'moon_MLT = {moon_MLT} hr is not on the MLT grid {mlt_grid}')
    lat_g = ds['footprint_lat_pc'].values[:, k[0]]
    wlon_g = ds['footprint_wlon'].values[:, k[0]]
    lon_grid = ds['moon_wlon'].values

    w = np.mod(np.atleast_1d(np.asarray(moon_wlon, float)), 360.0)
    i0 = np.clip(np.searchsorted(lon_grid, w, side='right') -
                 1, 0, lon_grid.size - 2)
    t = (w - lon_grid[i0])/(lon_grid[i0 + 1] - lon_grid[i0])

    x0, y0, z0 = pc_to_cart(lat_g[i0], wlon_g[i0], alt_km)
    x1, y1, z1 = pc_to_cart(lat_g[i0 + 1], wlon_g[i0 + 1], alt_km)
    xm, ym, zm = (1 - t)*x0 + t*x1, (1 - t)*y0 + t * \
        y1, (1 - t)*z0 + t*z1   # on the chord
    glat, elon, _ = cart_to_geodetic(xm, ym, zm)
    # back to alt_km
    return cart_to_pc(*geodetic_to_cart(glat, elon, alt_km))


# ===========================================================
# 1. Open the file and look at its contents
# ===========================================================
ds = xr.open_dataset(PATH)
# dimensions, coordinates, variables, units
print(ds)

# ===========================================================
# 2. As plain numpy arrays: shape (n_moon_wlon, n_moon_MLT)
# ===========================================================
moon_wlon = ds['moon_wlon'].values          # [deg]
moon_MLT = ds['moon_MLT'].values            # [hr]
lat = ds['footprint_lat_pc'].values         # [deg]
wlon = ds['footprint_wlon'].values          # [deg]
print('lat.shape =', lat.shape)

# ===========================================================
# 3. Value at a grid point (moon at 120 deg W, 18 MLT)
# ===========================================================
p = ds.sel(moon_wlon=120.0, moon_MLT=18.0)
lat_gp, wlon_gp = p['footprint_lat_pc'].item(), p['footprint_wlon'].item()
print(f'grid point:   lat = {lat_gp:.6f} deg, wlon = {wlon_gp:.6f} deg')

# ===========================================================
# 4. Interpolation along the moon longitude (MLT on the grid)
# ===========================================================
# check: at a grid point the interpolation returns the stored values
lat_i, wlon_i = footprint_at(ds, 120.0, 18.0, ALT_KM)
print(
    f'same point via footprint_at: lat = {lat_i[0]:.6f} deg, wlon = {wlon_i[0]:.6f} deg')

lat_i, wlon_i = footprint_at(ds, 123.4, 18.0, ALT_KM)
print(
    f'interpolated (123.4 deg W, 18 MLT): lat = {lat_i[0]:.6f} deg, wlon = {wlon_i[0]:.6f} deg')

# several moon longitudes at once
lat_i, wlon_i = footprint_at(ds, np.array([0.5, 180.25, 359.5]), 6.0, ALT_KM)
print('interpolated (array, 6 MLT):', lat_i, wlon_i)

ds.close()

# ===========================================================
# (Alternative) netCDF4 only, without xarray
# ===========================================================
# from netCDF4 import Dataset
# with Dataset(PATH) as nc:
#     lat = nc['footprint_lat_pc'][:].filled(np.nan)   # (n_moon_wlon, n_moon_MLT)
#     wlon = nc['footprint_wlon'][:].filled(np.nan)
#     moon_wlon = nc['moon_wlon'][:]
#     moon_MLT = nc['moon_MLT'][:]
