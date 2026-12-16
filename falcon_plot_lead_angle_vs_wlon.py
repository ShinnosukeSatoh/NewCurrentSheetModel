"""plot_lead_angle_vs_wlon.py

Equatorial lead angle of the observed footprint spots of Io, Europa and Ganymede
against the moon's SIII west longitude at the observation time, from the CSV files
written by falcon_find_connected_moon_wlon.py ({MOON}_connected_moon_wlon.csv,
MOON = first two letters of the moon's name).

Layout (3 x 3):
    columns : MAW (a-c), TEB (d-f), RAW (g-i)
    rows    : Io, Europa, Ganymede
    North and South in the same panel: North red circles, South blue squares.

Error bars: upper = sig_m, lower = sig_p (a larger connected longitude W0 gives a
smaller delta_eq). Spots without errors (sig_p, sig_m = nan) are drawn without bars.
Spots with flag = 1 are drawn as open markers.

Fit (MAW only, North and South separately): second-order Fourier series
    delta_eq(phi0) = A0 + A1 cos(phi0) + B1 sin(phi0) + A2 cos(2 phi0) + B2 sin(2 phi0)
by weighted linear least squares, weight 1/sigma^2 with sigma = (sig_p + sig_m)/2.
Points without errors are left out of the fit; flag = 1 points are left out only if
FIT_EXCLUDE_FLAG is True. The coefficients are printed in the terminal; their errors
are from (A^T W A)^-1, i.e. sigma taken as absolute (reduced chi^2 printed beside).
The MAW fit curves of each moon / hemisphere are drawn in the TEB and RAW panels too.

Usage:  python plot_lead_angle_vs_wlon.py [CSV_DIR] [OUT_PNG]
Requires numpy, pandas, matplotlib.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from MyPlotRecipe.SharedX import ShareXaxis
from MyPlotRecipe.UniversalColor import UniversalColor
from MyPlotRecipe.legend_shadow import legend_shadow

UC = UniversalColor()
UC.set_palette()

CSV_DIR = sys.argv[1] if len(sys.argv) > 1 else 'results/fp_table'
OUT_PDF = sys.argv[2] if len(sys.argv) > 2 else \
    'results/fp_table/lead_angle_vs_wlon_IoEuGa.pdf'

MOONS = ('Io', 'Europa', 'Ganymede')                 # rows
SPOTS = ('MAW', 'TEB', 'RAW')                        # columns
HEMI_STYLE = {'North': dict(color=UC.red, marker='o'),    # red
              'South': dict(color=UC.blue, marker='s')}    # blue
MS = 1.0                                             # marker size [pt]
FIT_SPOT = 'MAW'                                     # spot type to fit
# True: leave flag = 1 out of the fit
FIT_EXCLUDE_FLAG = False


def load_moon(moon):
    """CSV of one moon, or None if the file does not exist."""
    path = os.path.join(CSV_DIR, f'{moon[:2]}_connected_moon_wlon.csv')
    if not os.path.exists(path):
        print(f'{moon}: no file ({path}), panels left empty')
        return None
    return pd.read_csv(path)


def plot_points(ax, d, x_col, st, face):
    """Points of one hemisphere / flag group, with error bars where available."""
    y_col = 'delta_eq[deg]'
    has_err = np.isfinite(d['sig_p[deg]']) & np.isfinite(d['sig_m[deg]'])
    e = d[has_err]
    if not e.empty:
        ax.errorbar(e[x_col], e[y_col],
                    # [lower, upper]
                    yerr=[e['sig_p[deg]'], e['sig_m[deg]']],
                    fmt=st['marker'], ms=MS, mfc=face, mec=st['color'],
                    ecolor=st['color'], elinewidth=0.7, capsize=0, mew=0.7,
                    ls='none')
    n = d[~has_err]
    if not n.empty:
        ax.plot(n[x_col], n[y_col], st['marker'], ms=MS, mfc=face,
                mec=st['color'], mew=0.7, ls='none')


def fourier2_design(phi_deg):
    """Design matrix [1, cos, sin, cos2, sin2] of the second-order Fourier series."""
    p = np.radians(np.asarray(phi_deg, float))
    return np.column_stack([np.ones_like(p), np.cos(p), np.sin(p),
                            np.cos(2*p), np.sin(2*p)])


def draw_fit(ax, coef, color):
    """Second-order Fourier curve with coefficients coef over 0-360 deg."""
    phi_grid = np.linspace(0.0, 360.0, 721)
    ax.plot(phi_grid, fourier2_design(phi_grid) @ coef, color='k', lw=0.9,
            linestyle=(0, (4, 2)), zorder=0.9)


def fit_and_draw(ax, d, x_col, color, moon, hemi):
    """Weighted second-order Fourier fit of delta_eq(phi0) for one moon / hemisphere;
    draws the curve on ax, prints the coefficients and returns them (None if no fit)."""
    y = d['delta_eq[deg]'].to_numpy(float)
    phi = d[x_col].to_numpy(float)
    sigma = 0.5*(d['sig_p[deg]'].to_numpy(float) +
                 d['sig_m[deg]'].to_numpy(float))
    ok = np.isfinite(y) & np.isfinite(phi) & np.isfinite(sigma) & (sigma > 0)
    if FIT_EXCLUDE_FLAG:
        ok &= d['flag'].to_numpy() != 1
    n = int(ok.sum())
    if n < 6:                                        # 5 parameters
        print(f'{moon:8s} {hemi:5s} {FIT_SPOT}: n = {n}, too few points, no fit')
        return None
    A = fourier2_design(phi[ok])
    w = 1.0/sigma[ok]
    coef, *_ = np.linalg.lstsq(A*w[:, None], y[ok]*w, rcond=None)
    cov = np.linalg.inv((A*w[:, None]**2).T @ A)
    err = np.sqrt(np.diag(cov))
    chi2_red = np.sum(((y[ok] - A @ coef)*w)**2)/(n - 5)
    names = ('A0', 'A1', 'B1', 'A2', 'B2')
    print(f'{moon:8s} {hemi:5s} {FIT_SPOT}: n = {n:4d}  ' +
          '  '.join(f'{nm} = {c:7.3f} +/- {e:5.3f}'
                    for nm, c, e in zip(names, coef, err)) +
          f'  chi2_red = {chi2_red:.2f}')
    draw_fit(ax, coef, color)
    return coef


data = {moon: load_moon(moon) for moon in MOONS}

F = ShareXaxis()
F.fontsize = 23
F.fontname = 'Liberation Sans Narrow'
F.wspace = 0.13
F.set_figparams(nrows=3, ncols=3, figsize=(17.0, 9),
                dpi='XL')
F.initialize()
F.panelname = [' a. Io ', ' b. Europa ', ' c. Ganymede ',
               ' d. Io ', ' e. Europa ', ' f. Ganymede ',
               ' g. Io ', ' h. Europa ', ' i. Ganymede ',]

F.set_xaxis(label=r'Moon SIII longitude $\varphi_0$ [deg]',
            min=0, max=360,
            ticks=np.arange(0, 360+1, 45),
            ticklabels=np.arange(0, 360+1, 45),
            minor_num=3)

# F.fig.set_rasterized(True)
for i in range(3):
    TARGET_MOON = MOONS[i]

    ymax = 1
    if TARGET_MOON == 'Io':
        ymin = -1
        ymax = 11
        dy = 5
    elif TARGET_MOON == 'Europa':
        ymin = -2
        ymax = 17
        dy = 5
    elif TARGET_MOON == 'Ganymede':
        ymin = -4.001
        ymax = 34
        dy = 10

    F.set_yaxis(ax_idx=i, label=r'$\delta_{\rm eq}$ [deg]',
                min=ymin, max=ymax,
                ticks=np.arange(0, ymax+1, dy),
                ticklabels=np.arange(0, ymax+1, dy),
                minor_num=5)

fits = {}                          # (moon, hemi) -> MAW fit coefficients
for j, spot in enumerate(SPOTS):   # FIT_SPOT (MAW) column comes first
    for i, moon in enumerate(MOONS):
        TARGET_MOON = moon
        ax = F.ax[i, j]

        df = data[moon]
        if df is None:
            ax.text(0.5, 0.5, 'no data', transform=ax.transAxes,
                    ha='center', va='center', color='#6B6B6B')
            continue
        x_col = f'{moon[:2]}_wlon[deg]'
        n_pts = 0
        for hemi, st in HEMI_STYLE.items():
            d = df[(df['hemi'] == hemi) & (df['spot'] == spot)]
            n_pts += len(d)
            for is_flag in (False, True):
                dd = d[(d['flag'] == 1) == is_flag]
                if not dd.empty:
                    plot_points(ax, dd, x_col, st,
                                'white' if is_flag else st['color'])
            if spot == FIT_SPOT:
                if not d.empty:
                    fits[(moon, hemi)] = fit_and_draw(
                        ax, d, x_col, st['color'], moon, hemi)
            elif fits.get((moon, hemi)) is not None:
                draw_fit(ax, fits[(moon, hemi)], st['color'])
        if n_pts == 0:
            ax.text(0.5, 0.5, 'no data', transform=ax.transAxes,
                    ha='center', va='center', color='#6B6B6B')

    F.ax[0, j].set_title(
        spot+r' equatorial lead angle $\delta_{\rm eq}$', fontsize=F.fontsize, weight='bold')

# Dummy
i = 0
for hemi in ['North', 'South']:
    F.ax[0, 1].scatter([-999, 999], [-999, 999],
                       marker=HEMI_STYLE[hemi]['marker'],
                       s=15-1.5*i, label=hemi)
    i += 1


# legend: hemisphere colour + marker; open marker = flag 1
legend = F.legend(ax_idx=F.ax[0, 1],
                  ncol=3, markerscale=2.0,
                  fontsize_scale=0.68, textcolor=False, handletextpad=0.2)
legend_shadow(fig=F.fig, ax=F.ax[0, 1], legend=legend, d=1.0)

F.fig.savefig(OUT_PDF, bbox_inches='tight')
print(f'saved {OUT_PDF}')
