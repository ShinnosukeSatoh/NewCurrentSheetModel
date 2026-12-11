import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.path import Path
import spiceypy as spice
import JupiterMag as jm
from CSField import CSField
from falcon_trace import CSFieldVec, make_total_field, trace_footprints, RJ_KM, RP_KM
from MyPlotRecipe.SharedX import ShareXaxis
from MyPlotRecipe.UniversalColor import UniversalColor
from MyPlotRecipe.legend_shadow import legend_shadow
import time

spice.furnsh(
    '/Users/shin/Documents/Research/Jupiter/Codes/HST/kernel/cassMetaK.txt')


# ===========================================================
# SELECT MOON
# ===========================================================
TARGET_MOON = 'Io'
if TARGET_MOON == 'Io':
    r_moon = 5.9    # [RJ]
    panelname = [' a. North ', ' b. South ']
    wlon_max = 1.0
    wlon_ticks = np.arange(-wlon_max, wlon_max+0.1, 0.5)
    wlon_minorticks_num = 5
elif TARGET_MOON == 'Europa':
    r_moon = 9.4    # [RJ]
    panelname = [' c. North ', ' d. South ']
    wlon_max = 6.0
    wlon_ticks = np.arange(-wlon_max, wlon_max+0.1, 3, dtype=int)
    wlon_minorticks_num = 3
elif TARGET_MOON == 'Ganymede':
    r_moon = 15.0   # [RJ]
    panelname = [' e. North ', ' f. South ']
    wlon_max = 6.0
    wlon_ticks = np.arange(-wlon_max, wlon_max+0.1, 3, dtype=int)
    wlon_minorticks_num = 3


# ===========================================================
# FALCON PARAMETERS
# ===========================================================
FALCON_i_phi0 = 5.122434194638976E-5  # 5.141729050953876E-5
FALCON_I_rho0 = 11.820639628697961  # 11.410985395585735
FALCON_a0 = 2.96602204E-6  # 2.64020376E-6
FALCON_MLT0 = 0.30105428  # 0.65427191
FALCON_a1 = 28.3373336  # 27.37051282
FALCON_MLT1 = 19.1830  # 19.1091
FALCON_b1 = 4.04277
FALCON_MLTb = -0.1678
FALCON_D = 3.6*math.sqrt(5/3)

jm.Internal.Config(Model='jrm33', Degree=18,
                   CartesianIn=True, CartesianOut=True)   # 入出力を直交座標に
csfield = CSField()
csfield.config(
    i_phi0=FALCON_i_phi0,
    I_rho0=FALCON_I_rho0,
    a0=FALCON_a0,
    MLT0=FALCON_MLT0,
    a1=FALCON_a1,
    MLT1=FALCON_MLT1,
    b1=FALCON_b1,
    MLTb=FALCON_MLTb,
    D=FALCON_D,
)
total = make_total_field(
    jm.Internal.Field, CSFieldVec(csfield))   # 内部磁場 + FALCON [T]


# ===========================================================
# Con2020（比較用）
# ===========================================================
class Con2020Vec:
    """JupiterMag の Con2020 を trace_footprints 用に包む（MLT は使わない）"""

    def field(self, x, y, z, MLT):
        Bx, By, Bz = jm.Con2020.Field(x, y, z)            # [nT]
        # [T]
        return np.asarray(Bx)*1e-9, np.asarray(By)*1e-9, np.asarray(Bz)*1e-9


jm.Con2020.Config(CartesianIn=True, CartesianOut=True,
                  equation_type='analytic')            # hybrid は非常に遅い
total_con = make_total_field(jm.Internal.Field, Con2020Vec())


# ===========================================================
# 出発点（例：Io、SIII 西経 0–359°、MLT 4通り、南北）
# ===========================================================
lonW = np.arange(0, 360, 2.0)     # SIII west longitude [deg]
MLTs = [0.0, 6.0, 12.0, 18.0]
LON, MLT, NS = np.meshgrid(lonW, MLTs, [-1, +1], indexing='ij')
LON, MLT, NS = LON.ravel(), MLT.ravel(), NS.ravel()
x0 = r_moon*np.cos(np.radians(-LON))            # 東経 = -西経
y0 = r_moon*np.sin(np.radians(-LON))
z0 = np.zeros_like(x0)


# ===========================================================
# 全部まとめて追跡（900 km と 0 km を1回で記録）
# ===========================================================
start = time.time()
out, nsteps = trace_footprints(x0, y0, z0, MLT, NS, total,
                               alts_km=(900.0, 0.0), ds0_km=20000.0)


# ===========================================================
# 惑星面座標（planetographic）に変換
# ===========================================================
f = (RJ_KM - RP_KM)/RJ_KM


def to_geo(out, shape):
    """trace_footprints の出力を、高度ごとに西経・緯度（PG と PC）に変換"""
    res = {}
    for alt in (900.0, 0.0):
        pos = out[alt]
        ok = np.all(np.isfinite(pos), axis=1)
        x, y, z = pos.T
        lat_pc = np.degrees(np.arctan2(z, np.hypot(x, y)))
        lonW = np.full(len(pos), np.nan)
        lat_pg = np.full(len(pos), np.nan)
        for i in np.nonzero(ok)[0]:
            lo, la, h = spice.recpgr('JUPITER', pos[i], RJ_KM, f)
            lonW[i], lat_pg[i] = np.degrees(lo), np.degrees(la)
        res[alt] = {'lonW': lonW.reshape(shape),
                    'lat_pg': lat_pg.reshape(shape),
                    'lat_pc': lat_pc.reshape(shape)}
    return res


# --- FALCON（今までどおり）---
fp = to_geo(out, (len(lonW), len(MLTs), 2))        # [衛星の西経, MLT, 北南]

# --- Con2020（MLT に依存しないので、経度 × 北南だけ追跡）---
LONc, NSc = np.meshgrid(lonW, [-1, +1], indexing='ij')
LONc, NSc = LONc.ravel(), NSc.ravel()
x0c = r_moon*np.cos(np.radians(-LONc))
y0c = r_moon*np.sin(np.radians(-LONc))
out_con, _ = trace_footprints(x0c, y0c, np.zeros_like(x0c), 0.0, NSc, total_con,
                              alts_km=(900.0, 0.0), ds0_km=20000.0)
fp_con = to_geo(out_con, (len(lonW), 2))            # [衛星の西経, 北南]

fp_lon900 = fp[900.0]['lonW']
fp_lat900_pc = fp[900.0]['lat_pc']
con_lon900 = fp_con[900.0]['lonW']
con_lat900_pc = fp_con[900.0]['lat_pc']
print('con_lon900.shape:', con_lon900.shape)


# ===========================================================
# 描画
# 横軸: 衛星のSIII経度 (西経)
# 縦軸: フットプリントのSIII経度 (西経)
# ===========================================================
UC = UniversalColor()
UC.set_palette()
F = ShareXaxis()
F.fontsize = 19
F.fontname = 'Liberation Sans Narrow'

F.set_figparams(nrows=2, figsize=(5.0, 5.5), dpi='XL')
F.initialize()
F.hspace = 0.2

F.panelname = panelname

xticks = np.arange(0, 360+1, 45)
xticklabels = np.arange(0, 360+1, 45, dtype=int)

F.set_xaxis(label=r'Moon System III longitude [$^\circ$W]',
            min=0.0, max=360.0,
            ticks=xticks,
            ticklabels=xticklabels,
            minor_num=3)
F.set_yaxis(ax_idx=0, label='',
            min=0.0, max=360.0,
            ticks=np.arange(0, 360+1, 90),
            ticklabels=np.arange(0, 360+1, 90),
            minor_num=6)
F.set_yaxis(ax_idx=1, label='',
            min=0.0, max=360.0,
            ticks=np.arange(0, 360+1, 90),
            ticklabels=np.arange(0, 360+1, 90),
            minor_num=6)
F.fig.supylabel(
    r'Footprint System III longitude [$^\circ$W]', x=-0.01, fontsize=F.fontsize)

for i in range(2):
    F.ax[i].plot(lonW, fp_lon900[:, 0, i],
                 label='0 MLT')
    F.ax[i].plot(lonW, fp_lon900[:, 1, i],
                 label='6 MLT')
    F.ax[i].plot(lonW, fp_lon900[:, 2, i],
                 label='12 MLT')
    F.ax[i].plot(lonW, fp_lon900[:, 3, i],
                 label='18 MLT', color=UC.orange)
    F.ax[i].plot(lonW, con_lon900[:, i],
                 label='Con2020',
                 linewidth=1.0, linestyle=(0, (4, 3)),
                 color='k')

    legend = F.legend(ax_idx=i,
                      ncol=2, markerscale=1.0,
                      loc='lower right',
                      handlelength=1.5,
                      textcolor=False,
                      fontsize_scale=0.65,
                      handletextpad=0.3)
    legend_shadow(legend=legend, fig=F.fig, ax=F.ax[i])

F.ax[0].set_title(TARGET_MOON+' footprint', weight='bold')

plt.savefig(
    'img/FP_'+TARGET_MOON[0:2]+'/fp_longitude_vs_MLT.png',
    bbox_inches='tight'
)


# ===========================================================
# 描画
# 横軸: 衛星のSIII経度 (西経)
# 縦軸: フットプリントのSIII経度、6 MLTに対する差 (西経)
# ===========================================================
UC = UniversalColor()
UC.set_palette()
F = ShareXaxis()
F.fontsize = 20
F.fontname = 'Liberation Sans Narrow'

F.set_figparams(nrows=2, figsize=(5.0, 5.5), dpi='XL')
F.initialize()
F.hspace = 0.2

F.panelname = panelname

xticks = np.arange(0, 360+1, 45)
xticklabels = np.arange(0, 360+1, 45, dtype=int)

F.set_xaxis(label=r'Moon System III longitude [$^\circ$W]',
            min=0.0, max=360.0,
            ticks=xticks,
            ticklabels=xticklabels,
            minor_num=3)
for i in range(2):
    if TARGET_MOON == 'Io':
        F.set_yaxis(ax_idx=i, label='',
                    min=-1.5, max=1.5,
                    ticks=np.arange(-1.5, 1.5+0.1, 0.5),
                    ticklabels=np.arange(-1.5, 1.5+0.1, 0.5),
                    minor_num=5)
    else:
        F.set_yaxis(ax_idx=i, label='',
                    min=-6, max=6,
                    ticks=np.arange(-6, 6+1, 3),
                    ticklabels=np.arange(-6, 6+1, 3, dtype=int),
                    minor_num=3)
F.fig.supylabel(
    'Longitude difference from 6 MLT\nat 900 km altitude [$^\circ$]',
    ha='center', x=-0.04, fontsize=F.fontsize
)


def dlon(a, b):
    """西経の差 a - b を -180〜+180° に折り返す"""
    return (a - b + 180.0) % 360.0 - 180.0


colors = [UC.red, UC.blue, UC.green, UC.orange]
labels = ['0 MLT', '6 MLT', '12 MLT', '18 MLT']
for i in range(2):
    legend_handle = []
    ref = fp_lon900[:, 1, i]                     # 6 MLT
    for k, lab in enumerate(labels):
        line1, = F.ax[i].plot(lonW, dlon(fp_lon900[:, k, i], ref),
                              color=colors[k], label=lab, zorder=0.1*k)
        if lab == '12 MLT':
            line2, = F.ax[i].plot(lonW, dlon(fp_lon900[:, k, i], ref),
                                  color=UC.lightgreen, alpha=0.25,
                                  linestyle=(0, (2, 2)), zorder=0.1*k+0.01)
            legend_handle += [(line1, line2)]
        elif lab == '18 MLT':
            line2, = F.ax[i].plot(lonW, dlon(fp_lon900[:, k, i], ref),
                                  color=UC.brown, alpha=0.2,
                                  linestyle=(0, (4, 4)), zorder=0.1*k+0.01)
            legend_handle += [(line1, line2)]
        else:
            legend_handle += [line1]
        print(np.max(dlon(fp_lon900[:, k, i], ref)))
    legend = F.legend(ax_idx=i,
                      handles=legend_handle,
                      labels=labels,
                      ncol=2, markerscale=1.0,
                      loc='upper right',
                      handlelength=1.5,
                      textcolor=False,
                      fontsize_scale=0.65,
                      handletextpad=0.3)
    legend_shadow(legend=legend, fig=F.fig, ax=F.ax[i])
F.ax[0].set_title(TARGET_MOON+' footprint', weight='bold')

plt.savefig(
    'img/FP_'+TARGET_MOON[0:2]+'/fp_longitude_delta_vs_MLT.pdf',
    bbox_inches='tight'
)


# ===========================================================
# 描画
# 横軸: 衛星のSIII経度 (西経)
# 縦軸: フットプリントのSIII経度、Con2020に対する差 (西経)
# ===========================================================
UC = UniversalColor()
UC.set_palette()
F = ShareXaxis()
F.fontsize = 20
F.fontname = 'Liberation Sans Narrow'

F.set_figparams(nrows=2, figsize=(5.0, 5.5), dpi='XL')
F.initialize()
F.hspace = 0.2

F.panelname = panelname

xticks = np.arange(0, 360+1, 45)
xticklabels = np.arange(0, 360+1, 45, dtype=int)

F.set_xaxis(label=r'Moon System III longitude [$^\circ$W]',
            min=0.0, max=360.0,
            ticks=xticks,
            ticklabels=xticklabels,
            minor_num=3)
for i in range(2):
    if TARGET_MOON == 'Io':
        F.set_yaxis(ax_idx=i, label='',
                    min=-wlon_max, max=wlon_max,
                    ticks=wlon_ticks,
                    ticklabels=wlon_ticks,
                    minor_num=wlon_minorticks_num)
    else:
        F.set_yaxis(ax_idx=i, label='',
                    min=-wlon_max, max=wlon_max,
                    ticks=wlon_ticks,
                    ticklabels=wlon_ticks,
                    minor_num=wlon_minorticks_num)
F.fig.supylabel(
    'Longitude difference from Con2020\nat 900 km altitude [$^\circ$]',
    ha='center', x=-0.04, fontsize=F.fontsize
)


def dlon(a, b):
    """西経の差 a - b を -180〜+180° に折り返す"""
    return (a - b + 180.0) % 360.0 - 180.0


colors = [UC.red, UC.blue, UC.green, UC.orange]
labels = ['0 MLT', '6 MLT', '12 MLT', '18 MLT']
for i in range(2):
    legend_handle = []
    ref = con_lon900[:, i]                     # Con2020
    for k, lab in enumerate(labels):
        line1, = F.ax[i].plot(lonW, dlon(fp_lon900[:, k, i], ref),
                              color=colors[k], label=lab, zorder=0.1*k)
        if lab == '12 MLT':
            line2, = F.ax[i].plot(lonW, dlon(fp_lon900[:, k, i], ref),
                                  color=UC.lightgreen, alpha=0.25,
                                  linestyle=(0, (2, 2)), zorder=0.1*k+0.01)
            legend_handle += [(line1, line2)]
        elif lab == '18 MLT':
            line2, = F.ax[i].plot(lonW, dlon(fp_lon900[:, k, i], ref),
                                  color=UC.brown, alpha=0.2,
                                  linestyle=(0, (4, 4)), zorder=0.1*k+0.01)
            legend_handle += [(line1, line2)]
        else:
            legend_handle += [line1]
        print(np.max(dlon(fp_lon900[:, k, i], ref)))
legend = F.legend(ax_idx=1,
                  handles=legend_handle,
                  labels=labels,
                  ncol=2, markerscale=1.0,
                  loc='lower right',
                  handlelength=1.5,
                  textcolor=False,
                  fontsize_scale=0.65,
                  handletextpad=0.3)
legend_shadow(legend=legend, fig=F.fig, ax=F.ax[1])
F.ax[0].set_title(TARGET_MOON+' footprint', weight='bold')

plt.savefig(
    'img/FP_'+TARGET_MOON[0:2]+'/fp_longitude_con_delta_vs_MLT.pdf',
    bbox_inches='tight'
)


# ===========================================================
# 描画
# 横軸: 衛星のSIII経度 (西経)
# 縦軸: フットプリントの緯度
# ===========================================================
UC = UniversalColor()
UC.set_palette()
F = ShareXaxis()
F.fontsize = 19
F.fontname = 'Liberation Sans Narrow'

F.set_figparams(nrows=2, figsize=(5.0, 5.5), dpi='XL')
F.initialize()
F.hspace = 0.2

F.panelname = panelname

xticks = np.arange(0, 360+1, 45)
xticklabels = np.arange(0, 360+1, 45, dtype=int)

F.set_xaxis(label=r'Moon System III longitude [$^\circ$W]',
            min=0.0, max=360.0,
            ticks=xticks,
            ticklabels=xticklabels,
            minor_num=3)
F.set_yaxis(ax_idx=0, label='',
            min=30.0, max=90.0,
            ticks=np.arange(30, 90+1, 30),
            ticklabels=np.arange(30, 90+1, 30),
            minor_num=3)
F.set_yaxis(ax_idx=i, label='',
            min=-1.5, max=1.5,
            ticks=np.arange(-1.5, 1.5+1, 0.5),
            ticklabels=np.arange(-1.5, 1.5+1, 0.5),
            minor_num=5)
F.fig.supylabel(
    r'Footprint latitude (PC) [$^\circ$]', x=-0.01, fontsize=F.fontsize)

for i in range(2):
    F.ax[i].plot(lonW, fp_lat900_pc[:, 0, i],
                 label='0 MLT')
    F.ax[i].plot(lonW, fp_lat900_pc[:, 1, i],
                 label='6 MLT')
    F.ax[i].plot(lonW, fp_lat900_pc[:, 2, i],
                 label='12 MLT')
    F.ax[i].plot(lonW, fp_lat900_pc[:, 3, i],
                 label='18 MLT', color=UC.orange)

    legend = F.legend(ax_idx=i,
                      ncol=2, markerscale=1.0,
                      loc='lower right',
                      handlelength=1.5,
                      textcolor=False,
                      fontsize_scale=0.65,
                      handletextpad=0.3)
    legend_shadow(legend=legend, fig=F.fig, ax=F.ax[i])

F.ax[0].set_title(TARGET_MOON+' footprint', weight='bold')

plt.savefig(
    'img/FP_'+TARGET_MOON[0:2]+'/fp_latitude_vs_MLT.png',
    bbox_inches='tight'
)


# ===========================================================
# 描画
# 横軸: 衛星のSIII経度 (西経)
# 縦軸: フットプリントの緯度、6 MLTに対する差
# ===========================================================
UC = UniversalColor()
UC.set_palette()
F = ShareXaxis()
F.fontsize = 20
F.fontname = 'Liberation Sans Narrow'

F.set_figparams(nrows=2, figsize=(5.0, 5.5), dpi='XL')
F.initialize()
F.hspace = 0.2

F.panelname = panelname

xticks = np.arange(0, 360+1, 45)
xticklabels = np.arange(0, 360+1, 45, dtype=int)

F.set_xaxis(label=r'Moon System III longitude [$^\circ$W]',
            min=0.0, max=360.0,
            ticks=xticks,
            ticklabels=xticklabels,
            minor_num=3)
for i in range(2):
    F.set_yaxis(ax_idx=i, label='',
                min=-1.0, max=1.0,
                ticks=np.arange(-1.0, 1.0+0.1, 0.5),
                ticklabels=np.arange(-1.0, 1.0+0.1, 0.5),
                minor_num=5)
F.fig.supylabel(
    'Latitudinal difference from 6 MLT\nat 900 km altitude [$^\circ$]',
    ha='center', x=-0.04, fontsize=F.fontsize
)

colors = [UC.red, UC.blue, UC.green, UC.orange]
labels = ['0 MLT', '6 MLT', '12 MLT', '18 MLT']
for i in range(2):
    legend_handle = []
    ref = fp_lat900_pc[:, 1, i]                     # 6 MLT
    for k, lab in enumerate(labels):
        line1, = F.ax[i].plot(lonW,
                              fp_lat900_pc[:, k, i]-ref,
                              color=colors[k], label=lab, zorder=0.1*k)
        if lab == '12 MLT':
            line2, = F.ax[i].plot(lonW,
                                  fp_lat900_pc[:, k, i]-ref,
                                  color=UC.lightgreen, alpha=0.25,
                                  linestyle=(0, (2, 2)), zorder=0.1*k+0.01)
            legend_handle += [(line1, line2)]
        elif lab == '18 MLT':
            line2, = F.ax[i].plot(lonW,
                                  fp_lat900_pc[:, k, i]-ref,
                                  color=UC.brown, alpha=0.2,
                                  linestyle=(0, (4, 4)), zorder=0.1*k+0.01)
            legend_handle += [(line1, line2)]
        else:
            legend_handle += [line1]
    legend = F.legend(ax_idx=i,
                      handles=legend_handle,
                      labels=labels,
                      ncol=2, markerscale=1.0,
                      loc='upper right',
                      handlelength=1.5,
                      textcolor=False,
                      fontsize_scale=0.65,
                      handletextpad=0.3)
    legend_shadow(legend=legend, fig=F.fig, ax=F.ax[i])
F.ax[0].set_title(TARGET_MOON+' footprint', weight='bold')

plt.savefig(
    'img/FP_'+TARGET_MOON[0:2]+'/fp_latitude_delta_vs_MLT.png',
    bbox_inches='tight'
)


# ===========================================================
# 描画
# 横軸: 衛星のSIII経度 (西経)
# 縦軸: フットプリントの緯度、Con2020に対する差
# ===========================================================
def signed_dist_km(pf, pc, north, win=20.0, dlonW=2.0):
    """
    FALCON の足元から Con2020 の足跡線までの符号付き距離 [km]（正 = 足跡線の内側 = 極側）。
    pf : (n, 3) FALCON の足元の位置 [km]
    pc : (n, 3) Con2020 の足元の位置 [km] (pf と同じ衛星経度のグリッド。閉じた曲線になる)
    win: 最近点を探す衛星経度の範囲 ±win [deg]（折り返した別の枝を拾わないため）
    """
    s = 1.0 if north else -1.0

    def polar(p):                               # 極を中心にした投影（内外判定用）
        lat = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
        th = 90.0 - s*lat                       # 極からの余緯度 [deg]
        lon = np.arctan2(p[:, 1], p[:, 0])
        return np.stack([th*np.cos(lon), th*np.sin(lon)], axis=1)

    inside = Path(polar(pc)).contains_points(polar(pf))

    n = len(pc)
    w = int(round(win/dlonW))
    out = np.full(n, np.nan)
    for j in range(n):
        if not np.all(np.isfinite(pf[j])):
            continue
        idx = (j + np.arange(-w, w)) % n
        A, B = pc[idx], pc[(idx + 1) % n]
        d = B - A
        t = np.clip(np.sum((pf[j] - A)*d, axis=1) /
                    np.sum(d*d, axis=1), 0.0, 1.0)
        dist = np.linalg.norm(pf[j] - (A + t[:, None]*d), axis=1)
        out[j] = dist.min() if inside[j] else -dist.min()   # 内側にあれば正
    return out


UC = UniversalColor()
UC.set_palette()
F = ShareXaxis()
F.fontsize = 20
F.fontname = 'Liberation Sans Narrow'

F.set_figparams(nrows=2, figsize=(5.0, 5.5), dpi='XL')
F.initialize()
F.hspace = 0.2

F.panelname = panelname

xticks = np.arange(0, 360+1, 45)
xticklabels = np.arange(0, 360+1, 45, dtype=int)

F.set_xaxis(label=r'Moon System III longitude [$^\circ$W]',
            min=0.0, max=360.0,
            ticks=xticks,
            ticklabels=xticklabels,
            minor_num=3)
for i in range(2):
    F.set_yaxis(ax_idx=i, label='',
                min=-250.0, max=250,
                ticks=np.arange(-250, 250+1, 250),
                ticklabels=np.arange(-250, 250+1, 250),
                minor_num=5)
F.fig.supylabel(
    'Perpendicular distance from Con2020\nat 900 km altitude [km]',
    ha='center', x=-0.07, fontsize=F.fontsize
)

pos_f = out[900.0].reshape(len(lonW), len(MLTs), 2, 3)   # [衛星経度, MLT, 北南, xyz]
pos_c = out_con[900.0].reshape(len(lonW), 2, 3)          # [衛星経度, 北南, xyz]

colors = [UC.red, UC.blue, UC.green, UC.orange]
labels = ['0 MLT', '6 MLT', '12 MLT', '18 MLT']
for i in range(2):
    legend_handle = []
    ref = con_lat900_pc[:, i]                     # 6 MLT
    for k, lab in enumerate(labels):
        dkm = signed_dist_km(pos_f[:, k, i], pos_c[:, i], north=(i == 0),
                             win=20.0, dlonW=lonW[1] - lonW[0])
        line1, = F.ax[i].plot(lonW,
                              dkm,
                              color=colors[k], label=lab, zorder=0.1*k)
        if lab == '12 MLT':
            line2, = F.ax[i].plot(lonW,
                                  dkm,
                                  color=UC.lightgreen, alpha=0.25,
                                  linestyle=(0, (2, 2)), zorder=0.1*k+0.01)
            legend_handle += [(line1, line2)]
        elif lab == '18 MLT':
            line2, = F.ax[i].plot(lonW,
                                  dkm,
                                  color=UC.brown, alpha=0.2,
                                  linestyle=(0, (4, 4)), zorder=0.1*k+0.01)
            legend_handle += [(line1, line2)]
        else:
            legend_handle += [line1]
legend = F.legend(ax_idx=1,
                  handles=legend_handle,
                  labels=labels,
                  ncol=2, markerscale=1.0,
                  loc='upper right',
                  handlelength=1.3,
                  textcolor=False,
                  fontsize_scale=0.6,
                  handletextpad=0.3)
legend_shadow(legend=legend, fig=F.fig, ax=F.ax[1])
F.ax[0].set_title(TARGET_MOON+' footprint', weight='bold')

plt.savefig(
    'img/FP_'+TARGET_MOON[0:2]+'/fp_latitude_con_delta_vs_MLT.pdf',
    bbox_inches='tight'
)
