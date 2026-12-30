import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib.colors as mplcolors
import matplotlib.ticker as ptick
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from MyPlotRecipe.SharedX import ShareXaxis
from MyPlotRecipe.UniversalColor import UniversalColor
from MyPlotRecipe.legend_shadow import legend_shadow

import spiceypy as spice
import JupiterMag as jm
from CSField import CSField

UC = UniversalColor()
UC.set_palette()

F = ShareXaxis()
F.fontsize = 23
F.fontname = 'Liberation Sans Narrow'
F.set_default()

jm.Internal.Config(Model='jrm33', CartesianIn=True,
                   CartesianOut=True)
jm.Con2020.Config(equation_type='integral')


# ===========================================================
# CONSTANTS
# ===========================================================
MU0 = 4*np.pi*1E-7       # 真空中の透磁率 [H m-1]
AMU2KG = 1.66E-27        # [kg]
RJ = 71492.0E+3          # JUPITER RADIUS [m]


# ===========================================================
# CONFIGURE CSFIELD
# ===========================================================
csfield = CSField()
csfield.config()


# ===========================================================
# u(z)/u(0)
# ===========================================================
z_cs = np.linspace(-20, 20, 450)     # [RJ]
D_can = 3.6                         # [RJ]
D_fal = math.sqrt(5/3)*D_can
D_har = math.sqrt(12/(5*np.pi**2))*D_fal
u_can = np.ones(z_cs.size)
sel = np.abs(z_cs/D_can) > 1
u_can[sel] *= 0.0
u_fal = 1 - (z_cs/D_fal)**2
sel = np.abs(z_cs/D_fal) > 1
u_fal[sel] *= 0.0
u_har = (1/np.cosh(z_cs/D_har))**2


# ===========================================================
# External field (修正版)
# ===========================================================
rho_cs_target = 15.0                 # Target CS radial distance [RJ]
phi_cs_target = np.radians(90.0)      # Target CS azimuth angle [rad] (任意の角度で可)

# 1. CS 座標系上でサンプリング位置を構築
x_cs = rho_cs_target * math.cos(phi_cs_target) * np.ones_like(z_cs)
y_cs = rho_cs_target * math.sin(phi_cs_target) * np.ones_like(z_cs)
# z_cs は np.linspace(-20, 20, 400) のまま

R = csfield.R_sys3_2_cs()
RT = csfield.R_cs_2_sys3()

Brho0 = np.zeros(z_cs.size)
Brho1 = np.zeros(z_cs.size)
Brho1_c = np.zeros(z_cs.size)

for i in range(z_cs.size):
    # CS 座標 -> System III 座標へ変換
    pos_cs = np.array([x_cs[i], y_cs[i], z_cs[i]])
    pos_s3 = RT @ pos_cs   # (x_s3, y_s3, z_s3)

    # --------------------------------------------------------
    # JRM33 (JupiterMag) の計算
    # --------------------------------------------------------
    Bx0, By0, Bz0 = jm.Internal.Field(
        pos_s3[0], pos_s3[1], pos_s3[2]
    )       # [nT]

    # SIII 磁場ベクトル -> CS 磁場ベクトル変換
    B_vec_cs = R @ np.array([float(Bx0), float(By0), float(Bz0)])
    B_vec_cs *= 1E-9    # [T]

    # CS 座標系の動径成分 B_rho_cs への射影
    Brho0[i] = B_vec_cs[0] * \
        math.cos(phi_cs_target) + B_vec_cs[1] * math.sin(phi_cs_target)

    # --------------------------------------------------------
    # FALCON (CSField) の計算
    # output_coords='current sheet' を指定すると直接 CS 座標系の (B_rho, B_phi, B_z) を返します
    # --------------------------------------------------------
    B_rho_cs, B_phi_cs, B_z_cs = csfield.magnetic_field_v2(
        pos_s3[0], pos_s3[1], pos_s3[2], output_coords='current sheet'
    )
    Brho1[i] = B_rho_cs

    # --------------------------------------------------------
    # Con2020 (JupiterMag) の計算
    # --------------------------------------------------------
    Bx_s3, By_s3, Bz_s3 = jm.Con2020.Field(pos_s3[0], pos_s3[1], pos_s3[2])

    # SIII 磁場ベクトル -> CS 磁場ベクトル変換
    B_vec_cs = R @ np.array([float(Bx_s3), float(By_s3), float(Bz_s3)])
    B_vec_cs *= 1E-9    # [T]

    # CS 座標系の動径成分 B_rho_cs への射影
    Brho1_c[i] = B_vec_cs[0] * \
        math.cos(phi_cs_target) + B_vec_cs[1] * math.sin(phi_cs_target)

# Harris 解はそのまま
Brho1_har = np.tanh(z_cs / D_har)


# ===========================================================
# f_z(z)
# ===========================================================
u_fal_m = (3/(4*D_fal*RJ))*(1-(z_cs/D_fal)**2)    # [m-1]
sel = np.abs(z_cs/D_fal) > 1
u_fal_m[sel] *= 0.0
i_phi_fal = csfield.i_phi_profile(
    MLT=0.0,
    rho_cs=rho_cs_target,
)   # [A m-1]
f_z_fal = -i_phi_fal*u_fal_m*(Brho0+Brho1)

u_can_m = (1/(2*D_can*RJ))*np.ones(z_cs.size)
sel = np.abs(z_cs/D_can) > 1
u_can_m[sel] *= 0.0
i_phi_con20 = csfield.i_phi_Con20(
    rho_cs=rho_cs_target
)    # [A m-1]
f_z_can = -i_phi_con20*u_can_m*(Brho0+Brho1_c)


# ===========================================================
# f_z(z)/(i_phi*B0/D_fal) [無次元]
# f_z = -j_phi*B_rho^ext,  j_phi = i_phi*u(z)  (u は面積 1)
#   -> f_z/(i_phi*B0/D_fal) = -D_fal*u(z)*(B_rho^ext/B0)
# D_fal は 3 モデル共通の規格化に使う
# FALCON, Con2020: B0 は各モデルの B_rho^ext の最大値
# Harris: u = sech^2(z/L)/(2L), B_rho/B0 = tanh(z/L)  (i_phi, B0 の値は不要)
# Harris 解には内部磁場がないので Brho0 (JRM33) は含めない
# ===========================================================
# Con2020 の端の不連続を正しく積分するため、細かい格子で計算する
zf = np.linspace(-20, 20, 1500)     # [RJ]
uf_fal = np.where(np.abs(zf) <= D_fal,
                  (3/(4*D_fal))*(1-(zf/D_fal)**2), 0.0)           # [RJ-1]
uf_can = np.where(np.abs(zf) <= D_can, 1/(2*D_can), 0.0)          # [RJ-1]
uf_har = 1/(2*D_har*np.cosh(zf/D_har)**2)                         # [RJ-1]
f_z_fal = -D_fal*uf_fal*np.interp(zf, z_cs, Brho1/np.max(Brho1))
f_z_can = -D_fal*uf_can*np.interp(zf, z_cs, Brho1_c/np.max(Brho1_c))
f_z_har = -D_fal*uf_har*np.tanh(zf/D_har)
for name, f_ in (('FALCON', f_z_fal), ('Con2020', f_z_can)):
    print(name, 'f_z/(i_phi*B0/D), relative L2 to Harris: %.2f'
          % np.sqrt(np.sum((f_-f_z_har)**2)/np.sum(f_z_har**2)))


# ===========================================================
# PLOT
# ===========================================================
F = ShareXaxis()
F.fontsize = 21
F.fontname = 'Liberation Sans Narrow'

F.set_figparams(nrows=3, figsize=(5.2, 8.5), dpi='XL')
F.hspace = 0.18
F.initialize()

F.set_xaxis(label=r'$z_{\rm cs}/D$',
            min=-2.0, max=2.0,
            ticks=np.linspace(-2, 2, 5),
            ticklabels=np.linspace(-2, 2, 5),
            minor_num=4)
F.set_yaxis(ax_idx=0,
            label=r'$u(z_{\rm cs})/u(0)$',
            min=-0.05, max=1.05,
            ticks=np.arange(0, 1+0.1, 0.25),
            ticklabels=np.arange(0, 10+1, 2.5)/10,
            minor_num=5,)
F.set_yaxis(ax_idx=1,
            label=r'$B_{\rho_{\rm cs}}^{\rm ext}(z_{\rm cs})/B_0^{\rm ext}$',
            min=-1.08, max=1.08,
            ticks=np.arange(-1, 1+0.1, 0.5),
            ticklabels=np.arange(-10, 10+1, 5)/10,
            minor_num=5,)
F.set_yaxis(ax_idx=2,
            label=r'$f_{z_{\rm cs}}/(i_\varphi B_0^{\rm ext}/D)$',
            min=-0.701, max=0.701,
            ticks=np.arange(-5, 5+1, 5)/10,
            ticklabels=np.arange(-5, 5+1, 5)/10,
            minor_num=5,)

F.ax[0].plot(z_cs/D_fal, u_fal, linewidth=2.0,
             label='FALCON', zorder=2)
F.ax[0].plot(z_cs/D_fal, u_can, linewidth=2.0,
             linestyle=(0, (3, 1)), label='Con2020', zorder=1)
F.plot(ax=F.ax[0], x=z_cs/D_fal, y=u_har,
       color=UC.green,
       overlay=dict(color=UC.lightgreen, alpha=0.35, linestyle=(0, (4, 4))),
       linewidth=2.0,
       label='Harris model')

F.ax[1].plot(z_cs/D_fal, Brho1/np.max(Brho1), linewidth=2.0,
             label='FALCON', zorder=2)
F.ax[1].plot(z_cs/D_fal, Brho1_c/np.max(Brho1_c), linewidth=2.0,
             linestyle=(0, (3, 1)), label='Con2020', zorder=2)
F.plot(ax=F.ax[1], x=z_cs/D_fal, y=Brho1_har/np.max(Brho1_har),
       color=UC.green,
       overlay=dict(color=UC.lightgreen, alpha=0.35, linestyle=(0, (4, 4))),
       linewidth=2.0,
       label='Harris model')

F.ax[2].plot(zf/D_fal, f_z_fal, linewidth=2.0,
             label='FALCON', zorder=2)
F.ax[2].plot(zf/D_fal, f_z_can, linewidth=2.0,
             linestyle=(0, (3, 1)), label='Con2020', zorder=1)
F.plot(ax=F.ax[2], x=zf/D_fal, y=f_z_har,
       color=UC.green,
       overlay=dict(color=UC.lightgreen, alpha=0.35, linestyle=(0, (4, 4))),
       linewidth=2.0,
       label='Harris model')

for i in range(3):
    F.ax[i].axhline(y=0, linestyle=(0, (6, 3)),
                    linewidth=0.9, color=UC.gray, zorder=0.1)
    F.ax[i].axvline(x=0, linestyle=(0, (6, 3)),
                    linewidth=0.9, color=UC.gray, zorder=0.1)

F.ax[0].set_title(r'Compared with the Harris model', weight='bold')

legend = F.legend(ax_idx=1,
                  ncol=1, markerscale=1.5,
                  loc='lower right',
                  handlelength=1.6,
                  textcolor=False,
                  fontsize_scale=0.65,
                  handletextpad=0.4)
legend_shadow(legend=legend, fig=F.fig, ax=F.ax[0], d=0.7)

plt.savefig('img/harris_sheet/001.png', bbox_inches='tight')
