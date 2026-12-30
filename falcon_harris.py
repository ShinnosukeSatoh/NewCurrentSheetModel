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
f_z_fal = i_phi_fal*u_fal_m*(Brho0+Brho1)

u_can_m = (1/(2*D_can*RJ))*np.ones(z_cs.size)
sel = np.abs(z_cs/D_can) > 1
u_can_m[sel] *= 0.0
i_phi_con20 = csfield.i_phi_Con20(
    rho_cs=rho_cs_target
)    # [A m-1]
f_z_can = i_phi_con20*u_can_m*(Brho0+Brho1_c)
print(np.max(f_z_can))


# ===========================================================
# PLOT
# ===========================================================
F = ShareXaxis()
F.fontsize = 21
F.fontname = 'Liberation Sans Narrow'

F.set_figparams(nrows=3, figsize=(5.5, 8.5), dpi='XL')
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
            ticks=np.arange(0, 1+0.1, 0.2),
            ticklabels=np.arange(0, 10+1, 2)/10,
            minor_num=2,)
F.set_yaxis(ax_idx=1,
            label=r'$B_{\rho_{\rm cs}}^{\rm ext}(z_{\rm cs})/B_0^{\rm ext}$',
            min=-1.08, max=1.08,
            ticks=np.arange(-1, 1+0.1, 0.5),
            ticklabels=np.arange(-10, 10+1, 5)/10,
            minor_num=2,)
F.set_yaxis(ax_idx=2,
            label=r'$f_{z_{\rm cs}}$ [$10^{-16}$ N m$^{-3}$]',
            min=-1, max=1,
            ticks=np.arange(-1, 1+0.1, 1),
            ticklabels=np.arange(-1, 1+0.1, 1),
            minor_num=2,)

F.ax[0].plot(z_cs/D_fal, u_fal, linewidth=2.0,
             label='FALCON', zorder=2)
F.ax[0].plot(z_cs/D_fal, u_can, linewidth=2.0,
             label='Con2020', zorder=1)
F.plot(ax=F.ax[0], x=z_cs/D_fal, y=u_har,
       color=UC.green,
       overlay=dict(color=UC.lightgreen, alpha=0.3, linestyle=(0, (4, 4))),
       linewidth=2.0,
       label='Harris model')

F.ax[1].plot(z_cs/D_fal, Brho1/np.max(Brho1), linewidth=2.0,
             label='FALCON', zorder=2)
F.ax[1].plot(z_cs/D_fal, Brho1_c/np.max(Brho1_c), linewidth=2.0,
             label='Con2020', zorder=2)
F.plot(ax=F.ax[1], x=z_cs/D_fal, y=Brho1_har/np.max(Brho1_har),
       color=UC.green,
       overlay=dict(color=UC.lightgreen, alpha=0.3, linestyle=(0, (4, 4))),
       linewidth=2.0,
       label='Harris model')

F.ax[2].plot(z_cs/D_fal, f_z_fal*1E+16, linewidth=2.0,
             label='FALCON', zorder=2)
F.ax[2].plot(z_cs/D_fal, f_z_can*1E+16, linewidth=1.0,
             label='Con2020', zorder=2)

for i in range(3):
    F.ax[i].axvline(x=0, linestyle=(0, (4, 4)),
                    linewidth=1.0, color=UC.gray, zorder=0.1)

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
