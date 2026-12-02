jm.Internal.Config(Model='jrm33', Degree=18, CartesianIn=True,
                   CartesianOut=True)
jm.Con2020.Config(equation_type='integral')
csfield.config(
    i_phi0=4.9213685925554586E-5,
    I_rho0=11.103883377723957,
    a0=3.46781481E-6,
    MLT0=0.52113394,
    a1=18.34895438,
    MLT1=20.0143857,
    b1=4.2518,
    MLTb=-0.2086,
)

# ===========================================================
# Create a grid
# ===========================================================
dusk_idx = np.where(JunoMLT_5_36 > 12.0)
d_rj = 0.5
grid_rho_cs = np.arange(1.0, 45.0+1, d_rj)
grid_z_cs = np.arange(-40.0, 15.0+1, d_rj)
RHO_CS, Z_CS = np.meshgrid(grid_rho_cs, grid_z_cs)   # shape (Nz, Nrho)
points = np.column_stack([
    rho_cs_5_36[dusk_idx],
    z_cs_5_36[dusk_idx]])  # shape (N, 2)


# ----------------------------------------------------------
# 1. 散布点 → 2D グリッドに補間
# ----------------------------------------------------------
def interp(values):
    grid = griddata(points, values, (RHO_CS, Z_CS), method='linear')
    grid_nn = griddata(points, values, (RHO_CS, Z_CS), method='nearest')
    mask = np.isnan(grid)
    grid[mask] = grid_nn[mask]
    return grid


# B^FACを補間
dBrho_cs_res_g = interp(Brho_cs_res_5_36[dusk_idx])
dBphi_cs_res_g = interp(Bphi_cs_res_5_36[dusk_idx])
dBz_cs_res_g = interp(Bz_cs_res_5_36[dusk_idx])

# B_rhoを補間 (total external field component)
dBrho_cs_g = interp(dBrho_cs_5_36[dusk_idx])
dBphi_cs_g = interp(dBphi_cs_5_36[dusk_idx])
dBz_cs_g = interp(dBz_cs_5_36[dusk_idx])

# カバレッジマスク
_ones = np.ones(len(rho_cs_5_36[dusk_idx]))
mask_coverage = griddata(points, _ones, (RHO_CS, Z_CS), method='linear')
outside_mask = np.isnan(mask_coverage)

# KDTreeマスク
tree = KDTree(np.column_stack([rho_cs_5_36[dusk_idx], z_cs_5_36[dusk_idx]]))
nn_dist, _ = tree.query(np.column_stack([RHO_CS.ravel(), Z_CS.ravel()]))
nn_dist_grid = nn_dist.reshape(RHO_CS.shape)
outside_mask = outside_mask | (nn_dist_grid > 0.5)

# 平滑化の前にマスク領域をnanに戻す
dBrho_cs_res_g[outside_mask] = np.nan
dBphi_cs_res_g[outside_mask] = np.nan
dBz_cs_res_g[outside_mask] = np.nan
dBrho_cs_g[outside_mask] = np.nan   # Total external field component
dBphi_cs_g[outside_mask] = np.nan   # Total external field component
dBz_cs_g[outside_mask] = np.nan     # Total external field component

# 各格子点から半径 r_count [RJ] 以内にある「異なる perijove」の数
r_count = 1.0  # 平滑化の σ と同程度
pj_sel = JunoPJ_5_36[dusk_idx]   # 各サンプルの perijove 番号(変数名は仮)
grid_pts = np.column_stack([RHO_CS.ravel(), Z_CS.ravel()])
neighbors = tree.query_ball_point(grid_pts, r=r_count)
n_pj = np.array(
    [len(np.unique(pj_sel[idx])) if len(idx) > 0 else 0 for idx in neighbors]
).reshape(RHO_CS.shape)


# ----------------------------------------------------------
# 2. 平滑化（マスク境界を考慮）
# ----------------------------------------------------------
smooth_sigma = 1.0 / d_rj


def smooth_with_mask(data, sigma, mask):
    data_filled = data.copy()
    data_filled[mask] = 0.0
    smoothed = gaussian_filter(data_filled, sigma=sigma)
    weight = np.ones_like(data)
    weight[mask] = 0.0
    weight_smoothed = gaussian_filter(weight, sigma=sigma)
    return np.where(weight_smoothed > 0.01, smoothed / weight_smoothed, 0.0)


dBrho_g = smooth_with_mask(dBrho_cs_res_g, smooth_sigma, outside_mask)
dBphi_g = smooth_with_mask(dBphi_cs_res_g, smooth_sigma, outside_mask)
dBz_g = smooth_with_mask(dBz_cs_res_g,   smooth_sigma, outside_mask)


# ----------------------------------------------------------
# 3. 数値微分: ∂/∂ρ, ∂/∂z  [nT/RJ]
# ----------------------------------------------------------
drho = np.gradient(grid_rho_cs)   # shape (Nrho,)
dz = np.gradient(grid_z_cs)     # shape (Nz,)

# np.gradient は各軸方向に微分: axis=1 → ρ方向, axis=0 → z方向
# dBphi_g: shape (Nz, Nrho)

# ∂(dBφ)/∂z  [nT/RJ]
ddBphi_dz = np.gradient(dBphi_g,  grid_z_cs,   axis=0)
# ∂(dBφ)/∂ρ  [nT/RJ]
ddBphi_drho = np.gradient(dBphi_g, grid_rho_cs, axis=1)
# ∂(ρ·dBφ)/∂ρ = dBφ + ρ·∂dBφ/∂ρ   [nT/RJ]
rho_ddBphi_drho = dBphi_g + RHO_CS * ddBphi_drho

# ∂(dBρ)/∂z  [nT/RJ]
ddBrho_dz = np.gradient(dBrho_g,  grid_z_cs,   axis=0)
# ∂(dBz)/∂ρ  [nT/RJ]
ddBz_drho = np.gradient(dBz_g,    grid_rho_cs, axis=1)


# ----------------------------------------------------------
# 4. 電流密度 J = rot(dB) / μ0   (軸対称仮定: ∂/∂φ = 0)
# ----------------------------------------------------------
# 単位変換: nT/RJ → T/m = nT/RJ * 1e-9 / (RJ_in_m)
# J [A/m²] = (1/μ0) * (nT/RJ) * 1e-9 / RJ_m
conv = 1E-9 / (RJ * MU0)   # [A/m² per (nT/RJ)]

# J_ρ = -(1/μ0) ∂(dBφ)/∂z
J_rho_grid = -ddBphi_dz * conv               # [A/m²]

# J_φ = (1/μ0) (∂dBρ/∂z - ∂dBz/∂ρ)
J_phi_grid = (ddBrho_dz - ddBz_drho) * conv  # [A/m²]

# J_z = (1/μ₀ρ) ∂(ρ·dBφ)/∂ρ
# ρ=0 の特異点を避ける (ρ > 0.5 RJ)
rho_safe = np.where(RHO_CS > 0.5, RHO_CS, 0.5)
J_z_grid = rho_ddBphi_drho / rho_safe * conv  # [A/m²]

# nA/m² に変換 (見やすい単位)
J_rho_grid *= 1E+9
J_phi_grid *= 1E+9
J_z_grid *= 1E+9


# ----------------------------------------------------------
# 5. 背景磁場方向 B̂ を取得して J∥ を計算
# ----------------------------------------------------------
jm.Internal.Config(Model='jrm33', Degree=18, CartesianIn=True,
                   CartesianOut=True)
csfield = CSField()
csfield.config(
    i_phi0=4.9213685925554586E-5,
    I_rho0=11.103883377723957,
    a0=3.46781481E-6,
    MLT0=0.52113394,
    a1=18.34895438,
    MLT1=20.0143857,
    b1=4.2518,
    MLTb=-0.2086,
)
Nz_g, Nrho_g = RHO_CS.shape
b_rho = np.zeros(RHO_CS.shape)
b_phi = np.zeros(RHO_CS.shape)
b_z = np.zeros(RHO_CS.shape)
B0_grid = np.zeros(RHO_CS.shape)

# R: SIII直交 → CS直交
theta_d = math.radians(csfield.theta_d_deg)
phi_d = math.radians(csfield.phi_d_deg)
R = np.array([
    [math.cos(theta_d)*math.cos(phi_d),  math.cos(theta_d)
     * math.sin(phi_d), -math.sin(theta_d)],
    [-math.sin(phi_d),
     math.cos(phi_d),                    0.0],
    [math.sin(theta_d)*math.cos(phi_d),  math.sin(theta_d)
     * math.sin(phi_d),  math.cos(theta_d)]
])

# RT: CS直交 → SIII直交 (Rの転置 = Rの逆行列、直交行列なので)
RT = R.T

phi_0 = math.radians(360.0-112.0)

for iz in range(Nz_g):
    for ir in range(Nrho_g):
        rho_0 = RHO_CS[iz, ir]
        z_0 = Z_CS[iz, ir]

        x_cs = rho_0 * math.cos(phi_0)
        y_cs = rho_0 * math.sin(phi_0)
        z_cs_val = z_0

        pos_siii = RT @ np.array([x_cs, y_cs, z_cs_val])
        x0, y0, z0 = pos_siii[0], pos_siii[1], pos_siii[2]

        try:
            Bx0, By0, Bz0 = jm.Internal.Field(x0, y0, z0)            # [nT]
            Bx1, By1, Bz1 = csfield.magnetic_field_v2(x0, y0, z0, 18.0)  # [T]

            Bx = (Bx0*1E-9)+Bx1     # [T]
            By = (By0*1E-9)+By1     # [T]
            Bz = (Bz0*1E-9)+Bz1     # [T]
            B0 = math.sqrt(Bx**2+By**2+Bz**2)      # [T]

            # SIII直交 → CS直交 (回転行列 R を適用)
            B_siii = np.array([Bx/B0, By/B0, Bz/B0])
            B_cs_cart = R @ B_siii   # CS直交成分

            # CS直交 → CS円柱 (phi_0 は CS座標でのφ角)
            B_rho_cs = B_cs_cart[0] * \
                math.cos(phi_0) + B_cs_cart[1]*math.sin(phi_0)
            B_phi_cs = -B_cs_cart[0] * \
                math.sin(phi_0) + B_cs_cart[1]*math.cos(phi_0)
            B_z_cs = B_cs_cart[2]

            b_rho[iz, ir] = B_rho_cs
            b_phi[iz, ir] = B_phi_cs
            b_z[iz, ir] = B_z_cs

            B0_grid[iz, ir] = B0

        except:
            b_rho[iz, ir], b_phi[iz, ir], b_z[iz, ir] = np.nan, np.nan, np.nan

J_para = J_rho_grid*b_rho + J_phi_grid*b_phi + J_z_grid*b_z

# データカバレッジ外をマスク
J_para[outside_mask] = np.nan
J_rho_grid[outside_mask] = np.nan
J_phi_grid[outside_mask] = np.nan
J_z_grid[outside_mask] = np.nan

J_para_1224 = J_para
RHO_CS_1224 = RHO_CS
Z_CS_1224 = Z_CS
J_rho_grid_1224 = J_rho_grid
J_phi_grid_1224 = J_phi_grid
J_z_grid_1224 = J_z_grid
dBrho_cs_res_g_1224 = dBrho_cs_res_g
dBphi_cs_res_g_1224 = dBphi_cs_res_g
dBz_cs_res_g_1224 = dBz_cs_res_g
dBrho_cs_g_1224 = dBrho_cs_g    # Total external field component
dBphi_cs_g_1224 = dBphi_cs_g    # Total external field component
dBz_cs_g_1224 = dBz_cs_g        # Total external field component
B0_grid_1224 = B0_grid
n_pj_1224 = n_pj


# 各格子の近傍(半径 1 RJ)にあるサンプルの |B^res| の上側四分位
Brho_s = np.abs(Brho_cs_res_5_36[dusk_idx])
Bz_s = np.abs(Bz_cs_res_5_36[dusk_idx])

q75_rho = np.array(
    [np.percentile(Brho_s[idx], 75) if len(idx) >
     0 else np.nan for idx in neighbors]
).reshape(RHO_CS.shape)
q75_z = np.array(
    [np.percentile(Bz_s[idx], 75) if len(idx) >
     0 else np.nan for idx in neighbors]
).reshape(RHO_CS.shape)

dphi = np.pi   # 12-24 MLT。0-6 MLT なら np.pi / 2

# 格子ごとの上限 [nA/m²](b̂ の向きによらない形)
dJ_bound = 2.0 * np.sqrt(q75_rho**2+q75_z**2)/(rho_safe*dphi)*conv*1E+9

# 上限を超える信号のある格子だけを残す
J_para_robust = np.where(np.abs(J_para) > dJ_bound, J_para, np.nan)
