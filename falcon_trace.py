"""falcon_trace.py

Vectorised FALCON field (CSField v2) + batched RK4 field-line tracer.

  - CSFieldVec(cs): wraps a configured CSField instance; .field(x, y, z, MLT)
    accepts numpy arrays (SIII right-handed, [RJ]) and returns (Bx, By, Bz) [T].
    Same equations as CSField._B_vector_cylindrical_v2 (verified to ~1e-15 rel).
  - trace_footprints(...): traces N field lines at once (each with its own MLT and
    direction) with arc-length RK4, and returns the exact crossing points of one
    or more geodetic altitudes (e.g. 900 km and 0 km) found by bisection.

Units: positions in RJ inside the tracer; outputs in km.
"""
import warnings

import numpy as np

MU0 = 4*np.pi*1E-7
RJ_M = 71492.0E+3          # [m]  (same as CSField.RJ)
RJ_KM = 71492.0            # equatorial radius [km]
RP_KM = 66854.0            # polar radius [km]


# ======================================================================
# Vectorised FALCON field
# ======================================================================
class CSFieldVec:
    def __init__(self, cs):
        """cs: a CSField instance on which .config(...) has been called."""
        self.R = cs.R_sys3_2_cs()
        self.RT = cs.R_cs_2_sys3()
        self.ck = np.asarray(cs.c_k_list, float)
        self.wk = np.asarray(cs.w_k_list, float)
        self.D0 = cs.D
        self.p5_test = getattr(cs, 'p5_test', False)
        self.I_rho0 = cs.I_rho0
        self.i_phi0 = cs.i_phi0
        self.a0, self.MLT0 = cs.a0, cs.MLT0
        self.a1, self.MLT1 = cs.a1, cs.MLT1
        self.b1 = cs.b1
        self.b_phs = np.radians(cs.MLTb*360.0/24.0)

    def rho_cs(self, x, y, z):
        """Cylindrical radius in the current-sheet frame [RJ] for SIII (x, y, z) [RJ]."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        z = np.asarray(z, float)
        R = self.R
        xc = R[0, 0]*x + R[0, 1]*y + R[0, 2]*z
        yc = R[1, 0]*x + R[1, 1]*y + R[1, 2]*z
        return np.hypot(xc, yc)

    def field(self, x, y, z, MLT):
        """x, y, z: arrays [RJ] (SIII RH). MLT: scalar or array [hr]. -> Bx, By, Bz [T]"""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        z = np.asarray(z, float)
        MLT = np.broadcast_to(np.asarray(MLT, float), x.shape)
        R, RT = self.R, self.RT

        xc = R[0, 0]*x + R[0, 1]*y + R[0, 2]*z
        yc = R[1, 0]*x + R[1, 1]*y + R[1, 2]*z
        zc = R[2, 0]*x + R[2, 1]*y + R[2, 2]*z
        rho = np.hypot(xc, yc)
        phi = np.arctan2(yc, xc)

        # no MLT dependence of D (FALCON, Dec 2026)
        D = np.full_like(x, self.D0)

        # LT angle for b_cross (CSField v2): RT @ (cs position) == (x, y, z)
        phi_sun = np.arctan2(y, x) - (MLT - 12.0)*np.pi/12.0
        cps, sps = np.cos(phi_sun), np.sin(phi_sun)
        sx = R[0, 0]*cps + R[0, 1]*sps
        sy = R[1, 0]*cps + R[1, 1]*sps
        MLT_rad = phi - np.arctan2(sy, sx) + np.pi

        I_rho = self.I_rho0 + self.a1*np.cos(np.pi*(MLT - self.MLT1)/12.0)
        i_phi = self.i_phi0 + self.a0*np.cos(np.pi*(MLT - self.MLT0)/12.0)
        # P5-like forced modulation (17%, 21 MLT) ! Not needed !
        # if self.p5_test:
        #     i_phi = self.i_phi0*(1.0 + 0.17*np.cos(np.pi*(MLT - 21.0)/12.0))

        az = np.abs(zc)
        sgn = np.sign(zc)
        inside = az <= D
        rho2 = rho*rho
        D3 = D**3

        Brho_in = np.zeros_like(x)
        Bz_in = np.zeros_like(x)
        Brho_out = np.zeros_like(x)
        Bz_out = np.zeros_like(x)
        with np.errstate(invalid='ignore', divide='ignore'):
            for c_k, w_k in zip(self.ck, self.wk):
                # |z| <= D
                C_p, C_m = c_k + zc, c_k - zc
                Z_p, Z_m = C_p + D, C_m + D
                R_p = np.sqrt(rho2 + Z_p**2)
                R_m = np.sqrt(rho2 + Z_m**2)
                R_0 = np.sqrt(rho2 + c_k**2)
                Brho_in += w_k*(R_p*(2*D - Z_p) - R_m*(2*D - Z_m) + 4*zc*R_0
                                - rho2*np.log((Z_p + R_p)/(Z_m + R_m)))
                Bz_in += w_k*(-R_p - R_m + (2*R_0**2 + D**2 - zc**2)/R_0
                              + C_p*np.log(Z_p + R_p) + C_m*np.log(Z_m + R_m)
                              - 2*c_k*np.log(c_k + R_0))
                # |z| > D
                Zp, Zm = c_k + az + D, c_k + az - D
                Rp = np.sqrt(rho2 + Zp**2)
                Rm = np.sqrt(rho2 + Zm**2)
                L = np.log((Zp + Rp)/(Zm + Rm))
                Brho_out += w_k*(Zp*Rm - Zm*Rp - rho2*L)
                Bz_out += w_k*((c_k + az)*L + Rm - Rp)

        Brho_in *= 3*MU0*i_phi/(8*rho*D3)
        Bz_in *= 3*MU0*i_phi/(4*D3)
        Brho_out *= sgn*3*MU0*i_phi/(8*rho*D3)
        Bz_out *= 3*MU0*i_phi/(4*D3)

        prof = zc*(3*D**2 - zc**2)/(2*D3)          # vertical profile inside
        Bphi_in = -prof*(MU0*I_rho)/(2*np.pi*rho*RJ_M)
        Bphi_out = -sgn*(MU0*I_rho)/(2*np.pi*rho*RJ_M)

        bc = np.where(inside, self.b1*prof, sgn*self.b1)   # b_cross magnitude
        cb, sb = np.cos(MLT_rad - self.b_phs), np.sin(MLT_rad - self.b_phs)

        Brho = np.where(inside, Brho_in, Brho_out) + bc*cb
        Bphi = np.where(inside, Bphi_in, Bphi_out) - bc*sb
        Bz = np.where(inside, Bz_in, Bz_out)

        cp, sp = np.cos(phi), np.sin(phi)
        Bxc = Brho*cp - Bphi*sp
        Byc = Brho*sp + Bphi*cp
        Bx = RT[0, 0]*Bxc + RT[0, 1]*Byc + RT[0, 2]*Bz
        By = RT[1, 0]*Bxc + RT[1, 1]*Byc + RT[1, 2]*Bz
        Bzz = RT[2, 0]*Bxc + RT[2, 1]*Byc + RT[2, 2]*Bz
        return Bx, By, Bzz


# ======================================================================
# Geodetic altitude on the oblate reference ellipsoid (vectorised)
# ======================================================================
def geodetic_alt_km(x, y, z, a=RJ_KM, b=RP_KM, n_iter=6):
    """x, y, z [km] -> geodetic (= planetographic) altitude [km]."""
    e2 = 1.0 - (b/a)**2
    p = np.hypot(x, y)
    lat = np.arctan2(z, p*(1.0 - e2))
    for _ in range(n_iter):
        s = np.sin(lat)
        N = a/np.sqrt(1.0 - e2*s*s)
        h = p*np.cos(lat) + z*s - a*np.sqrt(1.0 - e2*s*s)
        lat = np.arctan2(z, p*(1.0 - e2*N/(N + h)))
    s = np.sin(lat)
    return p*np.cos(lat) + z*s - a*np.sqrt(1.0 - e2*s*s)


# ======================================================================
# Batched RK4 tracer
# ======================================================================
def make_total_field(internal_field, csvec):
    """internal_field(x, y, z) [RJ] -> (Bx, By, Bz) [nT] (e.g. JupiterMag.Internal.Field
    configured with CartesianIn/Out=True). csvec: CSFieldVec or None (internal only).

    The returned function carries .csvec so that trace_footprints can check the
    start points against the current-sheet axis (rho_cs = 0)."""
    def total(x, y, z, MLT):
        B0x, B0y, B0z = internal_field(x, y, z)
        Bx, By, Bz = np.asarray(B0x)*1e-9, np.asarray(B0y) * \
            1e-9, np.asarray(B0z)*1e-9
        if csvec is not None:
            B1x, B1y, B1z = csvec.field(x, y, z, MLT)
            Bx, By, Bz = Bx + B1x, By + B1y, Bz + B1z
        return Bx, By, Bz                      # [T]
    total.csvec = csvec
    return total


def _fmt_idx(mask, nmax=10):
    i = np.nonzero(mask)[0]
    s = ', '.join(str(k) for k in i[:nmax])
    return s + (', ...' if i.size > nmax else '')


def trace_footprints(x0, y0, z0, MLT, ns, total_field,
                     alts_km=(900.0, 0.0), ds0_km=20000.0, p=3.0,
                     B_floor_nT=10.0, max_steps=40000, r_max=60.0, n_bisect=40,
                     rho_min=1e-6, return_rmax=False):
    """Trace N field lines simultaneously from (x0, y0, z0) [RJ].

    MLT : scalar or (N,) [hr] -- FALCON MLT applied along each line (local disc).
    ns  : +1 (along B) or -1 (against B), scalar or (N,).
    total_field(x, y, z, MLT) -> (Bx, By, Bz) [T], vectorised.
    alts_km : geodetic altitudes to record, in descending order.

    Step size: ds = ds0_km / log10(max(|B| [nT], B_floor_nT))**p.
        For |B| >= B_floor_nT this is the FASTERtrace law. Below B_floor_nT the
        step is held at its value at B_floor_nT, so ds never exceeds
        ds_max = ds0_km / log10(B_floor_nT)**p  (= ds0_km for the default 10 nT)
        and never diverges or turns negative in weak-field regions.

    Start points are validated; ValueError is raised if any start point
        - is not finite,
        - lies inside the planet (geodetic altitude < 0 km),
        - lies at or below the highest target altitude alts_km[0] (the tracer is
          for magnetosphere -> ionosphere/planet tracing only),
        - lies within rho_min [RJ] of the current-sheet axis (only checked when
          total_field comes from make_total_field with a CSFieldVec),
        - gives a non-finite or zero |B|.
    A line whose position becomes non-finite during tracing is stopped (NaN for
    the remaining altitudes) with a warning, so it does not run to max_steps.

    Returns dict {alt: (N, 3) array of footprint positions [km]} (NaN if not reached),
    and the number of RK4 steps taken by each line.
    If return_rmax is True, also returns the maximum radial distance [RJ] of each
    line, taken over the start point and the end point of every RK4 step (the
    resolution is therefore the local step size, <= ds_max).
    """
    r = np.stack([np.atleast_1d(np.asarray(x0, float)),
                  np.atleast_1d(np.asarray(y0, float)),
                  np.atleast_1d(np.asarray(z0, float))], axis=1).copy()
    N = r.shape[0]
    MLT = np.broadcast_to(np.asarray(MLT, float), (N,)).copy()
    ns = np.broadcast_to(np.asarray(ns, float), (N,)).copy()
    alts = np.asarray(alts_km, float)

    # ---------------- argument / start-point validation ----------------
    if alts.ndim != 1 or alts.size == 0:
        raise ValueError("alts_km must be a non-empty 1-D sequence")
    if np.any(np.diff(alts) >= 0):
        raise ValueError(f"alts_km must be strictly descending, got {alts_km}")
    if np.any(alts < 0):
        raise ValueError("alts_km must be >= 0 km")
    if not B_floor_nT > 1.0:
        raise ValueError(
            "B_floor_nT must be > 1 nT (log10 of the floor must be positive)")
    if not np.all(np.isin(ns, (-1.0, 1.0))):
        raise ValueError("ns must be +1 or -1")

    bad = ~np.isfinite(r).all(axis=1)
    if bad.any():
        raise ValueError(f"non-finite start point(s) at index {_fmt_idx(bad)}")

    alt0 = geodetic_alt_km(*(r*RJ_KM).T)
    bad = alt0 < 0.0
    if bad.any():
        raise ValueError(
            f"{bad.sum()} start point(s) inside the planet (geodetic altitude < 0 km) "
            f"at index {_fmt_idx(bad)}; min altitude = {alt0[bad].min():.1f} km")
    bad = alt0 <= alts[0]
    if bad.any():
        raise ValueError(
            f"{bad.sum()} start point(s) at or below the highest target altitude "
            f"({alts[0]:g} km) at index {_fmt_idx(bad)}; min altitude = "
            f"{alt0[bad].min():.1f} km. The tracer runs from the magnetosphere "
            f"toward the planet, so every start point must lie above all alts_km")

    csvec = getattr(total_field, 'csvec', None)
    if csvec is not None:
        rho0 = csvec.rho_cs(r[:, 0], r[:, 1], r[:, 2])
        bad = rho0 < rho_min
        if bad.any():
            raise ValueError(
                f"{bad.sum()} start point(s) on the current-sheet axis "
                f"(rho_cs < {rho_min:g} RJ) at index {_fmt_idx(bad)}")

    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        Bx0, By0, Bz0 = total_field(r[:, 0], r[:, 1], r[:, 2], MLT)
        B0 = np.sqrt(np.asarray(Bx0)**2 + np.asarray(By0)
                     ** 2 + np.asarray(Bz0)**2)
    bad = ~np.isfinite(B0) | (B0 <= 0.0)
    if bad.any():
        raise ValueError(
            f"{bad.sum()} start point(s) with non-finite or zero |B| at index {_fmt_idx(bad)}")

    # ---------------- initial state ----------------
    out = {a: np.full((N, 3), np.nan) for a in alts}
    nxt = np.zeros(N, int)                  # index of next altitude to record
    active = np.ones(N, bool)
    nsteps = np.zeros(N, int)
    lost = np.zeros(N, bool)
    # max radial distance along each line [RJ]
    rmax = np.linalg.norm(r, axis=1)
    logB_floor = np.log10(B_floor_nT)

    def direction(rr, mlt, s):
        Bx, By, Bz = total_field(rr[:, 0], rr[:, 1], rr[:, 2], mlt)
        B = np.sqrt(Bx*Bx + By*By + Bz*Bz)
        return (s/B)[:, None]*np.stack([Bx, By, Bz], axis=1), B

    def rk4(rr, h, mlt, s, k1=None):
        if k1 is None:
            k1, _ = direction(rr, mlt, s)
        k2, _ = direction(rr + 0.5*h[:, None]*k1, mlt, s)
        k3, _ = direction(rr + 0.5*h[:, None]*k2, mlt, s)
        k4, _ = direction(rr + h[:, None]*k3, mlt, s)
        return rr + (h[:, None]/6.0)*(k1 + 2*k2 + 2*k3 + k4)

    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        for _ in range(max_steps):
            idx = np.nonzero(active)[0]
            if idx.size == 0:
                break
            ra, ma, sa = r[idx], MLT[idx], ns[idx]
            k1, B = direction(ra, ma, sa)
            logB = np.maximum(np.log10(B*1e9), logB_floor)
            # [RJ], 0 < h <= ds_max
            h = (ds0_km/logB**p)/RJ_KM
            rn = rk4(ra, h, ma, sa, k1)
            nsteps[idx] += 1

            # lines that produced NaN/inf this step: stop them, do not update
            ok = np.isfinite(rn).all(axis=1)
            if not ok.all():
                lost[idx[~ok]] = True
                active[idx[~ok]] = False
                idx, ra, ma, sa, k1, h, rn = (idx[ok], ra[ok], ma[ok], sa[ok],
                                              k1[ok], h[ok], rn[ok])
                if idx.size == 0:
                    continue

            alt_new = geodetic_alt_km(*(rn*RJ_KM).T)
            # record every target altitude crossed during this step
            while True:
                tgt = np.full(idx.size, -np.inf)
                has = nxt[idx] < alts.size
                tgt[has] = alts[nxt[idx][has]]
                cross = has & (alt_new <= tgt)
                if not cross.any():
                    break
                c = np.nonzero(cross)[0]
                lo = np.zeros(c.size)
                hi = np.ones(c.size)
                r0c, hc, mc, sc, k1c, tc = ra[c], h[c], ma[c], sa[c], k1[c], tgt[c]
                # bisection on step fraction
                for _b in range(n_bisect):
                    mid = 0.5*(lo + hi)
                    rm = rk4(r0c, mid*hc, mc, sc, k1c)
                    above = geodetic_alt_km(*(rm*RJ_KM).T) > tc
                    lo = np.where(above, mid, lo)
                    hi = np.where(above, hi, mid)
                rf = rk4(r0c, 0.5*(lo + hi)*hc, mc, sc, k1c)
                for j, (gi, t) in enumerate(zip(idx[c], tc)):
                    out[t][gi] = rf[j]*RJ_KM
                nxt[idx[c]] += 1

            r[idx] = rn
            rn_abs = np.linalg.norm(rn, axis=1)
            rmax[idx] = np.maximum(rmax[idx], rn_abs)
            done = (nxt[idx] >= alts.size) | (rn_abs > r_max)
            active[idx[done]] = False

    if lost.any():
        warnings.warn(
            f"{lost.sum()} line(s) hit a non-finite field during tracing and were "
            f"stopped (index {_fmt_idx(lost)})", RuntimeWarning, stacklevel=2)
    if return_rmax:
        return out, nsteps, rmax
    return out, nsteps
