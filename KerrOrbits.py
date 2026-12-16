"""
KerrOrbits.py

Deflection of a massive test particle on an equatorial orbit around a Kerr
black hole (mass M, spin parameter a, G = c = 1).  Generalises SchwarzschildOrbits.py:
setting a = 0 reproduces the Schwarzschild result.

Two levels of generality live in this file
------------------------------------------
1. EQUATORIAL orbits (particle moves in the plane perpendicular to the spin axis):
   inputs (M, a, v, b).  Functions: DeflectionAngle, critImpact, equatorial_heatmap.
2. GENERAL (tilted, non-planar) orbits: inputs (M, a, v, b, psi_b, theta).
   Functions: ConservedQuantities, Scatter, Deflection3D, FinalSkyPosition, critImpact3D,
   impact_plane_map, plot_sky_map (rings of equal b -> final positions on the celestial sphere).
   The equatorial case is the slice theta = pi/2, psi_b = 0 (a>0 prograde) or pi (retrograde).

Conventions (equatorial part)
-----------------------------
* v : speed at infinity (0 < v < 1), b : impact parameter (same units as M)
* E = gamma, L = gamma*v*b  (per unit rest mass), L > 0 always
* a > 0  -> prograde orbit (particle co-rotates with the hole)
  a < 0  -> retrograde orbit (counter-rotating)
  |a| <= M for a black hole.
* Deflection angle = total change in phi  -  pi   (positive = bent towards the hole)

Physics
-------
With u = 1/r and x = L - a*E, the equatorial Kerr geodesic is

    dphi/du = (L - 2 M x u) / ( D(u) * sqrt(Q(u)) ),

    D(u) = 1 - 2 M u + a^2 u^2
    Q(u) = (E^2-1) + 2 M u + [a^2 (E^2-1) - L^2] u^2 + 2 M x^2 u^3

For a = 0:  D = 1-2Mu cancels against the numerator and you recover your
Schwarzschild cubic (divided by L^2).

For a != 0 the factor 1/D(u) turns the integral into one involving elliptic
integrals of the THIRD kind, so instead of K and F we integrate numerically.
The substitution u = u1 (1 - t^2) removes the inverse-square-root endpoint
singularity at the turning point u1, so the integrand is smooth on t in [0, 1].
"""

import numpy as np
from numpy.polynomial import Polynomial
from scipy.integrate import quad, solve_ivp
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm_mod


def EandL(v, b):
    """
    Returns Energy and L per unit mass of test particle
    """
    gamma = 1.0 / np.sqrt(1.0 - v**2)
    return gamma, gamma * v * b


def CalcCoef(M, a, v, b):
    """
    Coefficients of Q(u) from lowest to highest order (u^0 ... u^3).
    """
    E, L = EandL(v, b)
    x = L - a * E
    return (E**2 - 1.0,
            2.0 * M,
            a**2 * (E**2 - 1.0) - L**2,
            2.0 * M * x**2)


def Roots(coeff):
    return Polynomial(coeff).roots()


def TurningPoint(M, a, v, b):
    """
    Returns u1 = 1/r_min, the first turning point met when coming in from
    infinity, or None if the particle is captured (no turning point outside
    the horizon).
    """
    roots = Roots(CalcCoef(M, a, v, b))
    real = roots[np.abs(roots.imag) < 1e-9 / M].real
    positive = real[real > 0]
    if positive.size == 0:
        return None
    u1 = positive.min()
    # the turning point must lie OUTSIDE the horizon, otherwise the particle falls in
    if a**2 < M**2:
        r_plus = M + np.sqrt(M**2 - a**2)
        if u1 >= 1.0 / r_plus:
            return None
    return u1


def DeflectionAngle(M, a, v, b):
    """
    Deflection angle (radians). Returns nan if the particle is captured.
    """
    u1 = TurningPoint(M, a, v, b)
    if u1 is None:
        return np.nan

    E, L = EandL(v, b)
    x = L - a * E
    Q = Polynomial(CalcCoef(M, a, v, b))
    # Q(u) = (u1 - u) * S(u)  with S > 0 on [0, u1]
    S = -(Q // Polynomial([-u1, 1.0]))

    def integrand(t):
        u = u1 * (1.0 - t * t)
        D = 1.0 - 2.0 * M * u + a**2 * u**2
        return 2.0 * np.sqrt(u1) * (L - 2.0 * M * x * u) / (D * np.sqrt(S(u)))

    half, _ = quad(integrand, 0.0, 1.0, limit=200)
    return 2.0 * half - np.pi


def critImpact(M, a, v, rtol=1e-10):
    """
    Critical impact parameter (capture threshold) for speed v, found by
    bisection on 'does a turning point exist outside the horizon'.
    Reduces to your closed form when a = 0.
    """
    lo, hi = 1e-6 * M, 100.0 * M / v
    while TurningPoint(M, a, v, hi) is None:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if TurningPoint(M, a, v, mid) is None:
            lo = mid
        else:
            hi = mid
        if hi - lo < rtol * hi:
            break
    return hi


def equatorial_heatmap(M=1.0, a=0.9, NumOfPoints=200, vsmall=0.1,
                      filename="HeatMapKerr.png"):
    """Equatorial deflection heat map (the original b-v map, now for Kerr)."""
    assert M > 0
    assert abs(a) <= M, "|a| > M is a naked singularity, not handled here"

    vrange = np.linspace(vsmall, 1, NumOfPoints, endpoint=False)
    bcrit = np.array([critImpact(M, a, v) for v in vrange])
    brange = np.linspace(0.95 * bcrit.min(), bcrit.max() + 1.0 * M,
                         NumOfPoints, endpoint=False)

    defl = np.full((NumOfPoints, NumOfPoints), np.nan)
    for i, v in enumerate(vrange):
        for j, b in enumerate(brange):
            if b <= bcrit[i]:
                continue
            defl[i, j] = DeflectionAngle(M, a, v, b)

    V, B = np.meshgrid(vrange, brange)
    aNorm = np.mod(defl.T, 2 * np.pi)

    fig, ax = plt.subplots(figsize=(7, 5))
    mesh = ax.pcolormesh(V, B, aNorm, cmap="viridis", shading="auto")
    fig.colorbar(mesh, ax=ax, label="Angle (mod 2π)")
    ax.plot(vrange, bcrit, label="CritLine", color="red", linewidth=2)
    ax.set_xlabel(r"$v_0$")
    ax.set_ylabel("b")
    ax.set_title(f"Deflection Angle vs b,v  (M={M}, a={a})")
    ax.legend()
    plt.savefig(filename)
    plt.close()


# =============================================================================
#  GENERAL (non-equatorial) ORBITS
# =============================================================================
"""
Geometry / parameters
---------------------
Spin axis = +z.  The particle comes in from infinity with unit velocity
direction  n = (sin(theta), 0, cos(theta)), i.e. theta is the angle between the
incoming direction and the spin axis (theta = pi/2: the impact plane contains the
spin axis and the motion is "equatorial"-type; theta = 0: head-on along the axis).
Equivalently theta is the angle between the impact plane's NORMAL and the axis.
(If you prefer the angle between the impact plane itself and the axis, use
theta = pi/2 - that angle.)

The impact plane is perpendicular to n and passes through the hole.  Orthonormal basis
    e1 = (0, -1, 0)                  (horizontal direction in the plane)
    e2 = (-cos(theta), 0, sin(theta)) ("up" direction in the plane, e2_z >= 0)
and the impact vector is  b_vec = b (cos(psi_b) e1 + sin(psi_b) e2).
psi_b = 0 with theta = pi/2 is the prograde equatorial orbit, psi_b = pi retrograde.

Conserved quantities (read off in the flat region at infinity, p = gamma v)
    E   = gamma
    L_z = p b cos(psi_b) sin(theta)
    Q   = p^2 [ b^2 (1 - cos^2(psi_b) sin^2(theta)) - a^2 cos^2(theta) ]     (Carter)

Equations of motion in Mino time lambda (d lambda = d tau / Sigma):
    (dr/dlambda)^2   = R(r)
    (dmu/dlambda)^2  = Q - (Q + L_z^2 - a^2 p^2) mu^2 - a^2 p^2 mu^4,   mu = cos(theta_BL)
    dphi/dlambda     = a (2 M E r - a L_z)/Delta  +  L_z / sin^2(theta_BL)
with
    R(r) = [E(r^2+a^2) - a L_z]^2 - Delta [r^2 + Q + (L_z - aE)^2]

Numerical strategy
------------------
* Radial part (u = 1/r):  total Mino time  Lambda = 2 int_0^{u1} du / sqrt(Qu(u)),
  and the radial contribution to phi,  Phi_r = 2 int_0^{u1} a u (2ME - a L_z u)/(D sqrt(Qu)) du,
  where Qu = R/r^4 is a quartic in u.  Same u = u1 (1 - t^2) trick as the equatorial code.
* Angular part: the (theta, phi) motion is a particle moving on the unit sphere in the
  potential  W = -a^2 p^2 z^2 / 2  (z = cos theta_BL) with "time" lambda.  It is integrated
  in CARTESIAN components with an ODE, so there are no coordinate singularities at the
  poles even for orbits that pass over the axis.
* The a(2MEr - aL_z)/Delta part of dphi/dlambda only rotates the whole picture about z
  (it commutes with the sphere motion), so it is added at the end as a rotation by Phi_r.
* The outgoing direction of motion is the final position direction on the sphere.
"""


def ImpactPlaneBasis(theta):
    """n (incoming direction), e1, e2 spanning the impact plane (see conventions above)."""
    n = np.array([np.sin(theta), 0.0, np.cos(theta)])
    e1 = np.array([0.0, -1.0, 0.0])
    e2 = np.array([-np.cos(theta), 0.0, np.sin(theta)])
    return n, e1, e2


def ConservedQuantities(a, v, b, psi_b, theta):
    """
    Returns (E, L_z, Q) per unit rest mass from the impact-plane parameters.
    """
    gamma = 1.0 / np.sqrt(1.0 - v**2)
    p = gamma * v
    Lz = p * b * np.cos(psi_b) * np.sin(theta)
    Q = p**2 * (b**2 * (1.0 - np.cos(psi_b)**2 * np.sin(theta)**2)
                - a**2 * np.cos(theta)**2)
    # kill round-off such as cos(pi/2) ~ 6e-17: a tiny u^4 coefficient ruins the root finder
    if abs(Q) < 1e-12 * p**2 * (b**2 + a**2):
        Q = 0.0
    return gamma, Lz, Q


def RadialCoef(M, a, E, Lz, Q):
    """
    Coefficients (lowest to highest order, u^0..u^4) of  R(r)/r^4  as a polynomial in u = 1/r.
    """
    K = Q + (Lz - a * E)**2
    return (E**2 - 1.0,
            2.0 * M,
            a**2 * (E**2 - 1.0) - Lz**2 - Q,
            2.0 * M * K,
            -a**2 * Q)


def RadialTurningPoint(M, a, E, Lz, Q):
    """
    u1 = 1/r_min (smallest positive real root of R/r^4) or None if the particle is captured.
    """
    roots = Roots(RadialCoef(M, a, E, Lz, Q))
    real = roots[np.abs(roots.imag) < 1e-9 / M].real
    positive = real[real > 0]
    if positive.size == 0:
        return None
    u1 = positive.min()
    if a**2 < M**2:
        r_plus = M + np.sqrt(M**2 - a**2)
        if u1 >= 1.0 / r_plus:
            return None
    return u1


def RadialIntegrals(M, a, E, Lz, Q):
    """
    Returns (Lambda, Phi_r): total Mino time of the whole encounter and the radial
    contribution to the azimuth.  None if captured.
    """
    u1 = RadialTurningPoint(M, a, E, Lz, Q)
    if u1 is None:
        return None
    poly = Polynomial(RadialCoef(M, a, E, Lz, Q))
    S = -(poly // Polynomial([-u1, 1.0]))      # poly(u) = (u1 - u) S(u),  S > 0 on [0, u1]

    def lam_integrand(t):
        return 1.0 / np.sqrt(S(u1 * (1.0 - t * t)))

    def phi_integrand(t):
        u = u1 * (1.0 - t * t)
        D = 1.0 - 2.0 * M * u + a**2 * u**2
        return a * u * (2.0 * M * E - a * Lz * u) / (D * np.sqrt(S(u)))

    I_lam, _ = quad(lam_integrand, 0.0, 1.0, limit=200)
    I_phi, _ = quad(phi_integrand, 0.0, 1.0, limit=200)
    pref = 4.0 * np.sqrt(u1)
    return pref * I_lam, pref * I_phi


def Scatter(M, a, v, b, psi_b, theta):
    """
    Unit vector of the OUTGOING direction of motion (spin axis = z, incoming direction
    n = (sin theta, 0, cos theta)).  Returns None if the particle is captured.
    """
    E, Lz, Q = ConservedQuantities(a, v, b, psi_b, theta)
    res = RadialIntegrals(M, a, E, Lz, Q)
    if res is None:
        return None
    Lam, Phi_r = res

    p = E * v
    n, e1, e2 = ImpactPlaneBasis(theta)
    b_vec = b * (np.cos(psi_b) * e1 + np.sin(psi_b) * e2)

    # Sphere motion:  r'' = -(C + k z^2) r + k z (zhat - z r),  r(0) = -n,  r'(0) = p * b_vec
    C = Q + Lz**2
    k = (a * p)**2
    zhat = np.array([0.0, 0.0, 1.0])

    def rhs(lam, y):
        r, w = y[:3], y[3:]
        z = r[2]
        return np.concatenate((w, -(C + k * z * z) * r + k * z * (zhat - z * r)))

    y0 = np.concatenate((-n, p * b_vec))
    sol = solve_ivp(rhs, (0.0, Lam), y0, method="DOP853", rtol=1e-12, atol=1e-13)
    r_f = sol.y[:3, -1]
    r_f = r_f / np.linalg.norm(r_f)

    # rotate about z by the radial contribution to phi
    c, s = np.cos(Phi_r), np.sin(Phi_r)
    return np.array([c * r_f[0] - s * r_f[1], s * r_f[0] + c * r_f[1], r_f[2]])


def Deflection3D(M, a, v, b, psi_b, theta):
    """
    Returns (Theta, chi) or (nan, nan) if captured.
      Theta : angle between incoming and outgoing directions, in [0, pi]
      chi   : direction of the deflection inside the impact plane, measured from e1
              (for a = 0 the particle is bent towards the hole:  chi = psi_b + pi;
               chi - (psi_b + pi) is the out-of-plane twist caused by the spin)
    """
    out = Scatter(M, a, v, b, psi_b, theta)
    if out is None:
        return np.nan, np.nan
    n, e1, e2 = ImpactPlaneBasis(theta)
    Theta = np.arctan2(np.linalg.norm(np.cross(n, out)), n @ out)
    chi = np.arctan2(out @ e2, out @ e1)
    return Theta, chi


def FinalSkyPosition(M, a, v, b, psi_b, theta, phi_n=0.0):
    """
    Final location of the particle on the celestial sphere: (theta_f, phi_f), the polar
    angle from the spin axis (0..pi) and azimuth (0..2pi) of the direction in which it
    escapes to infinity.  Returns (nan, nan) if the particle is captured.

    phi_n : azimuth of the horizontal part of the INCOMING velocity direction n.  By
            axisymmetry the physics doesn't depend on it, it only rotates the picture
            about the spin axis.  With phi_n = 0 the particle starts on the sky at
            (theta_i, phi_i) = (pi - theta, pi), i.e. at position direction -n.
    """
    out = Scatter(M, a, v, b, psi_b, theta)
    if out is None:
        return np.nan, np.nan
    theta_f = np.arccos(np.clip(out[2], -1.0, 1.0))
    phi_f = (np.arctan2(out[1], out[0]) + phi_n) % (2.0 * np.pi)
    return theta_f, phi_f


def SkyMapData(M, a, v, theta, b_values, psi_values, phi_n=0.0):
    """
    Final sky positions for a grid of impact parameters.
    Returns (theta_f, phi_f), both shaped (len(b_values), len(psi_values)); nan = captured.
    """
    th_f = np.full((len(b_values), len(psi_values)), np.nan)
    ph_f = np.full_like(th_f, np.nan)
    for i, b in enumerate(b_values):
        for j, psi in enumerate(psi_values):
            th_f[i, j], ph_f[i, j] = FinalSkyPosition(M, a, v, b, psi, theta, phi_n)
    return th_f, ph_f


def _break_at_seam(lon, lat):
    """Insert nans where a curve jumps across the +-pi edge of the map (so no line is drawn across it)."""
    jumps = np.where(np.abs(np.diff(lon)) > np.pi)[0]
    return np.insert(lon, jumps + 1, np.nan), np.insert(lat, jumps + 1, np.nan)


def plot_sky_map(M=1.0, a=0.9, v=0.6, theta=np.pi / 3, b_min=None, b_max=None,
                 n_rings=15, n_psi=120, log_b=True, projection="mollweide",
                 phi_n=0.0, full_rings=True, cmap="viridis", filename="SkyMap.png"):
    """
    Left : the impact plane, coloured in rings of equal b (black = captured).
    Right: where those same particles end up on the celestial sphere, drawn on a flat map.
           Every ring of the impact plane becomes one closed curve, same colour.

    Map conventions
    ---------------
    latitude  = 90 deg - theta_f   (north pole = spin axis direction, +z)
    longitude = phi_f              (increases to the right, centred on phi = 0)
    star      = where an UNdeflected particle would end up (direction n)
    circle    = where the particle comes in from (direction -n)
    For a = 0 every ring maps to a perfect circle around the star.

    projection : "mollweide" (equal area), "hammer", "aitoff", "lambert",
                 or "equirectangular" (plain lon/lat rectangle, in degrees).
    b_min, b_max : ring range.  By default b_max = 4x the largest capture threshold and
                 b_min depends on full_rings:
    full_rings : True  -> b_min = 1.05 x the LARGEST capture threshold (over psi_b), so every
                          point of every ring scatters and the rings stay clean closed curves.
                 False -> b_min = the SMALLEST capture threshold.  Because the capture region of
                          a spinning hole is off-centre, the inner rings are then partly captured
                          (gaps) and the surviving points are barely-escaping orbits that wind many
                          times round the hole, so they land all over the sky (physical, but messy).
    log_b : space the rings logarithmically in b (most of the interesting
            structure is near the capture edge).
    phi_n : azimuth of the incoming direction (just rotates the picture about the axis).
    """
    psis = np.linspace(0.0, 2.0 * np.pi, n_psi, endpoint=False)

    if b_min is None or b_max is None:
        crits = [critImpact3D(M, a, v, p, theta) for p in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        if b_min is None:
            b_min = 1.05 * max(crits) if full_rings else min(crits)
        if b_max is None:
            b_max = 4.0 * max(crits)
    b_values = np.geomspace(b_min, b_max, n_rings) if log_b else np.linspace(b_min, b_max, n_rings)

    th_f, ph_f = SkyMapData(M, a, v, theta, b_values, psis, phi_n)
    captured = np.isnan(th_f)

    norm = mcolors.LogNorm(b_values[0], b_values[-1]) if log_b else mcolors.Normalize(b_values[0], b_values[-1])
    cm = plt.get_cmap(cmap)

    fig = plt.figure(figsize=(16, 6.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.7], wspace=0.12 if projection != "equirectangular" else 0.25)

    # ---------------- left: impact plane in rings of equal b ----------------
    axL = fig.add_subplot(gs[0], projection="polar")
    ring_colour = np.tile(b_values[:, None], (1, n_psi))
    axL.pcolormesh(psis, b_values, ring_colour, cmap=cm, norm=norm, shading="nearest")
    axL.pcolormesh(psis, b_values, np.ma.masked_where(~captured, np.ones_like(th_f)),
                   cmap=mcolors.ListedColormap(["black"]), shading="nearest")
    axL.fill_between(np.linspace(0, 2 * np.pi, 200), 0, 0.97 * b_values[0], color="black")
    axL.set_ylim(0, b_values[-1])
    axL.set_title("Impact plane  (angle = $\\psi_b$ from $e_1$, radius = b)\nblack = captured", pad=18)

    # ---------------- right: celestial sphere ----------------
    geo = projection != "equirectangular"
    axR = fig.add_subplot(gs[1], projection=projection if geo else None)
    k = 1.0 if geo else 180.0 / np.pi            # radians for geographic axes, degrees otherwise
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi

    lat = np.pi / 2 - th_f
    lon = wrap(ph_f)
    for i, b in enumerate(b_values):
        lo = np.append(lon[i], lon[i, 0])        # close the ring
        la = np.append(lat[i], lat[i, 0])
        lo, la = _break_at_seam(lo, la)
        axR.plot(lo * k, la * k, "-", color=cm(norm(b)), lw=1.4)
        axR.plot(lon[i] * k, lat[i] * k, ".", color=cm(norm(b)), ms=3)

    lat0, lon0 = np.pi / 2 - theta, wrap(phi_n)                  # undeflected exit direction n
    axR.plot(lon0 * k, lat0 * k, "*", color="red", ms=15, mec="black", label="undeflected direction", zorder=5)
    lon1 = wrap(phi_n + np.pi)                                   # where the particle came from (-n)
    for lo in {lon1, -lon1} if abs(abs(lon1) - np.pi) < 1e-9 else {lon1}:
        axR.plot(lo * k, -lat0 * k, "o", mfc="none", mec="red", ms=11, mew=2, label="incoming from", zorder=5)
    axR.grid(True, alpha=0.4)
    axR.tick_params(labelsize=8)
    if geo:
        axR.set_xticks(np.radians(np.arange(-120, 121, 60)))
        axR.set_yticks(np.radians(np.arange(-60, 61, 30)))
    if not geo:
        axR.set_xlim(-180, 180)
        axR.set_ylim(-90, 90)
        axR.set_xlabel(r"$\phi_f$ (deg)")
        axR.set_ylabel(r"$90^\circ-\theta_f$ (deg)")
    h, l = axR.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    axR.legend(uniq.values(), uniq.keys(), loc="lower center", bbox_to_anchor=(0.5, -0.12 if geo else -0.2), ncol=2, frameon=False)
    axR.set_title("Final position on the celestial sphere", pad=18)

    sm = cm_mod.ScalarMappable(norm=norm, cmap=cm)
    fig.colorbar(sm, ax=[axL, axR], label="impact parameter b", shrink=0.7, pad=0.03)
    fig.suptitle(f"M={M}, a={a}, v={v}, theta={theta:.3f}", y=0.98)
    plt.savefig(filename, bbox_inches="tight")
    plt.close()


def critImpact3D(M, a, v, psi_b, theta, rtol=1e-8):
    """
    Capture threshold b_crit(v, psi_b, theta), by bisection on 'is the particle captured?'.
    """
    def captured(b):
        E, Lz, Q = ConservedQuantities(a, v, b, psi_b, theta)
        return RadialTurningPoint(M, a, E, Lz, Q) is None

    lo, hi = 1e-6 * M, 100.0 * M / v
    while captured(hi):
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if captured(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < rtol * hi:
            break
    return hi


def impact_plane_map(M=1.0, a=0.9, v=0.6, theta=np.pi / 3, N=60, bmax=20.0,
                     filename="ImpactPlaneMap.png"):
    """
    Two maps over the impact plane (axes = components of b_vec along e1, e2):
      left : deflection angle Theta
      right: out-of-plane twist  chi - (psi_b + pi)  wrapped to (-pi, pi]  (zero for a = 0)
    Black = captured.   Cost: N^2 ODE solves.
    """
    xs = np.linspace(-bmax * M, bmax * M, N)
    Th = np.full((N, N), np.nan)
    Tw = np.full((N, N), np.nan)
    for i, by in enumerate(xs):          # e2 component  (rows)
        for j, bx in enumerate(xs):      # e1 component  (columns)
            b = np.hypot(bx, by)
            if b == 0.0:
                continue
            psi = np.arctan2(by, bx)
            Theta, chi = Deflection3D(M, a, v, b, psi, theta)
            Th[i, j] = Theta
            Tw[i, j] = (chi - (psi + np.pi) + np.pi) % (2 * np.pi) - np.pi

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, label, cmap in ((axs[0], Th, "Deflection angle Θ", "viridis"),
                                  (axs[1], Tw, "Out-of-plane twist", "RdBu")):
        ax.set_facecolor("black")
        mesh = ax.pcolormesh(xs, xs, data, cmap=cmap, shading="auto")
        fig.colorbar(mesh, ax=ax, label=label)
        ax.set_xlabel(r"$b\cos\psi_b$  (along $e_1$)")
        ax.set_ylabel(r"$b\sin\psi_b$  (along $e_2$, towards spin axis)")
        ax.set_aspect("equal")
    fig.suptitle(f"M={M}, a={a}, v={v}, theta={theta:.3f}")
    plt.savefig(filename)
    plt.close()



if __name__ == "__main__":
    #equatorial_heatmap(M=1.0, a=0.9, NumOfPoints=200)
    #impact_plane_map(M=1.0, a=0.9, v=0.6, theta=np.pi / 3, N=60)
    plot_sky_map(M=1.0, a=-0.9, v=0.6, theta=np.pi/3,
             n_rings=15, n_psi=120, projection="equirectangular")