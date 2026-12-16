import numpy as np
from numpy.polynomial import Polynomial
import scipy
import matplotlib.pyplot as plt

def F(theta, m):
    """
    Incomplete elliptic integral of first kind 
    """
    return(scipy.special.ellipkinc(theta, m))
def K(m):
    """
    Complete elliptic integral of first kind 
    """
    return(scipy.special.ellipk(m))
def Roots(coeff):
    p = Polynomial(coeff)
    return(p.roots())
def VietaFormula(root):
    """
	checks if u1+u2+u3 = 1/(2M)
    """
    return np.sum(root)
def m(root):
    return((root[1] - root[0])/(root[2] - root[0]))
def theta1(root):
    return np.arcsin(np.sqrt(-root[0]/(root[1]-root[0])))

def EandL(v,b):
    """
    Returns Energy and L per unit mass of test particle 
    """
    gamma = 1.0/np.sqrt(1-v**2)

    return (gamma, gamma*v*b)
def CalcCoef(M, v, b):
    """
    Returns from lowest to highest order polynomial coeff 
    """
    gamma = 1.0/np.sqrt(1.0 - v**2)
    return (1.0/b**2, 2.0*M/(gamma*v*b)**2, -1.0, 2.0*M)
def critImpact(v):
    s = np.sqrt(1.0 + 8.0*v**2)
    return (s+3)**(3/2)/(np.sqrt(2)*v*np.sqrt(s+1))
def DeflectionAngle(M, u, K, F, m, theta):
    return 2*np.sqrt(2/(M*(u[2]-u[0]))) * (K(m) - F(theta, m)) - np.pi

"""
v = 0.5
b = 10
if b <= critImpact(v):
    print("ERROR in b too small for v")
    exit()
M = 1
assert v < 1 and v > 0
assert M > 0

E, L = EandL(v,b)
coeff = CalcCoef(M, E, L)
roots = Roots(coeff)
k2 = m(roots)
Theta = theta1(roots)

a = DeflectionAngle(M, roots, K, F, k2, Theta)
"""

#Graph of non log heat map
"""
NumOfPoints = 1000
a = np.zeros((NumOfPoints, NumOfPoints))
aEL = np.zeros_like(a)
vsmall = 0.1
vrange = np.linspace(vsmall, 1, NumOfPoints, endpoint=False)
brange = np.linspace(critImpact(vsmall)+1.0, critImpact(1), NumOfPoints, endpoint=False)
M = 50
i = 0
for v in vrange:
    j = 0
    for b in brange:
        if b <= critImpact(v):
            a[i, j] = np.nan
            aEL[i, j] = np.nan
            j += 1
            continue
        coeff = CalcCoef(M, v, b)
        u = Roots(coeff)
        a[i, j] = (DeflectionAngle(M, u, K, F, m(u), theta1(u)))
        j += 1
    i += 1

V, B = np.meshgrid(vrange, brange)
aNorm = np.mod(a.T, 2*np.pi)

fig, ax = plt.subplots(figsize=(7, 5))
mesh = ax.pcolormesh(V, B, aNorm, cmap="viridis", shading="auto")
fig.colorbar(mesh, ax=ax, label="Angle")
plt.plot(vrange, critImpact(vrange), label="CritLine", color="red", linewidth=2)
ax.set_xlabel(r"v_0")
ax.set_ylabel("b")
ax.set_title("Deflection Angle vs b,v")
plt.legend()
plt.savefig("HeatMap.png")
plt.close()
"""

"""
NumOfPoints = 500
vsmall = 0.1
dmin, dmax = 1e-6, 100        # distance from crit line, in units of M

vrange = np.linspace(vsmall, 1, NumOfPoints, endpoint=False)
drange = np.logspace(np.log10(dmin), np.log10(dmax), NumOfPoints)

M = 1
a = np.full((NumOfPoints, NumOfPoints), np.nan)
n_complex = n_bad = 0

for i, v in enumerate(vrange):
    bcrit = critImpact(v)                  # in units of M
    for j, d in enumerate(drange):
        b = M * (bcrit + d)                # actual impact parameter
        u = np.asarray(Roots(CalcCoef(M, v, b)))

        if np.max(np.abs(u.imag)) > 1e-6 * np.max(np.abs(u)):
            n_complex += 1
            continue
        u = u.real

        try:
            a[i, j] = np.real(DeflectionAngle(M, u, K, F, m(u), theta1(u)))
        except Exception:
            n_bad += 1

V, D = np.meshgrid(vrange, drange, indexing="ij")
aNorm = np.ma.masked_invalid(np.mod(a, 2*np.pi))

fig, ax = plt.subplots(figsize=(7, 5))
mesh = ax.pcolormesh(V, D, aNorm, cmap="viridis", shading="auto")
fig.colorbar(mesh, ax=ax, label="Angle")
ax.set_yscale("log")
ax.set_xlabel(r"$v_0$")
ax.set_ylabel(r"$(b - b_{crit})/M$")
ax.set_title("Deflection Angle vs b, v (log distance from crit line)")
plt.savefig("HeatMap_log.png", dpi=300)
plt.close()
"""

from scipy.optimize import brentq


def ScatteringCrossSection(M, v, Theta,
                           dmin=1e-8,
                           derivative_step=1e-4):
    """
    Calculates the differential scattering cross section:

        dσ/dΩ = 1/sin(Theta) * sum_n b_n |db_n/dTheta|

    All branches satisfying:
        delta(b) = Theta + 2*pi*n
        delta(b) = 2*pi*n - Theta

    are included.

    The derivative is calculated using central finite differences
    in x = log((b-bcrit)/M).

    Returns dσ/dΩ in units of M^2.
    """

    bc = critImpact(v)

    # Evaluate the deflection angle using x = log(d),
    # where d = (b-bcrit)/M.
    def Delta(x):
        d = np.exp(x)
        b = M * (bc + d)

        u = np.asarray(Roots(CalcCoef(M, v, b)))

        if np.max(np.abs(u.imag)) > 1e-6 * np.max(np.abs(u)):
            raise ValueError("Complex polynomial roots")

        u = u.real

        return DeflectionAngle(
            M, u, K, F, m(u), theta1(u)
        )

    # Maximum deflection angle accessible at dmin.
    xmin = np.log(dmin)
    delta_max = Delta(xmin)

    if not np.isfinite(delta_max) or delta_max <= 0:
        return np.nan

    # Generate all possible positive deflection-angle branches.
    targets = []

    nmax = int(delta_max / (2*np.pi)) + 2

    for n in range(nmax + 1):

        target1 = Theta + 2*np.pi*n

        if 0 < target1 < delta_max:
            targets.append(target1)

        if n >= 1:
            target2 = 2*np.pi*n - Theta

            if 0 < target2 < delta_max:
                targets.append(target2)

    total = 0.0

    # Solve for each impact parameter.
    for target in targets:

        # Find an upper bracket where Delta(x) < target.
        xmax = np.log(max(1.0, bc))

        for _ in range(60):
            if Delta(xmax) < target:
                break
            xmax += np.log(2)

        else:
            continue

        # Solve Delta(x) = target.
        try:
            xroot = brentq(
                lambda x: Delta(x) - target,
                xmin,
                xmax,
                xtol=1e-11
            )

        except (ValueError, RuntimeError):
            continue

        d = np.exp(xroot)
        b = M * (bc + d)

        # Central finite difference:
        # dDelta/dx = [Delta(x+h)-Delta(x-h)]/(2h)
        h = derivative_step

        try:
            derivative_x = (
                Delta(xroot + h) - Delta(xroot - h)
            ) / (2*h)

            # Since db/dx = M*d:
            derivative_b = derivative_x / (M*d)

        except (ValueError, RuntimeError):
            continue

        if not np.isfinite(derivative_b) or abs(derivative_b) < 1e-14:
            continue

        # db/dTheta = 1/|dDelta/db|
        db_dTheta = 1.0 / abs(derivative_b)

        total += b * db_dTheta

    return total / np.sin(Theta)


def PlotScatteringCrossSection():

    # Black hole mass
    M = 1.0

    # Initial velocities
    velocities = [0.2, 0.5, 0.8, 0.95]

    # Scattering angle range (avoid the endpoints)
    NumOfTheta = 150

    ThetaRange = np.linspace(
        0.02,
        np.pi - 0.02,
        NumOfTheta
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    for v in velocities:

        sigma = np.zeros(NumOfTheta)

        print(f"Calculating v = {v}")

        for i, Theta in enumerate(ThetaRange):

            sigma[i] = ScatteringCrossSection(
                M, v, Theta
            )

        ax.plot(
            ThetaRange,
            sigma,
            label=fr"$v_0={v}$"
        )

    ax.set_xlabel(r"$\Theta$")
    ax.set_ylabel(r"$d\sigma/d\Omega\;[M^2]$")

    ax.set_title(
        "Differential Scattering Cross Section"
    )

    ax.set_yscale("log")

    ax.set_xlim(0, np.pi)

    ax.grid(True, which="both", alpha=0.3)

    ax.legend()

    plt.tight_layout()
    plt.savefig(
        "ScatteringCrossSection.png",
        dpi=300
    )
    plt.show()


# Run the calculation
#PlotScatteringCrossSection()


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm_mod


def PlotSchwarzschildSkyMapManyB(
        M=1.0,
        v0=0.5,
        theta_map=np.pi/3,
        b_min_factor=1.01,
        b_max_factor=4.0,
        n_rings=40,
        n_psi=500,
        log_b=True,
        cmap="viridis",
        filename="SchwarzschildSkyMapManyB.png"):

    """
    Left: impact plane, colored continuously by impact parameter b.
    Right: final celestial directions, colored by the same b.

    Schwarzschild case: a = 0.
    The undeflected direction is placed at (longitude, latitude) = (0, 0).
    """

    # --------------------------------------------------
    # 1. Critical impact parameter and b values
    # --------------------------------------------------

    bcrit = M * critImpact(v0)

    b_min = b_min_factor * bcrit
    b_max = b_max_factor * bcrit

    if log_b:
        b_values = np.geomspace(b_min, b_max, n_rings)
        norm = mcolors.LogNorm(b_min, b_max)
    else:
        b_values = np.linspace(b_min, b_max, n_rings)
        norm = mcolors.Normalize(b_min, b_max)

    cm = plt.get_cmap(cmap)

    psis = np.linspace(0, 2*np.pi, n_psi, endpoint=False)

    # --------------------------------------------------
    # 2. Incoming direction and impact-plane basis
    # --------------------------------------------------

    n = np.array([
        np.sin(theta_map),
        0.0,
        np.cos(theta_map)
    ])

    e1 = np.array([0.0, -1.0, 0.0])
    e2 = np.array([
        -np.cos(theta_map),
        0.0,
        np.sin(theta_map)
    ])

    # Celestial map basis:
    # x-axis points along the undeflected direction.
    map_x = n
    map_z = e2
    map_y = np.cross(map_z, map_x)

    # --------------------------------------------------
    # 3. Calculate final directions for every b and psi
    # --------------------------------------------------

    B, PSI = np.meshgrid(b_values, psis, indexing="ij")

    delta = np.empty(len(b_values))

    for i, b in enumerate(b_values):

        # Calculate polynomial roots
        coeff = CalcCoef(M, v0, b)
        u = np.asarray(Roots(coeff))

        # Check whether the roots are effectively real
        if np.max(np.abs(u.imag)) > 1e-6 * np.max(np.abs(u)):
            raise ValueError(
                f"Complex roots encountered for b={b}"
            )

        # Convert to real numbers before evaluating elliptic integrals
        u = u.real

        # Calculate elliptic-integral parameters
        mi = m(u)
        thetai = theta1(u)

        # Calculate deflection angle
        delta[i] = DeflectionAngle(
            M, u, K, F, mi, thetai
        )

    # Expand delta over all impact-plane angles
    delta = delta[:, None] * np.ones_like(PSI)

    # --------------------------------------------------
    # 4. Project onto the rotated celestial map
    # --------------------------------------------------
    # Incoming direction and impact-parameter basis
    n = np.array([np.sin(theta_map), 0.0, np.cos(theta_map)])

    e1 = np.array([0.0, -1.0, 0.0])
    e2 = np.array([-np.cos(theta_map), 0.0, np.sin(theta_map)])

    # Impact-parameter directions for every azimuth
    b_hat = (
        np.cos(PSI)[..., None] * e1
        + np.sin(PSI)[..., None] * e2
    )

    # Convert deflection angles into outgoing direction vectors
    outgoing = (
        np.cos(delta)[..., None] * n
        - np.sin(delta)[..., None] * b_hat
    )

    x = np.sum(outgoing * map_x, axis=-1)
    y = np.sum(outgoing * map_y, axis=-1)
    z = np.sum(outgoing * map_z, axis=-1)

    lon = np.degrees(np.arctan2(y, x))
    lat = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))

    # --------------------------------------------------
    # 5. Plot
    # --------------------------------------------------

    fig = plt.figure(figsize=(13, 6),constrained_layout=True)
    fig.set_constrained_layout_pads(
        w_pad=0.02,
        h_pad=0.02,
        wspace=0.05,
        hspace=0.05
    )
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1, 1],
    )

    # ---------------- LEFT: impact plane ----------------

    axL = fig.add_subplot(gs[0], projection="polar")

    mesh = axL.pcolormesh(
        PSI,
        B,
        B,
        cmap=cm,
        norm=norm,
        shading="auto"
    )

    # Captured region
    axL.fill_between(
        np.linspace(0, 2*np.pi, 300),
        0,
        bcrit,
        color="black"
    )

    axL.set_ylim(0, b_max)
    axL.set_title(
        "Impact plane\nblack = captured",
        pad=20
    )

    # ---------------- RIGHT: celestial sphere ----------------

    axR = fig.add_subplot(gs[1])

    # Connect points along each constant-b ring, avoiding longitude seam
    for i in range(B.shape[0]):

        lon_ring = lon[i, :]
        lat_ring = lat[i, :]

        # Find jumps across the +/-180 degree seam
        jumps = np.where(np.abs(np.diff(lon_ring)) > 180)[0]

        # Split the ring wherever a seam crossing occurs
        lon_segments = np.split(lon_ring, jumps + 1)
        lat_segments = np.split(lat_ring, jumps + 1)

        # Plot each segment separately
        for lon_seg, lat_seg in zip(lon_segments, lat_segments):
            axR.plot(
                lon_seg,
                lat_seg,
                color=cm(norm(B[i, 0])),
                linewidth=1,
                alpha=0.9
            )

    # Scatter avoids artificial connecting lines at the longitude seam.
    sky = axR.scatter(
        lon.ravel(),
        lat.ravel(),
        c=B.ravel(),
        cmap=cm,
        norm=norm,
        s=4,
        linewidths=0
    )

    # Undeflected direction: exactly the map origin
    axR.plot(0, 0, 'r*', markersize=16, markeredgecolor="black", label="Undeflected direction")

    # Incoming direction: antipode
    axR.plot([180, -180], [0, 0], 'ro', markersize=8, markeredgecolor="black", label="Incoming direction")

    axR.set_xlim(-180, 180)
    axR.set_ylim(-90, 90)
    axR.set_xlabel("Longitude (degrees)")
    axR.set_ylabel("Latitude (degrees)")
    axR.set_title("Final positions on celestial sphere")

    axR.set_xticks(np.arange(-180, 181, 45))
    axR.set_yticks(np.arange(-90, 91, 30))
    axR.grid(True, alpha=0.4)
    axR.legend(loc="upper right", bbox_to_anchor=(0.5, -0.22))

    # Shared color scale
    cbar = fig.colorbar(
        sky,
        ax=[axL, axR],
        shrink=0.85,
        pad=0.08
    )
    cbar.set_label(r"Impact parameter $b$")

    fig.suptitle(
        rf"Schwarzschild scattering: "
        rf"$M={M}$, $v_0={v0}$, "
        rf"$b_{{crit}}\approx{bcrit:.2f}$",
        fontsize=14
    )


    plt.savefig(filename, dpi=300, bbox_inches="tight")

PlotSchwarzschildSkyMapManyB(
    M=1.0,
    v0=0.5,
    theta_map=np.pi/3,
    n_rings=10,
    n_psi=100
)