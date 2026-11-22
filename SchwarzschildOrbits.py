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
