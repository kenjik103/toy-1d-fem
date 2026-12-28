from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np


def make_mesh(n: int) -> np.ndarray:
    return np.linspace(0, 1, n + 1)

def element_stiffness(xa : float, xb : float, c : float) -> np.ndarray:
    h = xb - xa
    return (c / h) *  np.array([[1, -1], [-1, 1]])

# assumes f is smooth on each element
def element_load(xa : int, xb : int, f : Callable[[np.ndarray], np.ndarray], n:int=3) -> np.ndarray:
    h = xb - xa
    xi, w = np.polynomial.legendre.leggauss(n)   # points, weights on [-1, 1]
    xq = (xa + xb)/2 + (h/2)*xi                  # map onto [xa, xb]
    phi_left  = (xb - xq) / h
    phi_right = (xq - xa) / h
    fq = f(xq)
    return (h/2) * np.array([np.sum(w*fq*phi_left),
                             np.sum(w*fq*phi_right)])

def assemble(x: np.ndarray, c: float, f: Callable[[np.ndarray], np.ndarray])  -> tuple[np.ndarray, np.ndarray]:
    N = len(x) - 1                     # number of elements
    K = np.zeros((N + 1, N + 1))       # one row per node
    F = np.zeros(N + 1)

    for i in range(N):
        xa, xb = x[i], x[i + 1]
        K[i:i+2, i:i+2] += element_stiffness(xa, xb, c)
        F[i:i+2]        += element_load(xa, xb, f)
    return K, F


def apply_bc(K : np.ndarray, F : np.ndarray, ua: float, ub : float) -> tuple[np.ndarray, np.ndarray]:
    K_int = K[1:-1, 1:-1]
    F_int = F[1:-1] - ua * K[1:-1, 0] - ub * K[1:-1, -1]     # move known values over
    return K_int, F_int

def solve(x: np.ndarray, c: float, f: Callable[[np.ndarray], np.ndarray], ua: float, ub: float) -> np.ndarray:
    K, F = assemble(x, c, f)
    K_int, F_int = apply_bc(K, F, ua, ub)
    U_int = np.linalg.solve(K_int, F_int)
    return np.concatenate(([ua], U_int, [ub]))

def error(x: np.ndarray, U: np.ndarray,
    u: Callable[[np.ndarray], np.ndarray],
    du: Callable[[np.ndarray], np.ndarray], n:int=5) -> tuple[float, float]:
    xi, w = np.polynomial.legendre.leggauss(n)
    L2_sq, slope_sq = 0.0, 0.0
    for i in range(len(x) - 1):
        xa, xb = x[i], x[i + 1]
        h = xb - xa
        xq = (xa + xb)/2 + (h/2)*xi                       # Gauss points on this element
        uh  = (U[i]*(xb - xq) + U[i+1]*(xq - xa)) / h     # straight line between nodes
        duh = (U[i+1] - U[i]) / h                         # its slope
        L2_sq    += (h/2) * np.sum(w * (u(xq)  - uh )**2)
        slope_sq += (h/2) * np.sum(w * (du(xq) - duh)**2)
    return np.sqrt(L2_sq), np.sqrt(slope_sq)

def plot_solution(x, U, u, du, title=""):
    """Plot exact u vs FEM u_h (top) and their slopes (bottom)."""
    L2_err, slope_err = error(x, U, u, du)

    xf = np.linspace(0, 1, 1000)               # fine grid for smooth curves
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

    ax1.plot(xf, u(xf), label="exact u")
    ax1.plot(x, U, "o-", label="FEM u_h")      # straight lines between nodes = hats
    ax1.set_ylabel("value")
    ax1.set_title(f"L2 error = {L2_err:.2e}")
    ax1.legend()

    ax2.plot(xf, du(xf), label="exact u'")
    ax2.stairs(np.diff(U) / np.diff(x), x, label="FEM u_h'")   # flat on each element
    ax2.set_ylabel("slope")
    ax2.set_xlabel("x")
    ax2.set_title(f"slope error = {slope_err:.2e}")
    ax2.legend()

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def run_case(name, u, du, f, N_list):
    for N in N_list:
        x = make_mesh(N)
        U = solve(x, 1.0, f, u(0.0), u(1.0))
        plot_solution(x, U, u, du, f"{name}, N = {N}")

if __name__ == "__main__":
    run_case("sin(pi x)",
             u=lambda t: np.sin(np.pi*t),
             du=lambda t: np.pi*np.cos(np.pi*t),
             f=lambda t: np.pi**2 * np.sin(np.pi*t),
             N_list=[4, 16])

    k = 3*np.pi
    run_case("sin(3 pi x)",
             u=lambda t: np.sin(k*t),
             du=lambda t: k*np.cos(k*t),
             f=lambda t: k**2 * np.sin(k*t),
             N_list=[4, 8, 32])

    a = 200.0
    bump   = lambda t: np.exp(-a*(t - 0.5)**2)
    run_case("narrow bump",
             u=bump,
             du=lambda t: -2*a*(t - 0.5) * bump(t),
             f=lambda t: (2*a - 4*a**2*(t - 0.5)**2) * bump(t),
             N_list=[8, 32])

    run_case("x^0.7",
             u=lambda t: t**0.7,
             du=lambda t: 0.7 * t**(-0.3),
             f=lambda t: 0.21 * t**(-1.3),
             N_list=[4, 16])
