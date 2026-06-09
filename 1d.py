"""
1D Burgers Equation Solver — Pure Python / NumPy
=================================================
PDE:
    du/dt + u*du/dx = nu*(d²u/dx²)

Linear solver  : GMRES  (KSP)           ← correct for non-symmetric systems
Preconditioner : ILU(0) / Jacobi        (pc_type = ilu / jacobi)
Nonlinear loop : Picard iteration       (SNES)
Time scheme    : Implicit Euler per step

Run:
    python burgers1d.py
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spilu, LinearOperator

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.titlesize": 24,
    "axes.labelsize": 22,
})

# ═══════════════════════════════════════════════════════════════════════════════
# Parameters
# ═══════════════════════════════════════════════════════════════════════════════
Lx           = 2.0
nx           = 129
nu           = 0.0
dt           = 1e-4
nsteps       = 10000
out_freq     = 250

# SNES (Picard nonlinear iteration)
snes_max_it  = 10
snes_atol    = 1e-10

# KSP: GMRES
gmres_max_it = 300
gmres_tol    = 1e-10
gmres_restart= 50        # restart parameter (GMRES(m))

# Preconditioner: "ilu"  or  "jacobi"
PC_TYPE      = "ilu"

# ═══════════════════════════════════════════════════════════════════════════════
# Grid
# ═══════════════════════════════════════════════════════════════════════════════
dx   = Lx / (nx - 1)
x    = np.linspace(0.0, Lx, nx)

ni   = nx - 2            # interior DOFs
Nint = ni

diff_no = nu * dt / dx**2
cfl     = dt / dx

print("=" * 66)
print("  1D Burgers Equation Solver")
print("=" * 66)
print(f"  Grid        : {nx}   dx={dx:.4f}")
print(f"  nu={nu}   dt={dt}   nsteps={nsteps}")
print(f"  CFL ~ {cfl:.4f}   diffusion no. = {diff_no:.5f}")
print(f"  KSP type    : GMRES(restart={gmres_restart})")
print(f"  PC type     : {PC_TYPE.upper()}")
print("=" * 66)

if diff_no > 0.5:
    raise ValueError(f"von Neumann criterion violated ({diff_no:.3f} > 0.5).")

# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════
def apply_bc(f):
    f[0]  = 0.0
    f[-1] = 0.0

def int2full(vec_int, nx):
    """Embed interior solution into full (nx,) array with zero BCs."""
    f = np.zeros(nx)
    f[1:-1] = vec_int
    return f

# ═══════════════════════════════════════════════════════════════════════════════
# Build sparse diffusion matrix  A = I + dt*nu*(-Laplacian)  on interior nodes
# ═══════════════════════════════════════════════════════════════════════════════
def build_diffusion_matrix(nu, dt, dx, ni):
    N   = ni
    cx  = nu * dt / dx**2
    d_c = 1.0 + 2*cx       # diagonal

    A = lil_matrix((N, N), dtype=np.float64)
    for i in range(ni):
        A[i, i] = d_c
        if i > 0:      A[i, i - 1] = -cx   # left
        if i < ni - 1: A[i, i + 1] = -cx   # right
    return csr_matrix(A)

A_diff = build_diffusion_matrix(nu, dt, dx, ni)

# ═══════════════════════════════════════════════════════════════════════════════
# Preconditioner factory
# ═══════════════════════════════════════════════════════════════════════════════
def build_preconditioner(A, pc_type="ilu"):
    """
    Returns a scipy LinearOperator  M_inv  such that  M_inv @ r ≈ A^{-1} r.

    pc_type="ilu"    → ILU(0) via scipy spilu  (analogous to PETSc PCILU)
    pc_type="jacobi" → diagonal (Jacobi) scaling  (analogous to PETSc PCJACOBI)
    """
    if pc_type == "ilu":
        ilu_fac = spilu(A, drop_tol=1e-4, fill_factor=10)
        M = LinearOperator(A.shape, matvec=ilu_fac.solve)
    elif pc_type == "jacobi":
        diag_inv = 1.0 / A.diagonal()
        M = LinearOperator(A.shape, matvec=lambda r: diag_inv * r)
    else:
        raise ValueError(f"Unknown pc_type: {pc_type}")
    return M

M_pc = build_preconditioner(A_diff, PC_TYPE)

# ═══════════════════════════════════════════════════════════════════════════════
# GMRES solver  (right-preconditioned GMRES(m))
# Mimics PETSc KSP GMRES + PC
# ═══════════════════════════════════════════════════════════════════════════════
def gmres_solve(A, b, M, x0=None, tol=gmres_tol,
                max_it=gmres_max_it, restart=gmres_restart):
    """
    Right-preconditioned GMRES(restart).
    Solves  A x = b  using preconditioner M (applied as M^{-1}).

    Returns (x, iterations, final_residual_norm, converged).
    """
    n   = len(b)
    x   = np.zeros(n) if x0 is None else x0.copy()
    b_norm = np.linalg.norm(b)
    if b_norm < 1e-15:
        return x, 0, 0.0, True

    total_it  = 0
    converged = False

    while total_it < max_it:
        # ── outer restart cycle ──
        r    = b - A @ x
        r_norm = np.linalg.norm(r)
        if r_norm / (b_norm + 1e-300) < tol:
            converged = True
            break

        # Arnoldi basis
        m    = min(restart, max_it - total_it)
        Q    = np.zeros((n, m + 1))
        H    = np.zeros((m + 1, m))
        Q[:, 0] = r / r_norm

        # rhs for least-squares problem
        g    = np.zeros(m + 1)
        g[0] = r_norm

        # Givens rotation storage
        cs   = np.zeros(m)
        sn   = np.zeros(m)

        k    = 0
        for k in range(m):
            # ── Arnoldi step with right preconditioning ──
            z      = M @ Q[:, k]
            w      = A @ z

            # Modified Gram–Schmidt
            for j in range(k + 1):
                H[j, k] = np.dot(w, Q[:, j])
                w       -= H[j, k] * Q[:, j]
            H[k+1, k] = np.linalg.norm(w)
            if H[k+1, k] > 1e-14:
                Q[:, k+1] = w / H[k+1, k]

            # Apply previous Givens rotations
            for j in range(k):
                tmp         =  cs[j]*H[j,k] + sn[j]*H[j+1,k]
                H[j+1, k]  = -sn[j]*H[j,k] + cs[j]*H[j+1,k]
                H[j,   k]  =  tmp

            # Compute new Givens rotation
            denom   = np.hypot(H[k,k], H[k+1,k])
            cs[k]   = H[k,   k] / (denom + 1e-300)
            sn[k]   = H[k+1, k] / (denom + 1e-300)
            H[k,   k] =  cs[k]*H[k,k] + sn[k]*H[k+1,k]
            H[k+1, k] = 0.0

            g[k+1] = -sn[k] * g[k]
            g[k]   =  cs[k] * g[k]

            total_it += 1
            if abs(g[k+1]) / (b_norm + 1e-300) < tol:
                k += 1
                converged = True
                break

        # ── Solve upper triangular system ──
        y = np.linalg.solve(H[:k, :k], g[:k])

        # Update solution  x += Q_k * M^{-1} y  (right preconditioning)
        for j in range(k):
            x += y[j] * (M @ Q[:, j])

        if converged:
            break

    res_norm = np.linalg.norm(b - A @ x)
    return x, total_it, res_norm, converged

# ═══════════════════════════════════════════════════════════════════════════════
# SNES  —  Picard nonlinear iteration
# ═══════════════════════════════════════════════════════════════════════════════
def snes_step(u_old):
    """
    Advance u by one time step using Picard iteration.
    Returns (u_new, snes_iters, ksp_iters_total, ksp_res_list).
    """
    u_k = u_old.copy()

    ksp_iters_total = 0
    ksp_res_list    = []

    for snes_it in range(1, snes_max_it + 1):

        ui = u_k[1:-1]

        # ── 1st-order upwind convection (frozen at iterate) ──
        dudx = np.where(ui > 0,
                        (u_k[1:-1] - u_k[:-2]) / dx,
                        (u_k[2:]   - u_k[1:-1]) / dx)

        rhs_u = (u_old[1:-1] - dt * ui * dudx)

        # ── KSP: GMRES + PC ──
        u_int, it_u, res_u, _ = gmres_solve(A_diff, rhs_u, M_pc,
                                             x0=ui.copy())

        ksp_iters_total += it_u
        ksp_res_list.append((it_u, res_u))

        u_new = int2full(u_int, nx)
        apply_bc(u_new)

        # ── SNES convergence check ──
        du = np.linalg.norm(u_new - u_k)
        u_k = u_new
        if du < snes_atol:
            break

    return u_k, snes_it, ksp_iters_total, ksp_res_list

# ═══════════════════════════════════════════════════════════════════════════════
# Initial condition  — Gaussian pulse centred at x = Lx/2
# ═══════════════════════════════════════════════════════════════════════════════
# x0    = Lx / 2
# sigma = 0.1 * Lx
# r2    = (x - x0)**2 / (2 * sigma**2)
# u     = np.exp(-r2)

# u = np.zeros_like(x)
# u[(x >= 0.5) & (x <= 1.0)] = 2.0

u = -np.sin(np.pi*x)

apply_bc(u)

# ═══════════════════════════════════════════════════════════════════════════════
# Time loop
# ═══════════════════════════════════════════════════════════════════════════════
snapshots  = [(0.0, u.copy())]
snes_hist  = []      # (step, t, snes_it, ksp_tot, wall_s)
t_sim      = 0.0
wall_total = 0.0

hdr = (f"{'Step':>6}  {'t':>8}  {'SNES':>5}  {'KSP':>6}  "
       f"{'min|u|':>9}  {'Wall(ms)':>9}")
print(f"\n{hdr}")
print("-" * 55)

for step in range(1, nsteps + 1):
    t0 = time.perf_counter()
    u, snes_it, ksp_tot, _ = snes_step(u)
    elapsed = time.perf_counter() - t0

    t_sim      += dt
    wall_total += elapsed
    snes_hist.append((step, t_sim, snes_it, ksp_tot, elapsed))

    if step % out_freq == 0 or step == 1:
        snapshots.append((t_sim, u.copy()))
        print(f"{step:6d}  {t_sim:8.5f}  {snes_it:5d}  {ksp_tot:6d}  "
              f"{u.min():9.5f}  {elapsed*1e3:9.3f}")

print("-" * 55)

# ── Summary ────────────────────────────────────────────────────────────────────
snes_arr = np.array([s[2] for s in snes_hist])
ksp_arr  = np.array([s[3] for s in snes_hist])
time_arr = np.array([s[4] for s in snes_hist])

print(f"\n  Total wall time : {wall_total:.3f} s")
print(f"  KSP   type      : GMRES(restart={gmres_restart})")
print(f"  PC    type      : {PC_TYPE.upper()}")
print(f"  SNES  iters     : mean={snes_arr.mean():.2f}  "
      f"max={snes_arr.max()}  min={snes_arr.min()}")
print(f"  KSP   iters     : mean={ksp_arr.mean():.1f}  "
      f"max={ksp_arr.max()}  min={ksp_arr.min()}")
print(f"  Step  time      : mean={time_arr.mean()*1e3:.2f} ms  "
      f"max={time_arr.max()*1e3:.2f} ms  min={time_arr.min()*1e3:.2f} ms")


# ═══════════════════════════════════════════════════════════════════════════════
# Line plots : t = 0.00, 0.25, 0.50, 0.75, 1.00 only
# ═══════════════════════════════════════════════════════════════════════════════

def line_plot(ylabel, fname):

    fig, ax = plt.subplots(figsize=(8,6))

    xc = x - Lx/2

    target_times = [0.0, 0.25, 0.50, 0.75, 1.00]

    styles = [
        dict(color='purple', linestyle='solid', marker='*'),
        dict(color='blue',   linestyle='solid', marker='o'),
        dict(color='red',    linestyle='solid', marker='s'),
        dict(color='green',  linestyle='solid', marker='^'),
        dict(color='black',  linestyle='solid', marker='D')
    ]

    for t_target, style in zip(target_times, styles):

        idx = min(
            range(len(snapshots)),
            key=lambda k: abs(snapshots[k][0] - t_target)
        )

        t_s, u_s = snapshots[idx]

        ax.plot(
            xc,
            u_s,
            linewidth=2.5,
            markersize=5,
            markerfacecolor='none',
            markeredgewidth=1.2,
            markevery=10,
            label=rf"$t={t_s:.2f}$",
            **style
        )

    ax.set_xlabel(r"$x$", fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)

    ax.tick_params(axis='both', labelsize=14)

    ax.grid(True, linestyle='--', alpha=0.3)

    ax.legend(
        fontsize=12,
        loc='best',
        frameon=True
    )

    ax.set_xlim(-Lx/2, Lx/2)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    plt.tight_layout()

    plt.savefig(
        fname,
        dpi=300,
        bbox_inches='tight'
    )

    print(f"Saved {fname}")

line_plot(ylabel=r"$u(x,\,t)$", fname="plot_lines_u_sign_1d.pdf")