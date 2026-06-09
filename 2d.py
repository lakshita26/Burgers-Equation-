"""
2D Burgers Equation Solver — Pure Python / NumPy
=================================================
PDE:
    du/dt + u*du/dx + v*du/dy = nu*(d²u/dx² + d²u/dy²)
    dv/dt + u*dv/dx + v*dv/dy = nu*(d²v/dx² + d²v/dy²)

Linear solver  : GMRES  (KSP)           ← correct for non-symmetric systems
Preconditioner : ILU(0) / Jacobi        (pc_type = ilu / jacobi)
Nonlinear loop : Picard iteration       (SNES)
Time scheme    : Implicit Euler per step

Run:
    python burgers2d.py
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
import time
from scipy.sparse import diags, lil_matrix, csr_matrix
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
Lx, Ly       = 2.0, 2.0
nx, ny       = 129, 129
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
dx = Lx / (nx - 1)
dy = Ly / (ny - 1)
x  = np.linspace(0.0, Lx, nx)
y  = np.linspace(0.0, Ly, ny)
X, Y = np.meshgrid(x, y)           # (ny, nx)

mi, ni = ny - 2, nx - 2            # interior grid size
Nint   = mi * ni                   # interior DOFs per field

diff_no = nu * dt * (1/dx**2 + 1/dy**2)
cfl     = dt / min(dx, dy)

print("=" * 66)
print("  2D Burgers Equation Solver")
print("=" * 66)
print(f"  Grid        : {nx} × {ny}   dx={dx:.4f}  dy={dy:.4f}")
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
    f[0,  :] = 0.0
    f[-1, :] = 0.0
    f[:,  0] = 0.0
    f[:, -1] = 0.0

def int2full(vec_int, ny, nx):
    """Embed interior solution into full (ny,nx) array with zero BCs."""
    f = np.zeros((ny, nx))
    f[1:-1, 1:-1] = vec_int.reshape(ny-2, nx-2)
    return f

# ═══════════════════════════════════════════════════════════════════════════════
# Build sparse diffusion matrix  A = I + dt*nu*(-Laplacian)  on interior nodes
# Ordering: row-major  (j, i) → index j*(nx-2) + i
# ═══════════════════════════════════════════════════════════════════════════════
def build_diffusion_matrix(nu, dt, dx, dy, mi, ni):
    N   = mi * ni
    cx  = nu * dt / dx**2
    cy  = nu * dt / dy**2
    d_c = 1.0 + 2*cx + 2*cy     # diagonal

    A = lil_matrix((N, N), dtype=np.float64)
    for j in range(mi):
        for i in range(ni):
            row = j * ni + i
            A[row, row] = d_c
            if i > 0:      A[row, row - 1]  = -cx   # left
            if i < ni - 1: A[row, row + 1]  = -cx   # right
            if j > 0:      A[row, row - ni] = -cy   # bottom
            if j < mi - 1: A[row, row + ni] = -cy   # top
    return csr_matrix(A)

A_diff = build_diffusion_matrix(nu, dt, dx, dy, mi, ni)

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
        Q    = np.zeros((n, m + 1))      # Krylov basis
        H    = np.zeros((m + 1, m))      # Hessenberg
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
            z      = M @ Q[:, k]         # apply preconditioner
            w      = A @ z               # apply A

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
def snes_step(u_old, v_old):
    """
    Advance (u, v) by one time step using Picard iteration.
    Returns (u_new, v_new, snes_iters, ksp_iters_total, ksp_res_list).
    """
    u_k = u_old.copy()
    v_k = v_old.copy()

    ksp_iters_total = 0
    ksp_res_list    = []

    for snes_it in range(1, snes_max_it + 1):

        ui = u_k[1:-1, 1:-1]
        vi = v_k[1:-1, 1:-1]

        # ── 1st-order upwind convection (frozen at iterate) ──
        dudx = np.where(ui > 0,
                        (u_k[1:-1,1:-1] - u_k[1:-1,:-2]) / dx,
                        (u_k[1:-1,2:]   - u_k[1:-1,1:-1]) / dx)
        dudy = np.where(vi > 0,
                        (u_k[1:-1,1:-1] - u_k[:-2,1:-1]) / dy,
                        (u_k[2:, 1:-1]  - u_k[1:-1,1:-1]) / dy)
        dvdx = np.where(ui > 0,
                        (v_k[1:-1,1:-1] - v_k[1:-1,:-2]) / dx,
                        (v_k[1:-1,2:]   - v_k[1:-1,1:-1]) / dx)
        dvdy = np.where(vi > 0,
                        (v_k[1:-1,1:-1] - v_k[:-2,1:-1]) / dy,
                        (v_k[2:, 1:-1]  - v_k[1:-1,1:-1]) / dy)

        rhs_u = (u_old[1:-1,1:-1] - dt*(ui*dudx + vi*dudy)).ravel()
        rhs_v = (v_old[1:-1,1:-1] - dt*(ui*dvdx + vi*dvdy)).ravel()

        # ── KSP: GMRES + PC ──
        u_int, it_u, res_u, _ = gmres_solve(A_diff, rhs_u, M_pc,
                                             x0=ui.ravel())
        v_int, it_v, res_v, _ = gmres_solve(A_diff, rhs_v, M_pc,
                                             x0=vi.ravel())

        ksp_iters_total += it_u + it_v
        ksp_res_list.append((it_u, res_u, it_v, res_v))

        u_new = int2full(u_int, ny, nx)
        v_new = int2full(v_int, ny, nx)
        apply_bc(u_new); apply_bc(v_new)

        # ── SNES convergence check ──
        du = np.linalg.norm(u_new - u_k) + np.linalg.norm(v_new - v_k)
        u_k, v_k = u_new, v_new
        if du < snes_atol:
            break

    return u_k, v_k, snes_it, ksp_iters_total, ksp_res_list

# ═══════════════════════════════════════════════════════════════════════════════
# Initial condition 
# ═══════════════════════════════════════════════════════════════════════════════
# x0, y0 = Lx/2, Ly/2
# sigma  = 0.1 * min(Lx, Ly)
# r2     = ((X-x0)**2 + (Y-y0)**2) / (2*sigma**2)
# u = np.exp(-r2);  apply_bc(u)
# v = np.exp(-r2);  apply_bc(v)

# u = np.zeros((ny, nx))
# v = np.zeros((ny, nx))
# u[(X >= 0.5) & (X <= 1.0) & (Y >= 0.5) & (Y <= 1.0)] = 2.0
# v[(X >= 0.5) & (X <= 1.0) & (Y >= 0.5) & (Y <= 1.0)] = 2.0
# apply_bc(u)
# apply_bc(v)

u = np.sin(np.pi*X/Lx) * np.cos(np.pi*Y/Ly)
v = -np.cos(np.pi*X/Lx) * np.sin(np.pi*Y/Ly)
apply_bc(u)
apply_bc(v)

# ═══════════════════════════════════════════════════════════════════════════════
# Time loop
# ═══════════════════════════════════════════════════════════════════════════════
snapshots  = [(0.0, u.copy(), v.copy())]
snes_hist  = []      # (step, t, snes_it, ksp_tot, wall_s)
t_sim      = 0.0
wall_total = 0.0

hdr = (f"{'Step':>6}  {'t':>8}  {'SNES':>5}  {'KSP':>6}  "
       f"{'min|u|':>9}  {'min|v|':>9}  {'Wall(ms)':>9}")
print(f"\n{hdr}")
print("-" * 68)

for n in range(1, nsteps + 1):
    t0 = time.perf_counter()
    u, v, snes_it, ksp_tot, _ = snes_step(u, v)
    elapsed = time.perf_counter() - t0

    t_sim      += dt
    wall_total += elapsed
    snes_hist.append((n, t_sim, snes_it, ksp_tot, elapsed))

    if n % out_freq == 0 or n == 1:
        snapshots.append((t_sim, u.copy(), v.copy()))
        print(f"{n:6d}  {t_sim:8.5f}  {snes_it:5d}  {ksp_tot:6d}  "
              f"{u.min():9.5f}  {v.min():9.5f}  {elapsed*1e3:9.3f}")

print("-" * 68)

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
# Plots
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# Line plots : t = 0.25, 0.50, 0.75, 1.00 only
# ═══════════════════════════════════════════════════════════════════════════════

mid_j = ny // 2

def line_plot(field_key, ylabel, fname):

    fig, ax = plt.subplots(figsize=(8,6))

    xc = x - Lx/2

    target_times = [0.0, 0.25, 0.50, 0.75, 1.00]

    styles = [
        dict(color='purple',  linestyle='solid',  marker='*'),
        dict(color='blue',  linestyle='solid',  marker='o'),
        dict(color='red',   linestyle='solid', marker='s'),
        dict(color='green', linestyle='solid', marker='^'),
        dict(color='black', linestyle='solid',  marker='D')
    ]

    for t_target, style in zip(target_times, styles):

        idx = min(
            range(len(snapshots)),
            key=lambda k: abs(snapshots[k][0] - t_target)
        )

        t_s, u_s, v_s = snapshots[idx]

        field = u_s if field_key == 'u' else v_s

        ax.plot(
            xc,
            field[mid_j, :],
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
    # plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# u-profile
# ──────────────────────────────────────────────────────────────────────────────

line_plot(
    'u',
    ylabel=r"$u(x,y=L_y/2,t)$",
    fname="plot_lines_u_sign.pdf"
)

# ──────────────────────────────────────────────────────────────────────────────
# v-profile
# ──────────────────────────────────────────────────────────────────────────────

line_plot(
    'v',
    ylabel=r"$v(x,y=L_y/2,t)$",
    fname="plot_lines_v_sign.pdf"
)


t_f, u_f, v_f = snapshots[-1]
speed_f = np.sqrt(u_f**2 + v_f**2)

# ── 1. Surface ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 6))
for k, (field, label, cmap) in enumerate(
        [(u_f,"u-velocity","coolwarm"),
         (v_f,"v-velocity","coolwarm")], 1):
    ax = fig.add_subplot(1, 2, k, projection='3d')
    ax.plot_surface(X, Y, field, cmap=cmap, edgecolor='none', alpha=0.92)
    ax.set_xlabel(r"$x$", fontsize=16); ax.set_ylabel(r"$y$", fontsize=16)
    if label == "u-velocity":
        ax.set_title(r"$u$-velocity", fontsize=24, pad=20)
    else:
        ax.set_title(r"$v$-velocity", fontsize=24, pad=20)
    ax.view_init(elev=28, azim=-55)
plt.tight_layout()
# plt.savefig("plot_surface_top.png", dpi=130); print("\nSaved plot_surface.png")
plt.savefig("plot_surface_sign.pdf", dpi=130); print("\nSaved plot_surface.png")
# plt.show()

# ── 2. Contour ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, field, label, cmap in zip(
        axes, [u_f, v_f],
        ["u-velocity","v-velocity"],
        ["RdBu_r","RdBu_r"]):
    cf = ax.contourf(X, Y, field, levels=40, cmap=cmap)
    cs = ax.contour (X, Y, field, levels=10, colors='k', linewidths=0.4, alpha=0.5)
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2f")
    fig.colorbar(cf, ax=ax, shrink=0.85)
    ax.set_xlabel(r"$x$", fontsize=22)
    ax.set_ylabel(r"$y$", fontsize=22)
    if label == "u-velocity":
        ax.set_title(r"$u$-velocity", fontsize=24, pad=20)
    else:
        ax.set_title(r"$v$-velocity", fontsize=24, pad=20)
plt.tight_layout()
# plt.savefig("plot_contour_top.png", dpi=130); print("Saved plot_contour.png")
plt.savefig("plot_contour_sign.pdf", dpi=130); print("Saved plot_contour.png")
# plt.show()

print("\nAll plots saved.")