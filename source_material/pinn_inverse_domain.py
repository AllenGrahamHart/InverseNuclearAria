"""
Joint PINN for an inverse *geometry* problem
============================================

PDE (steady diffusion, a = 1  ->  L = Laplacian):

        L u + f = 0          in  Omega
        L = div(a grad(.)),  a = 1   =>   Laplacian(u) + f = 0

Manufactured solution (method of manufactured solutions):

        u*(x,y) = x^2 + x y + 2 y^2      =>   Laplacian(u*) = 6
        =>  f = -6   (constant source)

The domain Omega is star-shaped about the origin with an UNKNOWN boundary

        r(theta) = a0 + sum_k [ ck cos(k theta) + sk sin(k theta) ]

Unknowns jointly estimated by Adam:
    * network weights of  u_w : R^2 -> R    (the field)
    * Fourier coefficients (a0, c_k, s_k)    (the shape  dOmega)

WELL-POSEDNESS NOTE
-------------------
Dirichlet data alone (u on the boundary, as a function of theta) does NOT
determine the shape: for *any* candidate domain the Dirichlet problem has a
unique solution, so infinitely many (domain, u) pairs fit the data.
We therefore supply OVER-DETERMINED (Cauchy) boundary data: both the value
u|_dOmega = g(theta) and the flux  a * du/dn |_dOmega = h(theta).
The extra Neumann condition is what pins the free boundary (this is the
classic Bernoulli free-boundary / inverse-obstacle structure), and it is
physically natural in nuclear work: flux + current at detectors.
"""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath

torch.manual_seed(0)
np.random.seed(0)
DT = torch.float64
torch.set_default_dtype(DT)
dev = "cpu"

# ----------------------------------------------------------------------
# Ground truth
# ----------------------------------------------------------------------
def u_true(xy):                       # xy: (...,2) numpy
    x, y = xy[..., 0], xy[..., 1]
    return x**2 + x*y + 2.0*y**2

def grad_u_true(xy):                  # analytic gradient of u*
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([2.0*x + y, x + 4.0*y], axis=-1)

LAP_TARGET = 6.0                      # Laplacian(u*) ; residual = Lap(u) - 6

# True boundary. Mode *ratios* 2:1:0.5 are the ones from the brief; the overall
# amplitude and offset are chosen so that r(theta) > 0 and the shape is
# well-conditioned (rescale AMP / TRUE_A0 freely).
AMP      = 0.30
TRUE_A0  = 1.40
TRUE_COS = np.array([0.0, 0.0, 0.0])
TRUE_SIN = AMP * np.array([2.0, 1.0, 0.5])   # k = 1,2,3

def _r_series(theta, a0, cos_c, sin_c):
    ks = np.arange(1, len(sin_c) + 1)
    ang = np.outer(theta, ks)
    r  = a0 + (cos_c*np.cos(ang)).sum(1) + (sin_c*np.sin(ang)).sum(1)
    rp = (-cos_c*ks*np.sin(ang)).sum(1) + (sin_c*ks*np.cos(ang)).sum(1)
    return r, rp

def true_boundary(theta):
    return _r_series(theta, TRUE_A0, TRUE_COS, TRUE_SIN)

def true_cauchy(theta):
    """Return boundary points, Dirichlet g(theta), Neumann flux h(theta)."""
    r, rp = true_boundary(theta)
    ct, st = np.cos(theta), np.sin(theta)
    xy = np.stack([r*ct, r*st], axis=-1)
    g  = u_true(xy)
    gu = grad_u_true(xy)                      # (N,2)
    # outward normal to r(theta):  n ~ (r' sin+r cos, -r' cos + r sin), |.|=sqrt(r^2+r'^2)
    nx = rp*st + r*ct
    ny = -rp*ct + r*st
    nrm = np.sqrt(r**2 + rp**2)
    n = np.stack([nx/nrm, ny/nrm], axis=-1)
    h = (gu*n).sum(1)                         # a=1
    return xy, g, h

# ----------------------------------------------------------------------
# Torch boundary series (differentiable in the Fourier coefficients)
# ----------------------------------------------------------------------
def r_theta_torch(theta, a0, cos_c, sin_c):
    ks = torch.arange(1, cos_c.numel() + 1, dtype=theta.dtype)
    ang = theta[:, None] * ks[None, :]
    r  = a0 + (cos_c*torch.cos(ang)).sum(1) + (sin_c*torch.sin(ang)).sum(1)
    rp = (-cos_c*ks*torch.sin(ang)).sum(1) + (sin_c*ks*torch.cos(ang)).sum(1)
    return r, rp

# ----------------------------------------------------------------------
# Network for u  (input/output normalised so the net sees O(1) quantities)
# ----------------------------------------------------------------------
class UNet(nn.Module):
    def __init__(self, Lscale, Uscale, width=64, depth=3):
        super().__init__()
        self.L = Lscale
        self.U = Uscale
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, xy):
        return (self.U * self.net(xy / self.L)).squeeze(-1)

# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train(iters=4000, verbose=True):
    K = 5                                   # model Fourier order (truth uses 3)
    N_int, N_bnd = 800, 360

    # --- synthetic measurements on a fixed angle grid ---
    theta_b_np = np.linspace(0, 2*np.pi, N_bnd, endpoint=False)
    _, g_np, h_np = true_cauchy(theta_b_np)
    theta_b = torch.tensor(theta_b_np)
    g_b = torch.tensor(g_np)
    h_b = torch.tensor(h_np)
    cb, sb = torch.cos(theta_b), torch.sin(theta_b)

    # scales from OBSERVABLE data (Dirichlet magnitude + a size guess)
    th_dense = np.linspace(0, 2*np.pi, 2000)
    r_dense, _ = true_boundary(th_dense)
    Lscale = 1.2 * float(r_dense.max())
    Uscale = max(1.0, float(np.abs(g_np).max()))

    model = UNet(Lscale, Uscale).to(dev)

    # boundary parameters: start from a circle (offset guess = 1.0, modes = 0)
    a0    = nn.Parameter(torch.tensor(1.0))
    cos_c = nn.Parameter(torch.zeros(K))
    sin_c = nn.Parameter(torch.zeros(K))

    opt = torch.optim.Adam([
        {"params": model.parameters(), "lr": 2e-3},
        {"params": [a0, cos_c, sin_c], "lr": 2e-2},
    ])

    lam_pde, lam_dir, lam_neu, lam_pos = 1.0, 2.0, 2.0, 10.0
    hist = {k: [] for k in ["tot", "pde", "dir", "neu"]}
    snaps = {}

    def snapshot():
        return (a0.item(), cos_c.detach().numpy().copy(), sin_c.detach().numpy().copy())
    snaps[0] = snapshot()

    for it in range(iters):
        opt.zero_grad()

        # ----- interior collocation (points move with the current domain,
        #       but we do NOT backprop the shape through them: the shape
        #       signal comes from the boundary losses) -----
        th_i = torch.rand(N_int) * (2*np.pi)
        s_i  = torch.rand(N_int)
        with torch.no_grad():
            r_i, _ = r_theta_torch(th_i, a0, cos_c, sin_c)
        rho = torch.sqrt(s_i) * r_i
        X = torch.stack([rho*torch.cos(th_i), rho*torch.sin(th_i)], 1
                        ).detach().requires_grad_(True)

        u = model(X)
        gX = torch.autograd.grad(u.sum(), X, create_graph=True)[0]
        lap = 0.0
        for d in range(2):
            lap = lap + torch.autograd.grad(gX[:, d].sum(), X,
                                            create_graph=True)[0][:, d]
        pde_loss = ((lap - LAP_TARGET)**2).mean()

        # ----- boundary points (DO carry gradient into the shape) -----
        r_bnd, rp_bnd = r_theta_torch(theta_b, a0, cos_c, sin_c)
        P = torch.stack([r_bnd*cb, r_bnd*sb], 1)          # depends on shape
        u_b = model(P)
        dir_loss = ((u_b - g_b)**2).mean()

        gP = torch.autograd.grad(u_b.sum(), P, create_graph=True)[0]
        nx = rp_bnd*sb + r_bnd*cb
        ny = -rp_bnd*cb + r_bnd*sb
        nrm = torch.sqrt(r_bnd**2 + rp_bnd**2) + 1e-12
        neu_pred = (gP[:, 0]*nx + gP[:, 1]*ny) / nrm
        neu_loss = ((neu_pred - h_b)**2).mean()

        pos_pen = torch.relu(0.15 - r_bnd).mean()         # keep r(theta) > 0

        loss = (lam_pde*pde_loss + lam_dir*dir_loss
                + lam_neu*neu_loss + lam_pos*pos_pen)
        loss.backward()
        opt.step()

        hist["tot"].append(loss.item()); hist["pde"].append(pde_loss.item())
        hist["dir"].append(dir_loss.item()); hist["neu"].append(neu_loss.item())
        if it in (200, 500, 1000, 2000):
            snaps[it] = snapshot()
        if verbose and (it % max(1, iters//10) == 0 or it == iters-1):
            print(f"it {it:5d} | tot {loss.item():.3e} | pde {pde_loss.item():.3e} "
                  f"| dir {dir_loss.item():.3e} | neu {neu_loss.item():.3e} "
                  f"| a0 {a0.item():.3f}")
    snaps[iters] = snapshot()
    return model, (a0, cos_c, sin_c), hist, snaps, (Lscale, Uscale)

# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def r_from_snap(theta, snap):
    a0, c, s = snap
    return _r_series(theta, a0, c, s)[0]

def make_plots(model, params, hist, snaps, scales):
    output_dir = Path(__file__).resolve().parents[1] / "figures" / "legacy_toy"
    output_dir.mkdir(parents=True, exist_ok=True)
    a0, cos_c, sin_c = params
    th = np.linspace(0, 2*np.pi, 600)
    r_true, _ = true_boundary(th)
    xt, yt = r_true*np.cos(th), r_true*np.sin(th)
    r_learn = _r_series(th, a0.item(), cos_c.detach().numpy(),
                        sin_c.detach().numpy())[0]
    xl, yl = r_learn*np.cos(th), r_learn*np.sin(th)

    # ---- Fig 1: boundary recovery + evolution ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
    order = sorted(snaps.keys())
    cmap = plt.cm.viridis(np.linspace(0.15, 0.9, len(order)))
    for col, it in zip(cmap, order):
        r = r_from_snap(th, snaps[it])
        ax[0].plot(r*np.cos(th), r*np.sin(th), color=col, lw=1.6,
                   label=f"iter {it}")
    ax[0].plot(xt, yt, "k--", lw=2.2, label="true")
    ax[0].set_aspect("equal"); ax[0].set_title("Boundary estimate over training")
    ax[0].legend(fontsize=8, loc="upper right"); ax[0].grid(alpha=0.3)

    ax[1].plot(xt, yt, "k--", lw=2.4, label="true $\\partial\\Omega$")
    ax[1].plot(xl, yl, color="crimson", lw=2.0, label="recovered")
    ax[1].fill(xl, yl, color="crimson", alpha=0.08)
    ax[1].set_aspect("equal"); ax[1].set_title("Final recovered boundary")
    ax[1].legend(fontsize=10); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(output_dir / "fig_boundary.png", dpi=130)
    plt.close(fig)

    # ---- Fig 2: field comparison (true / learned / error) ----
    m = 260
    gx = np.linspace(xt.min()-0.2, xt.max()+0.2, m)
    gy = np.linspace(yt.min()-0.2, yt.max()+0.2, m)
    GX, GY = np.meshgrid(gx, gy)
    pts = np.stack([GX.ravel(), GY.ravel()], 1)
    poly = MplPath(np.stack([xt, yt], 1))
    inside = poly.contains_points(pts).reshape(m, m)

    U_t = u_true(np.stack([GX, GY], -1))
    with torch.no_grad():
        U_l = model(torch.tensor(pts)).numpy().reshape(m, m)
    U_t_m = np.where(inside, U_t, np.nan)
    U_l_m = np.where(inside, U_l, np.nan)
    err = np.where(inside, np.abs(U_l - U_t), np.nan)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    vmin, vmax = np.nanmin(U_t_m), np.nanmax(U_t_m)
    for a, Z, t in [(ax[0], U_t_m, "true $u^*$"),
                    (ax[1], U_l_m, "learned $u_w$")]:
        c = a.contourf(GX, GY, Z, levels=25, vmin=vmin, vmax=vmax, cmap="viridis")
        a.plot(xt, yt, "k--", lw=1.5); a.set_aspect("equal"); a.set_title(t)
        fig.colorbar(c, ax=a, fraction=0.046)
    c = ax[2].contourf(GX, GY, err, levels=25, cmap="magma")
    ax[2].plot(xt, yt, "k--", lw=1.5); ax[2].set_aspect("equal")
    ax[2].set_title("$|u_w - u^*|$"); fig.colorbar(c, ax=ax[2], fraction=0.046)
    fig.tight_layout(); fig.savefig(output_dir / "fig_field.png", dpi=130)
    plt.close(fig)

    # ---- Fig 3: loss curves + coefficient recovery ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for k, lab in [("tot", "total"), ("pde", "PDE residual"),
                   ("dir", "Dirichlet"), ("neu", "Neumann")]:
        ax[0].semilogy(hist[k], lw=1.4, label=lab)
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("loss")
    ax[0].set_title("Training losses"); ax[0].legend(); ax[0].grid(alpha=0.3)

    K = cos_c.numel()
    names = ["a0"] + [f"s{k}" for k in range(1, K+1)] + [f"c{k}" for k in range(1, K+1)]
    true_vals = [TRUE_A0] + list(TRUE_SIN) + [0.0]*(K-len(TRUE_SIN)) \
                + list(TRUE_COS) + [0.0]*(K-len(TRUE_COS))
    learn_vals = [a0.item()] + list(sin_c.detach().numpy()) + list(cos_c.detach().numpy())
    xpos = np.arange(len(names)); w = 0.4
    ax[1].bar(xpos-w/2, true_vals, w, label="true", color="k", alpha=0.7)
    ax[1].bar(xpos+w/2, learn_vals, w, label="learned", color="crimson", alpha=0.8)
    ax[1].set_xticks(xpos); ax[1].set_xticklabels(names, rotation=45, fontsize=8)
    ax[1].set_title("Fourier coefficients"); ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(output_dir / "fig_diagnostics.png", dpi=130)
    plt.close(fig)

    # ---- quantitative report ----
    bnd_l2 = np.sqrt(np.mean((r_learn - r_true)**2))
    field_rel = np.sqrt(np.nanmean(err**2)) / (np.nanmax(U_t_m)-np.nanmin(U_t_m))
    return bnd_l2, field_rel

if __name__ == "__main__":
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    model, params, hist, snaps, scales = train(iters)
    bnd_l2, field_rel = make_plots(model, params, hist, snaps, scales)
    print(f"\nBoundary RMS error  ||r_hat - r*||: {bnd_l2:.4e}")
    print(f"Relative field RMS error         : {field_rel:.4e}")
