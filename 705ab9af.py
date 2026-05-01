
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import gaussian_kde
import plotly.graph_objects as go

class ChaoticSystem:
    def __init__(self, step_func, jacobian_func, name):
        self.step = step_func
        self.jacobian = jacobian_func
        self.name = name

    def generate_trajectory(self, u, N=20000, T_trans=500):
        # Placeholder for system-specific logic
        pass

def compute_log_weights(traj, system_func, u, n=6):
    N = len(traj) - n
    lw = np.zeros(N)
    for i in range(N):
        xi, yi = traj[i]
        log_wi = 0.0
        for _ in range(n):
            J = system_func.jacobian(xi, yi, u)
            eigvals = np.linalg.eigvals(J)
            log_wi += np.log(np.min(np.abs(eigvals)) + 1e-30)
            xi, yi = system_func.step(xi, yi, u)
        lw[i] = log_wi
    return lw

def calculate_js_divergence(sh, at, bw=0.09, grid_size=35):
    # Fast KDE-based JS Divergence
    if len(sh) < 40 or len(at) < 40: return np.nan
    grid = _create_grid(sh, at, grid_size)
    k1 = gaussian_kde(sh.T, bw_method=bw)(grid).flatten() + 1e-12
    k2 = gaussian_kde(at.T, bw_method=bw)(grid).flatten() + 1e-12
    k1 /= k1.sum(); k2 /= k2.sum()
    return float(jensenshannon(k1, k2)**2)

def _create_grid(sh, at, n):
    pts = np.vstack([sh, at])
    xl, xh = pts[:,0].min()-0.1, pts[:,0].max()+0.1
    yl, yh = pts[:,1].min()-0.1, pts[:,1].max()+0.1
    gx, gy = np.meshgrid(np.linspace(xl, xh, n), np.linspace(yl, yh, n))
    return np.vstack([gx.ravel(), gy.ravel()])

def box_counting_dim(pts, n_scales=10):
    if len(pts) < 20: return np.nan
    xmin, xmax = pts[:,0].min(), pts[:,0].max()
    ymin, ymax = pts[:,1].min(), pts[:,1].max()
    eps_vals = np.logspace(-2.5, -0.3, n_scales)
    counts = []
    for eps in eps_vals:
        xi = ((pts[:,0]-xmin)/max(xmax-xmin, 1e-12)/eps).astype(int)
        yi = ((pts[:,1]-ymin)/max(ymax-ymin, 1e-12)/eps).astype(int)
        counts.append(len(set(zip(xi.tolist(), yi.tolist()))))
    counts = np.array(counts, dtype=float)
    mask = counts > 2
    return np.polyfit(np.log(1/eps_vals[mask]), np.log(counts[mask]), 1)[0] if mask.sum() > 2 else np.nan

# Example Usage Template
if __name__ == "__main__":
    print("Shadow Fractal Duality Toolkit Loaded.")
    print("Ready for Hénon, Logistic, and Ikeda map analysis.")
