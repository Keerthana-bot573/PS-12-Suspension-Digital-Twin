"""Quarter-car suspension model: 2-DOF sprung/unsprung masses."""
import numpy as np
from scipy.integrate import solve_ivp

def road_profile(t, kind="Bumpy", speed_kmh=40):
    """Road elevation (m). Simplified deterministic test profiles."""
    t = np.asarray(t)
    speed = max(speed_kmh / 3.6, 0.1)
    x = speed * t
    if kind == "Smooth":
        return 0.001 * np.sin(2*np.pi*0.7*x)
    if kind == "Pothole":
        # A shallow negaTIVE  ression followed by a recovery.
        return -0.035 * np.exp(-((x-8.0)/0.45)**2)
    if kind == "Rough":
        return (0.008*np.sin(2*np.pi*1.7*x) +
                0.004*np.sin(2*np.pi*3.9*x) +
                0.002*np.sin(2*np.pi*7.2*x))
    # Bumpy: repeated rounded bumps
    z = np.zeros_like(x, dtype=float)
    for center in np.arange(3, max(float(x.max())+2, 4), 7):
        z += 0.025*np.exp(-((x-center)/0.65)**2)
    return z

def simulate_quarter_car(t, road_z=None, road_kind="Bumpy", speed_kmh=40,
                         sprung_mass=300.0, unsprung_mass=40.0,
                         spring_k=18000.0, damping_c=1800.0,
                         tire_k=190000.0):
    """Return body/wheel displacement and body acceleration for supplied road input."""
    t = np.asarray(t, dtype=float)
    if road_z is None:
        road_z = road_profile(t, road_kind, speed_kmh)
    road_z = np.asarray(road_z, dtype=float)
    if len(t) < 3:
        raise ValueError("At least 3 time samples are required.")
    # Interpolate measured/estimated road profile for ODE solver.
    def zr(tt):
        return float(np.interp(tt, t, road_z))
    def rhs(tt, y):
        zs, zsd, zu, zud = y
        tire_force = tire_k * (zr(tt) - zu)
        suspension_force = spring_k*(zu-zs) + damping_c*(zud-zsd)
        zsdd = suspension_force / sprung_mass
        zudd = (tire_force - suspension_force) / unsprung_mass
        return [zsd, zsdd, zud, zudd]
    sol = solve_ivp(rhs, (t[0], t[-1]), [0,0,0,0], t_eval=t,
                    max_step=max(np.median(np.diff(t)), 1e-4), rtol=1e-5, atol=1e-7)
    zs, zsd, zu, zud = sol.y
    # Compute acceleration from force balance.
    acc = (spring_k*(zu-zs) + damping_c*(zud-zsd))/sprung_mass
    return {"road_m": road_z, "body_disp_m": zs, "wheel_disp_m": zu,
            "body_acc_mps2": acc, "body_velocity_mps": zsd}

def rms(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.nanmean(x*x)))
