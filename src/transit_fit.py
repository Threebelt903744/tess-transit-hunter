import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="lightkurve")

import numpy as np
import lightkurve as lk
import batman
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


def batman_model(t, t0, per, rp, a, inc, u1=0.3, u2=0.2):
    """Evaluate a quadratic limb-darkened circular transit model."""
    params = batman.TransitParams()
    params.t0 = t0
    params.per = per
    params.rp = rp
    params.a = a
    params.inc = inc
    params.ecc = 0.0
    params.w = 90.0
    params.limb_dark = "quadratic"
    params.u = [u1, u2]

    model = batman.TransitModel(params, t)
    return model.light_curve(params)


def fit_transit(time, flux, flux_err, init_t0, init_per, init_depth, window_days=0.25):
    """Fit a batman transit model around mid-transit using scipy.optimize.curve_fit."""
    # Zoom into ±window_days around each transit
    phase_init = ((time - init_t0 + 0.5 * init_per) % init_per) - 0.5 * init_per
    mask = np.abs(phase_init) < window_days
    t_fit, f_fit, err_fit = time[mask], flux[mask], flux_err[mask]

    init_rp = np.sqrt(max(init_depth, 1e-5))
    p0 = [init_t0, init_per, init_rp, 10.0, 88.0]  # [t0, per, Rp/R*, a/R*, inc]
    bounds = (
        [init_t0 - 0.05, init_per - 0.02, 0.005, 2.0, 75.0],
        [init_t0 + 0.05, init_per + 0.02, 0.30, 50.0, 90.0],
    )

    popt, pcov = curve_fit(
        lambda t, t0, per, rp, a, inc: batman_model(t, t0, per, rp, a, inc),
        t_fit,
        f_fit,
        p0=p0,
        sigma=err_fit,
        absolute_sigma=True,
        bounds=bounds,
        maxfev=10000,
    )
    perr = np.sqrt(np.diag(pcov))
    t0, per, rp, a, inc = popt

    # Derived physical parameters
    inc_rad = np.radians(inc)
    b = a * np.cos(inc_rad)
    arg = np.clip((1.0 / a) * np.sqrt(max((1.0 + rp) ** 2 - b**2, 0.0)) / np.sin(inc_rad), 0.0, 1.0)
    duration_hr = (per / np.pi) * np.arcsin(arg) * 24.0

    return {
        "t_fit": t_fit,
        "f_fit": f_fit,
        "popt": popt,
        "t0": t0,
        "per": per,
        "rp_rs": rp,
        "rp_rs_err": perr[2],
        "a_rs": a,
        "inc_deg": inc,
        "impact_b": b,
        "duration_hr": duration_hr,
    }


def plot_transit_fit(fit_result, planet_name, xlim=0.25):
    """Plot phase-folded TESS flux vs. batman model (top) and residuals (bottom)."""
    t_fit = fit_result["t_fit"]
    f_fit = fit_result["f_fit"]
    t0, per, rp, a, inc = fit_result["popt"]

    model_flux = batman_model(t_fit, t0, per, rp, a, inc)
    residuals_ppm = (f_fit - model_flux) * 1e6

    phase = ((t_fit - t0 + 0.5 * per) % per) - 0.5 * per
    order = np.argsort(phase)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.scatter(phase, f_fit, s=8, alpha=0.25, color="gray", label="TESS Flux")
    ax1.plot(phase[order], model_flux[order], color="crimson", lw=2.5, label="batman Model")
    ax1.set_ylabel("Normalized Flux")
    ax1.set_title(
        f"{planet_name} | $R_p/R_*$ = {rp:.4f} | P = {per:.4f} d | "
        f"b = {fit_result['impact_b']:.2f} | $T_{{14}}$ = {fit_result['duration_hr']:.2f} hr"
    )
    ax1.legend()

    ax2.scatter(phase, residuals_ppm, s=8, alpha=0.35, color="steelblue")
    ax2.axhline(0, color="black", ls="--", lw=1)
    ax2.set_ylabel("Residuals (ppm)")
    ax2.set_xlabel("Time from Mid-Transit (days)")
    ax2.set_xlim(-xlim, xlim)

    plt.tight_layout()
    plt.show()


def run_transit_fit(tic_id, planet_name, period_min=1.0, period_max=15.0, window_days=0.25, sector_index=0):
    """Download TESS SPOC data, get BLS guesses, fit batman model, and plot residuals."""
    search = lk.search_lightcurve(tic_id, mission="TESS", author="SPOC")
    lc = search[sector_index].download()

    clean_lc = (
        lc.remove_nans()
        .remove_outliers(sigma_upper=5, sigma_lower=20)
        .flatten(window_length=401)
    )

    period_grid = np.linspace(period_min, period_max, 10000)
    bls = clean_lc.to_periodogram(method="bls", period=period_grid, frequency_factor=500)

    fit_res = fit_transit(
        time=clean_lc.time.value,
        flux=clean_lc.flux.value,
        flux_err=clean_lc.flux_err.value,
        init_t0=bls.transit_time_at_max_power.value,
        init_per=bls.period_at_max_power.value,
        init_depth=bls.depth_at_max_power.value,
        window_days=window_days,
    )

    print(f"=== {planet_name} ({tic_id}) ===")
    print(f"Rp/R*:            {fit_res['rp_rs']:.4f} ± {fit_res['rp_rs_err']:.4f}")
    print(f"Orbital Period:   {fit_res['per']:.4f} days")
    print(f"Duration (T14):   {fit_res['duration_hr']:.2f} hours")
    print(f"Impact Parameter: {fit_res['impact_b']:.2f}")

    plot_transit_fit(fit_res, planet_name, xlim=window_days)

    return {
        "Planet": planet_name,
        "TIC ID": tic_id,
        "Rp/R*": round(fit_res["rp_rs"], 4),
        "Period (d)": round(fit_res["per"], 4),
        "Duration (hr)": round(fit_res["duration_hr"], 2),
        "Impact b": round(fit_res["impact_b"], 2),
    }
