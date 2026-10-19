"""Optional physical-coordinate MCMC using the original observable prior.

The likelihood is evaluated on the original observations. Saved posterior
draws provide initial positions only, never an additional likelihood or prior.
"""

import copy
import json
from pathlib import Path

import emcee
import numpy as np
from scipy.special import logsumexp

from grbfit.artifacts import _json_safe
from grbfit.data import load_data, prepare_fit_data, prepare_upper_limit_data
from grbfit.extinction import PARAMETER_PREFIX
from grbfit.fit import (
    log_likelihood, make_model, sample_ensemble, to_sampling_value,
    to_physical_value, uses_log10_sampling,
)
from grbfit.models import UnsupportedBreakOrderingError
from grbfit.physical import (
    OBSERVABLES, REGIMES, WIND_A, _relations, derive_physical_posterior,
    jet_half_angle, plot_physical_corner,
)


def refit_eligibility(keys):
    missing = [key for key in OBSERVABLES if key not in keys]
    return None if not missing else "Observables were not sampled: " + ", ".join(missing)


def reload_fit_data(metadata, posterior_path, data_dir=None):
    """Replay archived data cuts, without changing the archive or working dir."""
    cfg = copy.deepcopy(metadata["config"])
    base = Path(data_dir).resolve() if data_dir is not None else Path(posterior_path).resolve().parent
    for key in ("radio_file", "other_file", "batxrt_file"):
        value = cfg["data"].get(key)
        if value is None:
            cfg["data"].pop(key, None)
            continue
        path = Path(value).expanduser()
        path = path if path.is_absolute() else base / path
        # load_data normally skips missing optional files. A refit must not
        # silently fit a different subset of the original observations.
        if not path.is_file():
            raise ValueError(f"Original data file unavailable: {path}. Use --data-dir to locate it.")
        cfg["data"][key] = str(path.resolve())
    if "radio_file" not in cfg["data"]:
        raise ValueError("Archived configuration has no data.radio_file")
    frame = load_data(cfg)
    x, y, err, upper, _, _ = prepare_fit_data(frame, cfg)
    for key in ("extinction_bands", "extinction_band_frequencies"):
        if cfg["fit"].get(key, {}) != metadata["config"]["fit"].get(key, {}):
            raise ValueError("Reloaded data produce different extinction bands from the archived fit")
    return cfg, x, y, err, prepare_upper_limit_data(upper, cfg)


class PhysicalTarget:
    """Density in log10 physical coordinates, marginalizing spectral branches."""

    def __init__(self, cfg, keys, fixed, x, y, err, upper, *, z, distance_cm):
        reason = refit_eligibility(keys)
        if reason:
            raise ValueError(reason)
        self.cfg = copy.deepcopy(cfg)
        self.keys = list(keys)
        self.fixed = dict(fixed)
        self.cfg["fit"].update(param_keys=self.keys, fixed_params=self.fixed)
        self.k, self.t0 = cfg["model"]["k"], cfg["burst"]["t0"]
        self.z, self.distance_cm = z, distance_cm
        self.fit_jet = "t_j" in keys
        self.has_jet = self.fit_jet or "t_j" in fixed
        self.nuisance = [key for key in keys if key not in OBSERVABLES and key != "t_j"]
        self.physical_keys = ["E_k_iso", "n" if self.k == 0 else "A_star", "epsilon_e", "epsilon_B"]
        if self.fit_jet:
            self.physical_keys.append("theta_j_rad")
        self.sampling_keys = self.physical_keys + self.nuisance
        self.bounds = []
        for key in keys:
            bounds = (cfg["fit"].get("extinction_correction_bounds", [1, 1000])
                      if key.startswith(PARAMETER_PREFIX) else cfg["fit"]["bounds"][key])
            low, high = [to_sampling_value(key, value) for value in bounds]
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError(f"Invalid archived sampling bounds for {key}")
            self.bounds.append((low, high))
        self.bounds = np.asarray(self.bounds)
        self.bounds_by_key = dict(zip(self.keys, self.bounds))
        self.model = make_model(self.cfg)
        self.x, self.y, self.err = x, y, err
        self.upper = upper if cfg["fit"].get("fit_upper_limits", True) else None

    def map_branch(self, q, regime):
        """Return linear observable theta and log|d observable_q / d q|.

        Nuisance coordinates are unchanged. Although p enters the spectral
        coefficients, its identity row makes the full Jacobian block triangular.
        """
        q = np.asarray(q, dtype=float)
        if q.shape != (len(self.sampling_keys),) or not np.isfinite(q).all():
            return None
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            physical = 10.0 ** q[:len(self.physical_keys)]
        if not np.isfinite(physical).all() or np.any(physical <= 0) or physical[2] + physical[3] > 1:
            return None
        params = dict(self.fixed)
        for key, value in zip(self.nuisance, q[len(self.physical_keys):]):
            low, high = self.bounds_by_key[key]
            if not low < value < high:
                return None
            if uses_log10_sampling(key) and not -300 < value < 300:
                return None
            params[key] = to_physical_value(key, value)
        p = params.get("p", self.cfg["model"].get("p", 2.2))
        if p <= 2:
            return None
        intercept, powers = _relations(p, self.k, self.t0, self.z, self.distance_cm, regime)
        log_values = np.log(physical[:4])
        if self.k == 2:
            log_values[1] += np.log(WIND_A)
        log_obs = intercept + powers @ log_values - np.log([1, 1e9, 1e9, 1e9])
        _, a, m, c = log_obs
        if not {"slow": a < m < c, "fast": a < c < m,
                "self_absorbed_slow": m < a < c}[regime]:
            return None
        if regime == "self_absorbed_slow":
            log_obs[0] -= (2-p)/2 * (m-a)
            # Adding multiples of the other rows leaves the determinant unchanged.
        log_jacobian = np.linalg.slogdet(powers)[1]
        if self.has_jet:
            if self.fit_jet:
                angle = physical[4]
                if not 0 < angle < np.pi/2:
                    return None
                one_day_angle = jet_half_angle(physical[0], physical[1], 1., self.z, self.k)
                slope = (8-2*self.k)/(3-self.k)
                log_tj = slope * (np.log(angle) - np.log(one_day_angle))
                if not -690 < log_tj < 690:
                    return None
                params["t_j"] = np.exp(log_tj)
                log_jacobian += np.log(slope)
            elif not 0 < jet_half_angle(physical[0], physical[1], params["t_j"], self.z, self.k) < np.pi/2:
                return None
            if params["t_j"] <= self.t0:
                return None
        if not np.isfinite(log_obs).all() or np.any(np.abs(log_obs) > 690):
            return None
        params.update(zip(OBSERVABLES, np.exp(log_obs)))
        theta = np.array([params[key] for key in self.keys])
        observable_q = np.array([to_sampling_value(key, val) for key, val in zip(self.keys, theta)])
        if np.any(observable_q <= self.bounds[:, 0]) or np.any(observable_q >= self.bounds[:, 1]):
            return None
        return theta, float(log_jacobian)

    def branches(self, q):
        result = []
        for regime in REGIMES:
            mapped = self.map_branch(q, regime)
            if mapped is None:
                continue
            theta, jacobian = mapped
            try:
                likelihood = log_likelihood(theta, self.model, self.x, self.y, self.err, self.upper)
            except UnsupportedBreakOrderingError:
                continue
            if np.isfinite(likelihood + jacobian):
                result.append((regime, theta, likelihood + jacobian))
        return result

    def __call__(self, q):
        branches = self.branches(q)
        return float(logsumexp([item[2] for item in branches])) if branches else -np.inf


def initialize_walkers(target, samples, derived, status, nwalkers, rng):
    """Use joint draws first, then bounded attempts to repair a sparse ensemble."""
    valid = np.flatnonzero(status == "valid")
    if not len(valid):
        raise ValueError("No valid transformed joint draws available to initialize the physical fit")
    count = len(target.physical_keys)
    seeds = np.log10(derived[valid, :count])
    if target.nuisance:
        nuisance = np.array([[to_sampling_value(key, row[target.keys.index(key)])
                             for key in target.nuisance] for row in samples[valid]])
        seeds = np.column_stack([seeds, nuisance])
    pool = []
    # Limit validation work on large archives; invalid points do not enter the ensemble.
    for index in rng.permutation(len(seeds))[:max(1000, 10*nwalkers)]:
        if np.isfinite(target(seeds[index])):
            pool.append(seeds[index])
        if len(pool) >= nwalkers:
            break
    if not pool:
        raise ValueError("No initial joint draws have finite probability with the reloaded data and archived bounds")
    pool = np.asarray(pool)
    pos = pool[rng.choice(len(pool), nwalkers, replace=len(pool) < nwalkers)].copy()
    if emcee.ensemble.walkers_independent(pos):
        return pos
    scale = np.maximum(np.std(seeds, axis=0), 1e-3)
    # Perturb the whole joint point; always validate the actual target support.
    for _ in range(20):
        for i in range(nwalkers):
            for _ in range(100):
                trial = pos[i] + rng.normal(size=pos.shape[1]) * scale * .01
                if np.isfinite(target(trial)):
                    pos[i] = trial
                    break
        if emcee.ensemble.walkers_independent(pos):
            return pos
    raise ValueError("Could not initialize a finite, full-rank physical walker ensemble")


def make_physical_sampler(nwalkers, target):
    # Differential-evolution proposals help cross separated spectral branches;
    # both kernels preserve the same target and need no posterior reweighting.
    return emcee.EnsembleSampler(
        nwalkers, len(target.sampling_keys), target,
        moves=[(emcee.moves.StretchMove(), .5), (emcee.moves.DEMove(), .5)],
    )


def run_physical_refit(samples, keys, metadata, derived, status, conversion_report,
                       posterior_path, output_dir, *, data_dir=None, rng=None,
                       trigger="Too few points to create valid contours"):
    """Run one fallback and save independent artifacts; return its JSON report."""
    reason = refit_eligibility(keys)
    if reason:
        raise ValueError(reason)
    rng = np.random.default_rng() if rng is None else rng
    cfg, x, y, err, upper = reload_fit_data(metadata, posterior_path, data_dir)
    target = PhysicalTarget(cfg, keys, metadata["fixed_params"], x, y, err, upper,
                            z=conversion_report["redshift"], distance_cm=conversion_report["distance_cm"])
    ndim = len(target.sampling_keys)
    nwalkers = max(2*ndim, int(cfg["fit"].get("nwalkers", max(32, 2*ndim+2))))
    pos = initialize_walkers(target, samples, derived, status, nwalkers, rng)
    sampler = make_physical_sampler(nwalkers, target)
    # Seed emcee separately without changing the caller's global random state.
    sampler.random_state = np.random.RandomState(int(rng.integers(2**32))).get_state()
    print(f"Physical refit triggered by {trigger}; using the original data.")
    sample_ensemble(sampler, pos, cfg["fit"], retain_all=True)
    chain = sampler.get_chain(flat=True)  # Preserve all production draws.
    diagnostics = dict(sampler.grbfit_diagnostics, thin=1, nwalkers=nwalkers,
                       moves={"StretchMove": .5, "DEMove": .5})
    try:
        tau = sampler.get_autocorr_time(tol=0)
        usable = np.isfinite(tau) & (tau > 0)
        diagnostics["autocorrelation_time"] = dict(zip(target.sampling_keys, np.where(usable, tau, np.nan)))
        diagnostics["effective_sample_size"] = dict(zip(target.sampling_keys,
                                                        len(chain)/np.where(usable, tau, np.nan)))
    except emcee.autocorr.AutocorrError:
        diagnostics.update(autocorrelation_time=None, effective_sample_size=None)

    # A physical point may have several observable preimages. Draw the branch
    # conditional on that point, rather than choosing whichever was checked first.
    observable_samples, regimes = [], []
    for q in chain:
        branches = target.branches(q)
        weights = np.array([item[2] for item in branches])
        selected = rng.choice(len(branches), p=np.exp(weights-logsumexp(weights)))
        regime, theta, _ = branches[selected]
        observable_samples.append(theta)
        regimes.append(regime)
    observable_samples = np.asarray(observable_samples)
    refit_metadata = dict(metadata, config=target.cfg, sampler=diagnostics)
    values, names, new_status, report = derive_physical_posterior(
        observable_samples, keys, refit_metadata, z=target.z, distance_cm=target.distance_cm,
    )
    if not np.all(new_status == "valid"):
        raise ValueError("Refit produced a draw outside the physical conversion domain")
    for key in target.nuisance:
        column = observable_samples[:, keys.index(key)]
        values = np.column_stack([values, column])
        names.append(key)
        unit = metadata["parameter_units"][key]
        lo, median, hi = np.percentile(column, [16, 50, 84])
        report["parameter_units"][key] = unit
        report["summary"][key] = dict(median=median, q16=lo, q84=hi, unit=unit)
    report.update(
        format="grbfit.physical_refit", format_version=1,
        method="physical_coordinate_mcmc", prior="original_observable_prior_conditioned_on_physical_domain",
        input_file=str(Path(posterior_path).resolve()), sampler=diagnostics,
        sampling_param_keys=target.sampling_keys,
        sampling_coordinates=["log10" if key in target.physical_keys or uses_log10_sampling(key) else "linear"
                              for key in target.sampling_keys],
        geometry="sampled" if target.fit_jet else "conditional_on_fixed_t_j" if target.has_jet else "absent",
        data_files=cfg["data"], detection_count=len(y), upper_limit_count=0 if upper is None else len(upper[1]),
        distance_source=conversion_report["distance_source"], cosmology=conversion_report["cosmology"],
        outcome="completed", converged=diagnostics["converged"],
        trigger=trigger,
    )
    report["warnings"] = [] if diagnostics["converged"] else ["Physical refit convergence was not established."]
    if target.has_jet and not target.fit_jet:
        report["warnings"].append("Jet angle is derived conditional on fixed t_j; geometry was not sampled.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    def save():
        encoded = json.dumps(_json_safe(report), indent=2, allow_nan=False)
        np.savez_compressed(output / "physical_samples.npz", samples=values,
                            param_keys=np.asarray(names), status=new_status,
                            observable_samples=observable_samples, observable_param_keys=np.asarray(keys),
                            regime=np.asarray(regimes), sampling_chain=sampler.get_chain(),
                            log_probability=sampler.get_log_prob(), metadata_json=np.asarray(encoded))
        (output / "physical_summary.json").write_text(encoded + "\n")

    save()  # Keep samples even if plotting fails.
    warned = plot_physical_corner(values, names, new_status, output / "physical_corner.png")
    report["contour_warning"] = warned
    if warned:
        report["warnings"].append("Physical refit still produced the contour warning; no further refit was attempted.")
    save()
    return _json_safe(report)
