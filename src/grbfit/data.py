import pandas as pd
import numpy as np
import warnings
from grbfit.extinction import PARAMETER_PREFIX, validate_extinction_config, group_band_frequencies

SECONDS_PER_DAY = 24 * 60 * 60
KEV_TO_HZ = 2.417989242e17
JY_IN_CGS = 1e-23
XRT_NU_LOWER_HZ = 0.3 * KEV_TO_HZ
XRT_NU_UPPER_HZ = 10.0 * KEV_TO_HZ
XRT_CENTER_FREQ_GHZ = np.sqrt(XRT_NU_LOWER_HZ * XRT_NU_UPPER_HZ) * 1e-9
X_RAY_MIN_FREQ_GHZ = XRT_NU_LOWER_HZ * 1e-9
SWIFT_COLUMNS = ["obsdate", "freq", "flux", "err", "rms", "instrument"]


def _xrt_band_flux_to_fnu(band_flux, beta):
    """Convert integrated 0.3-10 keV flux to F_nu at the geometric band center."""
    nu_lower = XRT_NU_LOWER_HZ
    nu_upper = XRT_NU_UPPER_HZ

    if np.isclose(beta, 1.0):
        return (
            band_flux
            / np.sqrt(nu_lower * nu_upper)
            / np.log(nu_upper / nu_lower)
        )

    if beta > 1.0:
        denominator = 1.0 - (nu_upper / nu_lower) ** (-(beta - 1.0))
        return (
            ((beta - 1.0) * band_flux / nu_lower)
            * (nu_lower / nu_upper) ** (beta / 2.0)
            / denominator
        )

    denominator = 1.0 - (nu_lower / nu_upper) ** (1.0 - beta)
    return (
        ((1.0 - beta) * band_flux / nu_upper)
        * (nu_upper / nu_lower) ** (beta / 2.0)
        / denominator
    )


def _xrt_band_flux_to_microjy(band_flux, beta, absorption_ratio):
    # absorption_ratio is unabsorbed flux / observed flux from the XRT spectrum.
    corrected_band_flux = band_flux * absorption_ratio
    fnu_cgs = _xrt_band_flux_to_fnu(corrected_band_flux, beta)
    return (fnu_cgs / JY_IN_CGS) * 1e6


def load_swift_data(filepath, xrt_photon_index, absorption_ratio):
    if xrt_photon_index is None:
        raise ValueError("xrt_photon_index is required when loading XRT data.")
    if absorption_ratio is None:
        raise ValueError("absorption_ratio is required when loading XRT data.")

    data = []
    beta = float(xrt_photon_index) - 1.0
    absorption_ratio = float(absorption_ratio)

    if absorption_ratio <= 0:
        raise ValueError("data.absorption_ratio must be greater than 0.")

    reading_pc = False

    with open(filepath, "r") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue

            line_upper = line.upper()

            if not reading_pc:
                if line.startswith("!"):
                    section = line[1:].strip().lower()
                    if section == "pc":
                        reading_pc = True
                    elif section == "pc_incbad":
                        warnings.warn(
                            "You are including XRT data marked as bad",
                            UserWarning,
                            stacklevel=2,
                        )
                        reading_pc = True
                continue

            if line.startswith("!"):
                # Inside the PC block a "!" line is either the header of the
                # next section, which ends this one, or a data row the user
                # commented out (excising an X-ray flare, say). Telling them
                # apart matters: treating a commented row as a section header
                # silently discarded that row AND every row after it.
                remainder = line[1:].strip().split()
                try:
                    float(remainder[0])
                except (IndexError, ValueError):
                    break
                continue
            if line_upper.startswith("NO"):
                break

            if line_upper.startswith("READ"):
                continue

            try:
                values = list(map(float, line.split()))
                time = values[0] / SECONDS_PER_DAY
                band_flux = values[3]
                err_plus = values[4]
                err_minus = abs(values[5])
            except (ValueError, IndexError) as exc:
                raise ValueError(
                    f"Could not parse XRT data line {line_number} in {filepath!r}; "
                    "expected at least 6 numeric columns."
                ) from exc

            flux = _xrt_band_flux_to_microjy(band_flux, beta, absorption_ratio)
            err = 0.5 * (
                _xrt_band_flux_to_microjy(abs(err_plus), beta, absorption_ratio)
                + _xrt_band_flux_to_microjy(err_minus, beta, absorption_ratio)
            )

            data.append({
                "obsdate": time,
                "freq": XRT_CENTER_FREQ_GHZ,
                "flux": flux,
                "err": err,
                "rms": 0.1 * abs(flux),
                "instrument": "XRT",
            })

    return pd.DataFrame(data, columns=SWIFT_COLUMNS)


def _require_xrt_config(cfg):
    missing = []

    if cfg["data"].get("xrt_photon_index") is None:
        missing.append("data.xrt_photon_index")

    if cfg["data"].get("absorption_ratio") is None:
        missing.append("data.absorption_ratio")

    if missing:
        raise ValueError(
            "An XRT data file was provided, so config.yaml must also define "
            f"{' and '.join(missing)}."
        )


def load_data(cfg):

    # 📡 radio (required)
    plotdata = pd.read_csv(cfg["data"]["radio_file"])
    plotdata["instrument"] = "radio"

    dfs = [plotdata]

    # 📄 optional files
    if "other_file" in cfg["data"]:
        other_file = cfg["data"]["other_file"]
        try:
            otherdata = pd.read_csv(other_file)
            otherdata["instrument"] = "other"
            dfs.append(otherdata)
        except FileNotFoundError:
            print(f"⚠️ Warning: {other_file} not found, skipping")

    # 🔥 NEW: Swift support
    if "batxrt_file" in cfg["data"] and cfg["data"]["batxrt_file"] is not None:
        _require_xrt_config(cfg)
        try:
            swift_df = load_swift_data(
                cfg["data"]["batxrt_file"],
                cfg["data"]["xrt_photon_index"],
                cfg["data"]["absorption_ratio"],
            )
            dfs.append(swift_df)
        except FileNotFoundError:
            print(f"⚠️ Warning: {cfg['data']['batxrt_file']} not found, skipping")

    # 📦 combine everything
    data = pd.concat(dfs, ignore_index=True)

    # optional: sort for sanity
    data = data.sort_values(by="freq").copy()

    return data

def prepare_fit_data(df, cfg):
    enable_extinction = validate_extinction_config(cfg)
    cfg["fit"]["extinction_bands"] = {}
    cfg["fit"]["extinction_band_frequencies"] = {}
    z = cfg["burst"].get("z", None)
    if enable_extinction:
        z = float(z)
    
    df = df.copy()
    
    if z is not None:
        df["freq_rest"] = df["freq"] * (1 + z)
    else:
        df["freq_rest"] = df["freq"]

    fitdata = df.copy()
    # Minimum observed frequency (GHz); excluded rows remain available to plot.
    min_freq = cfg["fit"].get("min_freq")
    if min_freq is not None:
        try:
            min_freq = float(min_freq)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "fit.min_freq must be a finite, non-negative frequency in GHz."
            ) from exc
        if not np.isfinite(min_freq) or min_freq < 0:
            raise ValueError(
                "fit.min_freq must be a finite, non-negative frequency in GHz."
            )
        fitdata = fitdata[fitdata["freq"] >= min_freq]

    # remove BAT
    fitdata = fitdata[fitdata["instrument"] != "BAT"]
    
    fit_xrt = cfg["fit"].get("fit_xrt",False)

    # The start-time cut is independent of the redshift and of the frequency
    # cuts below, so apply it unconditionally. It used to sit inside both
    # redshift-dependent branches, which silently disabled it whenever
    # burst.z was absent and let the early steep-decay/flare data into the fit.
    fitstart = cfg["burst"].get("fitstart")
    if fitstart is not None:
        fitstart = float(fitstart)
        if not np.isfinite(fitstart):
            raise ValueError("burst.fitstart must be a finite time in days.")
        fitdata = fitdata[fitdata["obsdate"] > fitstart]

    if z is None and cfg["fit"].get("max_rest_freq") is not None:
        warnings.warn(
            "burst.z is not set, so fit.max_rest_freq and the X-ray selection "
            "cannot be applied; every band that survives fit.min_freq is being "
            "fitted. Set burst.z to enable the rest-frame frequency cut.",
            UserWarning,
            stacklevel=2,
        )

    # Preserve legacy selection when the optional corrections are disabled.
    if enable_extinction:
        cutoff = float(cfg["fit"]["max_rest_freq"])
        is_xray = fitdata["freq"] >= X_RAY_MIN_FREQ_GHZ
        above_cutoff = fitdata["freq_rest"] >= cutoff
        candidates = fitdata[above_cutoff & ~is_xray]
        detections = candidates[(candidates["flux"] > 0) & (candidates["err"] > 0)]
        groups = group_band_frequencies(candidates["freq"].values)
        eligible_groups = [
            group for group in groups
            if detections["freq"].isin(group).sum() >= 3
        ]
        cfg["fit"]["extinction_band_frequencies"] = {
            f"{PARAMETER_PREFIX}{i}": group
            for i, group in enumerate(eligible_groups, start=1)
        }
        cfg["fit"]["extinction_bands"] = {
            key: group[0]
            for key, group in cfg["fit"]["extinction_band_frequencies"].items()
        }
        eligible = [frequency for group in eligible_groups for frequency in group]
        fitdata = fitdata[
            ((~above_cutoff | fitdata["freq"].isin(eligible)) & ~is_xray)
            | (is_xray & fit_xrt)
        ]
    elif z is not None and "max_rest_freq" in cfg["fit"]:
        below_cutoff = fitdata["freq_rest"] < cfg["fit"]["max_rest_freq"]
        if fit_xrt:
            below_cutoff |= fitdata["freq"] >= X_RAY_MIN_FREQ_GHZ
        fitdata = fitdata[below_cutoff]
    print("Total points:", len(df))
    print("After cuts:", len(fitdata))

    # 🧠 identify upper limits
    is_detection = (fitdata["flux"] > 0) & (fitdata["err"] > 0)
    is_upper = ~is_detection

    # ✅ detections (used for fitting)
    det = fitdata[is_detection]
    if det.empty:
        raise ValueError(
            "No detections remain for fitting after data cuts; "
            "check fit.min_freq and other selection settings."
        )

    t = det["obsdate"].values
    nu = det["freq"].values
    instrument_det = det["instrument"].values   # 👈 aligned with t, nu
    print("Freq range (GHz):", nu.min(), nu.max())

    y = det["flux"].values * 1e-6
    yerr = np.sqrt(det["err"]**2 + det["rms"]**2).values * 1e-6

    # Return selected upper limits for fitting and plotting.
    upper = fitdata[is_upper]

    # 👉 NEW: identify excluded points
    excluded = df.loc[~df.index.isin(fitdata.index)]
    return (t, nu), y, yerr, upper, excluded, instrument_det


def prepare_upper_limit_data(upper_df, cfg):
    """Return ((time_days, frequency_GHz), limit_Jy, sigma_Jy), or None.

    Input rows must already have passed prepare_fit_data's selection cuts.
    Existing nondetection sentinels in flux/err are not measurements; only
    |rms| supplies the noise and the corresponding 3-sigma threshold.
    """
    enabled = cfg.get("fit", {}).get("fit_upper_limits", True)
    if not isinstance(enabled, bool):
        raise ValueError("fit.fit_upper_limits must be true or false.")
    if not enabled or upper_df is None or upper_df.empty:
        return None

    values = upper_df[["obsdate", "freq", "rms"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    t, nu, rms = values.T
    sigma = np.abs(rms) * 1e-6
    limit = 3.0 * sigma
    valid = (
        np.isfinite(t) & (t > 0) & np.isfinite(nu) & (nu > 0)
        & np.isfinite(sigma) & (sigma > 0) & np.isfinite(limit)
    )
    if not np.all(valid):
        rows = upper_df.index[~valid].tolist()
        raise ValueError(
            f"Invalid upper-limit rows (DataFrame indices {rows}): "
            "obsdate, freq, and |rms| must be finite and positive."
        )
    return (t, nu), limit, sigma
