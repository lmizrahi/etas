#!/usr/bin/env python
# coding: utf-8
"""Simulation of earthquake catalogs with the ETAS model.

As described by Mizrahi et al. (2021), The Effect of Declustering on the
Size Distribution of Mainshocks, Seismological Research Letters,
https://doi.org/10.1785/0220200231.

- `generate_catalog` simulates a synthetic catalog from scratch:
  background events, then aftershocks generation by generation.
- `ETASSimulation` simulates continuations of an observed catalog
  after an inversion (forecasts), many times.

Units as in `etas.inversion`: km, days, rates per km² and day.
Random numbers come from numpy's global generator; `ETASSimulation.simulate`
reseeds it for each catalog (see its notes).
"""

import datetime as dt
import decimal
import logging
import os
import pprint

import geopandas as gpd
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from scipy.special import gamma as gamma_func
from scipy.special import gammainccinv
from shapely.geometry import Polygon

from etas.inversion import (ETASParameterCalculation, _make_parent_dir,
                            branching_integral, branching_ratio,
                            expected_aftershocks, haversine,
                            parameter_dict2array, round_half_up, to_days,
                            upper_gamma_ext)
from etas.mc_b_est import simulate_magnitudes, simulate_magnitudes_from_zone

logger = logging.getLogger(__name__)


def bin_to_precision(x: np.ndarray | list, delta_x: float = 0.1) -> np.ndarray:
    """
    Rounds a float number x to a given precision. If precision not given,
    assumes 0.1 bin size

    Args:
        x: decimal number that needs to be rounded
        delta_x: size of the bin, optional

    Returns:
        Value rounded to the given precision.
    """
    if x is None:
        raise ValueError("x cannot be None")

    if isinstance(x, list):
        x = np.array(x)
    d = decimal.Decimal(str(delta_x))
    decimal_places = abs(d.as_tuple().exponent)
    return np.round(round_half_up(x / delta_x) * delta_x, decimal_places)


def inverse_upper_gamma_ext(a, y):
    # TODO: find a more elegant way to do this
    """Inverse of `etas.inversion.upper_gamma_ext` in ``x``.

    Finds ``x`` with ``upper_gamma_ext(a, x) = y``. For ``a > 0`` this uses
    ``scipy.special.gammainccinv``; otherwise a numerical inverse
    (``pynverse``, with a Nelder-Mead fallback where that fails).

    Parameters
    ----------
    a : float
    y : np.ndarray

    Returns
    -------
    np.ndarray
    """
    if a > 0:
        return gammainccinv(a, y / gamma_func(a))
    else:
        import warnings

        from pynverse import inversefunc
        from scipy.optimize import minimize

        def uge(x):
            return upper_gamma_ext(a, x)

        # numerical inverse
        def num_inv(a, y):
            def diff(x, xhat):
                xt = upper_gamma_ext(a, x)
                return (xt - xhat) ** 2

            x = np.zeros(len(y))
            for idx, y_value in enumerate(y):
                res = minimize(
                    diff, 1.0, args=(y_value), method="Nelder-Mead", tol=1e-6
                )
                x[idx] = res.x[0]

            return x

        warnings.filterwarnings("ignore")
        result = inversefunc(uge, y)
        warnings.filterwarnings("default")

        # where inversefunc was unable to calculate a result, calculate
        # numerical approximation
        nan_idxs = np.argwhere(np.isnan(result)).flatten()
        if len(nan_idxs) > 0:
            num_res = num_inv(a, y[nan_idxs])
            result[nan_idxs] = num_res

        return result


def transform_parameters(par, beta, delta_m, dm_max_orig=None):
    """
    Transform the ETAS parameters to a different reference magnitude.

    Args:
        par (dict): A dictionary containing original parameter values.
        beta (float): The beta value used in the transformation.
        delta_m (float): The difference in reference magnitude
            (m_ref_new - m_ref_old)
        dm_max_orig (float): Difference between max magnitude and
            m_ref in original parameters. only required if alpha-beta >= 0

    Returns:
        dict: A dictionary with the transformed parameter values.

    """
    par_corrected = par.copy()
    if delta_m == 0:
        return par_corrected

    alpha_minus_beta = par["a"] - par["rho"] * par["gamma"] - beta

    if dm_max_orig is not None:
        branching_integral_orig = branching_integral(
            alpha_minus_beta, dm_max_orig)
        branching_integral_new = branching_integral(
            alpha_minus_beta,
            (dm_max_orig - delta_m if dm_max_orig is not None else None),
        )
        branching_integral_ratio = \
            branching_integral_new / branching_integral_orig
    else:
        assert alpha_minus_beta < 0, (
            "for unlimited magnitudes, " "alpha-beta must be negative."
        )
        branching_integral_ratio = 1

    par_corrected["log10_mu"] -= delta_m * beta / np.log(10)
    par_corrected["log10_d"] += delta_m * par_corrected["gamma"] / np.log(10)
    par_corrected["log10_k0"] += (delta_m * par_corrected["gamma"]
                                  * par_corrected["rho"] / np.log(10)
                                  - np.log10(branching_integral_ratio))

    return par_corrected


def parameters_from_standard_formulation(
        par_st, par_here, delta_m_ref=0, beta=np.log(10), dm_max_st=None):
    """
    Convert parameters of standard ETAS formulation (without spatial kernel)
    to parameters used here.

    Args:
        par_st (dict): A dictionary containing the parameters
            in standard formulation.
        par_here (dict): A dictionary containing spatial parameters
            in the formulation used here (rho, gamma, log10_d).
        delta_m_ref (float, optional) : reference magnitude difference.
            target m_ref minus m_ref of standard formulation.
        dm_max_st (float, optional): The possible magnitude range
            (above m_ref of the standard formulation).
            Used in case alpha-beta is non-negative when ensuring
            branching ratio stays the same when transforming
            to other reference magnitudes.

    Returns:
        dict: A dictionary with the transformed parameters.

    """
    here = par_here.copy()
    # first transform the "here" parameters to m_ref of standard formulation
    result = transform_parameters(
        here,
        beta=beta,
        delta_m=-delta_m_ref,
        dm_max_orig=(
            dm_max_st - delta_m_ref if dm_max_st is not None else None),
    )

    # define parameters based on standard formulation
    result["log10_c"] = par_st["log10_c"]
    result["log10_k0"] = (
        par_st["a"]
        - np.log10(np.pi / result["rho"])
        + (result["rho"] * result["log10_d"])
    )
    result["omega"] = par_st["p"] - 1
    result["log10_tau"] = 12.26 if result["omega"] <= 0 else np.inf
    result["a"] = par_st["alpha"] * \
        np.log(10) + par_here["rho"] * par_here["gamma"]

    # transform back to reference magnitude of interest
    result = transform_parameters(
        result, beta=beta, delta_m=delta_m_ref, dm_max_orig=dm_max_st
    )
    return result


def parameters_from_etes_formulation(etes_par, par, delta_m_ref=0):
    """
    Convert parameters of standard ETAS formulation (without spatial kernel)
    to parameters used here.

    Args:
        etes_par (dict): A dictionary containing the parameters
            in ETES formulation.
        par (dict): A dictionary containing parameters
            in the formulation used here.
        delta_m_ref (float, optional) : reference magnitude difference.
            target m_ref minus m_ref of standard formulation.

    Returns:
        dict: A dictionary with the transformed parameters.

    """
    result = par.copy()
    result["log10_c"] = etes_par["log10_c"]
    result["log10_k0"] = (
        etes_par["a"]
        - np.log10(np.pi / par["rho"])
        + (par["rho"] * par["log10_d"])
        + etes_par["alpha"] * delta_m_ref
    )
    result["omega"] = etes_par["p"] - 1
    result["log10_tau"] = 12.26 if result["omega"] <= 0 else np.inf
    result["a"] = etes_par["alpha"] * np.log(10) + par["rho"] * par["gamma"]
    return result


def simulate_aftershock_time(log10_c, omega, log10_tau, size=1):
    # time delay in days

    # this function makes sense. I have panicked and checked several times.
    # if you plot a histogram of simulated times with logarithmic bins,
    # make sure to account for bin width!

    """Sample time delays (days) of aftershocks from the tapered Omori kernel.

    Exact inverse-CDF sampling of the density proportional to
    ``exp(-t / tau) / (t + c)^(1 + omega)``. Can be slow for ``omega >= 0``
    (numerical inverse); `simulate_aftershock_time_rejection` is exact
    and fast.

    Parameters
    ----------
    log10_c, omega, log10_tau : float
        Time-kernel parameters.
    size : int
        Number of samples.

    Returns
    -------
    np.ndarray
    """
    c = np.power(10, log10_c)
    tau = np.power(10, log10_tau)
    y = np.random.uniform(size=size)

    return (
        inverse_upper_gamma_ext(-omega, (1 - y)
                                * upper_gamma_ext(-omega, c / tau))
        * tau
        - c
    )


def simulate_aftershock_time_untapered(log10_c, omega, size=1):
    # time delay in days

    # TODO: find a way to sample y values with higher precision that 1e-15
    # otherwise there is a maximum time delay that will be sampled...

    """Sample time delays (days) from the untapered Omori kernel
    ``1 / (t + c)^(1 + omega)``; requires ``omega > 0``.

    Parameters
    ----------
    log10_c, omega : float
    size : int

    Returns
    -------
    np.ndarray
    """
    c = np.power(10, log10_c)
    y = np.random.uniform(size=size)

    return np.power((1 - y), -1 / omega) * c - c


def _simulate_aftershock_time_window(log10_c, omega, log10_tau, start, end):
    """Sample time delays (days) from the time kernel restricted to a
    window of delays.

    One delay per entry of ``start`` and ``end``, from the density
    proportional to ``exp(-t / tau) / (t + c)^(1 + omega)`` on
    ``[start, end]`` (inverse-CDF sampling, exact). With ``start = 0`` and
    ``end = inf`` this is `simulate_aftershock_time`.

    Parameters
    ----------
    log10_c, omega, log10_tau : float
        Time-kernel parameters; ``log10_tau = inf`` (no taper) requires
        ``omega > 0``.
    start, end : np.ndarray
        Window of delays (days) per sample, ``0 <= start < end``.

    Returns
    -------
    np.ndarray
    """
    c = np.power(10, log10_c)
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    y = np.random.uniform(size=len(start))
    if log10_tau == np.inf:
        lower = np.power(start + c, -omega)
        upper = np.power(end + c, -omega)
        return np.power(lower - y * (lower - upper), -1 / omega) - c
    tau = np.power(10, log10_tau)
    lower = upper_gamma_ext(-omega, (start + c) / tau)
    upper = upper_gamma_ext(-omega, (end + c) / tau)
    return inverse_upper_gamma_ext(
        -omega, lower - y * (lower - upper)) * tau - c


def inv_time_cdf_approx(p, c, tau, omega):
    # approximated time kernel: k1 * (t + c)^-(1 + omega) for t < tau,
    # continued by k2 * exp(-t / tau) for t >= tau (continuous at tau).
    # part_a: integral of (t + c)^-(1 + omega) from 0 to tau;
    # for omega = 0 this is the limit ln((tau + c) / c).
    """Inverse CDF of the approximated time kernel.

    The approximation is ``(t + c)^-(1 + omega)`` for ``t < tau``, continued
    by an exponential taper ``exp(-t / tau)`` for ``t >= tau`` (continuous at
    ``tau``). Used by `simulate_aftershock_time_approx` and as proposal
    in `simulate_aftershock_time_rejection`.

    Parameters
    ----------
    p : np.ndarray
        Probabilities in [0, 1).
    c, tau : float
        Time-kernel parameters (not log10).
    omega : float

    Returns
    -------
    np.ndarray
        Time delays in days.
    """
    if omega == 0:
        part_a = np.log(tau + c) - np.log(c)
    else:
        part_a = -1 / omega * (
            np.power(tau + c, -omega) - np.power(c, -omega))
    part_b = np.exp(1) * np.power(tau + c, -(1 + omega)) * (tau / np.exp(1))
    k1 = 1 / (part_a + part_b)
    k2 = k1 * np.exp(1) / np.power(tau + c, 1 + omega)
    p_tau = part_a / (part_a + part_b)  # CDF at t = tau

    with np.errstate(invalid="ignore", divide="ignore"):
        if omega == 0:
            res_a = c * np.exp(p / k1) - c
        else:
            res_a = np.power(
                np.power(c, -omega) - omega * p / k1, -1 / omega) - c
        res_b = np.log(
            (p - p_tau) * (-1) / (tau * k2) + np.exp(-1)
        ) * (-tau)

    # power law below the CDF value at tau, exponential taper above
    return np.where(p < p_tau, res_a, res_b)


def simulate_aftershock_time_rejection(log10_c, omega, log10_tau, size=1):
    """Exact samples of the tapered time kernel
    exp(-t/tau) (t + c)^-(1 + omega)
    (requires 1 + omega > 0), as fast as the approximation: draw from the
    approximated kernel of inv_time_cdf_approx, which lies above the exact one
    everywhere (unnormalized), and accept with probability exact / approximate,
    i.e. exp(-t/tau) for t < tau and ((t + c) / (tau + c))^-(1 + omega) / e
    for t >= tau."""
    if log10_tau == np.inf:
        if omega <= 0:
            raise ValueError("An infinite taper requires omega > 0")
        return simulate_aftershock_time_untapered(log10_c, omega, size=size)
    c = np.power(10, log10_c)
    tau = np.power(10, log10_tau)
    out = np.empty(0)
    while len(out) < size:
        n = int((size - len(out)) * 1.3) + 10
        t = inv_time_cdf_approx(np.random.uniform(size=n), c, tau, omega)
        acc = np.where(
            t < tau,
            np.exp(-t / tau),
            np.power((t + c) / (tau + c), -(1 + omega)) * np.exp(-1),
        )
        out = np.concatenate([out, t[np.random.uniform(size=n) < acc]])
    return out[:size]


def simulate_aftershock_time_approx(log10_c, omega, log10_tau, size=1):
    # time delay in days
    """Sample time delays (days) from the approximated time kernel (see
    `inv_time_cdf_approx`). Fast, but not exact around ``tau``.

    Parameters
    ----------
    log10_c, omega, log10_tau : float
    size : int

    Returns
    -------
    np.ndarray
    """
    c = np.power(10, log10_c)
    tau = np.power(10, log10_tau)
    y = np.random.uniform(size=size)

    return inv_time_cdf_approx(y, c, tau, omega)


def simulate_aftershock_place(log10_d, gamma, rho, mi, mc):
    # x and y offset in km
    """Sample aftershock offsets (km) from the spatial kernel.

    Parameters
    ----------
    log10_d, gamma, rho : float
        Spatial-kernel parameters.
    mi : np.ndarray
        Magnitudes of the parent events (one offset per entry).
    mc : float
        Reference magnitude of the kernel.

    Returns
    -------
    tuple of np.ndarray
        ``(x, y)`` offsets in km.
    """
    d = np.power(10, log10_d)
    d_g = d * np.exp(gamma * (mi - mc))
    y_r = np.random.uniform(size=len(mi))
    r = np.sqrt(np.power(1 - y_r, -1 / rho) * d_g - d_g)
    phi = np.random.uniform(0, 2 * np.pi, size=len(mi))

    x = r * np.sin(phi)
    y = r * np.cos(phi)

    return x, y


def simulate_aftershock_radius(log10_d, gamma, rho, mi, mc):
    # x and y offset in km
    """Sample aftershock distances (km) from the spatial kernel.

    ``r^2`` is distributed with density proportional to
    ``1 / (r^2 + d_m)^(1 + rho)``, where ``d_m = d * exp(gamma * (mi - mc))``.

    Parameters
    ----------
    log10_d, gamma, rho : float
        Spatial-kernel parameters.
    mi : np.ndarray
        Magnitudes of the parent events (one distance per entry).
    mc : float
        Reference magnitude of the kernel.

    Returns
    -------
    np.ndarray
    """
    d = np.power(10, log10_d)
    d_g = d * np.exp(gamma * (mi - mc))
    y_r = np.random.uniform(size=len(mi))
    r = np.sqrt(np.power(1 - y_r, -1 / rho) * d_g - d_g)

    return r


def simulate_background_location(
    latitudes,
    longitudes,
    background_probs,
    scale=0.1,
    grid=False,
    bsla=None,
    bslo=None,
    n=1,
):
    """Sample locations of background events from a set of candidate points.

    Candidate points are kept with probability ``background_probs`` (e.g. the
    background probabilities of the target events of an inversion); new
    locations are drawn among the kept points and perturbed, either by a
    Gaussian with standard deviation ``scale`` (degrees), or, with
    ``grid=True``, uniformly within a grid cell of size ``bsla`` x ``bslo``.

    Parameters
    ----------
    latitudes, longitudes : pd.Series
        Candidate points, in degrees.
    background_probs : array-like
        Probability per candidate point, at most 1.
    scale : float, default 0.1
    grid : bool, default False
    bsla, bslo : float, optional
        Grid cell size in latitude and longitude (degrees), for ``grid=True``.
    n : int, default 1
        Number of locations.

    Returns
    -------
    tuple of pd.Series
        ``(latitudes, longitudes)``.
    """
    assert np.max(background_probs) <= 1, "background_probs cannot exceed 1"

    keep_idxs = []
    while sum(keep_idxs) == 0:
        keep_idxs = background_probs >= np.random.uniform(
            size=len(background_probs))

    sample_lats = latitudes[keep_idxs]
    sample_lons = longitudes[keep_idxs]

    choices = np.floor(np.random.uniform(
        0, len(sample_lats), size=n)).astype(int)

    if grid:
        lats = sample_lats.iloc[choices] + \
            np.random.uniform(0, bsla, size=n) - bsla / 2
        lons = sample_lons.iloc[choices] + \
            np.random.uniform(0, bslo, size=n) - bslo / 2
    else:
        lats = sample_lats.iloc[choices] + \
            np.random.normal(loc=0, scale=scale, size=n)
        lons = sample_lons.iloc[choices] + \
            np.random.normal(loc=0, scale=scale, size=n)

    return lats, lons


def generate_background_events(
    polygon,
    timewindow_start,
    timewindow_end,
    parameters,
    beta,
    mc,
    delta_m=0,
    m_max=None,
    background_lats=None,
    background_lons=None,
    background_probs=None,
    gaussian_scale=None,
    bsla=None,
    bslo=None,
    grid=False,
    mfd_zones=None,
    zones_from_latlon=None,
):
    """Simulate background events in a region and time window.

    The number of events is Poisson with mean ``mu * area * duration``; times
    are uniform; locations uniform in ``polygon`` or, if
    ``background_lats``/``background_lons``/``background_probs`` are given,
    drawn with `simulate_background_location`; magnitudes from the
    Gutenberg-Richter law (or from ``mfd_zones``). Each event also gets its
    number of aftershocks, drawn from
    `etas.inversion.expected_aftershocks`.

    Parameters
    ----------
    polygon : shapely.geometry.Polygon
        Region, with (lat, lon) vertices.
    timewindow_start, timewindow_end : datetime
    parameters : dict
        ETAS parameters.
    beta : float
        Gutenberg-Richter parameter (natural-log units).
    mc : float
        Completeness magnitude; events are simulated above ``mc - delta_m /
        2``.
    delta_m : float, default 0
    m_max : float, optional
        Maximum magnitude.
    background_lats, background_lons, background_probs : optional
        See `simulate_background_location`.
    gaussian_scale : float, optional
    bsla, bslo, grid : optional
        Grid-based background locations.
    mfd_zones, zones_from_latlon : optional
        Magnitude-frequency distributions per zone, and a function mapping
        (lat, lon) to a zone.

    Returns
    -------
    pd.DataFrame
        With columns latitude, longitude, time, magnitude, generation (0),
        parent (0), is_background (True), expected_n_aftershocks and
        n_aftershocks.
    """
    from etas.inversion import polygon_surface, to_days

    theta = parameter_dict2array(parameters)
    theta_without_mu = theta[2:]

    area = polygon_surface(polygon)
    timewindow_length = to_days(timewindow_end - timewindow_start)

    # area of surrounding rectangle
    min_lat, min_lon, max_lat, max_lon = polygon.bounds
    coords = [
        [min_lat, min_lon],
        [max_lat, min_lon],
        [max_lat, max_lon],
        [min_lat, max_lon],
    ]
    rectangle = Polygon(coords)
    rectangle_area = polygon_surface(rectangle)

    # number of background events
    expected_n_background = (
        np.power(10, parameters["log10_mu"]) * area * timewindow_length
    )
    n_background = np.random.poisson(lam=expected_n_background)

    # generate too many events, afterwards filter those that are in the polygon
    n_generate = int(np.round(n_background * rectangle_area / area * 1.2))

    logger.info(f"  number of background events needed: {n_background}")
    if n_background == 0:
        return pd.DataFrame()
    logger.info(
        f"  generating {n_generate} to throw away those outside the polygon")

    # define dataframe with background events
    catalog = pd.DataFrame(
        None,
        columns=["latitude", "longitude", "time",
                 "magnitude", "parent", "generation"],
    )

    # generate lat, long
    if background_probs is not None:
        catalog["latitude"], catalog["longitude"] = \
            simulate_background_location(background_lats,
                                         background_lons,
                                         background_probs=background_probs,
                                         scale=gaussian_scale,
                                         bsla=bsla,
                                         bslo=bslo,
                                         grid=grid,
                                         n=n_generate,
                                         )
    else:
        catalog["latitude"] = np.random.uniform(
            min_lat, max_lat, size=n_generate)
        catalog["longitude"] = np.random.uniform(
            min_lon, max_lon, size=n_generate)

    catalog = gpd.GeoDataFrame(
        catalog, geometry=gpd.points_from_xy(
            catalog.latitude, catalog.longitude)
    )
    catalog = catalog[catalog.intersects(polygon)].head(n_background)

    # if not enough events fell into the polygon, do it again...
    while len(catalog) != n_background:
        logger.info("  didn't create enough events. trying again..")

        # define dataframe with background events
        catalog = pd.DataFrame(
            None,
            columns=[
                "latitude",
                "longitude",
                "time",
                "magnitude",
                "parent",
                "generation",
            ],
        )

        # generate lat, long
        catalog["latitude"] = np.random.uniform(
            min_lat, max_lat, size=n_generate)
        catalog["longitude"] = np.random.uniform(
            min_lon, max_lon, size=n_generate)

        catalog = gpd.GeoDataFrame(
            catalog, geometry=gpd.points_from_xy(
                catalog.latitude, catalog.longitude)
        )
        catalog = catalog[catalog.intersects(polygon)].head(n_background)

    # generate time, magnitude
    catalog["time"] = [
        timewindow_start + dt.timedelta(days=d)
        for d in np.random.uniform(0, timewindow_length, size=n_background)
    ]

    if mfd_zones is not None:
        zones = zones_from_latlon(catalog["latitude"], catalog["longitude"])
        catalog["magnitude"] = simulate_magnitudes_from_zone(zones, mfd_zones)
    else:
        catalog["magnitude"] = simulate_magnitudes(
            n_background,
            beta=beta,
            mc=mc - delta_m / 2,
            m_max=m_max + delta_m / 2 if m_max is not None else None,
        )

    # info about origin of event
    catalog["generation"] = 0
    catalog["parent"] = 0
    catalog["is_background"] = True

    # reindexing
    catalog = catalog.sort_values(by="time").reset_index(drop=True)
    catalog.index += 1
    catalog["gen_0_parent"] = catalog.index

    # simulate number of aftershocks
    catalog["expected_n_aftershocks"] = expected_aftershocks(
        catalog["magnitude"],
        params=[theta_without_mu, mc - delta_m / 2],
        no_start=True,
        no_end=True,
        # axis=1
    )
    catalog["n_aftershocks"] = np.random.poisson(
        lam=catalog["expected_n_aftershocks"])

    return catalog.drop("geometry", axis=1)


def generate_aftershocks(
    sources,
    generation,
    parameters,
    beta,
    mc,
    timewindow_end,
    timewindow_length,
    auxiliary_end=None,
    delta_m=0,
    m_max=None,
    earth_radius=6.3781e3,
    polygon=None,
    approx_times=False,
    mfd_zones=None,
    zones_from_latlon=None,
):
    """Simulate the direct aftershocks of the events of one generation.

    Each source has ``n_aftershocks`` aftershocks; their time delays are drawn
    from the time kernel, locations from the spatial kernel around the source,
    magnitudes from the Gutenberg-Richter law. Aftershocks after
    ``timewindow_end`` (and, if given, before ``auxiliary_end`` or outside
    ``polygon``) are dropped. Each aftershock gets its own number of
    aftershocks, for the next generation.

    Parameters
    ----------
    sources : pd.DataFrame
        Events of the current generation, with columns latitude, longitude,
        time, magnitude, n_aftershocks.
    generation : int
        Generation of the sources; aftershocks get ``generation + 1``.
    parameters : dict
        ETAS parameters.
    beta : float
        Gutenberg-Richter parameter of the aftershocks (natural-log units).
    mc : float
        Completeness magnitude.
    timewindow_end : datetime
    timewindow_length : float
        In days; aftershocks with a longer delay are dropped.
    auxiliary_end : datetime, optional
        Drop aftershocks before this time.
    delta_m : float, default 0
    m_max : float, optional
    earth_radius : float, default 6378.1
        In km.
    polygon : shapely.geometry.Polygon, optional
    approx_times : bool, default False
        Use `simulate_aftershock_time_approx` (faster, approximate).
    mfd_zones, zones_from_latlon : optional
        See `generate_background_events`.

    Returns
    -------
    pd.DataFrame
        The aftershocks, with the same columns as the sources plus parent,
        generation and is_background (False).
    """
    return _generate_aftershocks(
        sources, generation, parameters, beta, mc, timewindow_end,
        timewindow_length, auxiliary_end=auxiliary_end, delta_m=delta_m,
        m_max=m_max, earth_radius=earth_radius, polygon=polygon,
        approx_times=approx_times, mfd_zones=mfd_zones,
        zones_from_latlon=zones_from_latlon)


def _generate_aftershocks(
    sources,
    generation,
    parameters,
    beta,
    mc,
    timewindow_end,
    timewindow_length,
    auxiliary_end=None,
    delta_m=0,
    m_max=None,
    earth_radius=6.3781e3,
    polygon=None,
    approx_times=False,
    mfd_zones=None,
    zones_from_latlon=None,
    delay_window=None,
):
    """`generate_aftershocks`, optionally with the time delays of each
    source's aftershocks restricted to a window: ``delay_window`` is a pair
    of arrays ``(start, end)`` (days, one entry per source), and the
    sources' ``n_aftershocks`` must be the numbers in that window."""
    theta = parameter_dict2array(parameters)
    theta_without_mu = theta[2:]

    # random timedeltas for all aftershocks
    total_n_aftershocks = sources["n_aftershocks"].sum()

    if delay_window is not None:
        n_per_source = sources["n_aftershocks"].to_numpy()
        all_deltas = _simulate_aftershock_time_window(
            log10_c=parameters["log10_c"],
            omega=parameters["omega"],
            log10_tau=parameters["log10_tau"],
            start=np.repeat(delay_window[0], n_per_source),
            end=np.repeat(delay_window[1], n_per_source),
        )
    elif parameters["log10_tau"] == np.inf:
        all_deltas = simulate_aftershock_time_untapered(
            log10_c=parameters["log10_c"],
            omega=parameters["omega"],
            size=total_n_aftershocks,
        )
    elif approx_times:
        all_deltas = simulate_aftershock_time_approx(
            log10_c=parameters["log10_c"],
            omega=parameters["omega"],
            log10_tau=parameters["log10_tau"],
            size=total_n_aftershocks,
        )
    else:
        all_deltas = simulate_aftershock_time(
            log10_c=parameters["log10_c"],
            omega=parameters["omega"],
            log10_tau=parameters["log10_tau"],
            size=total_n_aftershocks,
        )

    # one row per aftershock, with the information of its parent. The
    # columns are, as before: the columns of the sources that contain
    # "parent" (e.g. gen_0_parent), then parent and parent_<col>
    n_per_source = sources["n_aftershocks"].to_numpy()
    rep = np.repeat(np.arange(len(sources)), n_per_source)
    keep_columns = ["time", "latitude", "longitude", "magnitude"]
    columns = list(sources.columns)
    for col in ["parent"] + ["parent_" + c for c in keep_columns]:
        if col not in columns:
            columns.append(col)
    data = {}
    for col in columns:
        if "parent" not in col:
            continue
        if col == "parent":
            data[col] = sources.index.to_numpy()[rep]
        elif col[len("parent_"):] in keep_columns and col.startswith(
                "parent_"):
            data[col] = sources[col[len("parent_"):]].to_numpy()[rep]
        else:
            data[col] = sources[col].to_numpy()[rep]

    # time of aftershock
    data["time_delta"] = np.asarray(all_deltas)
    keep = data["time_delta"] <= timewindow_length
    data = {k: v[keep] for k, v in data.items()}
    data["time"] = data["parent_time"] + pd.to_timedelta(
        data["time_delta"], unit="D").to_numpy()
    keep = data["time"] <= np.datetime64(pd.Timestamp(timewindow_end))
    if auxiliary_end is not None:
        keep &= data["time"] > np.datetime64(pd.Timestamp(auxiliary_end))
    data = {k: v[keep] for k, v in data.items()}

    # location of aftershock
    parent_lat = data["parent_latitude"].astype(float)
    data["radius"] = simulate_aftershock_radius(
        parameters["log10_d"],
        parameters["gamma"],
        parameters["rho"],
        data["parent_magnitude"].astype(float),
        mc=mc,
    )
    data["angle"] = np.random.uniform(0, 2 * np.pi, size=len(parent_lat))
    data["degree_lon"] = haversine(
        np.radians(parent_lat),
        np.radians(parent_lat),
        np.radians(0),
        np.radians(1),
        earth_radius,
    )
    data["degree_lat"] = haversine(
        np.radians(parent_lat - 0.5),
        np.radians(parent_lat + 0.5),
        np.radians(0),
        np.radians(0),
        earth_radius,
    )
    data["latitude"] = (
        parent_lat
        + (data["radius"] * np.cos(data["angle"])) / data["degree_lat"]
    )
    data["longitude"] = (
        data["parent_longitude"]
        + (data["radius"] * np.sin(data["angle"])) / data["degree_lon"]
    )
    aftershocks = pd.DataFrame(data)

    if polygon is not None:
        aftershocks = gpd.GeoDataFrame(
            aftershocks,
            geometry=gpd.points_from_xy(
                aftershocks.latitude, aftershocks.longitude),
        )
        aftershocks = aftershocks[aftershocks.intersects(polygon)]

    aadf = aftershocks.reset_index(drop=True)

    # magnitudes
    n_total_aftershocks = len(aadf.index)
    if mfd_zones is not None:
        zones = zones_from_latlon(aadf["latitude"], aadf["longitude"])
        magnitudes = simulate_magnitudes_from_zone(zones, mfd_zones)
    else:
        magnitudes = simulate_magnitudes(
            n_total_aftershocks,
            beta=beta,
            mc=mc - delta_m / 2,
            m_max=m_max + delta_m / 2 if m_max is not None else None,
        )
    magnitudes = np.asarray(magnitudes)

    # info for next generation
    expected_n = expected_aftershocks(
        magnitudes,
        params=[theta_without_mu, mc - delta_m / 2],
        no_start=True,
        no_end=True,
    )
    aadf = aadf.assign(
        magnitude=magnitudes,
        # info about generation and being background
        generation=generation + 1,
        is_background=False,
        expected_n_aftershocks=expected_n,
        n_aftershocks=np.random.poisson(lam=expected_n),
    )

    return aadf


def _add_aftershock_generations(catalog, log=logger.debug,
                                auxiliary_end=None, observed=None,
                                **aftershock_kwargs):
    """Add aftershocks generation by generation, until a generation has no
    aftershocks.

    ``catalog`` holds generation 0 (with ``n_aftershocks``). The aftershocks
    of generation ``g`` are simulated with `generate_aftershocks` from the
    events of generation ``g`` that have aftershocks, and get ids after the
    largest id so far. Events before ``auxiliary_end`` are dropped. The
    generations are concatenated once at the end (columns sorted, as
    before).

    ``observed`` (boolean, one entry per row of ``catalog``) marks observed
    events whose ``n_aftershocks`` count only the aftershocks between
    ``auxiliary_end`` and ``timewindow_end``; their aftershock times are
    drawn within that window. Their aftershocks come after those of the
    other generation-0 events (background, induced).
    """
    parts = [catalog]
    max_index = catalog.index.max()
    timewindow_end = aftershock_kwargs["timewindow_end"]
    previous = catalog
    generation = 0
    while True:
        log(f"generation {generation}")
        has_aftershocks = (
            (previous["generation"] == generation)
            & (previous["n_aftershocks"] > 0)
        ).to_numpy()
        log(f"number of events with aftershocks: {has_aftershocks.sum()}")
        if not has_aftershocks.any():
            break

        groups = [(previous[has_aftershocks], None)]
        if generation == 0 and observed is not None:
            observed = np.asarray(observed, dtype=bool)
            sources = previous[has_aftershocks & observed]
            delays_to = [
                to_days(t - sources["time"]).to_numpy(dtype=float)
                for t in (auxiliary_end, timewindow_end)]
            groups = [(previous[has_aftershocks & ~observed], None),
                      (sources, (np.clip(delays_to[0], 0, None),
                                 delays_to[1]))]

        new = []
        for sources, delay_window in groups:
            if len(sources.index) == 0:
                continue
            aftershocks = _generate_aftershocks(
                sources, generation, auxiliary_end=auxiliary_end,
                delay_window=delay_window, **aftershock_kwargs)
            aftershocks.index += max_index + 1
            if auxiliary_end is not None:
                aftershocks = aftershocks[
                    aftershocks["time"] > auxiliary_end]
                aftershocks["xi_plus_1"] = 1
            if len(aftershocks.index) > 0:
                max_index = max(max_index, aftershocks.index.max())
            new.append(aftershocks)
        aftershocks = new[0] if len(new) == 1 else pd.concat(new)
        log(f"number of aftershocks: {len(aftershocks.index)}")
        parts.append(aftershocks)
        previous = aftershocks
        generation = generation + 1

    if len(parts) == 1:
        return catalog
    return pd.concat(parts, ignore_index=False, sort=True)


def _prepare_auxiliary_catalog_in_window(auxiliary_catalog, parameters, mc,
                                         window_start, window_end,
                                         delta_m=0):
    """Like `prepare_auxiliary_catalog`, but the number of aftershocks of
    each observed event counts only those between ``window_start`` and
    ``window_end`` (the forecast window).

    The expected number in the window is the integral of the time kernel
    over the window (`etas.inversion.expected_aftershocks` with start and
    end), times ``xi_plus_1``. Drawing only these aftershocks gives the same
    distribution as drawing all of them and discarding those outside the
    window, with far fewer random numbers.
    """
    theta = parameter_dict2array(parameters)
    theta_without_mu = theta[2:]

    catalog = auxiliary_catalog.copy()
    catalog.loc[:, "generation"] = 0
    catalog.loc[:, "parent"] = 0
    catalog.loc[:, "is_background"] = False

    # reindexing
    catalog["evt_id"] = catalog.index.values
    catalog = catalog.sort_values(by="time").reset_index(drop=True)
    catalog.index += 1
    catalog["gen_0_parent"] = catalog.index

    to_start = np.clip(
        to_days(window_start - catalog["time"]).to_numpy(dtype=float),
        0, None)
    to_end = to_days(window_end - catalog["time"]).to_numpy(dtype=float)
    expected = expected_aftershocks(
        [catalog["magnitude"].to_numpy(dtype=float), to_start, to_end],
        params=[theta_without_mu, mc - delta_m / 2],
    ) * catalog["xi_plus_1"].to_numpy(dtype=float)
    # events after the end of the window have no aftershocks in it
    expected = np.where(to_end > to_start, expected, 0.0)
    catalog["expected_n_aftershocks"] = expected
    catalog["n_aftershocks"] = np.random.poisson(lam=expected)

    return catalog


def prepare_auxiliary_catalog(auxiliary_catalog, parameters, mc, delta_m=0):
    """Prepare observed events as generation 0 of a catalog continuation.

    Assigns generation 0, new consecutive ids (old ids in ``evt_id``), and
    draws each event's number of aftershocks (expected number times its
    ``xi_plus_1`` column, see `etas.inversion.responsibility_factor`).

    Parameters
    ----------
    auxiliary_catalog : pd.DataFrame
        Observed events, with columns time, magnitude and xi_plus_1.
    parameters : dict
        ETAS parameters.
    mc : float
        Reference magnitude.
    delta_m : float, default 0

    Returns
    -------
    pd.DataFrame
    """
    theta = parameter_dict2array(parameters)
    theta_without_mu = theta[2:]

    catalog = auxiliary_catalog.copy()

    catalog.loc[:, "generation"] = 0
    catalog.loc[:, "parent"] = 0
    catalog.loc[:, "is_background"] = False

    # reindexing
    catalog["evt_id"] = catalog.index.values
    catalog = catalog.sort_values(by="time").reset_index(drop=True)
    catalog.index += 1
    catalog["gen_0_parent"] = catalog.index

    # simulate number of aftershocks
    catalog["expected_n_aftershocks"] = expected_aftershocks(
        catalog["magnitude"],
        params=[theta_without_mu, mc - delta_m / 2],
        no_start=True,
        no_end=True,
        # axis=1
    )
    catalog["expected_n_aftershocks"] = (
        catalog["expected_n_aftershocks"] * catalog["xi_plus_1"]
    )

    catalog["n_aftershocks"] = np.random.poisson(
        lam=catalog["expected_n_aftershocks"].to_numpy())

    return catalog


def generate_catalog(
    polygon,
    timewindow_start,
    timewindow_end,
    parameters,
    mc,
    beta_main,
    beta_aftershock=None,
    delta_m=0,
    m_max=None,
    background_lats=None,
    background_lons=None,
    background_probs=None,
    gaussian_scale=None,
    approx_times=False,
):
    """
    Simulates an earthquake catalog.

    Optionally use coordinates and independence probabilities
    of observed events to simulate locations of background events.

    Parameters
    ----------
    polygon : Polygon
        Coordinates of boundaries in which catalog is generated.
    timewindow_start : datetime
        Simulation start.
    timewindow_end : datetime
         Simulation end.
    parameters : dict
        As estimated in the ETAS EM inversion.
    mc : float
        Completeness magnitude. If delta_m > 0, magnitudes are
        simulated above mc-delta_m/2.
    beta_main : float
        Beta used to generate background event magnitudes.
    beta_aftershock : float, optional
        Beta used to generate aftershock magnitudes. If none,
        beta_main is used.
    delta_m : float, default 0
        Bin size of magnitudes.
    m_max : float, default None
        Maximum simulated magnitude bin (m_max + delta_m/2 can be simulated).
    background_lats : list, optional
        list of latitudes
    background_lons : list, optional
        list of longitudes
    background_probs : list, optional
        list of independence probabilities
        these three lists are assumed to be sorted
        such that corresponding entries belong to the same event
    gaussian_scale : float, optional
        sigma to be used when background locations are generated
    approx_times : bool, optional
        if True, times are simulated using an approximation,
        making it much faster.
    """

    if beta_aftershock is None:
        beta_aftershock = beta_main

    # generate background events
    logger.info("generating background events..")
    catalog = generate_background_events(
        polygon,
        timewindow_start,
        timewindow_end,
        parameters,
        beta=beta_main,
        mc=mc,
        delta_m=delta_m,
        m_max=m_max,
        background_lats=background_lats,
        background_lons=background_lons,
        background_probs=background_probs,
        gaussian_scale=gaussian_scale,
    )

    theta = parameter_dict2array(parameters)
    br = branching_ratio(theta, beta_main)

    logger.info(f"  number of background events: {len(catalog.index)}")
    logger.info(f"\n  branching ratio: {br}")
    logger.info(
        f"  expected total number of events (if time were infinite):"
        f" {len(catalog) / (1 - br)}"
    )

    timewindow_length = to_days(timewindow_end - timewindow_start)
    catalog = _add_aftershock_generations(
        catalog,
        parameters=parameters,
        beta=beta_aftershock,
        mc=mc,
        delta_m=delta_m,
        m_max=m_max,
        timewindow_end=timewindow_end,
        timewindow_length=timewindow_length,
        approx_times=approx_times,
        log=logger.info,
    )

    logger.info(f"\n\ntotal events simulated: {len(catalog)}")
    catalog = gpd.GeoDataFrame(
        catalog, geometry=gpd.points_from_xy(
            catalog.latitude, catalog.longitude)
    )
    catalog = catalog[catalog.intersects(polygon)]
    logger.info(f"inside the polygon: {len(catalog)}")

    return catalog.drop("geometry", axis=1)


def simulate_catalog_continuation(
    auxiliary_catalog,
    auxiliary_start,
    auxiliary_end,
    polygon,
    simulation_end,
    parameters,
    mc,
    beta_main,
    beta_aftershock=None,
    delta_m=0,
    m_max=None,
    background_lats=None,
    background_lons=None,
    background_probs=None,
    gaussian_scale=None,
    bsla=None,
    bslo=None,
    bg_grid=False,
    mfd_zones=None,
    zones_from_latlon=None,
    filter_polygon=True,
    approx_times=False,
    induced_lats=None,
    induced_lons=None,
    induced_term=None,
    induced_bsla=None,
    induced_bslo=None,
    n_induced=None,
):
    """
    auxiliary_catalog : pd.DataFrame
        Catalog used for aftershock generation in simulation period
    auxiliary_start : datetime
        Start time of auxiliary catalog.
    auxiliary_end : datetime
        End time of auxiliary_catalog. start of simulation period.
    polygon : Polygon
        Polygon in which events are generated.
    simulation_end : datetime
        End time of simulation period.
    parameters : dict
        ETAS parameters
    mc : float
        Reference mc for ETAS parameters.
    beta_main : float
        Beta for main shocks. can be a map for spatially variable betas.
    beta_aftershock : float, optional
        Beta for aftershocks. if None, is set to be same as main shock beta.
    delta_m : float, default 0
        Bin size for discrete magnitudes.
    m_max : float, default None
        Maximum simulated magnitude bin (m_max + delta_m/2 can be simulated).
    background_lats : list, optional
        Latitudes of background events.
    background_lons : list, optional
        Longitudes of background events.
    background_probs : list, optional
        Independence probabilities of background events.
    gaussian_scale : float, optional
        Extent of background location smoothing.
    bsla : float, optional
        Latitude bin size of background grid.
    bslo : float, optional
        Longitude bin size of background grid.
    bg_grid : bool, optional
        if True, background events are simulated assuming that
        background_lats, background_lons, and background_probs
        define a grid.
        if False, it is assumed that they define locations of
        past background earthquakes which will be sampled
    # TODO: add description here
    mfd_zones:
    zones_from_latlon:
    approx_times : bool, optional
        if True, times are simulated using an approximation,
        making it much faster.
    induced_lats : list, optional
        Latitudes of induced events.
    induced_lons : list, optional
        Longitudes of induced events.
    induced_term : list, optional
        Term proportiaonal to rate of induced events.
    induced_bsla : float, optional
        Latitude bin size of induced grid term.
    induced_bslo : float, optional
        Longitude bin size of induced grid term.
    n_induced : float, optional
        Expected number of induced earthquakes.
    """
    # preparing betas
    if beta_aftershock is None:
        beta_aftershock = beta_main

    background = generate_background_events(
        polygon,
        auxiliary_end,
        simulation_end,
        parameters,
        beta_main,
        mc,
        delta_m,
        m_max=m_max,
        background_lats=background_lats,
        background_lons=background_lons,
        background_probs=background_probs,
        gaussian_scale=gaussian_scale,
        bsla=bsla,
        bslo=bslo,
        grid=bg_grid,
        mfd_zones=mfd_zones,
        zones_from_latlon=zones_from_latlon,
    )
    background["evt_id"] = ""
    background["xi_plus_1"] = 1

    if induced_lats is not None:
        from etas.inversion import polygon_surface

        parameters_induced = parameters.copy()
        area = polygon_surface(polygon)
        timewindow_length = to_days(simulation_end - auxiliary_end)
        mu_induced = n_induced / (timewindow_length * area)
        parameters_induced["log10_mu"] = np.log10(mu_induced)
        induced = generate_background_events(
            polygon,
            auxiliary_end,
            simulation_end,
            parameters_induced,
            beta_main,
            mc,
            delta_m,
            m_max=m_max,
            background_lats=induced_lats,
            background_lons=induced_lons,
            background_probs=induced_term,
            bsla=induced_bsla,
            bslo=induced_bslo,
            grid=True,
        )
        induced["is_background"] = "induced"
        induced["evt_id"] = ""
        induced["xi_plus_1"] = 1
    else:
        induced = pd.DataFrame()
    logger.debug(f"number of induced events: {len(induced.index)}")
    auxiliary_catalog = _prepare_auxiliary_catalog_in_window(
        auxiliary_catalog=auxiliary_catalog,
        parameters=parameters,
        mc=mc,
        delta_m=delta_m,
        window_start=auxiliary_end,
        window_end=simulation_end,
    )
    # ids: observed events first, then background, then induced events
    # (also if there are no background events in the window)
    next_id = auxiliary_catalog.index.max() + 1
    background.index += next_id
    background["evt_id"] = background.index.values
    if len(background.index) > 0:
        next_id = background.index.max() + 1

    induced.index += next_id
    induced["evt_id"] = induced.index.values

    catalog = pd.concat(
        [a for a in [background, induced, auxiliary_catalog] if len(a) != 0],
        sort=True
    )
    observed = catalog.index.isin(auxiliary_catalog.index)

    logger.debug(f"number of background events: {len(background.index)}")
    logger.debug(f"number of auxiliary events: {len(auxiliary_catalog.index)}")
    timewindow_length = to_days(simulation_end - auxiliary_start)
    catalog = _add_aftershock_generations(
        catalog,
        parameters=parameters,
        beta=beta_aftershock,
        mc=mc,
        delta_m=delta_m,
        m_max=m_max,
        timewindow_end=simulation_end,
        timewindow_length=timewindow_length,
        auxiliary_end=auxiliary_end,
        approx_times=approx_times,
        mfd_zones=mfd_zones,
        zones_from_latlon=zones_from_latlon,
        observed=observed,
        log=logger.debug,
    )
    if filter_polygon:
        catalog = gpd.GeoDataFrame(
            catalog, geometry=gpd.points_from_xy(
                catalog.latitude, catalog.longitude)
        )
        catalog = catalog[catalog.intersects(polygon)]
        return catalog.drop("geometry", axis=1)
    else:
        return catalog


def _simulate_catalogs(continuation_kwargs, sim_ids, forecast_start,
                       forecast_end, min_magnitude, seed=None):
    """Simulate one catalog continuation per id in ``sim_ids``.

    Keeps the events in the forecast window with magnitude at least
    ``min_magnitude``, adds ``catalog_id``, and concatenates the catalogs.
    Used by `ETASSimulation.simulate`, also in worker processes; with
    ``seed``, numpy's global random number generator is seeded before each
    catalog from ``seed`` and the catalog id, so that a catalog draws the
    same numbers in whichever process it is simulated.
    """
    catalogs = []
    for sim_id in sim_ids:
        if seed is not None:
            np.random.seed(np.random.SeedSequence(
                seed, spawn_key=(int(sim_id),)).generate_state(4))
        continuation = simulate_catalog_continuation(**continuation_kwargs)
        continuation["catalog_id"] = sim_id
        continuation = continuation[
            (continuation["time"] >= forecast_start)
            & (continuation["time"] <= forecast_end)
            & (continuation["magnitude"] >= min_magnitude)
        ]
        catalogs.append(continuation)
    return pd.concat(catalogs, ignore_index=False)


class ETASSimulation:
    def __init__(
        self,
        inversion_params: ETASParameterCalculation,
        gaussian_scale: float = 0.1,
        approx_times: bool = False,
        m_max: float = None,
        induced_info: list = None,
    ):
        """Simulate catalogs (forecasts) from an inverted ETAS model.

        Parameters
        ----------
        inversion_params : ETASParameterCalculation
            A finished (or loaded) inversion; the simulations continue its
            catalog after ``timewindow_end``.
        gaussian_scale : float, default 0.1
            Standard deviation (degrees) of the perturbation of background
            locations around the target events.
        approx_times : bool, default False
            Use the faster, approximate time sampler.
        m_max : float, optional
            Maximum magnitude of simulated events.
        induced_info : list, optional
            ``[lats, lons, induced_term, bsla, bslo, n_induced]`` for
            simulating induced events (``bg_term`` models).

        Notes
        -----
        Usage:

            simulation = ETASSimulation(calculation)
            simulation.prepare()
            simulation.simulate_to_csv("forecast.csv", forecast_n_days=30,
                                       n_simulations=1000)
        """
        self.logger = logging.getLogger(__name__)

        self.inversion_params = inversion_params

        self.forecast_start_date = None
        self.forecast_end_date = None

        self.catalog = None
        self.target_events = None
        self.source_events = None

        self.polygon = None

        self.m_max = m_max
        self.gaussian_scale = gaussian_scale
        self.approx_times = approx_times

        self.mfd_zones = None
        self.zones_from_latlon = None

        self.background_lats = None
        self.background_lons = None
        self.background_probs = None
        self.bg_grid = False
        self.bsla = None
        self.bslo = None

        self.induced = induced_info is not None
        if self.induced:
            (
                self.induced_lats,
                self.induced_lons,
                self.induced_term,
                self.induced_bsla,
                self.induced_bslo,
                self.n_induced,
            ) = induced_info
        else:
            (
                self.induced_lats,
                self.induced_lons,
                self.induced_term,
                self.induced_bsla,
                self.induced_bslo,
                self.n_induced,
            ) = [None, None, None, None, None, None]

        self.logger.debug(
            "using parameters calculated on {}\n".format(
                inversion_params.calculation_date
            )
        )
        self.logger.debug(pprint.pformat(self.inversion_params.theta))

        self.logger.info(
            "m_ref: {}, min magnitude in training catalog: {}".format(
                self.inversion_params.m_ref,
                self.inversion_params.catalog["magnitude"].min(),
            )
        )

    def prepare(self):
        """Set up region, source events and background locations from the
        inversion: background events are later placed near target events,
        weighted by their background probability.
        """
        self.polygon = Polygon(self.inversion_params.shape_coords)
        # Xi_plus_1 is aftershock productivity inflation factor.
        # If not used, set to 1.
        self.source_events = self.inversion_params.source_events.copy()
        if "xi_plus_1" not in self.source_events.columns:
            self.source_events["xi_plus_1"] = 1

        self.catalog = pd.merge(
            self.source_events,
            self.inversion_params.catalog[
                ["latitude", "longitude", "time", "magnitude"]
            ],
            left_index=True,
            right_index=True,
            how="left",
        )
        assert len(self.catalog) == len(self.source_events), (
            "lost/found some sources in the merge! "
            f"{len(self.catalog)} -- "
            f"{len(self.source_events)}"
        )

        np.testing.assert_allclose(
            self.catalog.magnitude.min(),
            self.inversion_params.m_ref,
            err_msg="smallest magnitude in sources is "
            f"{self.catalog.magnitude.min()} "
            f"but I am supposed to simulate "
            f"above {self.inversion_params.m_ref}",
        )

        self.target_events = self.inversion_params.target_events.query(
            "magnitude>=@self.inversion_params.m_ref "
            "-@self.inversion_params.delta_m/2"
        )
        self.target_events = gpd.GeoDataFrame(
            self.target_events,
            geometry=gpd.points_from_xy(
                self.target_events.latitude, self.target_events.longitude
            ),
        )
        self.target_events = self.target_events[
            self.target_events.intersects(self.polygon)
        ]

        self.background_lats = self.target_events["latitude"]
        self.background_lons = self.target_events["longitude"]
        self.background_probs = self.target_events["P_background"] * (
            self.target_events["zeta_plus_1"]
            / self.target_events["zeta_plus_1"].max()
        )

    def _continuation_kwargs(self):
        """Arguments of `simulate_catalog_continuation` for one forecast
        catalog (requires ``forecast_start_date`` and
        ``forecast_end_date``)."""
        return dict(
            auxiliary_catalog=self.catalog,
            auxiliary_start=self.inversion_params.auxiliary_start,
            auxiliary_end=self.forecast_start_date,
            polygon=self.polygon,
            simulation_end=self.forecast_end_date,
            parameters=self.inversion_params.theta,
            mc=(self.inversion_params.m_ref
                - self.inversion_params.delta_m / 2),
            m_max=(
                self.m_max + self.inversion_params.delta_m / 2
                if self.m_max is not None
                else None
            ),
            beta_main=self.inversion_params.beta,
            background_lats=self.background_lats,
            background_lons=self.background_lons,
            background_probs=self.background_probs,
            bg_grid=self.bg_grid,
            bsla=self.bsla,
            bslo=self.bslo,
            gaussian_scale=self.gaussian_scale,
            filter_polygon=False,
            approx_times=self.approx_times,
            mfd_zones=self.mfd_zones,
            zones_from_latlon=self.zones_from_latlon,
            induced_lats=self.induced_lats,
            induced_lons=self.induced_lons,
            induced_term=self.induced_term,
            induced_bsla=self.induced_bsla,
            induced_bslo=self.induced_bslo,
            n_induced=self.n_induced,
        )

    def simulate(
            self,
            forecast_n_days: int,
            n_simulations: int,
            m_threshold: float = None,
            filter_polygon: bool = True,
            chunksize: int = 100,
            info_cols: list = ["is_background"],
            i_start: int = 0,
            n_jobs: int = 1,
            seed: int = None):
        """Simulate catalog continuations, in chunks.

        Generator: yields DataFrames with the simulated events of up to
        ``chunksize`` simulations each.

        Parameters
        ----------
        forecast_n_days : int
            Length of the forecast period, starting at the end of the training
            period (``inversion_params.timewindow_end``).
        n_simulations : int
            Number of simulated catalogs (ids ``i_start`` to
            ``n_simulations - 1``).
        m_threshold : float, optional
            Keep events with ``magnitude >= m_threshold - delta_m / 2``.
            Default is ``m_ref`` of the inversion.
        filter_polygon : bool, default True
            Keep only events inside the region.
        chunksize : int, default 100
        info_cols : list, default ["is_background"]
            Additional columns to return.
        i_start : int, default 0
        n_jobs : int, default 1
            Number of worker processes. With ``n_jobs > 1`` (or -1 for all
            cores), the catalogs of each chunk are simulated in parallel;
            the output has the same form and order. On a cluster, use at
            most the number of cores reserved for the job (with Slurm,
            ``--cpus-per-task``).
        seed : int, optional
            Seed of the forecast. Each catalog is simulated with its own
            seed, derived from ``seed`` and its id
            (`numpy.random.SeedSequence`), so the catalogs do not depend on
            ``n_jobs``, ``chunksize`` or ``i_start``. Default: a random seed
            from the operating system.

        Yields
        ------
        pd.DataFrame
            With columns latitude, longitude, magnitude, time, the
            ``info_cols`` and ``catalog_id`` (if ``n_simulations != 1``).

        Note: reseeds numpy's global random number generator.
        """
        start = dt.datetime.now()
        if seed is None:
            seed = np.random.SeedSequence().entropy
        logger.debug("induced info: {}".format(self.induced))

        if m_threshold is None:
            m_threshold = self.inversion_params.m_ref

        # columns returned in resulting DataFrame
        cols = ["latitude", "longitude", "magnitude", "time"] + info_cols
        if n_simulations != 1:
            cols.append("catalog_id")

        # end of training period is start of forecasting period
        self.forecast_start_date = self.inversion_params.timewindow_end
        self.forecast_end_date = self.forecast_start_date + dt.timedelta(
            days=forecast_n_days
        )

        continuation_kwargs = self._continuation_kwargs()
        delta_m = self.inversion_params.delta_m
        window = dict(
            forecast_start=self.forecast_start_date,
            forecast_end=self.forecast_end_date,
            min_magnitude=m_threshold - delta_m / 2,
            seed=seed,
        )

        # simulations are stored (yielded) after simulation 0, every
        # chunksize-th simulation, and after the last one, as before
        chunks, current = [], []
        for sim_id in range(i_start, n_simulations):
            current.append(sim_id)
            if sim_id % chunksize == 0 or sim_id == n_simulations - 1:
                chunks.append(current)
                current = []

        # number of workers; for -1, the cores available to this process
        # (joblib respects CPU affinity and container limits)
        n_workers = effective_n_jobs(n_jobs)
        parallel = Parallel(n_jobs=n_workers) if n_workers > 1 else None
        for chunk in chunks:
            if parallel is None:
                simulations = _simulate_catalogs(
                    continuation_kwargs, chunk, **window)
            else:
                blocks = np.array_split(chunk, min(len(chunk), n_workers))
                simulations = pd.concat(parallel(
                    delayed(_simulate_catalogs)(
                        continuation_kwargs, list(block), **window)
                    for block in blocks), ignore_index=False)

            sim_id = chunk[-1]
            if delta_m > 0:
                simulations.magnitude = bin_to_precision(
                    simulations.magnitude, delta_m)
            simulations.index.name = "id"
            self.logger.debug("storing simulations up to {}".format(sim_id))
            self.logger.debug(
                f"took {dt.datetime.now() - start} to simulate "
                f"{sim_id + 1} catalogs."
            )

            # now filter polygon
            if filter_polygon:
                simulations = gpd.GeoDataFrame(
                    simulations,
                    geometry=gpd.points_from_xy(
                        simulations.latitude, simulations.longitude
                    ),
                )
                simulations = simulations[simulations.intersects(
                    self.polygon)]

            yield simulations[cols]
        self.logger.info("DONE simulating!")

    def simulate_to_csv(
        self,
        fn_store: str,
        forecast_n_days: int,
        n_simulations: int,
        m_threshold: float = None,
        filter_polygon: bool = True,
        chunksize: int = 100,
        info_cols: list = [],
        i_start: int = 0,
        n_jobs: int = 1,
        seed: int = None,
    ) -> None:
        """Simulate catalog continuations and append them to a csv file.

        Parameters as in `simulate`; ``fn_store`` is the csv file
        (created with a header if it does not exist, appended to otherwise).
        """
        i_end = i_start + n_simulations

        _make_parent_dir(fn_store)

        if not os.path.exists(fn_store):
            # create new file for first chunk
            generator = self.simulate(
                forecast_n_days,
                i_end,
                m_threshold,
                filter_polygon,
                chunksize,
                info_cols,
                i_start=i_start,
                n_jobs=n_jobs,
                seed=seed,
            )

            next(generator).to_csv(fn_store, mode="w", header=True, index=True)
        else:
            logger.info("file already exists.")
            with open(fn_store, "r") as f:
                lines = f.read().splitlines()
                first_line = lines[0]
                first_line = first_line.split(",")
                if "catalog_id" in first_line:
                    cat_id_index = first_line.index("catalog_id")
                    last_line = lines[-1]
                    last_line = last_line.split(",")
                    last_index = int(float(last_line[cat_id_index]))
                    logger.debug(
                        "simulations were stored until index {}".format(
                            last_index)
                    )
                else:
                    logger.info("no column 'catalog_id' in this file.")
                    last_index = -1

            max_store_incomplete = (
                (n_simulations - 1) // chunksize) * chunksize
            if last_index > max_store_incomplete:
                logger.debug("all done, nothing left to do.")
                exit()
            else:
                chunks_done = last_index // chunksize
                if last_index % chunksize > 0:
                    # last simulation done
                    # didn't have any events
                    chunks_done += 1

                i_next = chunks_done * chunksize + 1
                logger.debug(
                    "will continue from simulation {}.".format(i_next))

                generator = self.simulate(
                    forecast_n_days,
                    i_end,
                    m_threshold,
                    filter_polygon,
                    chunksize,
                    info_cols,
                    i_start=i_next,
                    n_jobs=n_jobs,
                    seed=seed,
                )

        # append rest of chunks to file
        for chunk in generator:
            chunk.to_csv(fn_store, mode="a", header=False, index=True)

    def simulate_to_df(
        self,
        forecast_n_days: int,
        n_simulations: int,
        m_threshold: float = None,
        filter_polygon: bool = True,
        chunksize: int = 100,
        info_cols: list = [],
        n_jobs: int = 1,
        seed: int = None,
    ) -> "ForecastCatalog":  # noqa: F821
        """Simulate catalog continuations and return them in one object.

        Parameters as in `simulate`.

        Returns
        -------
        seismostats.ForecastCatalog
            Requires the ``hermes`` extra (``seismostats``).
        """
        try:
            from seismostats import ForecastCatalog
        except ImportError as e:
            raise ImportError(
                "simulate_to_df returns a seismostats ForecastCatalog; "
                "install the 'hermes' extra: pip install etas[hermes]"
            ) from e
        store = pd.DataFrame()
        for chunk in self.simulate(
            forecast_n_days,
            n_simulations,
            m_threshold,
            filter_polygon,
            chunksize,
            info_cols,
            n_jobs=n_jobs,
            seed=seed,
        ):
            store = pd.concat([store, chunk], ignore_index=False)
        return ForecastCatalog(data=store)
