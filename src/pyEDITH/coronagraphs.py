from abc import ABC, abstractmethod
import numpy as np
from . import utils
from astropy import units as u
from .units import *
from scipy.interpolate import interp1d
from yippy import Coronagraph as yippycoro
from lod_unit import lod
import logging
from pyEDITH import parse_input
import copy

logger = logging.getLogger("pyEDITH")


def _generate_radii(numx: int, numy: int = 0) -> np.ndarray:
    """
    Generate a 2D distribution of radii from the center of a matrix.

    This function creates a 2D numpy array representing the radial distance
    from the center for each element. The origin is assumed to be in the
    center of the matrix. Radii are calculated assuming 1 pixel = 1 unit.
    The number of pixels can be odd or even.

    Parameters
    -----------
    numx : int
        Number of pixels in the x direction.
    numy : int, optional
        Number of pixels in the y direction. If 0 (default), it is set equal to numx.

    Returns
    --------
    np.ndarray
        A 2D numpy array of shape (numy, numx) containing the radial distances
        from the center for each pixel.

    Note
    ----
    - The function handles both odd and even dimensions.
    - Formerly  in rgen.pro
    """

    xo2 = int(numx / 2)  # if it is odd, gets the int (lower value)

    if numy == 0:
        numy = numx
    yo2 = int(numy / 2)

    xn1 = int(xo2)
    # xn2 = int(xo2-1)
    yn1 = int(yo2)
    # yn2 = int(yo2-1)

    oddx = 0
    oddy = 0
    if (xo2 + xo2) < numx:
        oddx = 1
        # xn2 = xo2
        xo2 += 1

    if (yo2 + yo2) < numy:
        oddy = 1
        # yn2 = yo2
        yo2 += 1

    xa = np.arange(0, xo2) + 0.5
    ya = np.arange(0, yo2) + 0.5
    if oddx == 1:
        xa -= 0.5
    if oddy == 1:
        ya -= 0.5

    xb = np.array([xa for i in np.arange(numy)])

    yb = np.array([ya for i in np.arange(numx)]).T  # rotate by 90 deg CCW

    # FLIPPED BECAUSE IDL WORKS WITH COLUMNS X ROWS AND PYTHON THE OPPOSITE.
    # TODO consider changing this

    x = np.zeros((numy, numx))

    x[:, int(xn1) : int(numx)] = xb

    if oddx == 1:
        x[:, 0 : int(xn1) + 1] = -np.flip(xb, axis=1)
    else:
        x[:, 0 : int(xn1)] = -np.flip(xb, axis=1)

    y = np.zeros((numy, numx))
    y[int(yn1) : int(numy), :] = yb

    if oddy == 1:
        y[0 : int(yn1) + 1, :] = -np.flip(yb, axis=0)
    else:
        y[0 : int(yn1), :] = -np.flip(yb, axis=0)

    r = np.sqrt(x * x + y * y)
    return r


class Coronagraph(ABC):
    """
    A base class representing a generic coronagraph.

    This class defines the basic structure and methods common to all coronagraphs.
    Specific coronagraph models should inherit from this class and implement
    their own methods.
    Right now, there are two coronagraph sub-classes:

        -> **ToyModelCoronagraph**
        This is a simplistic coronagraph setup where the user can specify all
        coronagraph parameters. Use this for testing coronagraph parameters
        not defined by a Yield Input Package (files containing models of
        realistic coronagraph responses).

        -> **CoronagraphYIP**
        This is a coronagraph setup that is defined by a Yield Input Package (YIP),
        which contains models of realistic coronagraph responses. User this for
        testing specific coronagraph cases. Requires a path to a YIP.

    Parameters
    -----------
    Istar : np.ndarray
        Star intensity distribution, shape (npix, npix, nlambda): one map per
        wavelength point in the observation, since the stellar angular
        diameter in λ/D units (and therefore Istar) depends on wavelength.
    noisefloor : np.ndarray
        Noise floor of the coronagraph, shape (npix, npix, nlambda).
    photometric_aperture_throughput : np.ndarray
        Photometric aperture throughput.
    omega_lod : np.ndarray
        Solid angle of the photometric aperture in λ/D units.
    skytrans : np.ndarray
        Sky transmission.
    pixscale : float
        Pixel scale in λ/D units.
    npix : int
        Number of pixels in the image.
    xcenter : float
        X-coordinate of the image center.
    ycenter : float
        Y-coordinate of the image center.
    coronagraph_bandwidth : float
        Bandwidth of the coronagraph.
    stellar_angular_diameter_lod : np.ndarray
        Stellar angular diameter in units of λ/D, one value per wavelength
        point in the observation (CoronagraphYIP only).
    stellar_diam_valid : np.ndarray
        Boolean mask, one entry per wavelength, True where the stellar
        angular diameter in λ/D falls within the coronagraph's valid range
        (for CoronagraphYIP, the YIP's own stellar-diameter grid; always True
        for ToyModelCoronagraph).
    photometric_aperture_radius : float
        Photometric aperture radius (in units of lambda/D).
    psf_trunc_ratio : np.ndarray
        PSF truncation ratio.
    npsfratios : int
        Number of PSF ratios.
    nrolls : int
        Number of roll angles.
    coronagraph_optical_throughput: np.ndarray
        Throughput for all coronagraph optics in the optical path
    coronagraph_spectral_resolution: np.ndarray
        Spectral resolution of the coronagraph.
    """

    # Keys that a user is NOT allowed to override for this coronagraph mode.
    # Subclasses override this. An empty set means "everything is user-editable".
    LOCKED_KEYS: set = set()

    @abstractmethod
    def load_configuration(self) -> None:  # pragma: no cover
        """
        Load configuration parameters for the coronagraph.

        This abstract method must be implemented by subclasses to define
        how coronagraph configuration parameters are loaded and processed.
        """
        pass

    def validate_configuration(self) -> None:
        """
        Check that mandatory variables are present and have the correct format.

        This method validates that all required attributes exist on the coronagraph
        object and that they have the expected types and units.  It specifically
        verifies that either photometric_aperture_radius or psf_trunc_ratio is
        defined but not necessarily both.
        Raises
        ------
        AttributeError
            If a required attribute is missing
        TypeError
            If an attribute has an incorrect type
        ValueError
            If a Quantity attribute has incorrect units
        """

        expected_args = {
            "Istar": DIMENSIONLESS,  # contrast
            "noisefloor": DIMENSIONLESS,  # contrast
            "photometric_aperture_throughput": DIMENSIONLESS,  # throughput
            "omega_lod": LAMBDA_D**2,
            "skytrans": DIMENSIONLESS,  # throughput
            "pixscale": LAMBDA_D,
            "npix": int,
            "xcenter": PIXEL,
            "ycenter": PIXEL,
            "coronagraph_bandwidth": float,
            "npsfratios": int,
            "nrolls": int,
            "coronagraph_optical_throughput": DIMENSIONLESS,
            "coronagraph_spectral_resolution": DIMENSIONLESS,
        }

        # Either photometric_aperture_radius or psf_trunc_ratio must be present
        if (
            hasattr(self, "photometric_aperture_radius")
            and getattr(self, "photometric_aperture_radius") is not None
        ):
            expected_args["photometric_aperture_radius"] = LAMBDA_D
        elif (
            hasattr(self, "psf_trunc_ratio")
            and getattr(self, "psf_trunc_ratio") is not None
        ):
            expected_args["psf_trunc_ratio"] = DIMENSIONLESS
        else:
            raise AttributeError(
                "Coronagraph must have either 'photometric_aperture_radius' or 'psf_trunc_ratio' attribute."
            )
        utils.validate_attributes(self, expected_args)

        # Istar/noisefloor are (npix, npix, nlambda) cubes: one stellar
        # intensity map per observed wavelength (the stellar angular diameter
        # in lambda/D changes with wavelength). Check that the two cubes and
        # the per-wavelength validity mask are mutually consistent.
        if self.Istar.ndim != 3:
            raise ValueError(
                "Coronagraph.Istar must have shape (npix, npix, nlambda); got "
                f"shape {self.Istar.shape}."
            )
        if self.noisefloor.shape != self.Istar.shape:
            raise ValueError(
                "Coronagraph.noisefloor must have the same shape as Istar; got "
                f"{self.noisefloor.shape} vs {self.Istar.shape}."
            )
        if (
            hasattr(self, "stellar_diam_valid")
            and len(self.stellar_diam_valid) != self.Istar.shape[2]
        ):
            raise ValueError(
                "Coronagraph.stellar_diam_valid must have one entry per "
                f"wavelength; got {len(self.stellar_diam_valid)} vs "
                f"{self.Istar.shape[2]} wavelengths in Istar."
            )


class ToyModelCoronagraph(Coronagraph):
    """
    A toy model coronagraph class that extends the base Coronagraph class.

    This class implements a simplified coronagraph model with basic functionality
    for generating secondary parameters and setting up coronagraph characteristics.
    It allows users to specify all coronagraph parameters manually rather than
    using predefined models from Yield Input Packages.

    Parameters
    ----------
    path : str, optional
        Path to configuration files (not used in toy model)
    """

    # In toy-model mode EVERY parameter is user-editable, so nothing is locked.
    LOCKED_KEYS: set = set()

    DEFAULT_CONFIG = {
        "pixscale": 0.25 * LAMBDA_D,
        "contrast": 1.05e-13
        * DIMENSIONLESS,  # noise floor contrast of coronagraph (uniform over dark hole and unitless)
        "noisefloor_factor": 0.03
        * DIMENSIONLESS,  #  1 sigma systematic noise floor expressed as a multiplicative factor to the contrast (unitless)
        "coronagraph_bandwidth": 0.2,  # fractional bandwidth of coronagraph (unitless)
        "photometric_aperture_radius": 0.85 * LAMBDA_D,
        "Tcore": 0.2968371
        * DIMENSIONLESS,  # core throughput of coronagraph (uniform over dark hole, unitless, scalar)
        "TLyot": 0.65 * DIMENSIONLESS,  # Lyot transmission of the coronagraph
        "nrolls": 1,  # number of rolls
        "coronagraph_optical_throughput": [0.44]
        * DIMENSIONLESS,  # Coronagraph throughput [made up from EAC1-ish]
        "coronagraph_spectral_resolution": 1
        * DIMENSIONLESS,  # Set to default. It is used to limit the bandwidth if the coronagraph has a specific spectral window.
    }

    def __init__(self, path: str = None):
        """
        Initialize a ToyModelCoronagraph instance.

        Parameters
        ----------
        path : str, optional
            Path to configuration files (not used in toy model)
        """
        self.path = path
        self.DEFAULT_CONFIG = copy.deepcopy(self.DEFAULT_CONFIG)

    def load_configuration(self, parameters: dict, mediator: object) -> None:
        """
        Load configuration parameters for the toy model coronagraph simulation.

        This method sets up all coronagraph parameters using either user-provided
        values or default configurations. It calculates derived parameters such as
        pixel coordinates, radial separations, and throughput maps based on the
        specified inner and outer working angles.

        Parameters
        ----------
        parameters : dict
            A dictionary containing simulation parameters including coronagraph
            specifications, observational parameters, and noise characteristics
        mediator : ObservatoryMediator
            Mediator object providing access to observation and scene parameters
        """
        parameters = parse_input.parse_parameters(parameters)
        # Load parameters, use defaults if not provided
        utils.fill_parameters(
            self, parameters, self.DEFAULT_CONFIG, locked_keys=self.LOCKED_KEYS
        )

        # # Convert to numpy array when appropriate
        array_params = ["coronagraph_optical_throughput"]
        utils.convert_to_numpy_array(self, array_params)

        # Derived parameters
        self.npsfratios = 1
        self.npix = int(2 * 60 / self.pixscale)
        self.xcenter = self.npix / 2.0 * PIXEL
        self.ycenter = self.npix / 2.0 * PIXEL

        self.r = (
            _generate_radii(self.npix, self.npix) * self.pixscale
        )  # create an array of circumstellar separations in units of lambd/D centered on star

        self.omega_lod = (
            np.full(
                (self.npix, self.npix, self.npsfratios),
                float(np.pi) * self.photometric_aperture_radius**2,
            )
            * (self.photometric_aperture_radius.unit) ** 2
        )  # size of photometric aperture at all separations (npix,npix,len(psftruncratio))

        self.skytrans = (
            np.full((self.npix, self.npix), self.TLyot) * self.TLyot.unit
        )  # skytrans at all separations

        self.photometric_aperture_throughput = (
            np.full((self.npix, self.npix, self.npsfratios), self.Tcore)
            * self.Tcore.unit
        )  # core throughput at all separations (npix,npix,len(psftruncratio))
        # j = np.where(r lt self.IWA or r gt self.OWA)
        # find separations interior to IWA or exterior to OWA
        # if j[0] ne -1 then photometric_aperture_throughput1[j] = 0.0

        # put in the right dimensions (3d arrays), but third dimension
        # is 1 (number of psf_trunc_ratio)
        # self.omega_lod = np.array([self.omega_lod])
        # self.photometric_aperture_throughput = np.array([self.photometric_aperture_throughput])

        self.PSFpeak = (
            0.025 * self.TLyot
        )  # this is an approximation based on PAPLC results

        # Number of wavelength points in this observation. The toy model's
        # Istar/noisefloor do not depend on the stellar angular diameter (and
        # therefore not on wavelength), but they are broadcast to shape
        # (npix, npix, nlambda) so that every Coronagraph subclass exposes the
        # same dimensionality to the exposure time calculator.
        nlambda = len(np.atleast_1d(mediator.get_observation_parameter("wavelength")))

        Istar_2d = np.full((self.npix, self.npix), self.contrast * self.PSFpeak)
        self.Istar = (
            np.repeat(np.asarray(Istar_2d)[:, :, np.newaxis], nlambda, axis=2)
            * DIMENSIONLESS
        )

        if "noisefloor_factor" not in parameters.keys():
            if "noisefloor_PPF" in parameters.keys():
                raise KeyError(
                    "Noisefloor_PPF mode not implemented in ToyModel coronagraph. Please use the noisefloor_factor method."
                )
            logger.warning(
                "noisefloor_factor value not provided. Using the default value: "
                + str(self.DEFAULT_CONFIG["noisefloor_factor"])
            )

        logger.info(
            "Calculating noisefloor by multiplying noisefloor_factor="
            + str(self.noisefloor_factor)
            + ", contrast="
            + str(self.contrast)
            + ", PSFpeak="
            + str(self.PSFpeak)
        )
        # 1 sigma systematic noise floor expressed as a contrast (uniform over dark hole and unitless) * PSF peak # scalar
        noisefloor_2d = np.full(
            (self.npix, self.npix),
            self.noisefloor_factor * self.contrast * self.PSFpeak,
        )
        self.noisefloor = (
            np.repeat(np.asarray(noisefloor_2d)[:, :, np.newaxis], nlambda, axis=2)
            * DIMENSIONLESS
        )

        # All wavelengths are "valid" for the toy model: there is no YIP
        # diameter grid to fall outside of.
        self.stellar_diam_valid = np.ones(nlambda, dtype=bool)


class CoronagraphYIP(Coronagraph):
    """
    A coronagraph class that uses a Yield Input Package (YIP) for realistic modeling.

    This class implements a coronagraph simulation based on Yield Input Package files
    that contain pre-computed coronagraph responses, stellar intensity distributions,
    and off-axis PSFs. It combines coronagraph optical throughput from HWO yaml files
    with detailed coronagraph response data from YIP files.

    Parameters
    ----------
    path : str, optional
        Path to the YIP files containing coronagraph response data
    """

    # In YIP mode these quantities are OWNED by the YIP / yippy and must stay
    # consistent with the loaded package. The user is NOT allowed to override
    # them; if they try, fill_parameters will warn and keep the YIP value.
    # Anything not listed here (e.g. noisefloor_PPF, Tcore, az_avg,
    # coronagraph_spectral_resolution) remains user-editable.
    LOCKED_KEYS: set = {
        "pixscale",
        "npix",
        "xcenter",
        "ycenter",
        "skytrans",
        "r",
        "npsfratios",
        "nrolls",
        "omega_lod",
        "photometric_aperture_throughput",
        "Istar",
        "noisefloor",
        "coronagraph_bandwidth",
    }

    DEFAULT_CONFIG = {
        "noisefloor_PPF": 30.0,  # 30.0 #  divide Istar by this to get the noise floor (unitless)
        "nrolls": 1,  # number of rolls
        "Tcore": 0.2968371
        * DIMENSIONLESS,  # core throughput within off-axis PSF (only used with photometric_aperture_radius method of calculating Omega)
        "coronagraph_optical_throughput": None,
        "coronagraph_spectral_resolution": 1
        * DIMENSIONLESS,  # Set to default. It is used to limit the bandwidth if the coronagraph has a specific spectral window.
        "az_avg": True,  # azimuthally average the contrast maps and noise floor if True
    }

    def __init__(self, path: str = None, yippy_coro: yippycoro = None):
        """
        Initialize a CoronagraphYIP instance.

        Parameters
        ----------
        path : str, optional
            Path to the YIP files containing coronagraph response data
        """

        # Ensure that either a path or a yippy_coro is provided
        if path is None and yippy_coro is None:
            raise ValueError("Either a path or a yippy_coro must be provided")
        if yippy_coro is not None and path is not None:
            raise ValueError("Only one of path or yippy_coro can be provided")

        self.path = path
        self.yippy_coro = yippy_coro
        self.DEFAULT_CONFIG = copy.deepcopy(self.DEFAULT_CONFIG)

    def load_configuration(self, parameters: dict, mediator: object) -> None:
        """
        Load configuration parameters from YIP files and user specifications.

        This method loads coronagraph parameters from multiple sources: EACy YAML files
        for optical throughput, YIP files for detailed coronagraph response including
        stellar intensity and PSF data, and user-provided parameters. It handles both
        imaging and IFS observing modes with appropriate wavelength averaging or
        interpolation.

        Parameters
        ----------
        parameters : dict
            A dictionary containing simulation parameters including observing mode,
            bandwidth specifications, and coronagraph overrides
        mediator : ObservatoryMediator
            Mediator object providing access to observation and scene parameters
            including wavelength, PSF truncation ratios, and stellar properties

        Raises
        ------
        KeyError
            If neither psf_trunc_ratio nor photometric_aperture_radius are specified

        Notes
        -----
        The stellar angular diameter in λ/D is wavelength-dependent and is
        computed separately for every wavelength point in the observation. A
        wavelength whose diameter falls outside the YIP's stellar-diameter
        grid is not an error: it is logged as a warning, its Istar/noisefloor
        slice is set to NaN, and `stellar_diam_valid` is False for that
        wavelength so the exposure time calculator reports infinity for it.
        """
        parameters = parse_input.parse_parameters(parameters)

        from eacy import load_instrument, load_telescope

        # ***** Load the YAML using EACy *****
        instrument_params = load_instrument("CI").__dict__

        # averaging over bandpass is only required for imaging mode.
        if mediator.get_observation_parameter("observing_mode") == "IMAGER":

            instrument_params = utils.average_over_bandpass(
                instrument_params,
                mediator.get_observation_parameter("wavelength_range"),
            )
        else:  # IFS case
            instrument_params = utils.interpolate_over_bandpass(
                instrument_params, mediator.get_observation_parameter("wavelength")
            )

        # Ensure coronagraph_optical_throughput has dimensions nlambda
        if np.isscalar(instrument_params["total_inst_refl"]):
            self.DEFAULT_CONFIG["coronagraph_optical_throughput"] = (
                np.array([instrument_params["total_inst_refl"]]) * DIMENSIONLESS
            )
        else:
            self.DEFAULT_CONFIG["coronagraph_optical_throughput"] = (
                np.array(instrument_params["total_inst_refl"]) * DIMENSIONLESS
            )

        # Load photometric aperture radius or psf truncation ratio from user. Fail if not provided
        psf_trunc = parameters.get("psf_trunc_ratio")
        phot_aperture = parameters.get("photometric_aperture_radius")

        # Check that at least one is provided
        if psf_trunc is None and phot_aperture is None:
            raise KeyError(
                "Either 'photometric_aperture_radius' or 'psf_trunc_ratio' must be provided in the parameters."
            )

        # Prefer psf_trunc_ratio if both are provided
        use_trunc_ratio = psf_trunc is not None  # flag for later

        if use_trunc_ratio:
            self.psf_trunc_ratio = psf_trunc * DIMENSIONLESS
            if phot_aperture is not None:
                logger.warning(
                    "Both 'photometric_aperture_radius' and 'psf_trunc_ratio' provided. "
                    "Using 'psf_trunc_ratio' and ignoring 'photometric_aperture_radius'."
                )
            self.photometric_aperture_radius = None
            obs_trunc_float = float(self.psf_trunc_ratio)  # Fed to YIPPY
        else:
            self.psf_trunc_ratio = None
            self.photometric_aperture_radius = phot_aperture * LAMBDA_D
            obs_trunc_float = None

        if self.yippy_coro is not None:
            yippy_obj = self.yippy_coro
            if (
                obs_trunc_float is not None
                and yippy_obj.psf_trunc_ratio != obs_trunc_float
            ):
                logger.warning(
                    f"Pre-constructed yippy_coro has psf_trunc_ratio="
                    f"{yippy_obj.psf_trunc_ratio}, but observation specifies "
                    f"{obs_trunc_float}. The pre-constructed value will be used."
                )
        else:
            yippy_obj = yippycoro(self.path, psf_trunc_ratio=obs_trunc_float)

        # ***** Set the bandwith *****
        # get bandwidth info from yippy, if it exists in the YIP files
        if (
            hasattr(yippy_obj, "header")
            and hasattr(yippy_obj.header, "lambda0")
            and hasattr(yippy_obj.header, "minlam")
            and hasattr(yippy_obj.header, "maxlam")
        ):
            coronagraph_bandwidth = (
                yippy_obj.header.maxlam - yippy_obj.header.minlam
            ) / yippy_obj.header.lambda0
            self.DEFAULT_CONFIG["coronagraph_bandwidth"] = coronagraph_bandwidth.value
        else:
            logger.warning(
                "No bandwidth info in YIPs, setting coronagraph_bandwidth = 0.2"
            )

            self.DEFAULT_CONFIG["coronagraph_bandwidth"] = 0.2

        # get nrolls from yippy, if it exists in the YIP files
        if hasattr(yippy_obj, "nrolls"):
            self.DEFAULT_CONFIG["nrolls"] = yippy_obj.nrolls
        else:
            # if yippy did not find nrolls, assume YIP has 360deg coverage and default to 1
            logger.warning("No nrolls in YIPs, setting nrolls = 1.")
            self.DEFAULT_CONFIG["nrolls"] = 1

        # ***** Set all parameters that are defined in the YIP (unpack YIP metadata) *****
        self.DEFAULT_CONFIG["pixscale"] = (
            yippy_obj.header.pixscale.value * LAMBDA_D
        )  # has units of lam/D / pix
        self.DEFAULT_CONFIG["npix"] = yippy_obj.header.naxis1
        self.DEFAULT_CONFIG["xcenter"] = yippy_obj.header.xcenter * PIXEL
        self.DEFAULT_CONFIG["ycenter"] = yippy_obj.header.ycenter * PIXEL

        # Sky transmission map for extended sources
        self.DEFAULT_CONFIG["skytrans"] = yippy_obj.sky_trans() * DIMENSIONLESS

        # Separation grid from yippy (replaces generate_radii)
        self.DEFAULT_CONFIG["r"] = yippy_obj.separation_map() * LAMBDA_D

        self.DEFAULT_CONFIG["npsfratios"] = 1

        if use_trunc_ratio:

            logger.info("Using psf_trunc_ratio to calculate Omega...")

            # Throughput and core area from yippy (replaces zoom+threshold+interp)
            omega_lod = yippy_obj.core_area_map()[..., np.newaxis]
            photometric_aperture_throughput = yippy_obj.throughput_map()[
                ..., np.newaxis
            ]

        else:
            logger.info("Using photometric_aperture_radius to calculate Omega...")

            # Use the photometric_aperture_radius method of calculating Omega.
            # this method also requires you to set Tcore or uses the default one (does not use the YIP to calculate this)
            # ***** Tcore *****
            if "Tcore" in parameters.keys():
                logger.info("Using user-defined Tcore...")
                setattr(
                    self,
                    "Tcore",
                    parameters.get("Tcore") * DIMENSIONLESS,
                )
            else:
                logger.info("Using default Tcore...")
                setattr(
                    self,
                    "Tcore",
                    self.DEFAULT_CONFIG["Tcore"],
                )

            # simple omega calculation, omega = pi * (photometric_aperture_radius)**2, where photometric_aperture_radius is in lambda/D

            omega_lod = (
                np.full(
                    (self.DEFAULT_CONFIG["npix"], self.DEFAULT_CONFIG["npix"], 1),
                    float(np.pi) * self.photometric_aperture_radius**2,
                )
                * (self.photometric_aperture_radius.unit) ** 2
            )  # size of photometric aperture at all separations (npix,npix,len(psftruncratio))

            photometric_aperture_throughput = (
                np.full(
                    (self.DEFAULT_CONFIG["npix"], self.DEFAULT_CONFIG["npix"], 1),
                    self.Tcore,
                )
                * self.Tcore.unit
            )  # core throughput at all separations (npix,npix,len(psftruncratio))

        omega_lod = np.maximum(omega_lod, 0)
        photometric_aperture_throughput = np.maximum(photometric_aperture_throughput, 0)

        self.DEFAULT_CONFIG["omega_lod"] = omega_lod * DIMENSIONLESS
        self.DEFAULT_CONFIG["photometric_aperture_throughput"] = (
            photometric_aperture_throughput * DIMENSIONLESS
        )

        stellar_angular_diameter_arcsec = mediator.get_scene_parameter(
            "stellar_angular_diameter_arcsec"
        )
        lam = np.atleast_1d(mediator.get_observation_parameter("wavelength"))
        nlambda = len(lam)

        tele_diam = mediator.get_telescope_parameter("diameter")

        # The stellar angular diameter in units of lambda/D depends on the
        # observing wavelength (diam_lod = diam_arcsec * D / lambda), so it is
        # computed once per wavelength point in the observation.
        stellar_angular_diameter_lod = arcsec_to_lambda_d(
            stellar_angular_diameter_arcsec, lam.to(WAVELENGTH), tele_diam
        )
        self.stellar_angular_diameter_lod = stellar_angular_diameter_lod

        # Valid range is set by the YIP's own stellar-diameter grid: yippy
        # cannot interpolate core_mean_intensity/stellar_intens outside it and
        # returns NaN there. Wavelengths that fall outside are masked below
        # rather than failing the whole observation, since other wavelength
        # channels may still be usable (the legacy C ETC extrapolated
        # linearly instead; we choose to mask since yippy does not expose an
        # extrapolation option).
        yip_diams = np.asarray(yippy_obj.stellar_intens.diams.value)
        diam_min, diam_max = yip_diams.min(), yip_diams.max()
        stellar_diam_valid = (stellar_angular_diameter_lod.value >= diam_min) & (
            stellar_angular_diameter_lod.value <= diam_max
        )
        self.stellar_diam_valid = stellar_diam_valid

        if not np.all(stellar_diam_valid):
            bad_lam = lam[~stellar_diam_valid]
            logger.warning(
                "Stellar angular diameter is outside the YIP's valid range "
                f"[{diam_min}, {diam_max}] lam/D for wavelength(s) {bad_lam}. "
                "Istar/noisefloor will be set to NaN and the exposure time/SNR "
                "for those wavelength channels will be reported as infinite."
            )

        # Load az_avg if the user provided it, otherwise use default
        setattr(self, "az_avg", parameters.get("az_avg", self.DEFAULT_CONFIG["az_avg"]))

        # Build the (npix, npix, nlambda) Istar cube. Calls to yippy are
        # deduplicated across wavelengths that round to the same stellar
        # diameter in lambda/D (common for IFS observations with many
        # closely-spaced wavelength points).
        npix = self.DEFAULT_CONFIG["npix"]
        Istar = np.full((npix, npix, nlambda), np.nan)

        valid_diam_vals = stellar_angular_diameter_lod.value[stellar_diam_valid]
        rounded_diams = np.round(valid_diam_vals, decimals=4)
        unique_diams, inverse = np.unique(rounded_diams, return_inverse=True)
        valid_indices = np.flatnonzero(stellar_diam_valid)

        for u_idx, diam_val in enumerate(unique_diams):
            stellar_diam = diam_val * lod
            if self.az_avg:
                # Radial profile projection (replaces 100x rotate-and-average)
                map_2d = yippy_obj.core_mean_intensity_map(stellar_diam)
            else:
                map_2d = yippy_obj.stellar_intens(stellar_diam)[:, :]
            channel_indices = valid_indices[inverse == u_idx]
            Istar[:, :, channel_indices] = np.asarray(map_2d)[:, :, np.newaxis]

        self.DEFAULT_CONFIG["Istar"] = Istar * DIMENSIONLESS

        if "noisefloor_PPF" in parameters.keys():
            logger.info("Setting the noise floor via user-supplied noisefloor_PPF...")
            self.DEFAULT_CONFIG["noisefloor_PPF"] = parameters["noisefloor_PPF"]
        else:
            if "noisefloor_factor" in parameters.keys():
                raise ValueError(
                    "Noisefloor_factor mode not implemented in CoronagraphYIP "
                    "coronagraph. Please use the noisefloor_PPF method."
                )
            logger.warning(
                "noisefloor_PPF value not provided. Using the default value: "
                + str(self.DEFAULT_CONFIG["noisefloor_PPF"])
            )

        self.DEFAULT_CONFIG["noisefloor"] = (
            self.DEFAULT_CONFIG["Istar"] / self.DEFAULT_CONFIG["noisefloor_PPF"]
        )

        # ***** REPLACE PARAMETERS WITH USER-SPECIFIED ONES (no override allowed) ****
        utils.fill_parameters(
            self,
            parameters,
            self.DEFAULT_CONFIG,
            locked_keys=self.LOCKED_KEYS,
        )
