import pytest
import numpy as np
from astropy import units as u
from astropy import constants as const
from unittest.mock import patch, MagicMock
from pyEDITH.detectors import ToyModelDetector, EACDetector
from pyEDITH.units import (
    MAS,
    DIMENSIONLESS,
    DARK_CURRENT,
    READ_NOISE,
    READ_TIME,
    CLOCK_INDUCED_CHARGE,
    QUANTUM_EFFICIENCY,
    WAVELENGTH,
    LENGTH,
    ARCSEC,
    SECOND,
    FRAME,
    LAMBDA_D,
    lambda_d_to_arcsec,
)
import logging


# ============================================================================
# Mock Objects and Fixtures
# ============================================================================
class MockMediator:
    """Mock mediator for testing detector configurations."""

    def __init__(
        self,
        observing_mode="IMAGER",
        eac_config=None,
        active_channel=None,
        delta_wavelength=None,
    ):
        self.observing_mode = observing_mode
        self._eac_config = eac_config
        self._active_channel = active_channel
        self._delta_wavelength = delta_wavelength

    def get_scene_parameter(self, param):
        if param == "stellar_radius":
            return 1 * const.R_sun
        return 1.0

    def get_telescope_parameter(self, param):
        if param == "diameter":
            return 8.0 * LENGTH
        return 1.0

    def get_observation_parameter(self, param):
        if param == "observing_mode":
            return self.observing_mode
        if param == "wavelength":
            if self.observing_mode == "IFS":
                return np.array([0.5, 0.7, 1.2]) * WAVELENGTH
            return np.array([0.5]) * WAVELENGTH
        if param == "wavelength_range":
            if self.observing_mode == "IFS":
                return np.array([0.5, 1.2]) * WAVELENGTH
            return np.array([0.45, 0.55]) * WAVELENGTH
        if param == "delta_wavelength":
            return self._delta_wavelength
        return 1.0

    def get_eac_configuration(self):
        return self._eac_config

    def get_active_channel(self):
        return self._active_channel


@pytest.fixture
def fake_eac_config():
    """Minimal unified EAC configuration dict, matching hwome/eacy output shape."""
    spectral_imager = {
        "wavelength": np.array([0.4, 0.5, 0.6]),
        "optics_throughput": np.array([0.8, 0.8, 0.8]),
        "qe": np.array([0.9, 0.9, 0.9]),
        "dqe": np.array([0.75, 0.75, 0.75]),
    }
    spectral_ifs = {
        "wavelength": np.array([0.5, 0.7, 0.9, 1.1, 1.2]),
        "optics_throughput": np.array([0.8, 0.8, 0.8, 0.8, 0.8]),
        "qe": np.array([0.9, 0.9, 0.9, 0.9, 0.9]),
        "dqe": np.array([0.75, 0.75, 0.75, 0.75, 0.75]),
    }

    return {
        "diameter": 8.0,  # must match telescope diameter (in meters) to avoid pixscale recompute warning
        "temperature": 290.0,
        "IMAGER": {
            "VIS": {
                "pixscale_mas": 10.0,
                "dc": 3e-5,
                "rn": 0.1,
                "cic": 0.0,
                "wavelength_range": (0.45, 0.55),
                "spectral": spectral_imager,
            },
        },
        "IFS": {
            "VIS": {
                "pixscale_mas": 10.0,
                "dc": 3e-5,
                "rn": 0.1,
                "cic": 0.0,
                "wavelength_range": (0.5, 1.2),
                "spectral": spectral_ifs,
            },
        },
    }


@pytest.fixture
def imager_toy_detector_parameters():
    """Fixture providing standard parameters for ToyModelDetector testing."""
    return {
        "pixscale_mas": 10,
        "npix_multiplier": 2,
        "DC": 4e-5,
        "RN": 1.0,
        "tread": 1100,
        "CIC": 1.5e-3,
        "wavelength": 0.5,
        "observing_mode": "IMAGER",
    }


@pytest.fixture
def ifs_toy_detector_parameters():
    """Fixture providing standard parameters for ToyModelDetector testing."""
    return {
        "pixscale_mas": 10,
        "npix_multiplier": 2,
        "DC": 4e-5,
        "RN": 1.0,
        "tread": 1100,
        "CIC": 1.5e-3,
        "wavelength": [0.5, 0.7, 1.2],
        "observing_mode": "IFS",
    }


@pytest.fixture
def imager_eac_detector_parameters():
    """Fixture providing standard parameters for EACDetector testing."""
    return {"wavelength": 0.5, "observing_mode": "IMAGER"}


@pytest.fixture
def ifs_eac_detector_parameters():
    """Fixture providing standard parameters for EACDetector testing."""
    return {"wavelength": [0.5, 0.7, 1.2], "observing_mode": "IFS"}


# ============================================================================
# Tests for ToyModelDetector initialization
# ============================================================================


def test_toy_model_detector_init():
    """Test that ToyModelDetector initializes with None values."""
    detector = ToyModelDetector()

    assert detector.path is None
    assert detector.keyword is "ToyModel"


# ============================================================================
# Tests for ToyModelDetector.load_configuration - IMAGER mode
# ============================================================================


def test_toy_model_detector_load_configuration_imager_user_params(
    imager_toy_detector_parameters,
):
    """Test loading ToyModelDetector configuration with user parameters in IMAGER mode."""
    detector = ToyModelDetector()
    mediator = MockMediator("IMAGER")
    parameters = imager_toy_detector_parameters.copy()
    detector.load_configuration(parameters, mediator)
    assert detector.pixscale_mas == 10 * MAS
    assert detector.npix_multiplier == 2 * DIMENSIONLESS
    assert np.all(detector.DC == [4e-5] * DARK_CURRENT)
    assert np.all(detector.RN == [1.0] * READ_NOISE)
    assert np.all(detector.tread == [1100] * READ_TIME)
    assert np.all(detector.CIC == [1.5e-3] * CLOCK_INDUCED_CHARGE)
    assert np.all(detector.QE == [0.9] * QUANTUM_EFFICIENCY)  # default
    assert np.all(detector.dQE == [0.75] * DIMENSIONLESS)  # default


def test_toy_model_detector_load_configuration_imager_defaults(caplog):
    """Test that default pixscale is calculated correctly in IMAGER mode."""
    detector = ToyModelDetector()
    mediator = MockMediator("IMAGER")

    with caplog.at_level(logging.WARNING, logger="pyEDITH"):
        detector.load_configuration({"wavelength": 0.5}, mediator)

    assert np.isclose(detector.pixscale_mas, 6.4457752 * MAS)
    assert detector.npix_multiplier == 1 * DIMENSIONLESS
    assert np.all(detector.DC == [3e-5] * DARK_CURRENT)
    assert np.all(detector.RN == [0.0] * READ_NOISE)
    assert np.all(detector.tread == [1000] * READ_TIME)
    assert np.all(detector.CIC == [1.3e-3] * CLOCK_INDUCED_CHARGE)
    assert np.all(detector.QE == [0.9] * QUANTUM_EFFICIENCY)  # defaults
    assert np.all(detector.dQE == [0.75] * DIMENSIONLESS)  # defaults

    # ToyModelDetector now logs a warning before computing the default
    # Nyquist-sampled pixel scale (12/17/2026).
    assert any(
        "Calculating pixel scale assuming Nyquist sampling at 500 nm reference wavelength..."
        in record.message
        for record in caplog.records
    ), "Expected the Nyquist pixel-scale warning, but none was logged."


# ============================================================================
# Tests for ToyModelDetector.load_configuration - IFS mode
# ============================================================================


def test_toy_model_detector_load_configuration_ifs_user_params(
    ifs_toy_detector_parameters,
):
    """Test loading ToyModelDetector configuration with user parameters in IFS mode."""
    detector = ToyModelDetector()
    mediator = MockMediator("IFS")

    detector.load_configuration(ifs_toy_detector_parameters, mediator)

    assert detector.pixscale_mas == 10 * MAS
    assert np.all(detector.npix_multiplier == [2, 2, 2] * DIMENSIONLESS)
    assert np.all(detector.DC == [4e-5, 4e-5, 4e-5] * DARK_CURRENT)
    assert np.all(detector.RN == [1.0, 1.0, 1.0] * READ_NOISE)
    assert np.all(detector.tread == [1100, 1100, 1100] * READ_TIME)
    assert np.all(detector.CIC == [1.5e-3, 1.5e-3, 1.5e-3] * CLOCK_INDUCED_CHARGE)
    assert np.all(detector.QE == [0.9, 0.9, 0.9] * QUANTUM_EFFICIENCY)  # defaults
    assert np.all(detector.dQE == [0.75, 0.75, 0.75] * DIMENSIONLESS)  # defaults


def test_toy_model_detector_load_configuration_ifs_defaults():
    """Test that default pixscale is calculated correctly in IFS mode."""
    detector = ToyModelDetector()
    mediator = MockMediator("IFS")

    detector.load_configuration({"wavelength": [0.5, 0.7, 1.2]}, mediator)

    assert np.isclose(detector.pixscale_mas, 6.4457752 * MAS)
    assert np.all(detector.npix_multiplier == [1, 1, 1] * DIMENSIONLESS)
    assert np.all(detector.DC == [3e-5, 3e-5, 3e-5] * DARK_CURRENT)
    assert np.all(detector.RN == [0.0, 0.0, 0.0] * READ_NOISE)
    assert np.all(detector.tread == [1000, 1000, 1000] * READ_TIME)
    assert np.all(detector.CIC == [1.3e-3, 1.3e-3, 1.3e-3] * CLOCK_INDUCED_CHARGE)
    assert np.all(detector.QE == [0.9, 0.9, 0.9] * QUANTUM_EFFICIENCY)  # defaults
    assert np.all(detector.dQE == [0.75, 0.75, 0.75] * DIMENSIONLESS)  # defaults


# # ============================================================================
# # Tests for EACDetector.load_configuration - IMAGER mode
# # ============================================================================


def test_eac_detector_load_configuration_imager_basic(
    fake_eac_config,
    imager_eac_detector_parameters,
):
    """Test basic EACDetector configuration loading in IMAGER mode."""
    parameters = imager_eac_detector_parameters.copy()
    detector = EACDetector(keyword="EAC1")
    mediator = MockMediator(
        "IMAGER",
        eac_config=fake_eac_config,
        active_channel="VIS",
    )

    detector.load_configuration(parameters, mediator)

    assert detector.pixscale_mas is not None
    assert detector.npix_multiplier == 1 * DIMENSIONLESS
    assert detector.DC.unit == DARK_CURRENT
    assert detector.RN.unit == READ_NOISE
    assert detector.tread.unit == READ_TIME
    assert detector.CIC.unit == CLOCK_INDUCED_CHARGE
    assert detector.QE.unit == QUANTUM_EFFICIENCY
    assert detector.dQE.unit == DIMENSIONLESS
    expected_shape = (1,)
    assert detector.DC.shape == expected_shape
    assert detector.RN.shape == expected_shape
    assert detector.QE.shape == expected_shape


def test_eac_detector_none_config_raises(imager_eac_detector_parameters):
    """When the observatory hands back no EAC config, we must refuse to proceed."""
    detector = EACDetector(keyword="EAC1")
    parameters = imager_eac_detector_parameters.copy()
    mediator = MockMediator(
        eac_config=None,
    )

    with pytest.raises(RuntimeError, match="Failed to load EAC configuration"):
        detector.load_configuration(parameters=parameters, mediator=mediator)


def test_eac_detector_bad_channel_raises(imager_eac_detector_parameters):
    """An active_channel that isn't present in the mode config is unrecoverable."""
    detector = EACDetector(keyword="EAC1")

    eac_config = {
        "IMAGER": {
            # note: no "VIS" key here
        },
        "diameter": 6.0,
    }
    parameters = imager_eac_detector_parameters.copy()
    mediator = MockMediator(
        eac_config=eac_config,
        observing_mode="IMAGER",
        active_channel="VIS",  # deliberately not in mode_config["IMAGER"]
    )

    with pytest.raises(RuntimeError, match="Could not parse detector specs"):
        detector.load_configuration(parameters=parameters, mediator=mediator)


# ============================================================================
# Tests for EACDetector.load_configuration - IFS mode
# ============================================================================


def test_eac_detector_load_configuration_ifs_basic(
    fake_eac_config,
    ifs_eac_detector_parameters,
):
    """Test basic EACDetector configuration loading in IFS mode."""

    detector = EACDetector(keyword="EAC1")
    parameters = ifs_eac_detector_parameters.copy()
    mediator = MockMediator(
        "IFS",
        eac_config=fake_eac_config,
        active_channel="VIS",
    )

    detector.load_configuration(parameters, mediator)

    assert detector.pixscale_mas is not None
    assert detector.npix_multiplier == 1 * DIMENSIONLESS
    assert detector.DC.unit == DARK_CURRENT
    assert detector.RN.unit == READ_NOISE
    assert detector.tread.unit == READ_TIME
    assert detector.CIC.unit == CLOCK_INDUCED_CHARGE
    assert detector.QE.unit == QUANTUM_EFFICIENCY
    assert detector.dQE.unit == DIMENSIONLESS

    expected_shape = (3,)
    assert detector.DC.shape == expected_shape
    assert detector.RN.shape == expected_shape
    assert detector.QE.shape == expected_shape
    assert detector.CIC.shape == expected_shape


def test_eac_detector_ifs_pixscale_uses_yaml_spaxel_size_no_diameter_mismatch(
    fake_eac_config, ifs_eac_detector_parameters, caplog
):
    """12/17/2026: in IFS mode, pixscale_mas represents the spaxel size, a
    physical property of the IFS design -- it is taken from the YAML's
    channel_config["pixscale_mas"] and scaled by the diameter ratio (NOT
    recomputed via the Nyquist formula like IMAGER mode, see
    test_eac_detector_pixscale_always_uses_nyquist_formula). When the
    EAC-config diameter already matches the telescope's, the ratio is 1 and
    the value passes through unchanged, with no mismatch warning."""
    # fake_eac_config["diameter"] == 8.0, matching the mediator's diameter.
    mediator = MockMediator(
        "IFS",
        eac_config=fake_eac_config,
        active_channel="VIS",
    )

    detector = EACDetector(keyword="EAC1")

    with caplog.at_level(logging.WARNING, logger="pyEDITH"):
        detector.load_configuration(ifs_eac_detector_parameters, mediator)

    expected_pixscale = fake_eac_config["IFS"]["VIS"]["pixscale_mas"] * MAS
    assert np.isclose(detector.pixscale_mas.value, expected_pixscale.value), (
        f"IFS pixscale_mas should equal the YAML spaxel size when diameters "
        f"match (ratio of 1): got {detector.pixscale_mas}, expected {expected_pixscale}"
    )

    # The Nyquist-override warning is IMAGER-only and must NOT fire here.
    assert not any(
        "Calculating pixel scale assuming Nyquist sampling" in record.message
        for record in caplog.records
    ), "IFS mode should not trigger the IMAGER-only Nyquist pixel-scale override."

    # No diameters mismatch here, so no scaling warning either.
    assert not any(
        "Diameter value has been overwritten." in record.message
        for record in caplog.records
    ), "No diameter mismatch warning expected when diameters already match."


def test_eac_detector_ifs_pixscale_scaled_by_diameter_ratio_on_mismatch(
    fake_eac_config, ifs_eac_detector_parameters, caplog
):
    """When the EAC-config diameter differs from the telescope's actual
    diameter, IFS pixscale_mas (the spaxel size) must be scaled by the
    diameter ratio, with a warning -- restoring the pre-12/17/2026
    diameter-ratio-scaling behavior for IFS mode specifically."""
    fake_eac_config["diameter"] = 6.0  # != 8.0 m from the mediator

    mediator = MockMediator(
        "IFS",
        eac_config=fake_eac_config,
        active_channel="VIS",
    )

    detector = EACDetector(keyword="EAC1")

    with caplog.at_level(logging.WARNING, logger="pyEDITH"):
        detector.load_configuration(ifs_eac_detector_parameters, mediator)

    assert any(
        "Diameter value has been overwritten." in record.message
        for record in caplog.records
    ), "Expected a pixel-scale scaling warning, but none was logged."

    expected_pixscale = (
        fake_eac_config["IFS"]["VIS"]["pixscale_mas"]
        * MAS
        * fake_eac_config["diameter"]
        / 8.0  # mediator's telescope diameter
    )
    assert np.isclose(detector.pixscale_mas.value, expected_pixscale.value), (
        f"IFS pixscale_mas was not scaled by the diameter ratio: "
        f"got {detector.pixscale_mas}, expected {expected_pixscale}"
    )
    assert not np.isclose(
        detector.pixscale_mas.value, 10.0
    ), "Pixel scale still equals the raw YAML value; diameter scaling did not occur."


# # ============================================================================
# # Change pixscale
# # ============================================================================


def test_eac_detector_pixscale_always_uses_nyquist_formula(
    fake_eac_config, imager_eac_detector_parameters, caplog
):
    """
    12/17/2026: EAC5 YAML pixscale_mas values are not trusted, so EACDetector
    now unconditionally overrides them with the Nyquist-sampling value
    (0.5 * lambda/D at 500 nm, using the MEDIATOR's telescope diameter),
    regardless of whether eac_config["diameter"] matches the telescope
    diameter or what channel_config["pixscale_mas"] says.
    """
    # Diameter mismatch is irrelevant now, but keep it to show the YAML
    # diameter is ignored entirely.
    fake_eac_config["diameter"] = 6.0  # != 8.0 m from the mediator

    mediator = MockMediator(
        observing_mode="IMAGER",
        eac_config=fake_eac_config,
        active_channel="VIS",
        delta_wavelength=None,  # IMAGER -> "1d" interpolation, single wavelength
    )

    detector = EACDetector(keyword="EAC1")

    with caplog.at_level(logging.WARNING, logger="pyEDITH"):
        detector.load_configuration(imager_eac_detector_parameters, mediator)

    # 1. The warning must have fired (every call, not just on mismatch).
    assert any(
        "Calculating pixel scale assuming Nyquist sampling at 500 nm reference wavelength..."
        in record.message
        for record in caplog.records
    ), "Expected the Nyquist pixel-scale warning, but none was logged."

    # 2. The pixscale must be the Nyquist lambda/D value computed from the
    #    MEDIATOR's diameter (8.0 m) -- NOT the raw 10.0 mas from
    #    fake_eac_config["IMAGER"]["VIS"]["pixscale_mas"], and NOT scaled by
    #    the (now-ignored) eac_config["diameter"].
    expected_pixscale = (
        0.5
        * lambda_d_to_arcsec(
            1 * LAMBDA_D,
            0.5 * WAVELENGTH,
            (8.0 * LENGTH).to(LENGTH),
        )
    ).to(MAS)

    assert np.isclose(detector.pixscale_mas.value, expected_pixscale.value), (
        f"Pixel scale was not computed via the Nyquist formula: "
        f"got {detector.pixscale_mas}, expected {expected_pixscale}"
    )

    # 3. Sanity: it is NOT the raw config value.
    assert not np.isclose(
        detector.pixscale_mas.value, 10.0
    ), "Pixel scale still equals the raw YAML value; Nyquist override did not occur."


# ============================================================================
# OLD TEST (pre-12/17/2026 "always Nyquist" override) -- kept commented out
# for reference, to restore once the EAC5 YAML pixscale_mas values are
# validated and the diameter-ratio-scaling behavior in EACDetector is
# un-commented in detectors.py.
# ============================================================================
#
# def test_eac_detector_diameter_mismatch_recalculates_pixscale(
#     fake_eac_config, imager_eac_detector_parameters, caplog
# ):
#     """
#     When the telescope diameter differs from the EAC-config diameter, the
#     detector must warn and recompute the pixel scale from 0.5 * lambda/D,
#     discarding the YAML-provided pixscale_mas. Exercises lines 361-372.
#     """
#     # The MockMediator hard-codes telescope diameter at 8.0 m. Perturb the
#     # EAC-config diameter so the two disagree and the mismatch branch fires.
#     fake_eac_config["diameter"] = 6.0  # != 8.0 m from the mediator
#
#     mediator = MockMediator(
#         observing_mode="IMAGER",
#         eac_config=fake_eac_config,
#         active_channel="VIS",
#         delta_wavelength=None,  # IMAGER -> "1d" interpolation, single wavelength
#     )
#
#     detector = EACDetector(keyword="EAC1")
#
#     with caplog.at_level(logging.WARNING, logger="pyEDITH"):
#         detector.load_configuration(imager_eac_detector_parameters, mediator)
#
#     # 1. The warning must have fired.
#     assert any(
#         "Diameter value has been overwritten." in record.message
#         for record in caplog.records
#     ), "Expected a pixel-scale recalculation warning, but none was logged."
#
#     # 2. The pixscale must be the RECOMPUTED lambda/D value,
#     #    NOT the raw 10.0 mas from fake_eac_config["IMAGER"]["VIS"]["pixscale_mas"].
#     #    Recomputation uses the MEDIATOR's diameter (8.0 m), not the config's 6.0.
#
#     # 12/16/2026 patch= scales the input by the diameter ratio, does not necessarily imply Nyquist
#     expected_pixscale = (
#         fake_eac_config["IMAGER"]["VIS"]["pixscale_mas"]
#         * MAS
#         * fake_eac_config["diameter"]
#         / 8
#     )
#     # expected_pixscale = (
#     #     0.5
#     #     * lambda_d_to_arcsec(
#     #         1 * LAMBDA_D,
#     #         0.5 * WAVELENGTH,
#     #         (8.0 * LENGTH).to(LENGTH),
#     #     )
#     # ).to(MAS)
#
#     assert np.isclose(detector.pixscale_mas.value, expected_pixscale.value), (
#         f"Pixel scale was not recomputed correctly: "
#         f"got {detector.pixscale_mas}, expected {expected_pixscale}"
#     )
#
#     # 3. Sanity: it is NOT the raw config value (guards against a silent
#     #    'warning fired but value unchanged' regression).
#     assert not np.isclose(
#         detector.pixscale_mas.value, 10.0
#     ), "Pixel scale still equals the raw YAML value; recomputation did not occur."


# ============================================================================
# Tests for EACDetector locked parameters
# ============================================================================


def test_eac_detector_locked_parameters_ignore_user_overrides(
    fake_eac_config,
    imager_eac_detector_parameters,
    caplog,
):
    """EACDetector.LOCKED_KEYS ({DC, RN, tread, CIC, QE, dQE}) are owned by
    the unified EAC config. If the user tries to set them directly, a
    warning must be logged and the model-provided (YAML-derived) value must
    be used instead of the user's override -- mirroring
    test_eac_telescope_load_configuration_user_params_imager in
    test_telescopes.py."""
    detector = EACDetector(keyword="EAC1")
    mediator = MockMediator(
        "IMAGER",
        eac_config=fake_eac_config,
        active_channel="VIS",
    )

    parameters = {
        **imager_eac_detector_parameters,
        "DC": [999.0],
        "RN": [999.0],
        "tread": [999.0],
        "CIC": [999.0],
        "QE": [999.0],
        "dQE": [999.0],
    }

    with caplog.at_level(logging.WARNING, logger="pyEDITH"):
        detector.load_configuration(parameters, mediator)

    # 1. The user-supplied values must NOT have been used.
    assert not np.any(detector.DC.value == 999.0)
    assert not np.any(detector.RN.value == 999.0)
    assert not np.any(detector.tread.value == 999.0)
    assert not np.any(detector.CIC.value == 999.0)
    assert not np.any(detector.QE.value == 999.0)
    assert not np.any(detector.dQE.value == 999.0)

    # 2. The YAML/EAC-derived values must have been used instead.
    assert np.all(detector.DC.value == fake_eac_config["IMAGER"]["VIS"]["dc"])
    assert np.all(detector.RN.value == fake_eac_config["IMAGER"]["VIS"]["rn"])
    assert np.all(detector.CIC.value == fake_eac_config["IMAGER"]["VIS"]["cic"])

    # 3. A "locked in this mode" warning must have fired for each locked key.
    warning_messages = [
        record.message for record in caplog.records if record.levelname == "WARNING"
    ]
    for key in EACDetector.LOCKED_KEYS:
        assert any(
            key in msg and "is locked in this mode" in msg for msg in warning_messages
        ), f"Expected warning message for locked key '{key}' not found"


# # ============================================================================
# # Tests for EACDetector validation inputs
# # ============================================================================


@pytest.mark.parametrize("observing_mode", ["IMAGER", "IFS"])
def test_eac_detector_etc_validation_inputs(
    observing_mode,
    fake_eac_config,
    ifs_eac_detector_parameters,
    imager_eac_detector_parameters,
):
    """Test that ETC validation inputs are correctly loaded."""
    detector = EACDetector(keyword="EAC1")
    mediator = MockMediator(
        observing_mode,
        eac_config=fake_eac_config,
        active_channel="VIS",
    )
    parameters = (
        imager_eac_detector_parameters
        if observing_mode == "IMAGER"
        else ifs_eac_detector_parameters
    )
    parameters["t_photon_count_input"] = 0.7
    parameters["det_npix_input"] = 200

    detector.load_configuration(parameters, mediator)

    assert hasattr(detector, "t_photon_count_input")
    assert hasattr(detector, "det_npix_input")
    assert detector.t_photon_count_input == 0.7 * SECOND / FRAME
    assert np.allclose(detector.det_npix_input, 200 * DIMENSIONLESS)


# ============================================================================
# Regression tests for the DEFAULT_CONFIG shared-mutable-class-attribute fix
# ============================================================================


def test_toy_model_detector_default_config_not_shared_class_attribute():
    """Direct identity check: self.DEFAULT_CONFIG must be a distinct object
    from the class-level dict immediately after __init__, and mutating one
    instance's copy must not affect the class attribute or sibling
    instances. This works regardless of load_configuration() internals."""
    detector = ToyModelDetector()

    assert detector.DEFAULT_CONFIG is not ToyModelDetector.DEFAULT_CONFIG

    detector.DEFAULT_CONFIG["DC"] = [999.0] * DARK_CURRENT

    other = ToyModelDetector()
    assert ToyModelDetector.DEFAULT_CONFIG["DC"] == [3e-5] * DARK_CURRENT
    assert other.DEFAULT_CONFIG["DC"] == [3e-5] * DARK_CURRENT


def test_toy_model_detector_default_config_leak_ifs_then_imager():
    """True reproduction of the originally reported bug: an IFS-mode
    instance (nlambda=3) run BEFORE an IMAGER-mode instance (nlambda=1),
    where NEITHER instance supplies the array-valued keys explicitly --
    both rely on parse_input.normalize_list_shapes() resizing
    DEFAULT_CONFIG's hardcoded scalar defaults to the current wavelength
    grid length.

    Before the copy.deepcopy() fix, the IFS call would resize the *shared
    class-level* DEFAULT_CONFIG arrays up to length 3; the later IMAGER
    call would then find DEFAULT_CONFIG already at length 3 and fail to
    shrink it back to length 1 (matching the reported
    "DC has length 3 but the expected input size is 1" error).
    """
    mediator_ifs = MockMediator("IFS")
    detector_ifs = ToyModelDetector()
    detector_ifs.load_configuration(
        {
            "wavelength": mediator_ifs.get_observation_parameter("wavelength"),
            "observing_mode": "IFS",
        },  # array_params keys deliberately omitted
        mediator_ifs,
    )

    mediator_imager = MockMediator("IMAGER")
    detector_imager = ToyModelDetector()
    detector_imager.load_configuration(
        {
            "wavelength": mediator_imager.get_observation_parameter("wavelength"),
            "observing_mode": "IMAGER",
        },  # array_params keys deliberately omitted
        mediator_imager,
    )

    n_ifs = len(mediator_ifs.get_observation_parameter("wavelength"))
    n_imager = len(mediator_imager.get_observation_parameter("wavelength"))

    assert detector_ifs.DC.shape == (n_ifs,)
    assert detector_imager.DC.shape == (n_imager,)  # would be (n_ifs,) if leaking

    # class-level dict must remain at its original, un-resized hardcoded default
    assert len(ToyModelDetector.DEFAULT_CONFIG["DC"]) == 1


def test_eac_detector_default_config_not_shared_class_attribute():
    """Direct identity check for EACDetector. Unlike ToyModelDetector,
    EACDetector's load_configuration() never resizes a *stale* previous
    value -- every array key (QE, dQE, DC, RN, CIC, pixscale_mas) is
    unconditionally recomputed fresh from the current call's eac_config/
    active_channel/wavelength grid, and `tread`'s shape always comes from
    the current call's wavelength array too. So there is no length-leak
    symptom to reproduce via load_configuration() the way there is for
    ToyModelDetector -- this identity check is the only test capable of
    actually discriminating the fix for this class."""
    detector = EACDetector(keyword="EAC1")

    assert detector.DEFAULT_CONFIG is not EACDetector.DEFAULT_CONFIG

    detector.DEFAULT_CONFIG["DC"] = [999.0] * DARK_CURRENT

    other = EACDetector(keyword="EAC2")
    assert EACDetector.DEFAULT_CONFIG["DC"] is None
    assert other.DEFAULT_CONFIG["DC"] is None


# ============================================================================
# Correctness test (NOT a regression test for the shared-mutable-attribute
# bug -- see test_eac_detector_default_config_not_shared_class_attribute
# above for that). This just confirms two EACDetector instances loaded with
# different eac_configs/active_channels produce independent, correct
# attribute values. Since EACDetector always unconditionally recomputes its
# array-valued keys from fresh data each call, this test would pass even
# without the copy.deepcopy() fix -- it's kept for general correctness
# coverage, not bug-regression coverage.
# ============================================================================


def test_eac_detector_load_configuration_independent_per_call():
    """Two EACDetector instances loaded with different eac_configs produce
    independent, correct pixscale_mas/DC/RN/CIC/QE/dQE values."""

    eac_config_1 = {
        "diameter": 8.0,
        "temperature": 290.0,
        "IMAGER": {
            "vis": {
                "dc": 3e-5,
                "rn": 0.1,
                "cic": 0.0,
                "pixscale_mas": 10.0,
                "wavelength_range": (0.4, 0.6),
                "spectral": {
                    "wavelength": np.array([0.4, 0.5, 0.6]),
                    "optics_throughput": np.array([0.8, 0.8, 0.8]),
                    "qe": np.array([0.9, 0.9, 0.9]),
                    "dqe": np.array([0.75, 0.75, 0.75]),
                },
            }
        },
        "IFS": {},
    }

    eac_config_2 = {
        "diameter": 8.0,
        "temperature": 290.0,
        "IMAGER": {
            "vis": {
                "dc": 6e-5,
                "rn": 0.5,
                "cic": 1.0,
                "pixscale_mas": 25.0,
                "wavelength_range": (0.4, 0.6),
                "spectral": {
                    "wavelength": np.array([0.4, 0.5, 0.6]),
                    "optics_throughput": np.array([0.7, 0.7, 0.7]),
                    "qe": np.array([0.5, 0.5, 0.5]),
                    "dqe": np.array([0.6, 0.6, 0.6]),
                },
            }
        },
        "IFS": {},
    }

    mediator1 = MockMediator("IMAGER", eac_config=eac_config_1, active_channel="vis")
    detector1 = EACDetector(keyword="EAC1")
    detector1.load_configuration(
        {"wavelength": 0.5, "observing_mode": "IMAGER"}, mediator1
    )

    mediator2 = MockMediator("IMAGER", eac_config=eac_config_2, active_channel="vis")
    detector2 = EACDetector(keyword="EAC2")
    detector2.load_configuration(
        {"wavelength": 0.5, "observing_mode": "IMAGER"}, mediator2
    )

    # Instance-level values must reflect their own eac_config, not leak from the other.
    # NOTE: pixscale_mas is no longer sourced from channel_config["pixscale_mas"] --
    # 12/17/2026, EACDetector always overrides it with the Nyquist lambda/D value
    # computed from the mediator's telescope diameter (same for both instances here,
    # since both mediators report 8.0 m), so both detectors get the same pixscale.
    expected_pixscale = (
        0.5
        * lambda_d_to_arcsec(
            1 * LAMBDA_D,
            0.5 * WAVELENGTH,
            (8.0 * LENGTH).to(LENGTH),
        )
    ).to(MAS)
    # OLD ASSERTION (pre-12/17/2026), kept for reference -- restore once the
    # diameter-ratio-scaling behavior is un-commented in detectors.py:
    # assert np.isclose(detector1.pixscale_mas.value, 10.0)
    assert np.isclose(detector1.pixscale_mas.value, expected_pixscale.value)
    assert np.all(detector1.DC.value == 3e-5)
    assert np.all(detector1.RN.value == 0.1)
    assert np.all(detector1.CIC.value == 0.0)
    assert np.all(detector1.QE.value == 0.9)
    assert np.all(detector1.dQE.value == 0.75)

    # OLD ASSERTION (pre-12/17/2026), kept for reference -- restore once the
    # diameter-ratio-scaling behavior is un-commented in detectors.py:
    # assert np.isclose(detector2.pixscale_mas.value, 25.0)
    assert np.isclose(detector2.pixscale_mas.value, expected_pixscale.value)
    assert np.all(detector2.DC.value == 6e-5)
    assert np.all(detector2.RN.value == 0.5)
    assert np.all(detector2.CIC.value == 1.0)
    assert np.all(detector2.QE.value == 0.5)
    assert np.all(detector2.dQE.value == 0.6)


# ============================================================================
# Tests for Detector.validate_configuration
# ============================================================================


def test_detector_validate_configuration_all_valid(imager_toy_detector_parameters):
    """Test that validation passes with all correct attributes."""
    detector = ToyModelDetector()
    parameters = {
        **imager_toy_detector_parameters,
        "QE": [0.95],
        "dQE": [0.8],
    }
    mediator = MockMediator()

    detector.load_configuration(parameters, mediator)

    # Should not raise
    detector.validate_configuration()


def test_detector_validate_configuration_missing_pixscale(
    imager_toy_detector_parameters,
):
    """Test that missing pixscale_mas attribute raises AttributeError."""
    detector = ToyModelDetector()
    mediator = MockMediator()

    detector.load_configuration(imager_toy_detector_parameters, mediator)
    delattr(detector, "pixscale_mas")

    with pytest.raises(
        AttributeError, match="Detector is missing attribute: pixscale_mas"
    ):
        detector.validate_configuration()


def test_detector_validate_configuration_pixscale_not_quantity(
    imager_toy_detector_parameters,
):
    """Test that non-Quantity pixscale_mas raises TypeError."""
    detector = ToyModelDetector()
    mediator = MockMediator()

    detector.load_configuration(imager_toy_detector_parameters, mediator)
    detector.pixscale_mas = 10  # Not a Quantity

    with pytest.raises(
        TypeError, match="Detector attribute pixscale_mas should be a Quantity"
    ):
        detector.validate_configuration()


def test_detector_validate_configuration_incorrect_pixscale_units(
    imager_toy_detector_parameters,
):
    """Test that pixscale_mas with incorrect units raises ValueError."""
    detector = ToyModelDetector()
    mediator = MockMediator()

    detector.load_configuration(imager_toy_detector_parameters, mediator)
    detector.pixscale_mas = 10 * u.arcsec  # Wrong unit

    with pytest.raises(
        ValueError, match="Detector attribute pixscale_mas has incorrect units"
    ):
        detector.validate_configuration()


# # ============================================================================
# # Tests for parameter broadcasting in IFS mode
# # ============================================================================


def test_toy_model_detector_scalar_to_array_broadcasting():
    """Test that scalar detector parameters are correctly broadcast to arrays in IFS mode."""
    detector = ToyModelDetector()
    mediator = MockMediator("IFS")

    parameters = {
        "DC": [4e-5],  # Single value
        "RN": [1.0],
        "tread": [1100],
        "CIC": [1.5e-3],
        "wavelength": [0.5, 0.6, 0.7],
        "observing_mode": "IFS",
    }

    detector.load_configuration(parameters, mediator)

    # Should be broadcast to match wavelength array length (3)
    assert len(detector.DC) == 3
    assert len(detector.RN) == 3
    assert len(detector.tread) == 3
    assert len(detector.CIC) == 3
