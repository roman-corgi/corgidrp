import numpy as np
import os
import astropy.units as u
import astropy.wcs as wcs
import astropy.io.fits as fits
import pytest
from astropy.coordinates import SkyCoord
from corgidrp import data, mocks, astrom
from corgidrp.l2b_to_l3 import create_wcs, _cd_matrix, _cd_to_wcs

LMC_TARGET = (80.553428801, -69.514096821)
# 0-based pixels at which a WCS is compared with the truth: the center and four points 300 px away
TEST_PIXELS = np.array([[511., 511.], [211., 211.], [811., 211.], [211., 811.], [811., 811.]])
WCS_KEYWORDS = ['CTYPE1', 'CTYPE2', 'CRPIX1', 'CRPIX2', 'CRVAL1', 'CRVAL2', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2']


def true_wcs(target, platescale, northangle, boresight_pix):
    """WCS of a frame whose detector center (1-based 512) lies boresight_pix away from where the commanded pointing lands.

    Args:
        target (tuple): Commanded RA and Dec [deg]
        platescale (float): Plate scale [mas/pixel]
        northangle (float): North angle of the frame [deg]
        boresight_pix (np.ndarray): Detector vector from the commanded pointing to the detector center [pixel]

    Returns:
        astropy.wcs.WCS: the true WCS of the frame
    """
    return _cd_to_wcs(_cd_matrix(platescale, northangle), np.array([512., 512.]) - boresight_pix, target)


def header_to_wcs(header):
    """The WCS of a header, read from its WCS keywords only.

    Args:
        header (astropy.io.fits.Header): Header with the WCS

    Returns:
        astropy.wcs.WCS: the WCS
    """
    # the full L2b header has cards whose comments astropy truncates with a warning
    return wcs.WCS(fits.Header([(key, header[key]) for key in WCS_KEYWORDS]))


def max_separation_mas(header, reference_wcs):
    """Largest sky separation between the WCS in a header and a reference WCS over TEST_PIXELS.

    Args:
        header (astropy.io.fits.Header): Header with the WCS to check
        reference_wcs (astropy.wcs.WCS): The reference WCS

    Returns:
        float: Largest separation [mas]
    """
    header_wcs = header_to_wcs(header)
    return np.max(header_wcs.pixel_to_world(*TEST_PIXELS.T).separation(reference_wcs.pixel_to_world(*TEST_PIXELS.T)).to_value(u.mas))

def test_create_wcs():
    """
    Unit test of the create WCS function. The test checks that all WCS keywords (['CD{}_{}'], ['CRPIX{}'], ['CTYPE{}'], ['CDELT{}'], ['CRVAL{}']) exist in the updated ext_hdr 
    and that the values are consistent with those derived from the AstrometricCalibration file.
    """

    # create mock dataset (arbitrary northangle)
    # Use 1 dither pointing instead of 2 for faster testing (WCS creation doesn't require multiple pointings)
    field_path = astrom.default_field_path
    mock_dataset = mocks.create_astrom_data(field_path, platescale=21.8, rotation=20, dither_pointings=1)

    # run the boresight calibration to get an AstrometricCalibration file
    # find_distortion=False for faster testing (WCS keywords don't require distortion coefficients)
    astrom_cal = astrom.boresight_calibration(mock_dataset, field_path, find_threshold=200, find_distortion=False, position_error=0.5)

    # create the wcs
    updated_dataset = create_wcs(mock_dataset, astrom_cal)

    # check that all wcs keywords exist in the ext_hdrs of the mock dataset
    # and that the values are as expected from the AstrometricCalibration file
    platescale = astrom_cal.platescale
    northangle = astrom_cal.northangle
    ra_offset, dec_offset = astrom_cal.avg_offset

    for mock_frame, updated_frame in zip(mock_dataset, updated_dataset):
        pa_aper_deg = mock_frame.pri_hdr['PA_APER']
        data = mock_frame.data
        image_shape = data.shape
        center_pixel = [(image_shape[1]-1) // 2, (image_shape[0]-1) // 2]
        target_ra, target_dec = mock_frame.pri_hdr['RA'], mock_frame.pri_hdr['DEC']
        roll_offset_deg = pa_aper_deg - astrom_cal.pri_hdr['PA_APER']
        pc = np.array([[-np.cos(np.radians(northangle - roll_offset_deg)), np.sin(np.radians(northangle - roll_offset_deg))], [np.sin(np.radians(northangle - roll_offset_deg)), np.cos(np.radians(northangle - roll_offset_deg))]])
        # assuming platescale is the same along both axes
        matrix = pc * (platescale * 0.001) / 3600.
        
        # gather expected values in a dictionary
        expected = {}
        expected['CD1_1'] = matrix[0,0]
        expected['CD1_2'] = matrix[0,1]
        expected['CD2_1'] = matrix[1,0]
        expected['CD2_2'] = matrix[1,1]

        expected['CRPIX1'] = center_pixel[0]
        expected['CRPIX2'] = center_pixel[1]

        expected['CTYPE1'] = 'RA---TAN'
        expected['CTYPE2'] = 'DEC--TAN'

        #expected['CDELT1'] = (platescale * 0.001) / 3600  ## converting to degrees
        #expected['CDELT2'] = (platescale * 0.001) / 3600

        expected['NORTHANG'] = northangle - roll_offset_deg
        
        # gather the wcs values from the updated dataset
        wcs = {}
        for key in expected.keys():
            wcs[key] = updated_frame.ext_hdr[key]

        # compare the expected dictionary to the updated dateset output
        assert wcs.items() == expected.items()

        # at the roll of the calibration the detector center (1-based pixel 512) lies at the commanded pointing
        # moved by the stored on-sky offset, and CRVAL is the sky position of CRPIX
        center = SkyCoord(target_ra, target_dec, unit='deg').spherical_offsets_by(ra_offset * u.deg, dec_offset * u.deg)
        expected_wcs = _cd_to_wcs(matrix, [512., 512.], [center.ra.deg, center.dec.deg])
        assert max_separation_mas(updated_frame.ext_hdr, expected_wcs) < 0.1


def make_frames(targets, pa_apers):
    """L2b frames with only the header keywords create_wcs reads.

    Args:
        targets (list): Commanded (RA, Dec) of each frame [deg]
        pa_apers (list): PA_APER of each frame [deg]

    Returns:
        corgidrp.data.Dataset: the frames
    """
    frames = []
    for (ra, dec), pa_aper in zip(targets, pa_apers):
        prihdr, exthdr, _, _, _ = mocks.create_default_L2b_headers()
        prihdr['RA'], prihdr['DEC'], prihdr['PA_APER'] = ra, dec, pa_aper
        frames.append(data.Image(np.zeros((1024, 1024)), pri_hdr=prihdr, ext_hdr=exthdr))
    return data.Dataset(frames)


def test_create_wcs_boresight_offset_follows_roll_and_declination():
    """
    By default the boresight offset is a misalignment fixed to the instrument. An AstrometricCalibration measured at one
    roll and declination must give the right WCS for frames at another roll and at another declination.
    """
    platescale, northangle, pa_aper_cal = 21.8, 20., 0.
    boresight_pix = np.array([15., -8.])  # from where the commanded pointing lands to the detector center
    # avg_offset as compute_boresight defines it: on-sky offset from the commanded pointing to the detector center
    cal_truth = true_wcs(LMC_TARGET, platescale, northangle, boresight_pix)
    ra_offset, dec_offset = SkyCoord(*LMC_TARGET, unit='deg').spherical_offsets_to(cal_truth.pixel_to_world(511., 511.))

    center = cal_truth.pixel_to_world(511., 511.)
    cal_frames = make_frames([LMC_TARGET], [pa_aper_cal])
    cal_vector = np.zeros(39)
    cal_vector[:6] = [center.ra.deg, center.dec.deg, platescale, northangle, ra_offset.deg, dec_offset.deg]
    astrom_cal = data.AstrometricCalibration(cal_vector, pri_hdr=cal_frames[0].pri_hdr, ext_hdr=cal_frames[0].ext_hdr,
                                             input_dataset=cal_frames)

    cases = [(LMC_TARGET, 0.), (LMC_TARGET, 30.), (LMC_TARGET, -95.), ((210.3, 31.7), 0.), ((210.3, 31.7), 30.)]
    science = make_frames([c[0] for c in cases], [pa_aper_cal + c[1] for c in cases])
    updated = create_wcs(science, astrom_cal)
    for (target, roll), frame in zip(cases, updated):
        truth = true_wcs(target, platescale, northangle + roll, boresight_pix)
        # 0.1 mas allows for CRVAL being given at CRPIX (1-based 511) rather than at the tangent point of the truth
        assert max_separation_mas(frame.ext_hdr, truth) < 0.1, (target, roll)


@pytest.mark.parametrize("roll", [0., 30.])
def test_create_wcs_recovers_injected_pointing_offset(roll):
    """
    End to end: a pointing offset injected into the mock is measured by boresight_calibration, and create_wcs then
    reproduces the WCS the stars were placed with, also for a frame at a different roll.
    """
    field_path = astrom.default_field_path
    platescale, northangle = 21.8, 20.
    boresight_pix = np.array([15., -8.])

    def injected_offset(rotation):
        # the mock adds its offset to the commanded RA/DEC as a coordinate difference
        center = true_wcs(LMC_TARGET, platescale, rotation, boresight_pix).pixel_to_world(511., 511.)
        return (center.ra.deg - LMC_TARGET[0], center.dec.deg - LMC_TARGET[1])

    cal_dataset = mocks.create_astrom_data(field_path, platescale=platescale, rotation=northangle,
                                           offset=injected_offset(northangle), add_gauss_noise=False, vignette_radius=None)
    astrom_cal = astrom.boresight_calibration(cal_dataset, field_path, find_threshold=25, find_distortion=False)

    science = mocks.create_astrom_data(field_path, platescale=platescale, rotation=northangle + roll,
                                       offset=injected_offset(northangle + roll), add_gauss_noise=False, vignette_radius=None)
    for frame in science:
        frame.pri_hdr['PA_APER'] = astrom_cal.pri_hdr['PA_APER'] + roll
    updated = create_wcs(science, astrom_cal)
    truth = true_wcs(LMC_TARGET, platescale, northangle + roll, boresight_pix)
    assert max_separation_mas(updated[0].ext_hdr, truth) < 2.


def test_create_wcs_without_boresight_offset():
    """With apply_boresight_offset=False the commanded pointing lands on the detector center, whatever the calibration's offset."""
    platescale, northangle = 21.8, 20.
    cal_truth = true_wcs(LMC_TARGET, platescale, northangle, np.array([15., -8.]))
    ra_offset, dec_offset = SkyCoord(*LMC_TARGET, unit='deg').spherical_offsets_to(cal_truth.pixel_to_world(511., 511.))
    cal_frames = make_frames([LMC_TARGET], [0.])
    cal_vector = np.zeros(39)
    cal_vector[:6] = [LMC_TARGET[0], LMC_TARGET[1], platescale, northangle, ra_offset.deg, dec_offset.deg]
    astrom_cal = data.AstrometricCalibration(cal_vector, pri_hdr=cal_frames[0].pri_hdr, ext_hdr=cal_frames[0].ext_hdr,
                                             input_dataset=cal_frames)

    science = make_frames([(210.3, 31.7)], [30.])
    updated = create_wcs(science, astrom_cal, apply_boresight_offset=False)
    truth = true_wcs((210.3, 31.7), platescale, northangle + 30., np.zeros(2))
    assert max_separation_mas(updated[0].ext_hdr, truth) < 0.1
    assert 'without the boresight offset' in str(updated[0].ext_hdr['HISTORY'])


def test_create_wcs_uses_stored_reference_pixel():
    """
    An AstrometricCalibration whose boresight is given at another pixel (REFPIX_X/REFPIX_Y) gives the right WCS at
    other rolls and declinations. Read at the old default pixel instead, the same numbers would be off by the distance
    between the two pixels.
    """
    platescale, northangle = 21.8, 20.
    boresight_pix = np.array([15., -8.])
    reference_pixel = (528., 507.)  # 0-based (x, y)
    cal_truth = true_wcs(LMC_TARGET, platescale, northangle, boresight_pix)
    boresight = cal_truth.pixel_to_world(*reference_pixel)
    ra_offset, dec_offset = SkyCoord(*LMC_TARGET, unit='deg').spherical_offsets_to(boresight)
    cal_frames = make_frames([LMC_TARGET], [0.])
    cal_vector = np.zeros(39)
    cal_vector[:6] = [boresight.ra.deg, boresight.dec.deg, platescale, northangle, ra_offset.deg, dec_offset.deg]
    astrom_cal = data.AstrometricCalibration(cal_vector, pri_hdr=cal_frames[0].pri_hdr, ext_hdr=cal_frames[0].ext_hdr,
                                             input_dataset=cal_frames)
    astrom_cal.ext_hdr['REFPIX_X'], astrom_cal.ext_hdr['REFPIX_Y'] = reference_pixel

    cases = [(LMC_TARGET, 0.), (LMC_TARGET, -95.), ((210.3, 31.7), 30.)]
    science = make_frames([c[0] for c in cases], [c[1] for c in cases])
    for (target, roll), frame in zip(cases, create_wcs(science, astrom_cal)):
        truth = true_wcs(target, platescale, northangle + roll, boresight_pix)
        assert max_separation_mas(frame.ext_hdr, truth) < 0.1, (target, roll)

    # without the boresight offset the commanded pointing lands on the detector center, whatever pixel is reported
    unshifted = create_wcs(make_frames([LMC_TARGET], [0.]), astrom_cal, apply_boresight_offset=False)[0]
    landed = header_to_wcs(unshifted.ext_hdr).pixel_to_world(511., 511.)
    assert landed.separation(SkyCoord(*LMC_TARGET, unit='deg')).to_value(u.mas) < 0.01

    del astrom_cal.ext_hdr['REFPIX_X'], astrom_cal.ext_hdr['REFPIX_Y']
    assert astrom_cal.reference_pixel is None
    legacy = create_wcs(make_frames([LMC_TARGET], [0.]), astrom_cal)[0]
    assert max_separation_mas(legacy.ext_hdr, true_wcs(LMC_TARGET, platescale, northangle, boresight_pix)) > 300.


def test_reference_pixel_does_not_change_the_wcs():
    """
    End to end: calibrations of the same frames reported at two reference pixels describe the same sky, so create_wcs
    gives the same WCS from both, and the WCS the stars were placed with, also at another roll.
    """
    field_path = astrom.default_field_path
    platescale, northangle, roll = 21.8, 20., 30.
    boresight_pix = np.array([15., -8.])

    def injected_offset(rotation):
        center = true_wcs(LMC_TARGET, platescale, rotation, boresight_pix).pixel_to_world(511., 511.)
        return (center.ra.deg - LMC_TARGET[0], center.dec.deg - LMC_TARGET[1])

    cal_dataset = mocks.create_astrom_data(field_path, platescale=platescale, rotation=northangle,
                                           offset=injected_offset(northangle), add_gauss_noise=False, vignette_radius=None)
    science = mocks.create_astrom_data(field_path, platescale=platescale, rotation=northangle + roll,
                                       offset=injected_offset(northangle + roll), add_gauss_noise=False, vignette_radius=None)
    truth = true_wcs(LMC_TARGET, platescale, northangle + roll, boresight_pix)
    headers = []
    for reference_pixel in [None, (528., 507.)]:
        astrom_cal = astrom.boresight_calibration(cal_dataset, field_path, find_threshold=25, reference_pixel=reference_pixel)
        for frame in science:
            frame.pri_hdr['PA_APER'] = astrom_cal.pri_hdr['PA_APER'] + roll
        headers.append(create_wcs(science, astrom_cal)[0].ext_hdr)
        assert max_separation_mas(headers[-1], truth) < 2.
    assert max_separation_mas(headers[1], header_to_wcs(headers[0])) < 0.01


def test_reference_pixel_does_not_change_the_wcs_with_sky_offset():
    """
    With boresight_offset_frame="sky" too, the pixel at which the calibration reports the boresight does not change the
    WCS at another roll: only the offset of the detector center is fixed on the sky, not the distance between the pixels.
    """
    platescale, northangle = 21.8, 20.
    cal_truth = true_wcs(LMC_TARGET, platescale, northangle, np.array([15., -8.]))
    headers = []
    for reference_pixel in [(511., 511.), (528., 507.), (300., 800.)]:
        boresight = cal_truth.pixel_to_world(*reference_pixel)
        ra_offset, dec_offset = SkyCoord(*LMC_TARGET, unit='deg').spherical_offsets_to(boresight)
        cal_frames = make_frames([LMC_TARGET], [0.])
        cal_vector = np.zeros(39)
        cal_vector[:6] = [boresight.ra.deg, boresight.dec.deg, platescale, northangle, ra_offset.deg, dec_offset.deg]
        astrom_cal = data.AstrometricCalibration(cal_vector, pri_hdr=cal_frames[0].pri_hdr, ext_hdr=cal_frames[0].ext_hdr,
                                                 input_dataset=cal_frames)
        astrom_cal.ext_hdr['REFPIX_X'], astrom_cal.ext_hdr['REFPIX_Y'] = reference_pixel
        headers.append(create_wcs(make_frames([LMC_TARGET], [70.]), astrom_cal, boresight_offset_frame="sky")[0].ext_hdr)
    for header in headers[1:]:
        assert max_separation_mas(header, header_to_wcs(headers[0])) < 0.1


def test_create_wcs_boresight_offset_fixed_on_sky():
    """
    With boresight_offset_frame="sky" the detector center lies the same distance east and north of the commanded pointing
    at every roll and declination. It agrees with the default at the roll of the calibration only.
    """
    platescale, northangle = 21.8, 20.
    ra_offset, dec_offset = 300. / 3.6e6, -200. / 3.6e6
    cal_frames = make_frames([LMC_TARGET], [0.])
    cal_vector = np.zeros(39)
    cal_vector[:6] = [LMC_TARGET[0], LMC_TARGET[1], platescale, northangle, ra_offset, dec_offset]
    astrom_cal = data.AstrometricCalibration(cal_vector, pri_hdr=cal_frames[0].pri_hdr, ext_hdr=cal_frames[0].ext_hdr,
                                             input_dataset=cal_frames)

    cases = [(LMC_TARGET, 0.), (LMC_TARGET, 30.), (LMC_TARGET, -95.), ((210.3, 31.7), 30.)]
    science = make_frames([c[0] for c in cases], [c[1] for c in cases])
    on_sky = create_wcs(science, astrom_cal, boresight_offset_frame="sky")
    on_detector = create_wcs(science, astrom_cal)
    for (target, roll), sky_frame, detector_frame in zip(cases, on_sky, on_detector):
        center = SkyCoord(*target, unit='deg').spherical_offsets_by(ra_offset * u.deg, dec_offset * u.deg)
        truth = _cd_to_wcs(_cd_matrix(platescale, northangle + roll), [512., 512.], [center.ra.deg, center.dec.deg])
        assert max_separation_mas(sky_frame.ext_hdr, truth) < 0.1, (target, roll)
        # turning an offset of length r by the roll moves it by 2 r sin(roll / 2)
        expected_difference = 2 * np.hypot(300., 200.) * np.abs(np.sin(np.radians(roll) / 2))
        assert max_separation_mas(detector_frame.ext_hdr, truth) == pytest.approx(expected_difference, abs=0.2), (target, roll)
    assert 'fixed on the sky' in str(on_sky[0].ext_hdr['HISTORY'])

    # an optics offset moves the reference pixel and the detector center together, so CRVAL stays
    shifted = create_wcs(science, astrom_cal, offset=(3.3, 1.0))
    for shifted_frame, detector_frame in zip(shifted, on_detector):
        for key in ('CRVAL1', 'CRVAL2'):
            assert shifted_frame.ext_hdr[key] == pytest.approx(detector_frame.ext_hdr[key], abs=1e-9)

    with pytest.raises(ValueError, match="boresight_offset_frame"):
        create_wcs(science, astrom_cal, boresight_offset_frame="detector")


if __name__ == "__main__":
    test_create_wcs()
    test_create_wcs_boresight_offset_follows_roll_and_declination()
    test_create_wcs_recovers_injected_pointing_offset(0.)
    test_create_wcs_without_boresight_offset()
    test_create_wcs_boresight_offset_fixed_on_sky()
    test_create_wcs_recovers_injected_pointing_offset(30.)
    test_create_wcs_uses_stored_reference_pixel()
    test_reference_pixel_does_not_change_the_wcs()
    test_reference_pixel_does_not_change_the_wcs_with_sky_offset()
