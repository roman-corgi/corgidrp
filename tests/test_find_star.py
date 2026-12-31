import copy
import datetime

import numpy as np
import pytest

import corgidrp
from corgidrp import star_center
import corgidrp.data as data
import corgidrp.mocks as mocks
from corgidrp.l3_to_l4 import find_star
import corgidrp.l2b_to_l3 as l2b_to_l3

old_err_tracking = corgidrp.track_individual_errors

# Static parameters for testing
image_shape = (201, 201)
satellite_spot_parameters_defaults = star_center.satellite_spot_parameters_defaults

def test_find_star_offset():
    """
    Generate mock input data and pass into find_star function with an offset guess
    """
    corgidrp.track_individual_errors = True # this test uses individual error components

    # Set the star center position for injection of satellite spots

    # Add small offset and rotation in the injected data
    injected_position = (image_shape[1] // 2  + 2, image_shape[0] // 2  - 1)
    guess_position = (image_shape[1] // 2, image_shape[0] // 2)

    satellite_spot_angle_offset = 3
    guess_angle_offset = 0

    modes = ['NFOV', 'WFOV', 'SPEC660', 'SPEC730']

    for mode in modes:
        separation = satellite_spot_parameters_defaults[mode]['separation']['spotSepPix']

        # Generate test data
        input_dataset = mocks.create_satellite_spot_observing_sequence(
                n_sci_frames=3,
                n_satspot_frames=6,
                image_shape=image_shape,
                bg_sigma=1.0,
                bg_offset=10.0,
                gaussian_fwhm=5.0,
                separation=separation,
                star_center=injected_position,
                angle_offset=satellite_spot_angle_offset,
                amplitude_multiplier=100,
                observing_mode=mode)

        # Set initial guesses for angle offset
        thetaOffsetGuess = guess_angle_offset

        dataset_with_center = find_star(
            input_dataset=input_dataset, 
            star_coordinate_guess=guess_position,
            thetaOffsetGuess=thetaOffsetGuess)

        measured_x, measured_y = (dataset_with_center.frames[0].ext_hdr['STARLOCX'],
                                dataset_with_center.frames[0].ext_hdr['STARLOCY'])

        assert np.isclose(injected_position[0], measured_x, atol=0.1), \
            f"{mode}. Expected {injected_position[0]}, got {measured_x}"
        assert np.isclose(injected_position[1], measured_y, atol=0.1), \
            f"{mode}. Expected {injected_position[1]}, got {measured_y}"

    corgidrp.track_individual_errors = old_err_tracking


def test_overwrite_parameters():
    """
    Generate mock input data and pass into find_star function
    """
    corgidrp.track_individual_errors = True # this test uses individual error components

    # Set the star center position for injection of satellite spots

    injected_position = (image_shape[1] // 2, image_shape[0] // 2)
    guess_position = (image_shape[1] // 2, image_shape[0] // 2)

    satellite_spot_angle_offset = 0
    guess_angle_offset = 0

    # Change some parameters
    overwrite_parameters = {"offset": {"roiRadiusPix": 4.5, "nSteps": 3, "stepSize": 1, "nIter": 6},
                            "separation": {"roiRadiusPix": 2.5}}

    modes = ['NFOV']

    for mode in modes:
        separation = satellite_spot_parameters_defaults[mode]['separation']['spotSepPix']

        # Generate test data
        input_dataset = mocks.create_satellite_spot_observing_sequence(
                n_sci_frames=3,
                n_satspot_frames=6,
                image_shape=image_shape,
                bg_sigma=1.0,
                bg_offset=10.0,
                gaussian_fwhm=5.0,
                separation=separation,
                star_center=injected_position,
                angle_offset=satellite_spot_angle_offset,
                amplitude_multiplier=100,
                observing_mode=mode)

        # Set initial guesses for angle offset
        thetaOffsetGuess = guess_angle_offset

        _ = find_star(
            input_dataset=input_dataset, 
            star_coordinate_guess=guess_position,
            thetaOffsetGuess=thetaOffsetGuess,
            satellite_spot_parameters=overwrite_parameters)

    corgidrp.track_individual_errors = old_err_tracking

def test_find_star_polarimetry():
    """
    Generate mock polarimetric input data and pass into find_star function with an offset guess
    """
    corgidrp.track_individual_errors = True # this test uses individual error components

    # Set the star center position for injection of satellite spots

    # Add small offset and rotation in the injected data
    injected_position = [(2, 1), (-2, - 1)]

    satellite_spot_angle_offset = 3
    guess_angle_offset = 0

    modes = ['NFOV', 'WFOV']

    # Ascending SCTSRT timestamps for the three satspot acquisition groups
    sctsrt_no_offset = '2024-01-01T00:00:01'
    sctsrt_pos_offset = '2024-01-01T00:00:02'
    sctsrt_neg_offset = '2024-01-01T00:00:03'

    for mode in modes:
        separation = satellite_spot_parameters_defaults[mode]['separation']['spotSepPix']

        # Build three satspot frames per polarization type:
        # no-offset (amplitude=0), positive-offset, negative-offset.

        # POL0 satspot frames
        image_WP1_sp_nooffset = mocks.create_mock_l2b_polarimetric_image_with_satellite_spots(
            dpamname='POL0', observing_mode=mode,
            left_image_value=1, right_image_value=2,
            image_shape=(1024, 1024), bg_sigma=1.0, bg_offset=10.0, gaussian_fwhm=5.0,
            separation=separation, star_center=injected_position,
            angle_offset=satellite_spot_angle_offset, amplitude_multiplier=0)
        image_WP1_sp_nooffset.ext_hdr['SCTSRT'] = sctsrt_no_offset

        image_WP1_sp = mocks.create_mock_l2b_polarimetric_image_with_satellite_spots(
            dpamname='POL0', observing_mode=mode,
            left_image_value=1, right_image_value=2,
            image_shape=(1024, 1024), bg_sigma=1.0, bg_offset=10.0, gaussian_fwhm=5.0,
            separation=separation, star_center=injected_position,
            angle_offset=satellite_spot_angle_offset, amplitude_multiplier=100)
        image_WP1_sp.ext_hdr['SCTSRT'] = sctsrt_pos_offset

        image_WP1_sp_neg = copy.deepcopy(image_WP1_sp)
        image_WP1_sp_neg.ext_hdr['SCTSRT'] = sctsrt_neg_offset

        image_WP1 = mocks.create_mock_l2b_polarimetric_image(
            dpamname='POL0', observing_mode=mode,
            left_image_value=1, right_image_value=2)

        # POL45 satspot frames
        image_WP2_sp_nooffset = mocks.create_mock_l2b_polarimetric_image_with_satellite_spots(
            dpamname='POL45', observing_mode=mode,
            left_image_value=1, right_image_value=2,
            image_shape=(1024, 1024), bg_sigma=1.0, bg_offset=10.0, gaussian_fwhm=5.0,
            separation=separation, star_center=injected_position,
            angle_offset=satellite_spot_angle_offset, amplitude_multiplier=0)
        image_WP2_sp_nooffset.ext_hdr['SCTSRT'] = sctsrt_no_offset

        image_WP2_sp = mocks.create_mock_l2b_polarimetric_image_with_satellite_spots(
            dpamname='POL45', observing_mode=mode,
            left_image_value=1, right_image_value=2,
            image_shape=(1024, 1024), bg_sigma=1.0, bg_offset=10.0, gaussian_fwhm=5.0,
            separation=separation, star_center=injected_position,
            angle_offset=satellite_spot_angle_offset, amplitude_multiplier=100)
        image_WP2_sp.ext_hdr['SCTSRT'] = sctsrt_pos_offset

        image_WP2_sp_neg = copy.deepcopy(image_WP2_sp)
        image_WP2_sp_neg.ext_hdr['SCTSRT'] = sctsrt_neg_offset

        image_WP2 = mocks.create_mock_l2b_polarimetric_image(
            dpamname='POL45', observing_mode=mode,
            left_image_value=1, right_image_value=2)

        # Input order: no-offset, +offset, -offset satspot frames, then science frame per POL.
        # After split and find_star (drop_satspots_frames=False), frame layout:
        #   frames[0..2]: POL0 satspot (no-offset, +offset, -offset)
        #   frames[3]:    POL0 science
        #   frames[4..6]: POL45 satspot (no-offset, +offset, -offset)
        #   frames[7]:    POL45 science
        input_dataset = data.Dataset([
            image_WP1_sp_nooffset, image_WP1_sp, image_WP1_sp_neg, image_WP1,
            image_WP2_sp_nooffset, image_WP2_sp, image_WP2_sp_neg, image_WP2,
        ])
        input_dataset_autocrop = l2b_to_l3.split_image_by_polarization_state(input_dataset)

        thetaOffsetGuess = guess_angle_offset

        dataset_with_center = find_star(
            input_dataset=input_dataset_autocrop,
            thetaOffsetGuess=thetaOffsetGuess,
            drop_satspots_frames=False)

        measured_x_slice_0, measured_y_slice_0 = (dataset_with_center.frames[0].ext_hdr['STARLOCX'],
                                                   dataset_with_center.frames[0].ext_hdr['STARLOCY'])

        measured_x_slice_45, measured_y_slice_45 = (dataset_with_center.frames[4].ext_hdr['STARLOCX'],
                                                     dataset_with_center.frames[4].ext_hdr['STARLOCY'])

        injected_x_slice_0 = dataset_with_center.frames[0].data[0].shape[0] // 2 + injected_position[0][0]
        injected_y_slice_0 = dataset_with_center.frames[0].data[0].shape[1] // 2 + injected_position[0][1]
        injected_x_slice_45 = dataset_with_center.frames[4].data[0].shape[0] // 2 + injected_position[0][0]
        injected_y_slice_45 = dataset_with_center.frames[4].data[0].shape[1] // 2 + injected_position[0][1]

        # Test find star on pol 0
        assert np.isclose(injected_x_slice_0, measured_x_slice_0, atol=0.1), \
            f"{mode}. Expected {injected_x_slice_0}, got {measured_x_slice_0}"
        assert np.isclose(injected_y_slice_0, measured_y_slice_0, atol=0.1), \
            f"{mode}. Expected {injected_y_slice_0}, got {measured_y_slice_0}"

        # Test that the slices are correctly aligned: find star on the second (aligned) slice
        # of the +offset satspot frame and verify it matches the first slice.
        tuningParamDict = satellite_spot_parameters_defaults[mode]

        star_xy, list_spots_xy = star_center.star_center_from_satellite_spots(
            img_ref=dataset_with_center.frames[3].data[1],      # POL0 science, second slice
            img_sat_spot=dataset_with_center.frames[1].data[1], # POL0 +offset satspot, second slice
            star_coordinate_guess=(dataset_with_center.frames[1].data[1].shape[1] // 2,
                                   dataset_with_center.frames[1].data[1].shape[0] // 2),
            thetaOffsetGuess=thetaOffsetGuess,
            satellite_spot_parameters=tuningParamDict,
        )
        assert np.isclose(star_xy[0], measured_x_slice_0, atol=0.1), \
            f"{mode}. Expected {measured_x_slice_0}, got {star_xy[0]}"
        assert np.isclose(star_xy[1], measured_y_slice_0, atol=0.1), \
            f"{mode}. Expected {measured_y_slice_0}, got {star_xy[1]}"

        # Test find star on pol 45
        assert np.isclose(injected_x_slice_45, measured_x_slice_45, atol=0.1), \
            f"{mode}. Expected {injected_x_slice_45}, got {measured_x_slice_45}"
        assert np.isclose(injected_y_slice_45, measured_y_slice_45, atol=0.1), \
            f"{mode}. Expected {injected_y_slice_45}, got {measured_y_slice_45}"

        # Test that slices are correctly aligned for POL45
        star_xy, list_spots_xy = star_center.star_center_from_satellite_spots(
            img_ref=dataset_with_center.frames[7].data[1],      # POL45 science, second slice
            img_sat_spot=dataset_with_center.frames[5].data[1], # POL45 +offset satspot, second slice
            star_coordinate_guess=(dataset_with_center.frames[5].data[1].shape[1] // 2,
                                   dataset_with_center.frames[5].data[1].shape[0] // 2),
            thetaOffsetGuess=thetaOffsetGuess,
            satellite_spot_parameters=tuningParamDict,
        )
        assert np.isclose(star_xy[0], measured_x_slice_45, atol=0.1), \
            f"{mode}. Expected {measured_x_slice_45}, got {star_xy[0]}"
        assert np.isclose(star_xy[1], measured_y_slice_45, atol=0.1), \
            f"{mode}. Expected {measured_y_slice_45}, got {star_xy[1]}"

    corgidrp.track_individual_errors = old_err_tracking

def test_find_star_dataset_split():
    '''
    We want to test that the dataset splitting is working as expected  and then that find_star is working on the split datasets using the default split parameters.
    '''

    delta_position = 1 #Between the two visits
    injected_position = [[(2, 1), (-2, - 1)],[(2, 1+delta_position), (-2, - 1)]]
    n_visits = len(injected_position)

    satellite_spot_angle_offset = 3
    guess_angle_offset = 0

    # Ascending SCTSRT timestamps for the three satspot acquisition groups
    sctsrt_no_offset = '2024-01-01T00:00:01'
    sctsrt_pos_offset = '2024-01-01T00:00:02'
    sctsrt_neg_offset = '2024-01-01T00:00:03'

    input_images = []

    #We'll have several visits each with a different injected_position
    for visit in range(n_visits):
        mode = 'NFOV'
        separation = satellite_spot_parameters_defaults[mode]['separation']['spotSepPix']

        # POL0 satspot group: no-offset, +offset, -offset
        image_WP1_sp_nooffset = mocks.create_mock_l2b_polarimetric_image_with_satellite_spots(
            dpamname='POL0', observing_mode=mode,
            left_image_value=1, right_image_value=2,
            image_shape=(1024, 1024), bg_sigma=1.0, bg_offset=10.0, gaussian_fwhm=5.0,
            separation=separation, star_center=injected_position[visit],
            angle_offset=satellite_spot_angle_offset, amplitude_multiplier=0)
        image_WP1_sp_nooffset.pri_hdr['VISITID'] = int(image_WP1_sp_nooffset.pri_hdr['VISITID']) + visit
        image_WP1_sp_nooffset.ext_hdr['SCTSRT'] = sctsrt_no_offset

        image_WP1_sp = mocks.create_mock_l2b_polarimetric_image_with_satellite_spots(
            dpamname='POL0', observing_mode=mode,
            left_image_value=1, right_image_value=2,
            image_shape=(1024, 1024), bg_sigma=1.0, bg_offset=10.0, gaussian_fwhm=5.0,
            separation=separation, star_center=injected_position[visit],
            angle_offset=satellite_spot_angle_offset, amplitude_multiplier=100)
        image_WP1_sp.pri_hdr['VISITID'] = int(image_WP1_sp.pri_hdr['VISITID']) + visit
        image_WP1_sp.ext_hdr['SCTSRT'] = sctsrt_pos_offset

        image_WP1_sp_neg = copy.deepcopy(image_WP1_sp)
        image_WP1_sp_neg.ext_hdr['SCTSRT'] = sctsrt_neg_offset

        image_WP1 = mocks.create_mock_l2b_polarimetric_image(
            dpamname='POL0', observing_mode=mode,
            left_image_value=1, right_image_value=2)
        image_WP1.pri_hdr['VISITID'] = int(image_WP1.pri_hdr['VISITID']) + visit

        # POL45 satspot group: no-offset, +offset, -offset
        image_WP2_sp_nooffset = mocks.create_mock_l2b_polarimetric_image_with_satellite_spots(
            dpamname='POL45', observing_mode=mode,
            left_image_value=1, right_image_value=2,
            image_shape=(1024, 1024), bg_sigma=1.0, bg_offset=10.0, gaussian_fwhm=5.0,
            separation=separation, star_center=injected_position[visit],
            angle_offset=satellite_spot_angle_offset, amplitude_multiplier=0)
        image_WP2_sp_nooffset.pri_hdr['VISITID'] = int(image_WP2_sp_nooffset.pri_hdr['VISITID']) + visit
        image_WP2_sp_nooffset.ext_hdr['SCTSRT'] = sctsrt_no_offset

        image_WP2_sp = mocks.create_mock_l2b_polarimetric_image_with_satellite_spots(
            dpamname='POL45', observing_mode=mode,
            left_image_value=1, right_image_value=2,
            image_shape=(1024, 1024), bg_sigma=1.0, bg_offset=10.0, gaussian_fwhm=5.0,
            separation=separation, star_center=injected_position[visit],
            angle_offset=satellite_spot_angle_offset, amplitude_multiplier=100)
        image_WP2_sp.pri_hdr['VISITID'] = int(image_WP2_sp.pri_hdr['VISITID']) + visit
        image_WP2_sp.ext_hdr['SCTSRT'] = sctsrt_pos_offset

        image_WP2_sp_neg = copy.deepcopy(image_WP2_sp)
        image_WP2_sp_neg.ext_hdr['SCTSRT'] = sctsrt_neg_offset

        image_WP2 = mocks.create_mock_l2b_polarimetric_image(
            dpamname='POL45', observing_mode=mode,
            left_image_value=1, right_image_value=2)
        image_WP2.pri_hdr['VISITID'] = int(image_WP2.pri_hdr['VISITID']) + visit

        input_images.extend([
            image_WP1_sp_nooffset, image_WP1_sp, image_WP1_sp_neg, image_WP1,
            image_WP2_sp_nooffset, image_WP2_sp, image_WP2_sp_neg, image_WP2,
        ])

    input_dataset = data.Dataset(input_images)
    input_dataset_autocrop = l2b_to_l3.split_image_by_polarization_state(input_dataset)

    dataset_with_center = find_star(
        input_dataset=input_dataset_autocrop,
        thetaOffsetGuess=guess_angle_offset,
        drop_satspots_frames=False,
        )

    #Check that the two visits have different star centers by delta_position in injected position,
    # and that the measured star centers reflect this. This tests that the dataset splitting is working as expected,
    # and that find_star is working on the split datasets using the default split parameters.
    measured_x_visit_0, measured_y_visit_0 = (dataset_with_center.frames[0].ext_hdr['STARLOCX'],
                                               dataset_with_center.frames[0].ext_hdr['STARLOCY'])
    measured_x_visit_1, measured_y_visit_1 = (dataset_with_center.frames[-1].ext_hdr['STARLOCX'],
                                               dataset_with_center.frames[-1].ext_hdr['STARLOCY'])

    assert np.isclose(measured_x_visit_0, measured_x_visit_1, atol=0.1), \
        f"Expected the same x position for both visits, got {measured_x_visit_0} and {measured_x_visit_1}"
    assert np.isclose(measured_y_visit_0, measured_y_visit_1 - delta_position, atol=0.1), \
        f"Expected y position for visit 1 to be {delta_position} pixels different from visit 0, got {measured_y_visit_0} and {measured_y_visit_1}"



def _nfov_sequence(n_satspot_frames=15, seed=0):
    """NFOV satellite spot sequence with the star at (102, 99), the same for a given seed."""
    np.random.seed(seed)
    return mocks.create_satellite_spot_observing_sequence(
        n_sci_frames=2,
        n_satspot_frames=n_satspot_frames,
        image_shape=image_shape,
        separation=satellite_spot_parameters_defaults['NFOV']['separation']['spotSepPix'],
        star_center=(102, 99),
        observing_mode='NFOV')


def _star_location(dataset, **kwargs):
    """Runs find_star and returns (STARLOCX, STARLOCY) and STARLERR of the first frame."""
    header = find_star(dataset, star_coordinate_guess=(100, 100), **kwargs).frames[0].ext_hdr
    return np.array([header['STARLOCX'], header['STARLOCY']]), header['STARLERR']


def test_find_star_with_static_bad_pixels():
    """
    A pixel that is NaN in every satellite spot frame, as correct_bad_pixels leaves a static
    bad pixel, must not stop find_star or move the star, with either spot fitting method.
    A pixel with DQ set must be ignored by the Gaussian fit whatever value it holds, as after
    replace_bad_pixels.
    """
    injected = np.array([102, 99])
    far_pixel = (10, 10)
    near_spot = (99, 102 + 16)
    for method in ['gaussian', 'aperture']:
        clean, _ = _star_location(_nfov_sequence(), spot_fit_method=method)
        for bad_pixel in [far_pixel, near_spot]:
            dataset = _nfov_sequence()
            for frame in dataset:
                frame.data[bad_pixel] = np.nan
            star_xy, _ = _star_location(dataset, spot_fit_method=method)
            assert np.allclose(star_xy, injected, atol=0.1), f"{method}, bad pixel {bad_pixel}: {star_xy}"
            if bad_pixel == far_pixel:
                assert np.allclose(star_xy, clean, atol=1e-9)

    dataset = _nfov_sequence()
    for frame in dataset:
        frame.data[near_spot] = 1e6
        frame.dq[near_spot] = 4
    star_xy, _ = _star_location(dataset)
    assert np.allclose(star_xy, injected, atol=0.1)


def test_find_star_rejects_unflagged_cosmic_ray():
    """
    A cosmic ray next to a spot in one frame, not flagged in DQ, is clipped from the mean
    of its group and leaves the star where it is. Without clipping it moves the star.
    """
    def with_cosmic_ray():
        dataset = _nfov_sequence()
        positive_offset_frame = [frame for frame in dataset if frame.ext_hdr['SATSPOTS'] == 1][6]
        positive_offset_frame.data[100:102, 118:120] += 2000.
        return dataset

    clean, star_err = _star_location(_nfov_sequence())
    clipped, _ = _star_location(with_cosmic_ray())
    unclipped_clean, _ = _star_location(_nfov_sequence(), spot_clip_sigma=np.inf)
    unclipped, _ = _star_location(with_cosmic_ray(), spot_clip_sigma=np.inf)

    assert star_err > 0
    assert np.all(np.abs(clipped - clean) < 1e-3)
    assert np.all(np.abs(unclipped - unclipped_clean) > 1e-2)


def test_find_star_invalid_spot_fit_method():
    """An unknown spot_fit_method raises a ValueError, and the aperture method writes no uncertainty."""
    with pytest.raises(ValueError):
        _star_location(_nfov_sequence(n_satspot_frames=6), spot_fit_method='centroid')
    _, star_err = _star_location(_nfov_sequence(n_satspot_frames=6), spot_fit_method='aperture')
    assert star_err == -999.


def test_star_center_from_gaussian_spot_fits_missing_pair():
    """
    A pair with a spot missing is left out with a warning and the star comes from the other
    pair; with no spot at all, a ValueError is raised instead of a position fitted to noise.
    """
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:101, 0:101]
    star = np.array([50.4, 49.7])
    separation = 14.0
    parameters = {"spotSepPix": separation, "roiRadiusPix": 4.5, "probeRotVecDeg": [0, 90]}
    variance = np.ones(xx.shape)
    noise = rng.normal(size=xx.shape)
    spots = [star + separation * np.array([1, 0]), star - separation * np.array([1, 0]),
             star + separation * np.array([0, 1])]
    image = noise + sum(30 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2) for x, y in spots)

    with pytest.warns(UserWarning, match="pair at 90 deg left out"):
        star_xy, _, spots_xy, _ = star_center.star_center_from_gaussian_spot_fits(image, variance, (50, 50), 0, parameters)
    assert len(spots_xy) == 2
    assert np.allclose(star_xy, star, atol=0.1)

    with pytest.warns(UserWarning), pytest.raises(ValueError, match="No satellite spot pair"):
        star_center.star_center_from_gaussian_spot_fits(noise, variance, (50, 50), 0, parameters)


def _spot_frames(images, exptime=10.0, em_gain=100.0, read_noise=120.0):
    """L3 Images in photoelectron/s with the header keywords the noise model uses."""
    frames = []
    for image in images:
        prihdr, exthdr, errhdr, dqhdr = mocks.create_default_L3_headers()
        exthdr['EXPTIME'], exthdr['EMGAIN_C'], exthdr['RN'] = exptime, em_gain, read_noise
        frames.append(data.Image(image.copy(), pri_hdr=prihdr, ext_hdr=exthdr, err_hdr=errhdr, dq_hdr=dqhdr))
    return frames


def test_combine_satellite_spot_frames():
    """
    The clipped mean leaves out a frame far from the group median and frames flagged in DQ,
    and its variance is the noise-model variance divided by the number of frames kept.
    """
    n_frames, exptime, em_gain, read_noise = 5, 10.0, 100.0, 120.0
    images = np.full((n_frames, 8, 8), 50.0)
    images[2, 3, 3] += 1e4
    images[0, 5, 5] = -1e4
    frames = _spot_frames(images, exptime, em_gain, read_noise)
    frames[0].dq[5, 5] = 4
    for frame in frames:
        frame.dq[1, 1] = 4

    mean, variance = star_center.combine_satellite_spot_frames(frames)

    frame_variance = star_center.frame_variance_model(50.0, exptime, em_gain, read_noise)
    assert np.isclose(frame_variance, ((2 - 1 / em_gain) * 500 + (read_noise / em_gain) ** 2) / exptime ** 2)
    assert np.isnan(mean[1, 1]) and np.isnan(variance[1, 1])
    assert np.allclose(mean[np.isfinite(mean)], 50.0)
    assert np.isclose(variance[3, 3], frame_variance / (n_frames - 1))
    assert np.isclose(variance[5, 5], frame_variance / (n_frames - 1))
    assert np.isclose(variance[0, 0], frame_variance / n_frames)


def test_combine_satellite_spot_frames_with_varying_brightness():
    """
    Brightness changes between frames that exceed the noise model many times are not clipped,
    while a cosmic ray in one frame still is.
    """
    brightness = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    images = 1e4 * brightness[:, None, None] * np.ones((5, 8, 8))
    images[2, 3, 3] += 1e5
    noise = np.sqrt(star_center.frame_variance_model(1e4, 10.0, 100.0, 120.0))
    assert 1e3 > 20 * noise

    mean, _ = star_center.combine_satellite_spot_frames(_spot_frames(images))

    cosmic_ray = np.zeros(mean.shape, dtype=bool)
    cosmic_ray[3, 3] = True
    assert np.allclose(mean[~cosmic_ray], 1e4)
    assert np.isclose(mean[3, 3], 1e4 * np.delete(brightness, 2).mean())


def test_fit_gaussian_to_satellite_spot_uncertainty():
    """
    The Gaussian fit recovers the spot position without bias, and its covariance matches the
    scatter of the positions over noise realisations.
    """
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:31, 0:31]
    true_xy = np.array([15.3, 14.6])
    model = 50 * np.exp(-((xx - true_xy[0]) ** 2 + (yy - true_xy[1]) ** 2) / (2 * 1.0 ** 2)) + 0.5
    variance = model + 1.0

    offsets, pulls = [], []
    for _ in range(300):
        image = model + rng.normal(size=model.shape) * np.sqrt(variance)
        xy, covariance = star_center.fit_gaussian_to_satellite_spot(image, variance, 14.0, 16.0, box_half_width=5)
        offsets.append(xy - true_xy)
        pulls.append((xy - true_xy) / np.sqrt(np.diag(covariance)))
    offsets, pulls = np.array(offsets), np.array(pulls)

    assert np.all(np.abs(offsets.mean(axis=0)) < 3 * offsets.std(axis=0) / np.sqrt(len(offsets)))
    assert np.all(np.abs(pulls.std(axis=0) - 1) < 0.15)


def test_star_center_from_gaussian_spot_fits_weights():
    """
    The star is the inverse-covariance-weighted mean of the pair midpoints, so a pair with a
    much larger variance hardly moves it even when its midpoint is off.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    star = np.array([50.4, 49.7])
    separation = 14.0
    spots = [star + separation * np.array([1, 0]), star - separation * np.array([1, 0]),
             star + separation * np.array([0, 1]) + 0.5, star - separation * np.array([0, 1]) + 0.5]
    image = sum(100 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2) for x, y in spots)
    variance = np.ones_like(image)
    variance[yy > star[1] + separation / 2] = 1e2
    variance[yy < star[1] - separation / 2] = 1e2

    parameters = {"spotSepPix": separation, "roiRadiusPix": 4.5, "probeRotVecDeg": [0, 90]}
    star_xy, star_covariance, spots_xy, spot_covariances = star_center.star_center_from_gaussian_spot_fits(
        image, variance, (50, 50), 0, parameters)

    # An unweighted mean of the midpoints would be 0.25 pixels off.
    assert np.allclose(spots_xy, spots, atol=1e-6)
    assert np.allclose(star_xy, star, atol=0.01)
    assert np.allclose(star_covariance, np.linalg.inv(sum(
        np.linalg.inv((spot_covariances[i] + spot_covariances[i + 1]) / 4) for i in (0, 2))))


def test_satspot_invalid_count():
    """
    Verify that find_star raises ValueError when the number of SATSPOTS=True frames
    in a group is not divisible by 3.
    """
    mode = 'NFOV'
    separation = satellite_spot_parameters_defaults[mode]['separation']['spotSepPix']

    # Create a valid 6-frame dataset, then drop one satspot frame to get 5 (not divisible by 3)
    valid_dataset = mocks.create_satellite_spot_observing_sequence(
        n_sci_frames=3,
        n_satspot_frames=6,
        image_shape=image_shape,
        separation=separation,
        observing_mode=mode)

    sci_frames = [f for f in valid_dataset.frames if not f.ext_hdr['SATSPOTS']]
    satspot_frames = [f for f in valid_dataset.frames if f.ext_hdr['SATSPOTS']]
    invalid_dataset = data.Dataset(sci_frames + satspot_frames[:-1])  # 5 satspot frames

    raised = False
    try:
        find_star(invalid_dataset)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when satspot frame count is not divisible by 3"


def test_find_star_skips_unocculted_star_fpm_frames():
    """
    Verify that unocculted-star frames with OPEN/ND FPAMNAME values skip satellite-spot
    analysis and are returned without populating STARLOC headers.
    """
    frames = []
    for i, fpamname in enumerate(['OPEN_12', 'ND225']):
        prihdr, exthdr, errhdr, dqhdr = mocks.create_default_L3_headers()
        prihdr['VISITID'] = '0000000000000000001'
        exthdr['DPAMNAME'] = 'POL0'
        exthdr['FPAMNAME'] = fpamname
        exthdr['FSMPRFL'] = 'NFOV'
        if 'SATSPOTS' in exthdr:
            del exthdr['SATSPOTS']
        frame = data.Image(
            np.ones((2, 20, 30)) * i,
            pri_hdr=prihdr,
            ext_hdr=exthdr,
            err_hdr=errhdr,
            dq_hdr=dqhdr,
        )
        frames.append(frame)

    dataset_with_center = find_star(data.Dataset(frames))

    assert len(dataset_with_center.frames) == 2
    for frame in dataset_with_center.frames:
        assert 'find_star skipped' in str(frame.ext_hdr['HISTORY'])


if __name__ == "__main__":
    # test_find_star_offset()
    # test_overwrite_parameters()
    # test_find_star_polarimetry()
    test_find_star_dataset_split()
