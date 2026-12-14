"""
Unit test suite for the calibrate_kgain module.

Frames for unit tests are simulated SCI-size frames made with Gaussian and Poisson 
noises included. The assumed flux map is a realistic pupil image made from 
TVAC frames.
"""

import os
import datetime
import tempfile
import pytest
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.ndimage import distance_transform_cdt

import test_check
from corgidrp import check
from corgidrp.data import Image, Dataset, KGain
from corgidrp.mocks import (make_fluxmap_image, nonlin_coefs)
from corgidrp.calibrate_kgain import (calibrate_kgain, CalKgainException, kgain_params_default,
    plateau_params_default, pupil_plateau_masks, dark_reference_mask, fit_ptc_gradient)


######################## function definitions ###############################

def count_contiguous_repeats(arr):
    """
    This function returns the count of the contiguous repeated exposure times.
    If input array is empty, returns empty array.

    Args:
        arr (np.array): 1d array of exposure times.

    Returns:
        counts (list): count of the contiguous repeated exposure times
    """

    if isinstance(arr, (np.ndarray, list)) and len(arr) == 0:
        return []
    counts = []
    current_count = 1
    for i in range(1, len(arr)):
        if arr[i] == arr[i - 1]:
            current_count += 1
        else:
            counts.append(current_count)
            current_count = 1
    counts.append(current_count)  # append the count of the last element
    return counts

def setup_module():
    """
    Sets up module
    """
    global n_cal, n_mean, kgain_in
    global dataset_kg
    ############### make stacks with simulated frames ##################
    np.random.seed(8585)

    # path to nonlin table made from running calibrate_nonlin.py on TVAC frames
    # table used only to choose parameters to make analytic nonlin functions
    here = os.path.abspath(os.path.dirname(__file__))
    nonlin_table_path = Path(here,'test_data','nonlin_table_TVAC.txt')
    nonlin_flag = False # True adds nonlinearity to simulated frames

    # Load the arrays needed for calibrate_nonlin function from the .npz file
    loaded = np.load(Path(here,'test_data','nonlin_arrays_ut.npz'))
    # Access the arrays needed for calibrate_nonlin function
    exp_time_stack_arr0 = loaded['array1']
    time_stack_arr0 = loaded['array2']
    len_list0 = loaded['array3']
    # Reducing the number of frames used in unit tests (each has 5 substacks).
    # Set to False to run the same test as in the IIT pipeline
    rn_in = 130 # read noise in e-
    if True:
        n_cal = 3
        exp_time_stack_arr0 = np.delete(exp_time_stack_arr0, np.s_[n_cal*5:])
        time_stack_arr0 = np.delete(time_stack_arr0, np.s_[n_cal*5:])
        # Update len_list0
        len_list0[0] = n_cal*5
        # Usual number of frames to deal with real rn values is ~200
        rn_in = 130/np.sqrt(200/n_cal) # read noise in e-

    # Load the flux map
    fluxmap_init =  np.load(Path(here,'test_data','FluxMap1024.npy'))
    fluxmap_init[fluxmap_init < 50] = 0 # cleanup flux map a bit
    fluxMap = 0.8*fluxmap_init # e/s/px, for G = 1

    # assumed detector parameters
    kgain_in = 8.7 # e-/DN
    bias = 2000 # e-
    actual_gain = 1.0

    # cubic function nonlinearity for emgain of 1
    if nonlin_flag:
        coeffs_1, DNs, _ = nonlin_coefs(nonlin_table_path,1.0,3)
    else:
        coeffs_1 = [0.0, 0.0, 0.0, 1.0]
        _, DNs, _ = nonlin_coefs(nonlin_table_path,1.0,3)

    frame_list = []
    # make some uniform frames with emgain = 1 (must be unity) P.S. IIT would use ~30
    n_mean = 3
    for j in range(n_mean):
        image_sim = make_fluxmap_image(fluxMap,bias,kgain_in,rn_in, 1, 7.0,coeffs_1,
            nonlin_flag=nonlin_flag)
        # Timestamp cannot be duplicated
        image_sim.ext_hdr['DATETIME'] = time_stack_arr0[j]
        image_sim.ext_hdr['SCTSRT'] = time_stack_arr0[j]
        # Temporary keyword value. Mean frame is TBD
        image_sim.pri_hdr['OBSNAME'] = 'MNFRAME'
        if j == 1:
            #to test the correct handling of cosmic ray flags
            image_sim.dq[500, 1200:1400] = 128
        frame_list.append(image_sim)

    index = 0
    iG = 0 # doing only the em gain = 1 case
    g = actual_gain # Note: Same value for all frames used to calibrate K-gain
    exp_time_loop = exp_time_stack_arr0[index:index+len_list0[iG]]
    index = index + len_list0[iG]
    if nonlin_flag:
        coeffs, _, vals = nonlin_coefs(nonlin_table_path,g,3)
    else:
        coeffs = [0.0, 0.0, 0.0, 1.0]
        vals = np.ones(len(DNs))

    exp_repeat_counts = count_contiguous_repeats(exp_time_loop)
    for j in range(len(exp_repeat_counts)):
        for t in range(exp_repeat_counts[j]):
            # Simulate full frame
            exp_time = exp_time_loop[t+j*exp_repeat_counts[j]]
            image_sim = make_fluxmap_image(fluxMap,bias,kgain_in,rn_in,g,
                                exp_time,coeffs,nonlin_flag=nonlin_flag,
                                divide_em=True)
            image_sim.ext_hdr['DATETIME'] = time_stack_arr0[t+j*exp_repeat_counts[j]]
            image_sim.ext_hdr['SCTSRT'] = time_stack_arr0[t+j*exp_repeat_counts[j]]
            # OBSNAME has no KGAIN value, but NONLIN
            image_sim.pri_hdr['OBSNAME'] = 'NONLIN'
            #to test the correct handling of cosmic ray flags
            if t == 1:
                image_sim.dq[500, 200:300] = 128
            frame_list.append(image_sim)
    dataset_kg = Dataset(frame_list)


def teardown_module():
    """
    Run at end of tests. Deletes variables
    """
    global n_cal, n_mean, kgain_in
    global dataset_kg

    del n_cal, n_mean, kgain_in
    del dataset_kg

# set input parameters for calibrate_kgain function
min_val = 800
max_val = 3000
binwidth = 68

def test_expected_results_sub():
    """Outputs are as expected, for imported frames."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning) # dof <= 0, and invalid value in scalar div
        warnings.filterwarnings("ignore", category=UserWarning) #catch expected Number of sub-stacks in cal_list warning from calibrate_kgain, because in this test n_cal = 3
        kgain = calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, max_val, binwidth)
        
    signal_bins_N = kgain_params_default['signal_bins_N']
    # kgain - should be close to the assumed value
    assert np.isclose(round(kgain.value,1), kgain_in, atol=0.5)
    assert np.all(np.equal(kgain.ptc.shape, (signal_bins_N,2)))

    # test bad input for kgain_params
    kgain_params_bad = kgain_params_default.copy()
    kgain_params_bad['colroi2'] = 'foo'
    with pytest.raises(TypeError):
        calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, max_val, binwidth,
                        kgain_params=kgain_params_bad)

def test_psi():
    """These three below must be positive scalar integers."""
    check_list = test_check.psilist
    # min_val
    for perr in check_list:
        with pytest.raises(TypeError):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning) #catch expected Number of sub-stacks in cal_list warning from calibrate_kgain, because in this test n_cal = 3
                calibrate_kgain(dataset_kg, n_cal, n_mean, perr, max_val, binwidth)
    # max_val
    for perr in check_list:
        with pytest.raises(TypeError):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning) #catch expected Number of sub-stacks in cal_list warning from calibrate_kgain, because in this test n_cal = 3
                calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, perr, binwidth)

    # binwidth
    for perr in check_list:
        with pytest.raises(TypeError):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning) #catch expected Number of sub-stacks in cal_list warning from calibrate_kgain, because in this test n_cal = 3
                calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, max_val, perr)
      
def test_binwidth():
    """binwidth must be >= 10."""
    with pytest.raises(CalKgainException):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning) #catch expected Number of sub-stacks in cal_list warning from calibrate_kgain
            calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, max_val, 9)

def make_plateau_dataset(exp_times, kgain, rn, n_frames=5, n_mean_frames=3):
    """
    Makes a dataset of simulated pupil frames to calibrate the k gain with the
    plateau method: n_mean_frames frames to build the mean frame, followed by
    n_frames frames for each exposure time. There is no nonlinearity.

    Args:
        exp_times (list): exposure times in seconds of the exposure sets
        kgain (float): k gain in e-/DN
        rn (float): read noise in e-
        n_frames (int): number of frames in each exposure set
        n_mean_frames (int): number of frames used to build the mean frame

    Returns:
        corgidrp.data.Dataset: dataset with the simulated frames
    """
    here = os.path.abspath(os.path.dirname(__file__))
    fluxmap_init = np.load(Path(here,'test_data','FluxMap1024.npy'))
    fluxmap_init[fluxmap_init < 50] = 0 # cleanup flux map a bit
    fluxMap = 0.8*fluxmap_init # e/s/px, for G = 1
    bias = 2000 # e-
    coeffs = [0.0, 0.0, 0.0, 1.0]
    # frames to build the mean frame, and then the exposure sets
    frame_exp_times = [5.0]*n_mean_frames
    for exp_time in exp_times:
        frame_exp_times += [exp_time]*n_frames
    start_time = datetime.datetime(2024, 3, 8, 4, 44, 11)
    frame_list = []
    for j, exp_time in enumerate(frame_exp_times):
        image_sim = make_fluxmap_image(fluxMap, bias, kgain, rn, 1, exp_time,
            coeffs, nonlin_flag=False, divide_em=True)
        # Timestamp cannot be duplicated
        timestamp = (start_time + datetime.timedelta(seconds=30*j)).isoformat(
            timespec='milliseconds')
        image_sim.ext_hdr['DATETIME'] = timestamp
        image_sim.ext_hdr['SCTSRT'] = timestamp
        if j < n_mean_frames:
            image_sim.pri_hdr['OBSNAME'] = 'MNFRAME'
        else:
            image_sim.pri_hdr['OBSNAME'] = 'KGAIN'
        if j == 1 or j == n_mean_frames + 1:
            #to test the correct handling of cosmic ray flags
            image_sim.dq[500, 1200:1400] = 128
        frame_list.append(image_sim)
    return Dataset(frame_list)

def test_plateau_method():
    """K gain, read noise and PTC gradient with the plateau method."""
    np.random.seed(2121)
    # realistic read noise: the plateau method measures it from dark
    # image-area pixels
    rn_plateau = 130 # e-
    # plateau signals between about 860 and 5750 DN, within the default
    # signal range of the fit
    exp_times = [1.5, 2.5, 4.0, 6.0, 8.0, 10.0]
    n_mean_plateau = 3
    dataset_plateau = make_plateau_dataset(exp_times, kgain_in, rn_plateau,
        n_mean_frames=n_mean_plateau)
    # dataset_copy=False to limit the memory used by the test
    kgain = calibrate_kgain(dataset_plateau, n_cal=len(exp_times),
        n_mean=n_mean_plateau, method='plateau', dataset_copy=False)

    # k gain and read noise - should be close to the assumed values
    assert np.isclose(kgain.value, kgain_in, rtol=0.02)
    assert kgain.error < 0.02*kgain_in
    assert np.isclose(kgain.ext_hdr['RN'], rn_plateau, rtol=0.03)
    # gradient of the shot noise in the PTC - should be 0.50
    assert kgain.ext_hdr['PTCMETH'] == 'plateau'
    assert np.isclose(kgain.ext_hdr['PTCGRAD'], 0.5, atol=0.02)
    assert 0 < kgain.ext_hdr['PTCGRERR'] < 0.02
    assert kgain.ext_hdr['PTCNSETS'] == len(exp_times)
    # PTC: one row per exposure set, ordered by signal. The total noise is
    # the quadrature sum of the shot noise and the read noise
    assert np.all(np.equal(kgain.ptc.shape, (len(exp_times), 2)))
    assert np.all(np.diff(kgain.ptc[:,0]) > 0)
    expected_noise = np.sqrt(kgain.ptc[:,0]/kgain_in + (rn_plateau/kgain_in)**2)
    assert np.allclose(kgain.ptc[:,1], expected_noise, rtol=0.02)

    # the calibration product can be saved and read back
    with tempfile.TemporaryDirectory() as tmpdir:
        kgain.save(filedir=tmpdir, filename='plateau_krn_cal.fits')
        kgain_read = KGain(os.path.join(tmpdir, 'plateau_krn_cal.fits'))
        assert np.isclose(kgain_read.value, kgain.value)
        assert np.all(np.equal(kgain_read.ptc.shape, (len(exp_times), 2)))
        assert kgain_read.ext_hdr['PTCMETH'] == 'plateau'
        assert np.isclose(kgain_read.ext_hdr['PTCGRAD'], kgain.ext_hdr['PTCGRAD'])

    # the default method does not write the keywords of the plateau method
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        kgain_binned = calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, max_val, binwidth)
    assert 'PTCMETH' not in kgain_binned.ext_hdr
    assert 'PTCGRAD' not in kgain_binned.ext_hdr

    # fewer than four exposure sets within the signal range of the fit
    plateau_params_narrow = plateau_params_default.copy()
    plateau_params_narrow['max_signal'] = 1500
    with pytest.raises(CalKgainException):
        calibrate_kgain(dataset_plateau, n_cal=len(exp_times),
            n_mean=n_mean_plateau, method='plateau',
            plateau_params=plateau_params_narrow, dataset_copy=False)

    # an exposure set with many flagged plateau pixels is not fitted (e.g.,
    # when part of the pupil reaches the saturation threshold of the cosmic
    # ray detection)
    for frame in dataset_plateau.frames[-5:]:
        frame.dq[300:600, 1500:1900] = 128
    kgain_flagged = calibrate_kgain(dataset_plateau, n_cal=len(exp_times),
        n_mean=n_mean_plateau, method='plateau', dataset_copy=False)
    assert kgain_flagged.ext_hdr['PTCNSETS'] == len(exp_times) - 1
    assert np.isclose(kgain_flagged.value, kgain_in, rtol=0.02)
    assert np.all(np.equal(kgain_flagged.ptc.shape, (len(exp_times), 2)))

def test_plateau_inputs():
    """Bad inputs for the method and the parameters of the plateau method."""
    # method
    with pytest.raises(CalKgainException):
        calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, max_val, binwidth,
            method='foo')
    # missing parameter
    plateau_params_bad = plateau_params_default.copy()
    del plateau_params_bad['edge_margin']
    with pytest.raises(ValueError):
        calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, max_val, binwidth,
            method='plateau', plateau_params=plateau_params_bad)
    # parameter that is not a number
    plateau_params_bad = plateau_params_default.copy()
    plateau_params_bad['max_signal'] = 'foo'
    with pytest.raises(TypeError):
        calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, max_val, binwidth,
            method='plateau', plateau_params=plateau_params_bad)
    # inverted signal range
    plateau_params_bad = plateau_params_default.copy()
    plateau_params_bad['min_signal'] = 9000
    plateau_params_bad['max_signal'] = 300
    with pytest.raises(ValueError):
        calibrate_kgain(dataset_kg, n_cal, n_mean, min_val, max_val, binwidth,
            method='plateau', plateau_params=plateau_params_bad)

def test_plateau_functions():
    """Pixel selection and PTC fit of the plateau method, on exact inputs."""
    # uniform disk of radius 100 pixels crossed by a dark strut
    yy, xx = np.indices((400, 400))
    radius = np.hypot(yy - 200, xx - 200)
    image = np.where(radius < 100, 1000., 0.)
    image[:, 198:203] = 0
    image[10, 10] = np.nan
    image[20, 20] = 5000 # isolated bright pixel outside the pupil
    pupil, plateau = pupil_plateau_masks(image, edge_margin=4)
    assert pupil.sum() == np.sum(image == 1000)
    # plateau pixels: more than 4 pixels, counted along rows and columns,
    # away from the pupil edge and from the strut
    assert plateau.sum() > 0
    assert np.all(pupil[plateau])
    dist_to_edge = distance_transform_cdt(pupil, metric='taxicab')
    assert dist_to_edge[plateau].min() > 4
    assert radius[200, plateau[200]].max() == 95
    assert not plateau[:, 194:207].any()
    # dark reference pixels: more than 8 pixels, counted along rows and
    # columns, away from the pupil, and within 20 pixels of its bounding box
    # (rows and columns 101 to 299)
    dark = dark_reference_mask(pupil, dark_margin=8, box_margin=20)
    assert dark.sum() > 0
    assert np.all(image[dark] == 0)
    dist_to_pupil = distance_transform_cdt(~pupil, metric='taxicab')
    assert dist_to_pupil[dark].min() > 8
    assert radius[200, dark[200]].min() == 108
    assert not dark[:81].any() and not dark[320:].any()
    assert not dark[:, :81].any() and not dark[:, 320:].any()
    # no pupil in the image
    with pytest.raises(CalKgainException):
        pupil_plateau_masks(np.zeros((400, 400)))

    # exact shot noise: gradient 0.50 and the k gain used to make it. The
    # points outside the signal range and the undefined ones are not fitted
    kgain_true = 8.7
    signal = np.array([100., 400., 800., 1600., 3200., 6400., 12800., 5000.])
    shot_noise = np.sqrt(signal/kgain_true)
    shot_noise[0] *= 3
    shot_noise[-2] *= 3
    shot_noise[-1] = np.nan
    fit = fit_ptc_gradient(signal, shot_noise, 300, 9000)
    assert fit['num_points'] == 5
    assert np.isclose(fit['gradient'], 0.5)
    assert np.isclose(fit['kgain'], kgain_true)
    assert fit['gradient_err'] < 1e-6
    assert fit['kgain_err'] < 1e-6
    # fewer than four points within the signal range
    with pytest.raises(CalKgainException):
        fit_ptc_gradient(signal, shot_noise, 300, 1000)
 
if __name__ == '__main__':
    setup_module()
    print('Running test_expected_results_sub')
    test_expected_results_sub()
    print('Running test_psi')
    test_psi()
    print('Running test_binwidth')
    test_binwidth()
    print('Running test_plateau_method')
    test_plateau_method()
    print('Running test_plateau_inputs')
    test_plateau_inputs()
    print('Running test_plateau_functions')
    test_plateau_functions()
