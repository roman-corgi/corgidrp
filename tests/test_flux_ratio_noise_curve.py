from corgidrp.mocks import create_psfsub_dataset,create_ct_cal, create_default_L4_headers
from corgidrp.klip_fm import measure_noise
from corgidrp.l3_to_l4 import do_psf_subtraction
from corgidrp.l4_to_tda import compute_flux_ratio_noise
import corgidrp.data as data
import corgidrp.mocks as mocks

from astropy.io import fits
from unittest.mock import Mock

import pytest
import warnings
import numpy as np

import os
import logging
import shutil

from corgidrp.check import (check_filename_convention, 
                           verify_header_keywords, 
                           )

## Helper functions/quantities

# iwa_lod = 3.
# owa_lod = 9.7
iwa_mas = 140 #default in klip_fm.meas_klip_thrupt()
owa_mas = 450 #default in klip_fm.meas_klip_thrupt()
d = 2.36 #m
lam = 573.8e-9 #m
pixscale_arcsec = 0.0218
fwhm_mas = 1.22 * lam / d * 206265 * 1000
fwhm_pix = fwhm_mas * 0.001 / pixscale_arcsec
sig_pix = fwhm_pix / (2 * np.sqrt(2. * np.log(2.)))
# iwa_pix = iwa_lod * lam / d * 206265 / pixscale_arcsec
# owa_pix = owa_lod * lam / d * 206265 / pixscale_arcsec
iwa_pix = iwa_mas/1000/pixscale_arcsec
owa_pix = owa_mas/1000/pixscale_arcsec

# Mock CT calibration

annuli = 1
subsections = 1
movement = 1
calibrate_flux = False

st_amp = 100.
noise_amp = 1e-3
pl_contrast = 0.0
rolls = [0,15.,0,0]
numbasis = [1]

max_thrupt_tolerance = 1 + (noise_amp * (2*fwhm_pix)**2)


def test_expected_flux_ratio_noise():

    # RDI
    mode = 'RDI'
    nsci, nref = (1,1)
 
    st_amp = 100.
    noise_amp = 1e-3
    pl_contrast = 0. # No planet
    rolls = [0,15.,0,0]
    numbasis = [1,2]
    data_shape=(101,101)
    mock_sci_rdi,mock_ref_rdi = create_psfsub_dataset(nsci,nref,rolls,
                                            fwhm_pix=fwhm_pix,
                                            st_amp=st_amp,
                                            noise_amp=noise_amp,
                                            pl_contrast=pl_contrast,
                                            data_shape=data_shape)

    nx,ny = (21,21)
    cenx, ceny = (25.,30.)
    ctcal = create_ct_cal(fwhm_mas, cfam_name='1F',
                  cenx=cenx,ceny=ceny,
                  nx=nx,ny=ny)
    
    klip_kwargs={'numbasis' : numbasis}
    psfsub_dataset_rdi = do_psf_subtraction(mock_sci_rdi,ctcal,
                                reference_star_dataset=mock_ref_rdi,
                                fileprefix='test_KL_THRU',
                                measure_klip_thrupt=True,
                                measure_1d_core_thrupt=True,
                                **klip_kwargs)
    
    # make unocculted star 
    x = np.arange(psfsub_dataset_rdi[0].data.shape[-1])
    y = np.arange(psfsub_dataset_rdi[0].data.shape[-2])
    X,Y = np.meshgrid(x,y)
    XY = np.vstack([X.ravel(),Y.ravel()])
    def gauss_spot(xy, A, x0, y0, sx, sy):
        (x, y) = xy
        return A*np.e**(-((x-x0)**2/(2*sx**2) + (y-y0)**2/(2*sy**2)))
    star_amp = 100
    x0 = 15
    y0 = 17
    sig_x = 4
    sig_y = 4
    FWHM_star = 2*np.sqrt(2*np.log(2))*sig_x
    star_PSF = np.reshape(gauss_spot(XY,star_amp,x0,y0,sig_x,sig_y), X.shape)
    # add some noise to the star
    np.random.seed(987)
    star_PSF += np.random.poisson(lam=star_PSF.mean(), size=star_PSF.shape)
    prihdr, exthdr, errhdr, dqhdr = create_default_L4_headers()
    star_image = data.Image(star_PSF, prihdr, exthdr)
    star_dataset = data.Dataset([star_image for i in range(len(psfsub_dataset_rdi))])
    # fake an ND calibration:
    nd_x, nd_y = np.meshgrid(np.linspace(0, data_shape[1], 5), np.linspace(0, data_shape[0], 5))
    nd_x = nd_x.ravel()
    nd_y = nd_y.ravel()
    nd_od_val = 2  # OD=2 → T=10**(-2)=1% transmission, physically realistic ND filter
    nd_od = np.ones(nd_y.shape) * nd_od_val
    # expected flux of star: Gaussian integral corrected for ND filter (true_flux = measured * 10**OD)
    Fs_expected = np.pi*star_amp*FWHM_star**2/(4*np.log(2)) * 10**nd_od_val
    pri_hdr, ext_hdr, errhdr, dqhdr, biashdr = mocks.create_default_L2b_headers()
    nd_cal = data.NDFilterSweetSpotDataset(np.array([nd_od, nd_x, nd_y]).T, pri_hdr=pri_hdr,
                                      ext_hdr=ext_hdr)

    # now see what the step function gives, with and without a supplied star location guess:
    frn_dataset_nostarloc = compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, halfwidth=3)
    frn_dataset_starloc = compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, unocculted_star_loc=np.array([[17],[15]]), halfwidth=3)
    frn_image_nostarloc = compute_flux_ratio_noise(psfsub_dataset_rdi[0], nd_cal, star_dataset, halfwidth=3)
    frn_image_starloc = compute_flux_ratio_noise(psfsub_dataset_rdi[0], nd_cal, star_dataset, unocculted_star_loc=np.array([[17], [15]]), halfwidth=3)

    assert isinstance(frn_image_nostarloc, data.Image)
    assert isinstance(frn_image_starloc, data.Image)
    assert 'FRN_CRV' in frn_image_nostarloc.hdu_list
    assert 'FRN_CRV' in frn_image_starloc.hdu_list
    assert np.array_equal(frn_image_nostarloc.hdu_list['FRN_CRV'].data, frn_dataset_nostarloc[0].hdu_list['FRN_CRV'].data)
    assert np.array_equal(frn_image_starloc.hdu_list['FRN_CRV'].data, frn_dataset_starloc[0].hdu_list['FRN_CRV'].data)

    for frn_dataset in [frn_dataset_nostarloc, frn_dataset_starloc]:
        for frame in frn_dataset:
            flux_ratio_noise = frame.hdu_list['FRN_CRV'].data
            frn_seps = flux_ratio_noise[0]
            klip = frame.hdu_list['KL_THRU'].data
            separations = klip[0,:,0]
            klip_tp = klip[1:,:,0]
            klip_fwhms = frame.hdu_list['KL_THRU'].data[1:,:,1]
            core_tp = frame.hdu_list['CT_THRU'].data[1]
            annular_noise = measure_noise(frame, separations, hw=3)
            noise_amp = annular_noise.T
            # expected planet flux: Guassian integral
            Fp_expected = np.pi*noise_amp*klip_fwhms**2/(4*np.log(2))
            # expected flux ratio noise, adjusting for KLIP and core throughputs
            frn_expected = (Fp_expected/Fs_expected)/(core_tp*klip_tp)
            flux_ratio_noise = frame.hdu_list['FRN_CRV'].data
            frn_seps = flux_ratio_noise[0]
            assert np.array_equal(frn_seps, separations)
            assert np.allclose(flux_ratio_noise[2:], frn_expected, rtol=0.05)
            assert 'FRN_CRV' in frn_dataset[0].ext_hdr["HISTORY"][-1]
            assert frn_dataset[0].hdu_list['FRN_CRV'].header['BUNIT'] == 'Fp/Fs'

    # last 2 separations below close to what they are in the KLIP extension, and increased the length from 2 separations in KLIP extension to 3 here to make sure that can be interpolated and handled
    requested_separations = np.array([26.5, 6.4, 14.8])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning) # catch Not all requested_separations from l4_to_tda
        frn_dataset_rseps = compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, requested_separations=requested_separations, halfwidth=3)
    for frame in frn_dataset_rseps:
        flux_ratio_noise = frame.hdu_list['FRN_CRV'].data
        frn_seps = flux_ratio_noise[0]
        klip = frame.hdu_list['KL_THRU'].data
        klip_tp = klip[1:,:,0]
        klip_fwhms = frame.hdu_list['KL_THRU'].data[1:,:,1]
        core_tp = frame.hdu_list['CT_THRU'].data[1]
        annular_noise = measure_noise(frame, requested_separations, hw=3)
        # the last 2 separation values should be close to what is expected from KLIP non-interpolated values
        noise_amp = annular_noise.T[:,1:]
        # expected planet flux: Guassian integral
        Fp_expected = np.pi*noise_amp*klip_fwhms**2/(4*np.log(2))
        # expected flux ratio noise, adjusting for KLIP and core throughputs
        frn_expected = (Fp_expected/Fs_expected)/(core_tp*klip_tp)
        flux_ratio_noise = frame.hdu_list['FRN_CRV'].data
        frn_seps = flux_ratio_noise[0]
        assert np.array_equal(frn_seps, requested_separations)
        # the last 2 separation values should be close to what is expected from KLIP non-interpolated values
        assert np.allclose(flux_ratio_noise[2:,1:], frn_expected, rtol=0.05)

    # halfwidth from the KLIP extension data's 2 separations used below
    frn_dataset_hw = compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, halfwidth=None)
    frn_dataset_true_hw = compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, halfwidth=8.41973985/2)
    frn_hw = frn_dataset_hw.frames[0].hdu_list['FRN_CRV'].data
    frn_true_hw = frn_dataset_true_hw.frames[0].hdu_list['FRN_CRV'].data
    assert np.array_equal(frn_hw, frn_true_hw)
    
    #test inputs
    # number of frames in input_dataset and unocculted_star_dataset should be equal
    bad_star_dataset = data.Dataset([star_image for i in range(len(psfsub_dataset_rdi)+2)])
    with pytest.raises(ValueError):
        compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, bad_star_dataset)
    # requested_separations includes at least 1 value outside the range covered by the KLIP extension header, so extrapolation is used
    with pytest.warns(UserWarning):
        compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, requested_separations=np.array([4, 13, 17]))
    # bad halfwidth input value
    with pytest.raises(ValueError):
        compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, halfwidth=0)
    # Halfwidth is wider than half the minimum spacing between separation values
    with pytest.warns(UserWarning):
        compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, halfwidth=100)
    # star location guess outside array bounds
    with pytest.raises(IndexError):
        compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, unocculted_star_loc=np.array([[50],[101]]))
    

def test_expected_flux_ratio_noise_pol():
    '''
    Test compute_flux_ratio_noise for POL mode

    Including the VAP testing infrastructure. 
    '''

    #######################################
    ########## Set up VAP Logger ##########
    #######################################

    current_file_path = os.path.dirname(os.path.abspath(__file__))

    output_dir = os.path.join(current_file_path, 'test_data','l4_to_tda_compute_quphi')
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    # set up logging
    global logger

    log_file = os.path.join(output_dir, 'l4_to_tda_pol_flux_ratio_noise.log')
    
    # Create a new logger specifically for this test, otherwise things have issues
    logger = logging.getLogger('l4_to_tda_pol_flux_ratio_noise')
    logger.setLevel(logging.INFO)

    # Create file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


    ##########################################################################
    ### Generate all the input data (copy and pasted from the on-pol case) ###
    ################################
    logger.info('='*80)
    logger.info('Polarimetry L4->TDA VAP Test 1: Flux Ratio Noise vs Separation')
    logger.info('='*80)
    
    logger.info('='*80)
    logger.info('Pre-test: set up input files and save to disk')
    logger.info('='*80)
        

    # RDI
    mode = 'RDI'
    nsci, nref = (1,1)
 
    st_amp = 100.
    noise_amp = 1e-3
    pl_contrast = 0. # No planet
    rolls = [0,15.,0,0]
    numbasis = [2] #Can only select 1 for pol mode
    data_shape=(101,101)
    mock_sci_rdi,mock_ref_rdi = create_psfsub_dataset(nsci,nref,rolls,
                                            fwhm_pix=fwhm_pix,
                                            st_amp=st_amp,
                                            noise_amp=noise_amp,
                                            pl_contrast=pl_contrast,
                                            data_shape=data_shape)

    nx,ny = (21,21)
    cenx, ceny = (25.,30.)
    ctcal = create_ct_cal(fwhm_mas, cfam_name='1F',
                  cenx=cenx,ceny=ceny,
                  nx=nx,ny=ny)
    
    klip_kwargs={'numbasis' : numbasis}
    psfsub_dataset_rdi = do_psf_subtraction(mock_sci_rdi,ctcal,
                                reference_star_dataset=mock_ref_rdi,
                                fileprefix='test_KL_THRU',
                                measure_klip_thrupt=True,
                                measure_1d_core_thrupt=True,
                                **klip_kwargs)
    
    # make unocculted star 
    x = np.arange(psfsub_dataset_rdi[0].data.shape[-1])
    y = np.arange(psfsub_dataset_rdi[0].data.shape[-2])
    X,Y = np.meshgrid(x,y)
    XY = np.vstack([X.ravel(),Y.ravel()])
    def gauss_spot(xy, A, x0, y0, sx, sy):
        (x, y) = xy
        return A*np.e**(-((x-x0)**2/(2*sx**2) + (y-y0)**2/(2*sy**2)))
    star_amp = 100
    x0 = 15
    y0 = 17
    # Use fwhm_pix to calculate sigma for consistency with the PSF subtraction dataset
    # FWHM = 2*sqrt(2*ln(2)) * sigma, so sigma = FWHM / (2*sqrt(2*ln(2)))
    sig_x = fwhm_pix / (2 * np.sqrt(2 * np.log(2)))
    sig_y = sig_x
    FWHM_star = 2*np.sqrt(2*np.log(2))*sig_x
    star_PSF = np.reshape(gauss_spot(XY,star_amp,x0,y0,sig_x,sig_y), X.shape)
    # add some noise to the star
    np.random.seed(987)
    star_PSF += np.random.poisson(lam=star_PSF.mean(), size=star_PSF.shape)
    prihdr, exthdr, errhdr, dqhdr = create_default_L4_headers()
    star_image = data.Image(star_PSF, prihdr, exthdr)
    star_dataset = data.Dataset([star_image for i in range(len(psfsub_dataset_rdi))])
    # fake an ND calibration:
    nd_x, nd_y = np.meshgrid(np.linspace(0, data_shape[1], 5), np.linspace(0, data_shape[0], 5))
    nd_x = nd_x.ravel()
    nd_y = nd_y.ravel()
    nd_od_val = 2  # OD=2 → T=10**(-2)=1% transmission, physically realistic ND filter
    nd_od = np.ones(nd_y.shape) * nd_od_val
    # expected flux of star: Gaussian integral corrected for ND filter (true_flux = measured * 10**OD)
    Fs_expected = np.pi*star_amp*FWHM_star**2/(4*np.log(2)) * 10**nd_od_val
    pri_hdr, ext_hdr, errhdr, dqhdr, biashdr = mocks.create_default_L2b_headers()
    nd_cal = data.NDFilterSweetSpotDataset(np.array([nd_od, nd_x, nd_y]).T, pri_hdr=pri_hdr,
                                      ext_hdr=ext_hdr)
    

    ####################################
    ## Create a mock L4 pol dataset ####
    ####################################

    l4_image = mocks.create_mock_stokes_image_l4(image_size = psfsub_dataset_rdi[0].data.shape[0])

    l4_image.data = psfsub_dataset_rdi[0].data
    l4_image.err = psfsub_dataset_rdi[0].err
    l4_image.dq = psfsub_dataset_rdi[0].dq
    l4_image.hdu_list['KL_THRU'] = psfsub_dataset_rdi[0].hdu_list['KL_THRU']
    l4_image.hdu_list['CT_THRU'] = psfsub_dataset_rdi[0].hdu_list['CT_THRU']

    mocks.rename_files_to_cgi_format(list_of_fits=[l4_image], output_dir=output_dir, level_suffix="l4")

    # ================================================================================
    # (2) Validate Input Images
    # ================================================================================
    
    logger.info('='*80)
    logger.info('Test Case 1: Input L4 Stokes Image Data Format and Content')
    logger.info('='*80)

    #Check input image complies with cgi format
    logger.info('='*80)
    logger.info('Test 4.1: Input L4 Image Data format')
    logger.info('='*80)
    frame_info = "Input L4 Polarimetry Image"
    check_filename_convention(getattr(l4_image , 'filename', None), 'cgi_*_l4_.fits', frame_info,logger,data_level='l4_')
    verify_header_keywords(l4_image .ext_hdr, {'BUNIT': 'photoelectron/s'},  frame_info,logger)
    verify_header_keywords(l4_image .ext_hdr, {'DATALVL': 'L4'},  frame_info,logger)
    logger.info("")


    ### Extract Stokes I frames from the L4 POL dataset to fake it as an L4 data product ###
    stokes_I = data.get_stokes_intensity_image(l4_image)
    stokes_I.data = stokes_I.data[None,:]
    stokes_I.err = stokes_I.err[None,:]
    stokes_I.dq = stokes_I.dq[None,:]
    
    # Set STARLOCX and STARLOCY to match the star position in the image (needed for the flux ratio noise curve)
    # Star is at x0, y0 in the test setup
    stokes_I.ext_hdr['STARLOCX'] = x0
    stokes_I.ext_hdr['STARLOCY'] = y0

    ############################################
    ### Now run the flux ratio noise curve ###
    ############################################
    stokes_I_dataset = data.Dataset([stokes_I])
    frn_dataset_pol = compute_flux_ratio_noise(stokes_I_dataset, nd_cal, star_dataset, unocculted_star_loc=np.array([[17],[15]]), halfwidth=3)

    # ================================================================================
    # (4) Validate Output Calibration Product
    # ================================================================================
    logger.info('='*80)
    logger.info('Test Case 2: Flux Ratio Noise Data Format and Content')
    logger.info('='*80)

    #  Check/log that FRN_CRV has correct shape [2+M, N] where:
    # - Row 0: separations in pixels
    # - Row 1: separations in mas
    # - Rows 2+: FRN values for M KL mode truncations
    logger.info('='*80)
    logger.info('Test 2.1: FRN_CRV Data Format')
    logger.info('='*80)
    frame_info = "Flux Ratio Noise Curve Extension"
    for frame in frn_dataset_pol:
        # Check that FRN_CRV extension exists
        if 'FRN_CRV' not in frame.hdu_list:
            logger.error(f"{frame_info}: FRN_CRV extension header not found. FAIL")
            assert False, f"{frame_info}: FRN_CRV extension header not found."
        else:
            logger.info(f"{frame_info}: FRN_CRV extension header exists. PASS")
        
        frn_crv_data = frame.hdu_list['FRN_CRV'].data
        n_separations = frn_crv_data.shape[1]
        n_klip_modes = 1 #Always 1 for pol mode. 
        expected_shape = (2 + n_klip_modes, n_separations)
        #VAP Version
        if frn_crv_data.shape != expected_shape:
            logger.error(f"{frame_info}: FRN_CRV data has shape {frn_crv_data.shape}, expected {expected_shape}. FAIL")
        else:
            logger.info(f"{frame_info}: FRN_CRV data has correct shape {frn_crv_data.shape}. PASS")
        #pytest version:
        assert frn_crv_data.shape == expected_shape, f"{frame_info}: FRN_CRV data has shape {frn_crv_data.shape}, expected {expected_shape}."
        
        # Verify row 0 contains separations in pixels
        separations_pix = frn_crv_data[0, :]
        if not np.all(separations_pix > 0):
            logger.error(f"{frame_info}: Row 0 (separations in pixels) contains non-positive values. FAIL")
        else:
            logger.info(f"{frame_info}: Row 0 correctly contains separations in pixels (all positive). PASS")
        assert np.all(separations_pix > 0), f"{frame_info}: Row 0 (separations in pixels) contains non-positive values."
        
        # Verify row 1 contains separations in mas
        separations_mas = frn_crv_data[1, :]
        if not np.all(separations_mas > 0):
            logger.error(f"{frame_info}: Row 1 (separations in mas) contains non-positive values. FAIL")
        else:
            logger.info(f"{frame_info}: Row 1 correctly contains separations in mas (all positive). PASS")
        assert np.all(separations_mas > 0), f"{frame_info}: Row 1 (separations in mas) contains non-positive values."
        
        # Verify rows 2+ contain FRN values
        frn_values = frn_crv_data[2:, :]
        if frn_values.shape[0] != n_klip_modes:
            logger.error(f"{frame_info}: Rows 2+ have shape {frn_values.shape[0]}, expected {n_klip_modes} KL mode truncations. FAIL")
        else:
            logger.info(f"{frame_info}: Rows 2+ correctly contain FRN values for {n_klip_modes} KL mode truncation(s). PASS")
        assert frn_values.shape[0] == n_klip_modes, f"{frame_info}: Rows 2+ have shape {frn_values.shape[0]}, expected {n_klip_modes} KL mode truncations."

    logger.info("")

    # Check/log that separations are within IWA-OWA range
    logger.info('='*80)
    logger.info('Test 2.2: FRN_CRV Separation Range Check')
    logger.info('='*80)
    for frame in frn_dataset_pol:
        frn_crv_data = frame.hdu_list['FRN_CRV'].data
        separations_pix = frn_crv_data[0,:]
        #Check if approximately small or large than IWA/OWA limits
        tolerance = 1e-3
        if np.any(separations_pix < iwa_pix - tolerance) or np.any(separations_pix > owa_pix + tolerance):
            logger.error(f"{frame_info}: FRN_CRV separations {separations_pix} exceed IWA/OWA limits ({iwa_pix}, {owa_pix}). FAIL")
        else:
            logger.info(f"{frame_info}: All FRN_CRV separations are within IWA/OWA limits ({iwa_pix}, {owa_pix}). PASS")
        #Pytest version:
        assert np.all(separations_pix >= iwa_pix - tolerance) and np.all(separations_pix <= owa_pix + tolerance), f"{frame_info}: FRN_CRV separations {separations_pix} exceed IWA/OWA limits ({iwa_pix}, {owa_pix})."

        #Check if separations in mas are within IWA/OWA limits
        iwa_mas_check = iwa_mas
        owa_mas_check = owa_mas
        if np.any(separations_mas < iwa_mas_check - tolerance) or np.any(separations_mas > owa_mas_check + tolerance):
            logger.error(f"{frame_info}: FRN_CRV separations in mas {separations_mas} exceed IWA/OWA limits ({iwa_mas_check}, {owa_mas_check}). FAIL")
        else:
            logger.info(f"{frame_info}: All FRN_CRV separations in mas are within IWA/OWA limits ({iwa_mas_check}, {owa_mas_check}). PASS")
        #Pytest version:
        assert np.all(separations_mas >= iwa_mas_check - tolerance) and np.all(separations_mas <= owa_mas_check + tolerance), f"{frame_info}: FRN_CRV separations in mas {separations_mas} exceed IWA/OWA limits ({iwa_mas_check}, {owa_mas_check})."
    logger.info("")

    # Check/log that FRN values are positive
    logger.info('='*80)
    logger.info('Test 2.3: FRN_CRV Positive Values Check')
    logger.info('='*80)
    for frame in frn_dataset_pol:
        frn_crv_data = frame.hdu_list['FRN_CRV'].data
        # FRN values are in rows 2+ (rows 0 and 1 are separations in pixels and mas)
        frn_values = frn_crv_data[2:, :]
        
        # Check for finite values (not NaN or inf)
        if not np.all(np.isfinite(frn_values)):
            logger.error(f"{frame_info}: FRN_CRV contains non-finite values (NaN or inf). FAIL")
            assert False, f"{frame_info}: FRN_CRV contains non-finite values (NaN or inf)."
        
        # Check that all values are positive (using same condition for logger and assert)
        all_positive = np.all(frn_values > 0)
        if not all_positive:
            non_positive_count = np.sum(frn_values <= 0)
            min_value = np.nanmin(frn_values)
            logger.error(f"{frame_info}: FRN_CRV contains {non_positive_count} non-positive values (min value: {min_value}). FAIL")
        else:
            logger.info(f"{frame_info}: All FRN_CRV values are positive. PASS")
        #Pytest version:
        assert all_positive, f"{frame_info}: FRN_CRV contains non-positive values."
    logger.info("")

    # Check/log that interpolation works for custom separation grid
    logger.info('='*80)
    logger.info('Test 2.4: FRN_CRV Interpolation Check for Custom Separation Grid')
    logger.info('='*80)
    requested_separations = np.array([26.5, 6.4, 14.8])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning) # catch Not all requested_separations from l4_to_tda
        frn_dataset_rseps_pol = compute_flux_ratio_noise(stokes_I_dataset, nd_cal, star_dataset, requested_separations=requested_separations, halfwidth=3)
    
    for frame in frn_dataset_rseps_pol:
        frn_crv_data = frame.hdu_list['FRN_CRV'].data
        frn_seps = frn_crv_data[0]
        if not np.array_equal(frn_seps, requested_separations):
            logger.error(f"{frame_info}: FRN_CRV separations {frn_seps} do not match requested separations {requested_separations}. FAIL")
        else:
            logger.info(f"{frame_info}: FRN_CRV separations match requested separations {requested_separations}. PASS")
        #Pytest version:
        assert np.array_equal(frn_seps, requested_separations), f"{frame_info}: FRN_CRV separations {frn_seps} do not match requested separations {requested_separations}."

    logger.info('='*80)
    logger.info('End of Polarimetry L4->TDA VAP Test 1: Flux Ratio Noise vs Separation')
    logger.info('='*80)
    # ================================================================================

    


def test_flux_ratio_noise_nsigma_and_correction():
    """Integration test for nsigma and small sample correction through the full
    compute_flux_ratio_noise pipeline.

    Unlike test_measure_noise_nsigma_and_correction (which tests measure_noise
    directly with synthetic noise), this test runs the full pipeline:
      do_psf_subtraction -> compute_flux_ratio_noise
    with mock coronagraphic data, unocculted star, and ND calibration to verify
    that nsigma and the Mawet correction propagate correctly through the entire
    flux ratio noise curve computation.
    """

    # --- Setup: create mock RDI coronagraphic data ---
    # RDI (Reference Differential Imaging) uses a separate reference star observation
    # to subtract the stellar PSF. We create 1 science frame and 1 reference frame.
    mode = 'RDI'
    nsci, nref = (1, 1)

    st_amp = 100.       # star amplitude in the coronagraphic images
    noise_amp = 1e-3    # background noise level
    pl_contrast = 0.    # no planet injected — we're only measuring noise
    rolls = [0, 15., 0, 0]
    numbasis = [1]      # use 1 KL mode for KLIP subtraction
    data_shape = (101, 101)
    mock_sci_rdi, mock_ref_rdi = create_psfsub_dataset(nsci, nref, rolls,
                                            fwhm_pix=fwhm_pix,
                                            st_amp=st_amp,
                                            noise_amp=noise_amp,
                                            pl_contrast=pl_contrast,
                                            data_shape=data_shape)

    # Core throughput calibration (how much planet flux the coronagraph transmits)
    nx, ny = (21, 21)
    cenx, ceny = (25., 30.)
    ctcal = create_ct_cal(fwhm_mas, cfam_name='1F',
                  cenx=cenx, ceny=ceny,
                  nx=nx, ny=ny)

    # Run PSF subtraction with KLIP, measuring both algorithm and core throughputs
    # so that the output frames carry KL_THRU and CT_THRU extensions.
    from corgidrp.l3_to_l4 import do_psf_subtraction
    klip_kwargs = {'numbasis': numbasis}
    psfsub_dataset_rdi = do_psf_subtraction(mock_sci_rdi, ctcal,
                                reference_star_dataset=mock_ref_rdi,
                                fileprefix='test_KL_THRU',
                                measure_klip_thrupt=True,
                                measure_1d_core_thrupt=True,
                                **klip_kwargs)

    # --- Create a synthetic unocculted star image ---
    # This simulates an observation of the same star without the coronagraph mask,
    # used to measure the total stellar flux (Fs). We model it as a 2D Gaussian
    # with Poisson noise added for realism.
    x = np.arange(psfsub_dataset_rdi[0].data.shape[-1])
    y = np.arange(psfsub_dataset_rdi[0].data.shape[-2])
    X, Y = np.meshgrid(x, y)
    XY = np.vstack([X.ravel(), Y.ravel()])
    def gauss_spot(xy, A, x0, y0, sx, sy):
        (x, y) = xy
        return A * np.e**(-((x-x0)**2/(2*sx**2) + (y-y0)**2/(2*sy**2)))
    star_amp = 100
    x0 = 15
    y0 = 17
    sig_x = 4
    sig_y = 4
    star_PSF = np.reshape(gauss_spot(XY, star_amp, x0, y0, sig_x, sig_y), X.shape)
    np.random.seed(987)
    star_PSF += np.random.poisson(lam=star_PSF.mean(), size=star_PSF.shape)
    from corgidrp.mocks import create_default_L4_headers
    prihdr, exthdr, errhdr, dqhdr = create_default_L4_headers()
    star_image = data.Image(star_PSF, prihdr, exthdr)
    star_dataset = data.Dataset([star_image for i in range(len(psfsub_dataset_rdi))])

    # --- Create a fake ND filter calibration ---
    # The unocculted star is observed through a neutral density filter to avoid
    # saturation. We use a nearly transparent ND (OD=1e-2) for simplicity.
    nd_x, nd_y = np.meshgrid(np.linspace(0, data_shape[1], 5), np.linspace(0, data_shape[0], 5))
    nd_x = nd_x.ravel()
    nd_y = nd_y.ravel()
    nd_od = np.ones(nd_y.shape) * 1e-2
    pri_hdr, ext_hdr, errhdr_nd, dqhdr_nd, biashdr = mocks.create_default_L2b_headers()
    nd_cal = data.NDFilterSweetSpotDataset(np.array([nd_od, nd_x, nd_y]).T, pri_hdr=pri_hdr,
                                      ext_hdr=ext_hdr)

    # --- Test 1: nsigma passthrough ---
    # The nsigma parameter flows through compute_flux_ratio_noise -> measure_noise.
    # Without small sample correction, the flux ratio noise curve should scale linearly
    # with nsigma, so FRN(5σ) = 5 × FRN(1σ) exactly.
    frn_1sig = compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, halfwidth=3, nsigma=1)
    frn_5sig = compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, halfwidth=3, nsigma=5)
    for f1, f5 in zip(frn_1sig, frn_5sig):
        vals_1 = f1.hdu_list['FRN_CRV'].data[2:]  # rows 0-1 are separations; row 2+ are FRN values
        vals_5 = f5.hdu_list['FRN_CRV'].data[2:]
        assert vals_5 == pytest.approx(5 * vals_1, rel=1e-10)

    # --- Test 2: FITS header metadata ---
    # The NSIGMA and SSCORR keywords should be recorded in the FRN_CRV extension header
    # so that downstream users know how the curve was computed.
    for frame in frn_5sig:
        hdr = frame.hdu_list['FRN_CRV'].header
        assert hdr['NSIGMA'] == 5
        assert hdr['SSCORR'] == False
    frn_corr = compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, halfwidth=3,
                                        nsigma=5, small_sample_correction=True)
    for frame in frn_corr:
        hdr = frame.hdu_list['FRN_CRV'].header
        assert hdr['NSIGMA'] == 5
        assert hdr['SSCORR'] == True

    # --- Test 3: small sample correction makes the curve more conservative ---
    # The Mawet et al. (2014) correction uses the t-distribution, which always produces
    # a threshold >= the naive Gaussian nsigma. So the corrected FRN should be >= the
    # uncorrected FRN at every separation.
    for fc, f5 in zip(frn_corr, frn_5sig):
        vals_corr = fc.hdu_list['FRN_CRV'].data[2:]
        vals_5 = f5.hdu_list['FRN_CRV'].data[2:]
        assert np.all(vals_corr >= vals_5 - 1e-15)


@pytest.mark.parametrize('location', [None, np.array([[35.2], [14.7]])])
def test_aperture_contrast_curve(location):
    """Apply total throughput once using the ND-corrected host aperture."""
    pri, ext, _, _ = create_default_L4_headers()
    ext['STARLOCX'], ext['STARLOCY'] = 25., 25.
    frame = data.Image(np.random.default_rng(42).normal(size=(1, 51, 51)), pri_hdr=pri, ext_hdr=ext)
    header = fits.Header(dict(THRUTYPE='TOTAL', CTNORM='UNOCCTOT', UNOCMETH='APERTURE', UNOCAPFL=.8,
                              APRAD=9., APFRAC=1., APMETH='subpixel', APSUBPIX=5, APBGSUB=False,
                              APBGIN=100., APBGOUT=150., APCENT='xy', APROI=5))
    throughput = np.array([[[10., 10.], [20., 20.]], [[.12, 2.8], [.12, 2.8]]])
    frame.add_extension_hdu('TOT_THRU', throughput, header)
    frame.add_extension_hdu('CT_THRU', np.array([[10., 20.], [.01, .01]]))  # Must be ignored.

    # 80 counts in the core and 20 in the wings, with OD = 1, give 1000 counts.
    core = mocks.gaussian_array((51, 51), sigma=1.2, xoffset=-10., yoffset=10.)
    host = data.Image(80.*core/core.sum(), pri_hdr=pri.copy(), ext_hdr=ext.copy())
    host.data[35, [8, 22]] += 5.
    host.data[[28, 42], 15] += 5.
    if location is not None:
        host.data[15, 35] = 100.  # A brighter source at the transposed coordinates.
    nd = Mock()
    nd.interpolate_od.return_value = 1.
    stars = data.Dataset([host])
    result = compute_flux_ratio_noise(frame, nd, stars, unocculted_star_loc=location, halfwidth=2.)
    assert nd.interpolate_od.call_args.args == pytest.approx((15., 35.), abs=.01)
    noise = measure_noise(frame, np.array([10., 20.]), 2.).T
    expected = noise*np.pi*2.8**2/(4*np.log(2)*.12*1000.)
    assert result.hdu_list['FRN_CRV'].data[2:] == pytest.approx(expected, rel=1e-5)


def test_total_throughput_stokes_intensity():
    """Compute the polarimetric contrast curve using only the Stokes I plane."""
    pri, ext, _, _ = create_default_L4_headers()
    ext['STARLOCX'], ext['STARLOCY'] = 25., 25.
    stokes = data.Image(np.random.default_rng(42).normal(size=(4, 51, 51)), pri_hdr=pri, ext_hdr=ext)
    throughput = np.array([[[10., 10.], [20., 20.]], [[.3, 2.8], [.3, 2.8]]])
    stokes.add_extension_hdu('TOT_THRU', throughput, fits.Header(dict(THRUTYPE='TOTAL', CTNORM='UNOCCTOT')))
    host = data.Image(mocks.gaussian_array((51, 51), sigma=2., xoffset=-10., yoffset=10.),
                      pri_hdr=pri.copy(), ext_hdr=ext.copy())
    stars = data.Dataset([host])
    nd = Mock()
    nd.interpolate_od.return_value = 0.
    # The single TOT_THRU curve applies to intensity alone. Extract I from the I, Q, U, V cube.
    with pytest.raises(ValueError, match='Stokes I'):
        compute_flux_ratio_noise(stokes, nd, stars)
    intensity = data.get_stokes_intensity_image(stokes)
    result = compute_flux_ratio_noise(intensity, nd, stars)
    assert result.hdu_list['FRN_CRV'].data.shape == (3, 2)
    assert nd.interpolate_od.call_args.args == pytest.approx((15., 35.), abs=.01)

    # TOT_THRU requires strictly increasing separations and unocculted-star normalization.
    table = intensity.hdu_list['TOT_THRU']
    table.data[0, 1, 0] = 10.  # Duplicate the first separation.
    with pytest.raises(ValueError, match='increasing finite separations'):
        compute_flux_ratio_noise(intensity, nd, stars)
    table.data[0, 1, 0] = 20.  # Restore the grid before testing CTNORM.
    table.header['CTNORM'] = 'UNKNOWN'
    with pytest.raises(ValueError, match='CTNORM=UNOCCTOT'):
        compute_flux_ratio_noise(intensity, nd, stars)


def test_detpix_coordinate_remap():
    """Regression test for issue #880: verify that DETPIX0X/Y is used to convert
    cropped-frame star coordinates to absolute EXCAM coordinates before ND interpolation.

    When the unocculted star frame is a small cutout (DETPIX0X/Y != 0), the star's
    position in the frame differs from its absolute detector position.  The ND
    calibration is stored in absolute EXCAM coordinates, so the two must be reconciled
    before calling interpolate_od.  Without the fix, interpolate_od returns NaN because
    the query point (e.g. (15, 17)) falls outside the calibration box (~(477, 479)).
    """
    mode = 'RDI'
    nsci, nref = (1, 1)
    rolls = [0, 15., 0, 0]
    numbasis = [1]
    data_shape = (101, 101)
    mock_sci_rdi, mock_ref_rdi = create_psfsub_dataset(nsci, nref, rolls,
                                            fwhm_pix=fwhm_pix,
                                            st_amp=100.,
                                            noise_amp=1e-3,
                                            pl_contrast=0.,
                                            data_shape=data_shape)
    ctcal = create_ct_cal(fwhm_mas, cfam_name='1F', cenx=25., ceny=30., nx=21, ny=21)
    psfsub_dataset_rdi = do_psf_subtraction(mock_sci_rdi, ctcal,
                                reference_star_dataset=mock_ref_rdi,
                                fileprefix='test_KL_THRU_detpix',
                                measure_klip_thrupt=True,
                                measure_1d_core_thrupt=True,
                                numbasis=numbasis)

    # Star at (x0=15, y0=17) inside the 101x101 cutout
    x0, y0, sig_x, sig_y = 15, 17, 4, 4
    x = np.arange(data_shape[1])
    y = np.arange(data_shape[0])
    X, Y = np.meshgrid(x, y)
    XY = np.vstack([X.ravel(), Y.ravel()])
    def gauss_spot(xy, A, x0, y0, sx, sy):
        (x, y) = xy
        return A * np.e**(-((x-x0)**2/(2*sx**2) + (y-y0)**2/(2*sy**2)))
    star_PSF = np.reshape(gauss_spot(XY, 100, x0, y0, sig_x, sig_y), X.shape)
    np.random.seed(42)
    star_PSF += np.random.poisson(lam=star_PSF.mean(), size=star_PSF.shape)

    prihdr, exthdr, errhdr, dqhdr = create_default_L4_headers()
    # Simulate a crop: the frame's (0,0) pixel corresponds to absolute EXCAM (462, 462)
    detpix0x, detpix0y = 462, 462
    exthdr['DETPIX0X'] = detpix0x
    exthdr['DETPIX0Y'] = detpix0y
    star_image = data.Image(star_PSF, prihdr, exthdr)
    star_dataset = data.Dataset([star_image for _ in range(len(psfsub_dataset_rdi))])

    # ND calibration covers absolute EXCAM coords around (477, 479) = (15+462, 17+462)
    nd_x, nd_y = np.meshgrid(np.linspace(440, 520, 5), np.linspace(440, 520, 5))
    nd_x = nd_x.ravel()
    nd_y = nd_y.ravel()
    nd_od_val = 2
    nd_od = np.ones(nd_y.shape) * nd_od_val
    pri_hdr, ext_hdr, errhdr_nd, dqhdr_nd, biashdr = mocks.create_default_L2b_headers()
    nd_cal = data.NDFilterSweetSpotDataset(np.array([nd_od, nd_x, nd_y]).T,
                                           pri_hdr=pri_hdr, ext_hdr=ext_hdr)

    frn_dataset = compute_flux_ratio_noise(psfsub_dataset_rdi, nd_cal, star_dataset, halfwidth=3)
    for frame in frn_dataset:
        frn_vals = frame.hdu_list['FRN_CRV'].data[2:]
        assert not np.any(np.isnan(frn_vals)), \
            "FRN curve contains NaN — coordinate remapping via DETPIX0X/Y likely failed"


if __name__ == '__main__':
    test_expected_flux_ratio_noise()
    test_expected_flux_ratio_noise_pol()
    test_flux_ratio_noise_nsigma_and_correction()
    test_detpix_coordinate_remap()