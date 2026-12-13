import argparse
import os
import numpy as np
from astropy.io import fits
import corgidrp
from corgidrp.data import Image
from corgidrp.mocks import (create_default_L2b_headers, create_default_L3_headers)
import corgidrp.mocks as mocks
import corgidrp.caldb as caldb
import corgidrp.astrom as astrom
import corgidrp.data as corgidata
import corgidrp.check as check
import corgidrp.walker as walker
from corgidrp.data import (Dataset, Image)
import pyklip.fakes
import pytest
import glob
import shutil
from datetime import datetime, timedelta
import pandas as pd
import corgidrp.fluxcal as fluxcal




thisfile_dir = os.path.dirname(__file__) # this file's folder

def create_and_clean_folder(folder_name):
    # Create the folder if it does not exist
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    # Clean up the folder by removing any old files
    for file in os.listdir(folder_name):
        os.remove(os.path.join(folder_name,file))

@pytest.mark.e2e
def test_l1_to_l4_e2e(e2edata_path, e2eoutput_path):
    '''
    End-to-end test for CAR123 noncoronagraphic Band 1 imaging,
    processing L1 data through L4 using supplied calibration products
    and a simulated astrometric calibration
    
    Args:
        e2edata_path: location of the CAR123 L1 data and calibration files
        e2eoutput_path: directory of e2e output data
    '''

    # Define the file paths for the car123 test data
    processed_cal_path = os.path.join(e2edata_path, "cals")
    car123_datadir = os.path.join(e2edata_path,"CAR123_AbsoluteFlux")
    
    # Locate the L1 data relative to the car123_datadir
    l1_datadir = os.path.join(car123_datadir,"CAR123_AbsoluteFlux", "V0200001001001001001")
    
    # Create output directories for the test

    # Top-level output folder
    test_outputdir = os.path.join(e2eoutput_path,"l1_to_l4_noncoron_e2e")
    # Clean previous test outputs
    if os.path.exists(test_outputdir):
        shutil.rmtree(test_outputdir)
    os.makedirs(test_outputdir)

    # Create input_data subfolder
    input_data_dir = os.path.join(test_outputdir,'input_l1')
    create_and_clean_folder(input_data_dir)
     
    # Create calibrations subfolder
    calibrations_dir = os.path.join(test_outputdir,'calibrations')
    if not os.path.exists(calibrations_dir):
        os.makedirs(calibrations_dir)
    
    # Create separate L2a and L2b outputdirs
    l2a_outputdir = os.path.join(test_outputdir,'l1_to_l2a')
    create_and_clean_folder(l2a_outputdir)
    
    l2b_outputdir = os.path.join(test_outputdir,'l2a_to_l2b')
    create_and_clean_folder(l2b_outputdir)

    # Create separate flux calibration outputdirs
    fluxcal_outputdir = os.path.join(test_outputdir, "l2b_to_fluxcal")
    create_and_clean_folder(fluxcal_outputdir)
   
    # Create L3 outputdir
    l3_outputdir = os.path.join(test_outputdir,'l2b_to_l3')
    create_and_clean_folder(l3_outputdir)
    
    # Create L4 outputdir
    l4_outputdir = os.path.join(test_outputdir,'l3_to_l4')
    create_and_clean_folder(l4_outputdir)
    
    #--------------------------------------------------------------------------  
    # Initialize a connection to the calibration database
    tmp_caldb_csv = os.path.join(corgidrp.config_folder, 'tmp_l1tol4_e2e_test_caldb.csv')
    corgidrp.caldb_filepath = tmp_caldb_csv
    # remove any existing caldb file so that CalDB() creates a new one
    if os.path.exists(corgidrp.caldb_filepath):
        os.remove(tmp_caldb_csv)
    this_caldb = caldb.CalDB() # connection to cal DB
    this_caldb.scan_dir_for_new_entries(corgidrp.default_cal_dir)
    this_caldb.scan_dir_for_new_entries(processed_cal_path)

    car123_calibs = {
    "BadPixelMap": "cgi_-000000000000000999_20260422t2302397_bpm_cal.fits",
    "DetectorNoiseMaps": "cgi_0200001001001001001_20260422t1602390_dnm_cal.fits",
    "KGain": "cgi_0200001001001001001_20260422t1602390_krn_cal.fits",
    "NonLinearityCalibration": "cgi_0200001001001001001_20260422t1602390_nln_cal.fits",
    "FlatField": "cgi_0200001001001001001_20260422t2302397_flt_cal.fits",
    }

    car123_calibs = {
        name: os.path.join(processed_cal_path, filename)
        for name, filename in car123_calibs.items()
    }

    for name, filepath in car123_calibs.items():
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"{name}: {filepath}")
        
    
    # Validate input L1 images
    input_files = sorted(f for f in os.listdir(l1_datadir) if f.endswith("_l1_.fits"))

    if not input_files:
        raise FileNotFoundError(f"No L1 FITS files found in {l1_datadir}")

    l1_data_filelist = [os.path.join(l1_datadir, f) for f in input_files]
    l1_dataset = Dataset(l1_data_filelist)

    #--------------------------------------------------------------------------  
    # Run L1 -> L2a -> L2b -> L3 -> L4
    print("Number of input files:", len(l1_data_filelist), flush=True)

    # Step 1: L1 -> L2a
    ## Run the walker to process from L1 to L2a
    recipes = walker.autogen_recipe(l1_data_filelist, l2a_outputdir)

    recipe = recipes[0]
    # Override the automatically selected calibrations with the CAR123-specific calibration files provided in processed_cal_path
    for step in recipe["steps"]:
        for calib_name in step.get("calibs", {}):
            if calib_name in car123_calibs:
                old_path = step["calibs"][calib_name]
                step["calibs"][calib_name] = car123_calibs[calib_name]
    
    walker.run_recipe(recipe, save_recipe_file=True)

    new_l2a_filelist = sorted(os.path.join(l2a_outputdir, f) for f in os.listdir(l2a_outputdir) if f.endswith("_l2a.fits"))
    print('Completed processing L1 to L2a')


    # Step 2: L2a -> L2b
    ## Run the walker to process from L2a to L2b
    l2b_recipes = walker.autogen_recipe(new_l2a_filelist, l2b_outputdir)

    recipe = l2b_recipes
    assert recipe["name"] == "l2a_to_l2b"

    # Override the automatically selected calibrations with the CAR123-specific calibration files provided in processed_cal_path
    for step in recipe["steps"]:
        for calib_name in step.get("calibs", {}):
            if calib_name in car123_calibs:
                step["calibs"][calib_name] = car123_calibs[calib_name]

    walker.run_recipe(recipe, save_recipe_file=True)

    new_l2b_filelist = [os.path.join(l2b_outputdir, f) for f in os.listdir(l2b_outputdir) if f.endswith('l2b.fits')]
    print('Completed processing L2a to L2b')


    # Step 3: Generate FluxcalFactor from car123 L2b data
    #
    # car123 contains absolute-flux calibration observations. In addition to
    # processing the L2b images into L3, we use them to generate a FluxcalFactor
    # calibration product, which is required by the L3 -> L4 processing.
    
    fluxcal_recipe = walker.autogen_recipe(new_l2b_filelist, fluxcal_outputdir)

    recipe = fluxcal_recipe
    assert recipe["name"] == "l2b_to_fluxcal_factor"

    walker.run_recipe(recipe, save_recipe_file=True)

    fluxcal_files = sorted(glob.glob(os.path.join(fluxcal_outputdir, "*_abf_cal.fits")))
    assert len(fluxcal_files) == 1

    fluxcal_fac = corgidata.FluxcalFactor(fluxcal_files[0])
    assert np.all(np.isfinite(fluxcal_fac.data))
    assert np.all(fluxcal_fac.data > 0)


    # Step 4: L2b -> L3
    # Change the visit type of the generated L2b products to simulate
    # noncoronagraphic target-reference observations and test automatic
    # recipe selection for L3 and L4 processing.
    for filepath in new_l2b_filelist:
        with fits.open(filepath, mode="update") as hdul:
            hdul[0].header["VISTYPE"] = "CGIVST_CAL_TGTREF_PHOT"
        
    # Astrometric calibration
    # Generate a mock astrometric calibration for L3 processing
    field_path = astrom.default_field_path
    
    # astrometric calibration input
    astrom_input_dir = os.path.join(calibrations_dir,'astrom_cal_input')
    create_and_clean_folder(astrom_input_dir)

    mock_dataset = mocks.create_astrom_data(field_path=field_path, filedir=None)
    mock_dataset.save(filedir=astrom_input_dir)

    # perform the astrometric calibration
    astrom_cal = astrom.boresight_calibration(input_dataset=mock_dataset, field_path=field_path, find_threshold=5)
    astrom_cal.save(filedir=calibrations_dir)

    # remove any existing caldb file so that CalDB() creates a new one
    if os.path.exists(corgidrp.caldb_filepath):
        os.remove(tmp_caldb_csv)
    this_caldb = caldb.CalDB()
    this_caldb.create_entry(astrom_cal)

    # CAR123 absolute-flux observations automatically select the flux-calibration
    # recipe. Explicitly select L2b-to-L3 to also test the science-processing path.
    l3_recipe = walker.autogen_recipe(new_l2b_filelist, l3_outputdir)
    assert l3_recipe["name"] == "l2b_to_l3"

    walker.run_recipe( l3_recipe, save_recipe_file=True)

    new_l3_filelist = sorted(glob.glob(os.path.join(l3_outputdir, "*_l3_.fits")))

    #Read in an L3 file
    l3_filename = glob.glob(os.path.join(l3_outputdir, "*l3_.fits"))[0]
    l3_image = Image(l3_filename)

    #Check if there's a WCS header
    assert l3_image.ext_hdr['CTYPE1'] == 'RA---TAN'
    assert l3_image.ext_hdr['CTYPE2'] == 'DEC--TAN'

    #Check if the Bunit is correct
    assert l3_image.ext_hdr['BUNIT'] == 'photoelectron/s'
    
    check.compare_to_mocks_hdrs(l3_filename)
    print('Completed processing L2b to L3')


    # Step 5: L3 -> L4
    # Flux Calibration
    # Register the CAR123-derived flux calibration in CalDB
    fluxcal_fac = corgidata.FluxcalFactor(fluxcal_files[0])
    this_caldb.create_entry(fluxcal_fac)

    l4_recipe = walker.autogen_recipe( new_l3_filelist, l4_outputdir)

    assert l4_recipe["name"] == "l3_to_l4_noncoron"

    for step in l4_recipe["steps"]:
        if step["name"] == "update_to_l4":
            assert os.path.samefile(step["calibs"]["FluxcalFactor"], fluxcal_files[0])
            assert step["calibs"]["CoreThroughputCalibration"] is None
        
    walker.run_recipe(l4_recipe, save_recipe_file=True)

    new_l4_filelist = sorted(glob.glob(os.path.join(l4_outputdir, "*_l4_.fits")))
    assert len(new_l4_filelist) == 1
    l4_filename = new_l4_filelist[0]


    ########################################################################
    #### Read in the images and test for source detection ###
    ########################################################################

    combined_image = Image(l4_filename)
    assert combined_image.filename == new_l3_filelist[-1].split(os.path.sep)[-1].replace("_l3_", "_l4_")

    # Find the sources and get their (x,y) coordinate
    y_source, x_source = np.unravel_index(np.nanargmax(combined_image.data), combined_image.data.shape)
    assert combined_image.dq[y_source, x_source] == 0 # check DQ
    peakflux, _, x_source, y_source = pyklip.fakes.gaussfit2d(combined_image.data, x_source, y_source, guesspeak=np.nanmax(combined_image.data))
    xcen = combined_image.ext_hdr['CRPIX1']
    ycen = combined_image.ext_hdr['CRPIX2']
    assert np.isclose(x_source, xcen, atol=1)
    assert np.isclose(y_source, ycen, atol=1)

    # Estimate expected flux of calspec standard
    filter_file = fluxcal.get_filter_name(combined_image)
    wave, filter_trans = fluxcal.read_filter_curve(filter_file)
    
    star_name = combined_image.pri_hdr["TARGET"]
    calspec_filepath, calspec_filename = fluxcal.get_calspec_file(star_name)
    flux_ref = fluxcal.read_cal_spec(calspec_filepath, wave)
    flux = fluxcal.calculate_band_flux(filter_trans, flux_ref, wave)

    # Measure the L4 count rate using the same aperture as the flux calibration,
    # then convert to physical flux and propagate the calibration-factor uncertainty.
    ap_sum, ap_sum_err = fluxcal.aper_phot(combined_image, encircled_radius=5, subpixels=5)
    flux_count = fluxcal_fac.fluxcal_fac * ap_sum
    flux_count_err = abs(ap_sum) * fluxcal_fac.fluxcal_err

    assert flux == pytest.approx(flux_count, abs=1.5 * flux_count_err)
    print(
    f"L4 photometry: "
    f"CALSPEC={flux:.4e}, "
    f"measured={flux_count:.4e}, "
    f"relative difference={(flux_count / flux - 1):.2%}" )

    input_filenames = [filepath.split(os.path.sep)[-1] for filepath in new_l3_filelist]

    assert combined_image.ext_hdr['FILE0'] in input_filenames
    assert combined_image.ext_hdr['FILE1'] in input_filenames
    assert combined_image.ext_hdr['FILE2'] in input_filenames
    assert combined_image.ext_hdr['FILE3'] in input_filenames
    assert combined_image.ext_hdr['FILE4'] in input_filenames

    check.compare_to_mocks_hdrs(l4_filename)





if __name__ == "__main__":
    # Use arguments to run the test. Users can then write their own scripts
    # that call this script with the correct arguments and they do not need
    # to edit the file. The arguments use the variables in this file as their
    # defaults allowing the use to edit the file if that is their preferred
    # workflow.


    outputdir = thisfile_dir
    e2edata_dir = '/home/cychung/CAR123_AbsoluteFluxBand1NFOV'

    ap = argparse.ArgumentParser(description="Run CAR123 noncoronagraphic L1-to-L4 end-to-end test")
    ap.add_argument("--e2edata_dir", default=e2edata_dir,
                    help="Path to CAR123 Data Folder [%(default)s]")
    ap.add_argument("-o", "--outputdir", default=outputdir,
                    help="directory to write results to [%(default)s]")
    args = ap.parse_args()
    e2edata_dir = args.e2edata_dir
    outputdir = args.outputdir

    test_l1_to_l4_e2e(e2edata_dir, outputdir)
