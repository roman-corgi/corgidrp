"""
Test the walker infrastructure to read and execute recipes
"""
import os
import copy
import glob
import json
import tempfile
import warnings
import shutil
import pytest
import numpy as np
import astropy.time as time
import astropy.io.fits as fits
import xml.etree.ElementTree as ET
import corgidrp
import corgidrp.data as data
import corgidrp.mocks as mocks
import corgidrp.caldb as caldb
import corgidrp.walker as walker
import corgidrp.detector as detector
import datetime
np.random.seed(456)

def test_autoreducing():
    """
    Tests both generating and processing a basic L1->L2a SCI recipe
    """
    # create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)


    # create simulated data
    l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=2)
    # simulate the expected CGI naming convention
    fname_template = "cgi_0200001999001000{:03d}_20250415t0305102_l1_.fits"
    for i, image in enumerate(l1_dataset):
        image.filename = fname_template.format(i)
    l1_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l1_dataset]


    ###########################################
    ### Create a dummy non-linearity file ####
    #Create a mock dataset because it is a required input when creating a NonLinearityCalibration
    dummy_dataset = mocks.create_prescan_files()

    # Make a non-linearity correction calibration file
    input_non_linearity_filename = "nonlin_table_TVAC.txt"
    input_non_linearity_path = os.path.join(os.path.dirname(__file__), "test_data", input_non_linearity_filename)
    test_non_linearity_filename = input_non_linearity_filename.split(".")[0] + ".fits"
    nonlin_fits_filepath = os.path.join(os.path.dirname(__file__), "test_data", test_non_linearity_filename)
    tvac_nonlin_data = np.genfromtxt(input_non_linearity_path, delimiter=",")

    pri_hdr, ext_hdr = mocks.create_default_L1_headers()
    new_nonlinearity = data.NonLinearityCalibration(tvac_nonlin_data,pri_hdr=pri_hdr,ext_hdr=ext_hdr,input_dataset = dummy_dataset)
    new_nonlinearity.filename = nonlin_fits_filepath
    new_nonlinearity.save()
    # index the sample nonlinearity correction that we need for processing
    # fake the headers because this frame doesn't have the proper headers
    prihdr, exthdr = mocks.create_default_L1_headers("SCI")
    new_nonlinearity.pri_hdr = prihdr
    new_nonlinearity.ext_hdr = exthdr
    new_nonlinearity.ext_hdr.set('DRPCTIME', time.Time.now().isot, "When this file was saved")
    new_nonlinearity.ext_hdr.set('DRPVERSN', corgidrp.__version__, "corgidrp version that produced this file")
    mycaldb = caldb.CalDB()
    mycaldb.create_entry(new_nonlinearity)
    
    #Make a KGain calibration file
    kgain = 8.8
    new_kgain = data.KGain(kgain,pri_hdr=prihdr,ext_hdr=exthdr,input_dataset = dummy_dataset)
    new_kgain.ext_hdr.set('DRPCTIME', time.Time.now().isot, "When this file was saved")
    new_kgain.ext_hdr.set('DRPVERSN', corgidrp.__version__, "corgidrp version that produced this file")
    new_kgain.save(filedir = os.path.join(os.path.dirname(__file__), "test_data"), filename = "kgain.fits")
    
    mycaldb.create_entry(new_kgain)
    

    CPGS_XML_filepath = "" # not yet implemented

    # generate recipe and run it
    # basic l2a recipe to keep things simple
    recipe = walker.walk_corgidrp(filelist, CPGS_XML_filepath, outputdir, template="l1_to_l2a_basic.json")

    # check that the output dataset is saved to the output dir
    # filenames have been updated to L2a. 
    output_files = [os.path.join(outputdir, frame.filename.replace("_l1_", "_l2a")) for frame in l1_dataset]
    output_dataset = data.Dataset(output_files)
    assert len(output_dataset) == len(l1_dataset) # check the same number of files
    # check that the recipe is saved into the header.

    for frame in output_dataset:
        assert "RECIPE" in frame.ext_hdr
        # test recipe was correctly written into the header
        # do a string comparison, easiest way to check
        hdr_recipe = json.loads(frame.ext_hdr["RECIPE"])
        assert json.dumps(hdr_recipe) == json.dumps(recipe)
        
    # clean up
    mycaldb.remove_entry(new_nonlinearity)
    mycaldb.remove_entry(new_kgain)

def test_auto_template_identification():
    """
    Tests the process of coming up with the right template and filling in calibration files
    """
    # create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)

    # create simulated data
    l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=2)
    # simulate the expected CGI naming convention
    fname_template = "cgi_0200001999001000{:03d}_20250415t0305102_l1_.fits"
    for i, image in enumerate(l1_dataset):
        image.filename = fname_template.format(i)
    l1_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l1_dataset]


    ###### Setup necessary calibration files
    # Create necessary calibration files
    # we are going to make calibration files using
    # a combination of the II&T nonlinearty file and the mock headers from
    # our unit test version
    pri_hdr, ext_hdr, errhdr, dqhdr = mocks.create_default_calibration_product_headers()
    ext_hdr["DRPCTIME"] = time.Time.now().isot
    ext_hdr['DRPVERSN'] =  corgidrp.__version__
    mock_input_dataset = data.Dataset(filelist)

    this_caldb = caldb.CalDB() # connection to cal DB

    # Nonlinearity calibration
    ### Create a dummy non-linearity file ####
    #Create a mock dataset because it is a required input when creating a NonLinearityCalibration
    dummy_dataset = mocks.create_prescan_files()

    # Make a non-linearity correction calibration file
    input_non_linearity_filename = "nonlin_table_TVAC.txt"
    input_non_linearity_path = os.path.join(os.path.dirname(__file__), "test_data", input_non_linearity_filename)
    test_non_linearity_filename = input_non_linearity_filename.split(".")[0] + ".fits"
    nonlin_fits_filepath = os.path.join(os.path.dirname(__file__), "test_data", test_non_linearity_filename)
    tvac_nonlin_data = np.genfromtxt(input_non_linearity_path, delimiter=",")

    pri_hdr, ext_hdr, errhdr, dqhdr = mocks.create_default_calibration_product_headers()
    new_nonlinearity = data.NonLinearityCalibration(tvac_nonlin_data,pri_hdr=pri_hdr,ext_hdr=ext_hdr,input_dataset = dummy_dataset)
    new_nonlinearity.filename = nonlin_fits_filepath
    # fake the headers because this frame doesn't have the proper headers
    new_nonlinearity.pri_hdr = pri_hdr
    new_nonlinearity.ext_hdr = ext_hdr
    this_caldb.create_entry(new_nonlinearity)

    # KGain
    kgain_val = 8.7
    kgain = data.KGain(kgain_val, pri_hdr=pri_hdr, ext_hdr=ext_hdr, 
                    input_dataset=mock_input_dataset)
    kgain.save(filedir=outputdir, filename="mock_kgain.fits")
    this_caldb.create_entry(kgain)

    # NoiseMap
    noise_map_dat = np.zeros((3, detector.detector_areas['SCI']['frame_rows'], detector.detector_areas['SCI']['frame_cols']))
    rows, cols, r0c0 = detector.unpack_geom('SCI', 'image')
    noise_map_noise = np.zeros([1,] + list(noise_map_dat.shape))
    noise_map_dq = np.zeros(noise_map_dat.shape, dtype=int)
    err_hdr = fits.Header()
    err_hdr['BUNIT'] = 'detected electron'
    ext_hdr['B_O'] = 0.
    ext_hdr['B_O_ERR'] = 0.
    noise_map = data.DetectorNoiseMaps(noise_map_dat, pri_hdr=pri_hdr, ext_hdr=ext_hdr,
                                    input_dataset=mock_input_dataset, err=noise_map_noise,
                                    dq = noise_map_dq, err_hdr=err_hdr)
    noise_map.save(filedir=outputdir, filename="mock_detnoisemaps.fits")
    this_caldb.create_entry(noise_map)

    ## Flat field
    flat_dat = np.ones((1024, 1024))
    flat = data.FlatField(flat_dat, pri_hdr=pri_hdr, ext_hdr=ext_hdr, input_dataset=mock_input_dataset)
    flat.save(filedir=outputdir, filename="mock_flat.fits")
    this_caldb.create_entry(flat)

    # bad pixel map
    bp_dat = np.zeros((1024, 1024), dtype=int)
    # Ensure BPM includes a dark(-like) frame.
    dark_pri, dark_ext, _, _ = mocks.create_default_calibration_product_headers()
    dark_ext['EXPTIME'] = float(mock_input_dataset.frames[0].ext_hdr.get('EXPTIME', 0.0))
    dark_ext['EMGAIN_C'] = float(mock_input_dataset.frames[0].ext_hdr.get('EMGAIN_C', 1.0))
    dark_ext['DRPNFILE'] = 1
    bp_dark = data.Dark(np.zeros_like(bp_dat, dtype=float), pri_hdr=dark_pri, ext_hdr=dark_ext,
                        input_dataset=mock_input_dataset,
                        err=np.zeros((1,) + bp_dat.shape, dtype=float),
                        dq=np.zeros(bp_dat.shape, dtype='uint16'),
                        err_hdr=fits.Header())
    bp_map_inputs = data.Dataset([bp_dark, flat])
    bp_map = data.BadPixelMap(bp_dat, pri_hdr=pri_hdr, ext_hdr=ext_hdr, input_dataset=bp_map_inputs)
    bp_map.save(filedir=outputdir, filename="mock_bpmap.fits")
    this_caldb.create_entry(bp_map)


    ### Finally, test the recipe identification
    recipe = walker.autogen_recipe(filelist, outputdir)

    assert recipe['name'] == 'l1_to_l2a_basic'
    assert recipe['template'] == False

    # now cleanup
    this_caldb.remove_entry(new_nonlinearity)
    this_caldb.remove_entry(kgain)
    this_caldb.remove_entry(noise_map)
    this_caldb.remove_entry(flat)
    this_caldb.remove_entry(bp_map)


def test_saving():
    """
    Tests the special save function including suffix. Tries both calibration image and non-calibration image
    """
    ### create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)

    ### load test recipe
    testdatadir = os.path.join(os.path.dirname(__file__), "test_data")
    save_recipe_path = os.path.join(testdatadir, "saving_only.json")
    save_recipe = json.load(open(save_recipe_path, 'r'))
    
    ######################
    ## Test regular images
    ######################

    ### Create mock Image data
    l1_dataset = mocks.create_dark_calib_files(filedir=datadir, numfiles=2)
    # simulate the expected CGI naming convention
    fname_template = "cgi_0200001999001000{:03d}_20250415t0305102_l1_.fits"
    for i, image in enumerate(l1_dataset):
        image.filename = fname_template.format(i)
    l1_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l1_dataset]

    this_recipe = walker.autogen_recipe(filelist, outputdir, template=save_recipe)
    walker.run_recipe(this_recipe)

    # check that the output dataset is saved to the output dir
    # filenames have been appended with a suffix
    output_files = [os.path.join(outputdir, "cgi_0200001999001000{:03d}_20250415t0305102_l1__test.fits".format(i)) for i in range(len(l1_dataset))]
    output_dataset = data.Dataset(output_files)
    assert len(output_dataset) == len(l1_dataset) # check the same number of files
    
    ##########################
    ## Test calibration image 
    ##########################
    # Fake a nonlinearity dataset
    ### Create a dummy non-linearity file ####
    #Create a mock dataset because it is a required input when creating a NonLinearityCalibration
    dummy_dataset = mocks.create_prescan_files()

    # Make a non-linearity correction calibration file
    input_non_linearity_filename = "nonlin_table_TVAC.txt"
    input_non_linearity_path = os.path.join(os.path.dirname(__file__), "test_data", input_non_linearity_filename)
    tvac_nonlin_data = np.genfromtxt(input_non_linearity_path, delimiter=",")
    test_non_linearity_filename = input_non_linearity_filename.split(".")[0] + ".fits"
    nonlin_fits_filepath = os.path.join(os.path.dirname(__file__), "test_data", test_non_linearity_filename)
    pri_hdr, ext_hdr, errhdr, dqhdr = mocks.create_default_calibration_product_headers()
    fake_nonlinearity = data.NonLinearityCalibration(tvac_nonlin_data,pri_hdr=pri_hdr,ext_hdr=ext_hdr,input_dataset = dummy_dataset)
    fake_nonlinearity.filename = nonlin_fits_filepath
    # fake the headers because this frame doesn't have the proper headers
    prihdr, exthdr = mocks.create_default_L1_headers("SCI")
    fake_nonlinearity.pri_hdr = prihdr
    fake_nonlinearity.ext_hdr = exthdr
    fake_nonlinearity.ext_hdr['DATATYPE'] = 'NonLinearityCalibration'
    fake_nonlinearity.ext_hdr.set('DRPCTIME', time.Time.now().isot, "When this file was saved")
    fake_nonlinearity.ext_hdr.set('DRPVERSN', corgidrp.__version__, "corgidrp version that produced this file")
    fake_nonlinearity.filename = "CGI_test.fits"

    # tested the run_recipe portion of the code already (nothing different)
    # test save_data when we only pass in a single calibration file and not a dataset to see how it goes
    walker.save_data(fake_nonlinearity, outputdir, "nonlin")
    output_filepath = os.path.join(outputdir, "CGI_test_nonlin.fits")
    new_nonlinearity = data.NonLinearityCalibration(output_filepath)

    # remove this entry. should only work if it's already in the database
    # also used for cleanup
    this_caldb = caldb.CalDB()
    this_caldb.remove_entry(new_nonlinearity)



def test_skip_missing_calib():
    """
    Tests the option of skipping steps with missing calibrations
    """
    # turn on skipping
    old_setting = corgidrp.skip_missing_cal_steps
    corgidrp.skip_missing_cal_steps = True

    # use an empty test caldb
    calibdir = os.path.join(os.path.dirname(__file__), "testcalib")
    if not os.path.exists(calibdir):
        os.mkdir(calibdir)
    testcaldb_filepath = os.path.join(calibdir, "empty_caldb.csv")
    old_caldb_filepath = corgidrp.caldb_filepath
    corgidrp.caldb_filepath = testcaldb_filepath

    # create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)

    # create simulated data
    l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=2)
    # simulate the expected CGI naming convention
    fname_template = "cgi_0200001999001000{:03d}_20250415t0305102_l1_.fits"
    for i, image in enumerate(l1_dataset):
        image.filename = fname_template.format(i)
    l1_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l1_dataset]


    ### Test that we are skipping the steps without calibrations
    # use l1 to l2b recipe
    template_filepath = os.path.join(os.path.dirname(walker.__file__), "recipe_templates", "l1_to_l2b.json")
    template_recipe = json.load(open(template_filepath, "r"))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning) # because walker throws a UserWarning about skipping missing calibs, catch here in tests
        recipe = walker.autogen_recipe(filelist, outputdir, template=template_recipe)

    assert recipe['name'] == 'l1_to_l2b'
    assert recipe['template'] == False

    assert recipe['steps'][0]['skip'] # prescan bias sub
    assert recipe['steps'][3]['skip'] # nonlinearity
    assert recipe['steps'][7]['skip'] # kgain

    # cut down to recipe to just the first 6 steps (to the first save)
    recipe['steps'] = recipe['steps'][:6]

    # run with all the ksips
    walker.run_recipe(recipe, save_recipe_file=False)

    # check that the output dataset is saved to the output dir
    # filenames have been appended with a suffix
    output_files = [os.path.join(outputdir, "cgi_0200001999001000{:03d}_20250415t0305102_l2a.fits".format(i)) for i in range(len(l1_dataset))]
    output_dataset = data.Dataset(output_files)
    assert len(output_dataset) == len(l1_dataset) # check the same number of files

    for hist_entry in output_dataset[0].ext_hdr['HISTORY']:
        assert 'non-linearity' not in hist_entry.lower()

    corgidrp.skip_missing_cal_steps = old_setting
    corgidrp.caldb_filepath = old_caldb_filepath



def test_skip_missing_optional_calib():
    """
    Tests optional calibrtion behavior when skpip_missing_calibs is True
    The behavior is that the step should not be skipped, given the calibration is optional
    """
    # turn on skipping
    old_setting = corgidrp.skip_missing_cal_steps
    corgidrp.skip_missing_cal_steps = True

    # use an empty test caldb
    calibdir = os.path.join(os.path.dirname(__file__), "testcalib")
    if not os.path.exists(calibdir):
        os.mkdir(calibdir)
    testcaldb_filepath = os.path.join(calibdir, "empty_caldb.csv")
    old_caldb_filepath = corgidrp.caldb_filepath
    corgidrp.caldb_filepath = testcaldb_filepath

    # create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)

    # create simulated data
    l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=2)
    # simulate the expected CGI naming convention
    fname_template = "cgi_0200001999001000{:03d}_20250415t0305102_l1_.fits"
    for i, image in enumerate(l1_dataset):
        image.filename = fname_template.format(i)
    l1_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l1_dataset]


    # use l1 to l2a recipe since it as optional calibration
    template_filepath = os.path.join(os.path.dirname(walker.__file__), "recipe_templates", "l1_to_l2a_basic.json")
    template_recipe = json.load(open(template_filepath, "r"))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning) # because walker throws a UserWarning about skipping missing calibs, catch here in tests
        recipe = walker.autogen_recipe(filelist, outputdir, template=template_recipe)

    # check prescan bias sub is not skipped and Detector Noise Maps is None
    assert 'skip' not in recipe['steps'][0] # prescan biassub
    assert recipe['steps'][0]['calibs']['DetectorNoiseMaps'] is None

    # assert nonlinearity is indeed skipped
    assert recipe['steps'][3]['skip'] # nonlinearity

    corgidrp.skip_missing_cal_steps = old_setting
    corgidrp.caldb_filepath = old_caldb_filepath

def test_jit_calibs():
    """
    Tests defining calibrations just in time
    """
    old_setting = corgidrp.jit_calib_id
    corgidrp.jit_calib_id = True

    # create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)


    # create simulated data
    l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=2)
    # simulate the expected CGI naming convention
    fname_template = "cgi_0200001999001000{:03d}_20250415t0305102_l1_.fits"
    for i, image in enumerate(l1_dataset):
        image.filename = fname_template.format(i)
    l1_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l1_dataset]


    # index the sample nonlinearity correction that we need for processing
    # Fake a nonlinearity dataset
    ### Create a dummy non-linearity file ####
    #Create a mock dataset because it is a required input when creating a NonLinearityCalibration
    dummy_dataset = mocks.create_prescan_files()

    # Make a non-linearity correction calibration file
    input_non_linearity_filename = "nonlin_table_TVAC.txt"
    input_non_linearity_path = os.path.join(os.path.dirname(__file__), "test_data", input_non_linearity_filename)
    tvac_nonlin_data = np.genfromtxt(input_non_linearity_path, delimiter=",")
    test_non_linearity_filename = input_non_linearity_filename.split(".")[0] + ".fits"
    nonlin_fits_filepath = os.path.join(os.path.dirname(__file__), "test_data", test_non_linearity_filename)
    pri_hdr, ext_hdr, errhdr, dqhdr = mocks.create_default_calibration_product_headers()
    new_nonlinearity = data.NonLinearityCalibration(tvac_nonlin_data,pri_hdr=pri_hdr,ext_hdr=ext_hdr,input_dataset = dummy_dataset)
    new_nonlinearity.filename = nonlin_fits_filepath
    # fake the headers because this frame doesn't have the proper headers
    prihdr, exthdr = mocks.create_default_L1_headers("SCI")
    new_nonlinearity.pri_hdr = prihdr
    new_nonlinearity.ext_hdr = exthdr
    new_nonlinearity.ext_hdr.set('DRPCTIME', time.Time.now().isot, "When this file was saved")
    new_nonlinearity.ext_hdr.set('DRPVERSN', corgidrp.__version__, "corgidrp version that produced this file")
    mycaldb = caldb.CalDB()
    mycaldb.create_entry(new_nonlinearity)

    #Make a KGain calibration file
    kgain_val = 8.8
    new_kgain = data.KGain(kgain_val,pri_hdr=prihdr,ext_hdr=exthdr,input_dataset = dummy_dataset)
    new_kgain.ext_hdr.set('DRPCTIME', time.Time.now().isot, "When this file was saved")
    new_kgain.ext_hdr.set('DRPVERSN', corgidrp.__version__, "corgidrp version that produced this file")
    new_kgain.save(filedir = os.path.join(os.path.dirname(__file__), "test_data"), filename = "kgain.fits")
    
    mycaldb.create_entry(new_kgain)

    CPGS_XML_filepath = "" # not yet implemented

    # generate recipe and check we haven't defined anyhting yet
    template_filepath = os.path.join(os.path.dirname(walker.__file__), "recipe_templates", "l1_to_l2a_basic.json")
    template_recipe = json.load(open(template_filepath, "r"))
    recipe = walker.autogen_recipe(filelist, outputdir, template=template_recipe)

    assert recipe['steps'][3]['calibs']['NonLinearityCalibration'] == 'AUTOMATIC'

    walker.run_recipe(recipe)

    # check that the output dataset is saved to the output dir
    # filenames have been updated to L2a. 
    output_files = [os.path.join(outputdir, frame.filename.replace("_l1_", "_l2a")) for frame in l1_dataset]
    output_dataset = data.Dataset(output_files)
    assert len(output_dataset) == len(l1_dataset) # check the same number of files
    
    # check that the recipe is saved into the header with specified calibrations
    new_recipe = json.loads(output_dataset[0].ext_hdr['RECIPE'])
    assert recipe['steps'][3]['calibs']['NonLinearityCalibration'] != 'AUTOMATIC'

    # this recipe has multiple steps with "calibs" (prescan_biassub, detect_cosmic_rays,
    # correct_nonlinearity), each of which triggers a recipe-header refresh under
    # jit_calib_id; that must not duplicate the recipe into RECIPE2/RECIPE3/...
    assert 'RECIPE2' not in output_dataset[0].ext_hdr, "A single standalone recipe should not be duplicated across RECIPE2+"
    assert 'NRECIPES' not in output_dataset[0].ext_hdr


    #### Test cases where JIT should be enabled or not
    # already tested pipeline setting True, nothing set in recipe. Resulted in keeping automatic keyword

    # pipeline setting false, and nothing set in recipe. Should define calibrations
    corgidrp.jit_calib_id = False
    template_recipe = json.load(open(template_filepath, "r"))
    recipe = walker.autogen_recipe(filelist, outputdir, template=template_recipe)
    assert recipe['steps'][3]['calibs']['NonLinearityCalibration'] != 'AUTOMATIC' 

    # pipeline setting false, but recipe says JIT. Should keep automatic calibration
    corgidrp.jit_calib_id = False
    template_recipe = json.load(open(template_filepath, "r"))
    template_recipe['drpconfig']['jit_calib_id'] = True
    recipe = walker.autogen_recipe(filelist, outputdir, template=template_recipe)
    assert recipe['steps'][3]['calibs']['NonLinearityCalibration'] == 'AUTOMATIC' 

    # pipeline setting false, and recipe says no JIT. Should define calibrations
    corgidrp.jit_calib_id = False
    template_recipe = json.load(open(template_filepath, "r"))
    template_recipe['drpconfig']['jit_calib_id'] = False
    recipe = walker.autogen_recipe(filelist, outputdir, template=template_recipe)
    assert recipe['steps'][3]['calibs']['NonLinearityCalibration'] != 'AUTOMATIC' 

    # pipeline setting True, and recipe says no JIT. Should define calibrations
    corgidrp.jit_calib_id = True
    template_recipe = json.load(open(template_filepath, "r"))
    template_recipe['drpconfig']['jit_calib_id'] = False
    recipe = walker.autogen_recipe(filelist, outputdir, template=template_recipe)
    assert recipe['steps'][3]['calibs']['NonLinearityCalibration'] != 'AUTOMATIC' 

    # pipeline setting True, and recipe says JIT. Should keep automatic calibration
    corgidrp.jit_calib_id = True
    template_recipe = json.load(open(template_filepath, "r"))
    template_recipe['drpconfig']['jit_calib_id'] = True
    recipe = walker.autogen_recipe(filelist, outputdir, template=template_recipe)
    assert recipe['steps'][3]['calibs']['NonLinearityCalibration'] == 'AUTOMATIC' 


    # clean up
    mycaldb.remove_entry(new_nonlinearity)
    mycaldb.remove_entry(new_kgain)

    corgidrp.jit_calib_id = old_setting



def test_generate_multiple_recipes():
    """
    Tests that we can generate multiple recipes when passing in a dataset
    """
    # create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)
    # Make a non-linearity correction calibration file
    input_non_linearity_filename = "nonlin_table_TVAC.txt"
    test_non_linearity_filename = input_non_linearity_filename.split(".")[0] + ".fits"
    test_non_linearity_path = os.path.join(os.path.dirname(__file__), "test_data", test_non_linearity_filename)

    dataset = mocks.create_nonlinear_dataset(test_non_linearity_path, filedir=datadir)
    # add vistype
    for frame in dataset:
        frame.pri_hdr['VISTYPE'] = "CGIVST_CAL_PUPIL_IMAGING"
        frame.pri_hdr['VISTYPE'] = "CGIVST_CAL_PUPIL_IMAGING"
    dataset.save()
    filelist = [frame.filepath for frame in dataset]

    recipes = walker.autogen_recipe(filelist, outputdir)
    # list of recipe chains
    assert len(recipes) == 2 # 1 chain for nonlin, 1 chain for k gain
    assert len(recipes[0]) == 3 # nonlin chain in 3 parts
    assert len(recipes[1]) == 2 # kgain chain in 2 parts

def test_chained_recipe_intermediate_levels():
    """
    Tests that running a chained recipe correctly marks intermediate output
    files with IM1 level using the real l2a_to_l2b_pc_1.json template, then
    verifies the next recipe in the chain can accept them.
    """
    # create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)

    # Create simulated L2a data (l2a_to_l2b_pc chain starts from L2a)
    l2a_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=2)
    fname_template = "cgi_0200001999001000{:03d}_20250415t0305102_l2a.fits"
    for i, image in enumerate(l2a_dataset):
        image.filename = fname_template.format(i)
        image.ext_hdr['DATALVL'] = "L2a"
        image.ext_hdr['ISPC'] = 1  # photon-counting mode (l2a_to_l2b_pc template)
    l2a_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l2a_dataset]

    # Load the real l2a_to_l2b_pc chain templates
    template_dir = os.path.join(os.path.dirname(walker.__file__), "recipe_templates")
    template_1 = json.load(open(os.path.join(template_dir, "l2a_to_l2b_pc_1.json"), "r"))
    template_2 = json.load(open(os.path.join(template_dir, "l2a_to_l2b_pc_2.json"), "r"))

    # Generate recipe from template 1
    recipe_1 = walker.autogen_recipe(filelist, outputdir, template=template_1)

    # Run recipe 1 (frame_select -> convert_to_electrons -> dark_subtraction -> update_to_intermediate -> save)
    output_filelist = walker.run_recipe(recipe_1)

    # Verify intermediate outputs on disk
    assert output_filelist is not None
    assert len(output_filelist) > 0
    output_dataset = data.Dataset(output_filelist)
    for frame in output_dataset:
        assert frame.ext_hdr['DATALVL'] == "IM1", (
            f"Expected DATALVL='IM1', got '{frame.ext_hdr['DATALVL']}'"
        )
        assert "_im1" in frame.filename, (
            f"Expected '_im1' in filename, got '{frame.filename}'"
        )

    # Verify chaining: recipe 2 accepts intermediate files as inputs
    recipe_2 = walker.autogen_recipe(output_filelist, outputdir, template=template_2)
    assert len(recipe_2['inputs']) > 0
    # Verify the inputs are the IM1 files
    for inp in recipe_2['inputs']:
        assert "_im1" in inp


def test_cpgs_satspots():
    """
    Tests passing in sat spot parameters from the CPGS XML into the 
    spec mode star centering function 
    """
    # create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)


    # create simulated data
    pri_hdr, ext_hdr, errhdr, dqhdr = mocks.create_default_L3_headers()
    ext_hdr['CFAMNAME'] = '3F'
    # Setup some wavelength zero-point values
    ext_hdr['WV0_X'], ext_hdr['WV0_Y'] = 38, 42
    # Add expected wavelength for a satellite spot (for UT, it could be any)
    ext_hdr['WAVLEN0'] = 753.83
    # Arbitrary number of images
    image_list = []
    for _ in range(12):
        data_2d = np.zeros([ext_hdr['NAXIS1'], ext_hdr['NAXIS2']])
        err = np.zeros_like(data_2d)
        dq = np.zeros_like(data_2d, dtype=int)
        image_list += [data.Image(
            data_or_filepath=data_2d,
            pri_hdr=pri_hdr.copy(),
            ext_hdr=ext_hdr.copy(),
            err=err,
            dq=dq)]
    l3_dataset = data.Dataset(image_list)       
    # simulate the expected CGI naming convention
    fname_template = "cgi_0200001999001000{:03d}_20250415t0305102_l3_.fits"
    for i, image in enumerate(l3_dataset):
        image.filename = fname_template.format(i)
    l3_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l3_dataset]

    # load CPGS
    CPGS_XML_filepath = os.path.join(os.path.dirname(__file__), "test_data", "CPGS_betatest_041426.xml")
    
    # create a recipe just to do spec star centering
    # use this simple saving recipe as a template
    save_recipe_path = os.path.join(os.path.dirname(__file__), "test_data", "saving_only.json")
    mini_recipe = json.load(open(save_recipe_path, 'r'))
    mini_recipe['name'] = 'spec_star_centering_test'
    mini_recipe['steps'].insert(0, { 'name' : 'find_spec_star'})
    mini_recipe['steps'][1]['keywords'] = { } # remove keywords for saving
 
    # generate recipe and run it
    # basic l2a recipe to keep things simple
    recipe = walker.walk_corgidrp(filelist, CPGS_XML_filepath, outputdir, template=mini_recipe)

    # check that the output dataset is saved to the output dir
    # filenames have not changed
    output_files = [os.path.join(outputdir, frame.filename) for frame in l3_dataset]
    output_dataset = data.Dataset(output_files)


    for frame in output_dataset:
        assert "RECIPE" in frame.ext_hdr
        # test recipe was correctly written into the header
        # do a string comparison, easiest way to check
        hdr_recipe = json.loads(frame.ext_hdr["RECIPE"])
        assert 'keywords' in hdr_recipe['steps'][0]
        assert 'r_lamD' in hdr_recipe['steps'][0]['keywords']
        assert hdr_recipe['steps'][0]['keywords']['r_lamD'] == 5.0
        assert 'phi_deg' in hdr_recipe['steps'][0]['keywords']
        assert hdr_recipe['steps'][0]['keywords']['phi_deg'] == 0.

def test_cpgs_one_satspot():
    """
    Tests if walker.py can parse CPGS XML to extract satspot info
    if just one satspot tuple is specified.
    """

    CPGS_XML_filepath = os.path.join(os.path.dirname(__file__), "test_data", "CPGS_satspot_test.xml")
    cpgs_xml = ET.parse(CPGS_XML_filepath)
    sat_spot_info = walker._get_satellite_spot_info_from_xml(cpgs_xml)
    assert sat_spot_info['num_spots'] == 1
    assert sat_spot_info['spot1_sep'] == 6.2
    assert sat_spot_info['spot1_angle'] == 45.4
    assert sat_spot_info['spot1_contrast'] == 1.7E-06
    assert sat_spot_info['spot1_filt'] == '3D'

def test_l1_to_l2b_default_calibs():
    """
    Tests that L1 to L2b processing works using only the packaged TVAC default
    calibrations, without creating any custom dummy calibration files.
    """
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    os.makedirs(outputdir, exist_ok=True)
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    os.makedirs(datadir, exist_ok=True)

    # Create simulated L1 data. The default headers have DPAMNAME='IMAGING',
    # CFAMNAME='1F', which the default TVAC flat (FPAMNAME='OPEN_12') satisfies.
    l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=2)
    fname_template = "cgi_0200001999001000{:03d}_20250415t0305102_l1_.fits"
    for i, image in enumerate(l1_dataset):
        image.filename = fname_template.format(i)
    l1_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l1_dataset]

    # Ensure the default calibrations are present and indexed in the caldb.
    caldb.initialized = False
    caldb.initialize()

    # Run l1 to l2b using only the packaged default calibrations.
    template_filepath = os.path.join(
        os.path.dirname(walker.__file__), "recipe_templates", "l1_to_l2b.json"
    )
    template_recipe = json.load(open(template_filepath, "r"))
    walker.walk_corgidrp(filelist, "", outputdir, template=template_recipe)

    # Verify that L2b output files were produced.
    output_files = sorted(glob.glob(os.path.join(outputdir, "*_l2b.fits")))
    assert len(output_files) == len(l1_dataset), (
        f"Expected {len(l1_dataset)} L2b files, found {len(output_files)}"
    )

    # Verify each output file is a valid L2b Image.
    for output_file in output_files:
        img = data.Image(output_file)
        assert img.ext_hdr["DATALVL"] == "L2b", (
            f"Expected DATALVL='L2b' in {output_file}, got {img.ext_hdr['DATALVL']!r}"
        )

def test_pc_science_analog_satspots():
    # create dirs
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)

    image_shape=(201, 201)
    bg_sigma=1.0
    bg_offset=10.0
    gaussian_fwhm=5.0
    separation=14.79
    star_center=None
    angle_offset=0
    amplitude_multiplier=100

    prihdr, exthdr, errhdr, dqhdr,biashdr = mocks.create_default_L2a_headers(arrtype="SCI")

    sci_image = mocks.create_synthetic_satellite_spot_image(
        image_shape, bg_sigma, bg_offset, gaussian_fwhm,
        separation, star_center, angle_offset,
        amplitude_multiplier=0
    )
    sci_frame = data.Image(sci_image, pri_hdr=prihdr.copy(), ext_hdr=exthdr.copy())
    sci_frame.ext_hdr["SATSPOTS"] = False
    sci_frame.ext_hdr["ISPC"] = True

    satspot_image = mocks.create_synthetic_satellite_spot_image(
                image_shape, bg_sigma, bg_offset, gaussian_fwhm,
                separation, star_center, angle_offset, amplitude_multiplier
            )
    satspot_frame = data.Image(satspot_image, pri_hdr=prihdr.copy(), ext_hdr=exthdr.copy())
    satspot_frame.ext_hdr["SATSPOTS"] = True

    for dpamname in ['IMAGING', 'PRISM3', 'POL0']:
        sci_frame.ext_hdr["DPAMNAME"] = dpamname
        visitid = sci_frame.pri_hdr["VISITID"]
        base_time = datetime.datetime.now()
        time_str = data.format_ftimeutc(base_time.isoformat())
        sci_frame.filename = f"cgi_{visitid}_{time_str}_l1_.fits"


        satspot_frame.ext_hdr["DPAMNAME"] = dpamname
        time_offset = datetime.timedelta(seconds=1000)  # Offset to avoid conflicts with science frames
        unique_time = base_time + time_offset
        time_str = data.format_ftimeutc(unique_time.isoformat())
        satspot_frame.filename = f"cgi_{visitid}_{time_str}_l1_.fits"

        all_frames = [sci_frame, satspot_frame]
        dataset = data.Dataset(all_frames)
        dataset.save(filedir=datadir)
        filelist = [frame.filepath for frame in dataset]

        templates, chained = walker.guess_template(dataset)
        assert len(templates)==2
        assert len(templates[0])==3
        assert len(templates[1])==1
        assert chained == True

        recipes = walker.autogen_recipe(filelist, outputdir)
        assert len(recipes) == 2
        assert recipes[0][0]["inputs"][0] == sci_frame.filepath
        assert recipes[1][0]["inputs"][0] == satspot_frame.filepath

        for file in filelist:
            os.remove(file)

def test_guess_template_l1_absflux_pol():
    """
    Tests that L1 ABSFLUX data with polarimetry correctly chains to l2b_to_fluxcal_factor_pol.json
    """
    test_cases = [
        ('CGIVST_CAL_ABSFLUX_FAINT', 'POL0'),
        ('CGIVST_CAL_ABSFLUX_FAINT', 'POL45'),
        ('CGIVST_CAL_ABSFLUX_BRIGHT', 'POL0'),
        ('CGIVST_CAL_ABSFLUX_BRIGHT', 'POL45'),
    ]
    for vistype, dpamname in test_cases:
        l1_dataset = mocks.create_prescan_files(arrtype="SCI", numfiles=2)
        for frame in l1_dataset:
            frame.pri_hdr['VISTYPE'] = vistype
            frame.ext_hdr['DATALVL'] = 'L1'
            frame.ext_hdr['DPAMNAME'] = dpamname

        recipe_filename, chained = walker.guess_template(l1_dataset)
        expected_chain = ["l1_to_l2a_basic.json", "l2a_to_l2b_pol.json", "l2b_to_fluxcal_factor_pol.json"]
        assert recipe_filename == expected_chain
        assert chained == True

def test_guess_template_l1_absflux_non_pol():
    """
    Tests that L1 ABSFLUX data without polarimetry still uses the regular flux calibration recipe
    """
    l1_dataset = mocks.create_prescan_files(arrtype="SCI", numfiles=9)
    for frame in l1_dataset:
        frame.pri_hdr['VISTYPE'] = 'CGIVST_CAL_ABSFLUX_FAINT'
        frame.ext_hdr['DATALVL'] = 'L1'
        frame.ext_hdr['DPAMNAME'] = 'NFOV'  # Not POL0 or POL45

    recipe_filename, chained = walker.guess_template(l1_dataset)
    expected_chain = ["l1_to_l2a_basic.json", "l2a_to_l2b.json", "l2b_to_fluxcal_factor.json"]
    assert recipe_filename == expected_chain
    assert chained == True

def test_guess_template_l1_pol_setup_dither():
    """
    Tests that L1 POL_SETUP data with dithers
    correctly chains through to l2b_to_polcal.json
    """
    test_dpamnames = ['POL0', 'POL45']

    for dpamname in test_dpamnames:
        l1_dataset = mocks.create_prescan_files(arrtype="SCI", numfiles=9)
        fsm_vals_dummy = range(len(l1_dataset))  # Dummy FSM values for dithering
        for ii, frame in enumerate(l1_dataset):
            frame.pri_hdr['VISTYPE'] = 'CGIVST_CAL_POL_SETUP'
            frame.ext_hdr['DATALVL'] = 'L1'
            frame.ext_hdr['DPAMNAME'] = dpamname
            frame.ext_hdr['FSMX'] = fsm_vals_dummy[ii] * 10.  # Assign dummy FSM values to simulate dithering
            frame.ext_hdr['FSMY'] = fsm_vals_dummy[ii] * 10.  # Assign dummy FSM values to simulate dithering
        recipe_filename, chained = walker.guess_template(l1_dataset)

        expected_chain = ["l1_to_l2a_basic.json", "l2a_to_l2b_pol.json", "l2b_to_polcal.json"]
        assert recipe_filename == expected_chain
        assert chained == True

def test_guess_template_l1_pol_setup_no_dither():
    """
    Tests that L1 POL_SETUP data with NO dithers 
    correctly chains through to l2b_to_l3_pol.json
    """
    test_dpamnames = ['POL0', 'POL45']

    for dpamname in test_dpamnames:
        l1_dataset = mocks.create_prescan_files(arrtype="SCI", numfiles=2)
        for frame in l1_dataset:
            frame.pri_hdr['VISTYPE'] = 'CGIVST_CAL_POL_SETUP'
            frame.ext_hdr['DATALVL'] = 'L1'
            frame.ext_hdr['DPAMNAME'] = dpamname
        recipe_filename, chained = walker.guess_template(l1_dataset)

        expected_chain = ["l1_to_l2a_basic.json", "l2a_to_l2b_pol.json", "l2b_to_l3_pol.json"]
        assert recipe_filename == expected_chain
        assert chained == True

def test_guess_template_l1_pol_setup_no_dither_within_tolerance():
    """
    Tests that L1 POL_SETUP data with NO dithers but with small FSM offsets within tolerance 
    correctly chains through to l2b_to_l3_pol.json
    """
    test_dpamnames = ['POL0', 'POL45']
    tol = 1e-6
    for dpamname in test_dpamnames:
        l1_dataset = mocks.create_prescan_files(arrtype="SCI", numfiles=9)
        for ii, frame in enumerate(l1_dataset):
            frame.pri_hdr['VISTYPE'] = 'CGIVST_CAL_POL_SETUP'
            frame.ext_hdr['DATALVL'] = 'L1'
            frame.ext_hdr['DPAMNAME'] = dpamname
            fsm_rand_offset = np.random.uniform(-0.5, 0.5)  # Random offset
            frame.ext_hdr['FSMX'] = fsm_rand_offset * tol  # Assign dummy FSM values to simulate dithering
            frame.ext_hdr['FSMY'] = fsm_rand_offset * tol  # Assign dummy FSM values to simulate dithering
        recipe_filename, chained = walker.guess_template(l1_dataset)

        # this chain should mimic the dither-free case, since the FSM values are within tolerance
        expected_chain = ["l1_to_l2a_basic.json", "l2a_to_l2b_pol.json", "l2b_to_l3_pol.json"]
        assert recipe_filename == expected_chain
        assert chained == True

def test_load_user_template_when_exists():
    """
    Test that user template is loaded when it exists in user_templates directory
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a user template programmatically
        user_template = {
            "name": "l1_to_l2a_basic",
            "template": True,
            "steps": [
                {"name": "prescan_biassub"},
                {"name": "discard_setup_frames"},
                {
                    "name": "detect_cosmic_rays",
                    "keywords": {"test_user_param": 42}
                },
                {"name": "correct_nonlinearity"},
                {"name": "update_to_l2a"},
                {"name": "save"}
            ]
        }

        # Write template to temp directory
        template_path = os.path.join(tmpdir, "l1_to_l2a_basic.json")
        with open(template_path, 'w') as f:
            json.dump(user_template, f)

        # Load template
        template, loaded_path, is_user_template = walker._load_recipe_template(
            "l1_to_l2a_basic.json", user_templates_dir=tmpdir
        )

        # Verify user template was loaded
        assert is_user_template == True
        assert tmpdir in loaded_path
        assert template['name'] == "l1_to_l2a_basic"

        # Verify user-specific parameter is present
        detect_cr_step = next(s for s in template['steps'] if s['name'] == 'detect_cosmic_rays')
        assert 'test_user_param' in detect_cr_step['keywords']
        assert detect_cr_step['keywords']['test_user_param'] == 42

def test_fallback_to_default_when_user_missing():
    """
    Test that default template is loaded when user template doesn't exist
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        # Empty temp directory - template doesn't exist here
        # Load template that doesn't exist in tmpdir (should fall back to default)
        template, template_path, is_user_template = walker._load_recipe_template(
            "l2a_to_l2b.json", user_templates_dir=tmpdir
        )

        # Verify default template was loaded
        assert is_user_template == False
        assert "recipe_templates" in template_path
        assert template['name'] == "l2a_to_l2b"

def test_template_not_found_raises_error():
    """
    Test that FileNotFoundError is raised when template not in user or default
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(FileNotFoundError) as exc_info:
            walker._load_recipe_template("nonexistent_template.json", user_templates_dir=tmpdir)

        assert "not found" in str(exc_info.value).lower()
        assert "nonexistent_template.json" in str(exc_info.value)

def test_validation_mode_matching_structure():
    """
    Test that validation passes when user template has matching structure
    """
    # Create mock templates with matching structure
    user_template = {
        'name': 'test',
        'steps': [
            {'name': 'step1'},
            {'name': 'step2'},
            {'name': 'step3'}
        ]
    }
    default_template = {
        'name': 'test',
        'steps': [
            {'name': 'step1'},
            {'name': 'step2'},
            {'name': 'step3'}
        ]
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        # Write template to temp directory
        default_template_path = os.path.join(tmpdir, "test_template.json")
        with open(default_template_path, 'w') as f:
            json.dump(default_template, f)
        # Save original setting
        original_enforce = corgidrp.enforce_template_structure
    
        try:
            corgidrp.enforce_template_structure = True
            # Should not raise
            walker._validate_template_structure(user_template, default_template_path, "test.json")
        finally:
            corgidrp.enforce_template_structure = original_enforce

def test_validation_mode_mismatched_structure_raises():
    """
    Test that validation raises ValueError when structures don't match
    """
    # Create mock templates with different structures
    user_template = {
        'name': 'test',
        'steps': [
            {'name': 'step1'},
            {'name': 'step3'},  # Missing step2
            {'name': 'step2'}   # Wrong order
        ]
    }
    default_template = {
        'name': 'test',
        'steps': [
            {'name': 'step1'},
            {'name': 'step2'},
            {'name': 'step3'}
        ]
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        # Write template to temp directory
        default_template_path = os.path.join(tmpdir, "test_template.json")
        with open(default_template_path, 'w') as f:
            json.dump(default_template, f)
        # Save original setting
        original_enforce = corgidrp.enforce_template_structure
    
        try:
            corgidrp.enforce_template_structure = True
            with pytest.raises(ValueError) as exc_info:
                walker._validate_template_structure(user_template, default_template_path, "test.json")
    
            error_msg = str(exc_info.value)
            assert "different step structure" in error_msg.lower()
            assert "test.json" in error_msg
        finally:
            corgidrp.enforce_template_structure = original_enforce

def test_validation_mode_disabled_allows_mismatch():
    """
    Test that validation is skipped when enforce_template_structure=False
    """
    # Create mock templates with different structures
    user_template = {
        'name': 'test',
        'steps': [
            {'name': 'step1'},
            {'name': 'step3'}
        ]
    }
    default_template = {
        'name': 'test',
        'steps': [
            {'name': 'step1'},
            {'name': 'step2'},
            {'name': 'step3'}
        ]
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        # Write template to temp directory
        default_template_path = os.path.join(tmpdir, "test_template.json")
        with open(default_template_path, 'w') as f:
            json.dump(default_template, f)
            
        # Save original setting
        original_enforce = corgidrp.enforce_template_structure
    
        try:
            corgidrp.enforce_template_structure = False
            # Should not raise even with mismatched structure
            walker._validate_template_structure(user_template, default_template_path, "test.json")
        finally:
            corgidrp.enforce_template_structure = original_enforce

def test_user_template_in_autogen_recipe():
    """
    Test that autogen_recipe correctly uses user templates and adds RECIPE_SRC
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a user template programmatically
        user_template = {
            "name": "l1_to_l2a_basic",
            "template": True,
            "process_in_chunks": True,
            "drpconfig": {"track_individual_errors": False},
            "inputs": [],
            "outputdir": "",
            "steps": [
                {
                    "name": "prescan_biassub",
                    "calibs": {"DetectorNoiseMaps": "AUTOMATIC,OPTIONAL"},
                    "keywords": {"return_full_frame": False, "dataset_copy": False}
                },
                {
                    "name": "discard_setup_frames",
                    "keywords": {"keywords_to_check": ["ISACQ"]}
                },
                {
                    "name": "detect_cosmic_rays",
                    "calibs": {"DetectorParams": "AUTOMATIC", "KGain": "AUTOMATIC, OPTIONAL"},
                    "keywords": {"dataset_copy": False, "test_user_param": 42}
                },
                {
                    "name": "correct_nonlinearity",
                    "calibs": {"NonLinearityCalibration": "AUTOMATIC"}
                },
                {"name": "update_to_l2a"},
                {"name": "save"}
            ]
        }

        # Write template to temp directory
        template_path = os.path.join(tmpdir, "l1_to_l2a_basic.json")
        with open(template_path, 'w') as f:
            json.dump(user_template, f)

        # Create simulated data
        datadir = os.path.join(os.path.dirname(__file__), "simdata")
        if not os.path.exists(datadir):
            os.mkdir(datadir)

        l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=2)
        for frame in l1_dataset:
            frame.pri_hdr['VISTYPE'] = 'CGIVST_OBS_CORIMG'
            frame.ext_hdr['DATALVL'] = 'L1'
        l1_dataset.save(filedir=datadir)
        filelist = [frame.filepath for frame in l1_dataset]

        # Save original setting
        original_user_templates = corgidrp.user_templates_dir

        try:
            # Temporarily set user_templates_dir
            corgidrp.user_templates_dir = tmpdir

            # Create output directory
            outputdir = os.path.join(os.path.dirname(__file__), "test_user_template_output")
            if not os.path.exists(outputdir):
                os.mkdir(outputdir)

            # Generate recipe
            recipe = walker.autogen_recipe(filelist, outputdir, template="l1_to_l2a_basic.json")

            # Verify RECIPE_SRC is present and points to user template
            assert 'RECIPE_SRC' in recipe
            assert tmpdir in recipe['RECIPE_SRC']

            # Verify user-specific parameter is in the recipe
            detect_cr_step = next(s for s in recipe['steps'] if s['name'] == 'detect_cosmic_rays')
            assert 'test_user_param' in detect_cr_step['keywords']

            # Clean up
            shutil.rmtree(outputdir, ignore_errors=True)

        finally:
            corgidrp.user_templates_dir = original_user_templates

def test_user_template_wrong_name_loads_without_validation():
    """
    User template with non-existent default name loads fine when validation disabled.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        wrong_template = {
            "name": "nonexistent_recipe",
            "template": True,
            "inputs": [],
            "outputdir": "",
            "drpconfig": {},
            "steps": [{"name": "save"}]
        }
        template_path = os.path.join(tmpdir, "nonexistent_recipe.json")
        with open(template_path, 'w') as f:
            json.dump(wrong_template, f)

        template, loaded_path, is_user = walker._load_recipe_template(
            "nonexistent_recipe.json", user_templates_dir=tmpdir
        )
        assert is_user == True
        assert template['name'] == "nonexistent_recipe"


def test_user_template_wrong_name_rejected_with_validation():
    """
    User template with non-existent default name raises FileNotFoundError
    when enforce_template_structure=True.
    """
    original_enforce = corgidrp.enforce_template_structure
    original_user_templates = corgidrp.user_templates_dir

    try:
        corgidrp.enforce_template_structure = True

        with tempfile.TemporaryDirectory() as tmpdir:
            wrong_template = {
                "name": "nonexistent_recipe",
                "template": True,
                "inputs": [],
                "outputdir": "",
                "drpconfig": {},
                "steps": [{"name": "save"}]
            }
            template_path = os.path.join(tmpdir, "nonexistent_recipe.json")
            with open(template_path, 'w') as f:
                json.dump(wrong_template, f)

            datadir = os.path.join(os.path.dirname(__file__), "simdata")
            os.makedirs(datadir, exist_ok=True)
            l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=1)
            l1_dataset[0].filename = "test_l1_.fits"
            l1_dataset.save(filedir=datadir)
            filelist = [l1_dataset[0].filepath]

            outputdir = os.path.join(os.path.dirname(__file__), "test_output")
            os.makedirs(outputdir, exist_ok=True)

            corgidrp.user_templates_dir = tmpdir

            with pytest.raises(FileNotFoundError) as exc_info:
                walker.autogen_recipe(filelist, outputdir, template="nonexistent_recipe.json")

            assert "nonexistent_recipe.json" in str(exc_info.value)
            assert "default" in str(exc_info.value).lower()

    finally:
        corgidrp.enforce_template_structure = original_enforce
        corgidrp.user_templates_dir = original_user_templates


def test_set_recipe_header():
    """
    Tests that _set_recipe_header correctly writes RECIPE, RECIPE2, NRECIPES
    for chained recipes, based solely on its recipe/prev_recipes arguments.

    _set_recipe_header is intentionally stateless: it never reads recipe
    history back out of frame.ext_hdr. It can be called more than once for
    the same recipe/prev_recipes within a single run_recipe execution (e.g.
    once up front, and again for each "calibs" step once calibrations are
    resolved -- see test_jit_calibs), including on different frame/Image
    objects derived from one another as steps run; each call must be a
    deterministic function of its arguments alone so repeated calls don't
    duplicate entries. Preserving cross-call history (from an earlier,
    separate run_recipe invocation) is run_recipe's job, done once up front
    via _read_prior_recipe_history -- see test_run_recipe_preserves_prior_chain_headers.
    """
    recipe0 = {"name": "recipe_zero", "inputs": ["a.fits"], "steps": []}
    recipe1 = {"name": "recipe_one", "inputs": [], "steps": []}
    stale = {"name": "stale", "inputs": ["z.fits"], "steps": []}

    # Frame carries stale RECIPE2/RECIPE3 from some earlier, unrelated write
    # (simulating what a fresh object inherited from a prior step might look
    # like); _set_recipe_header must not read that as history to preserve --
    # only prev_recipes is authoritative.
    pri_hdr, ext_hdr = mocks.create_default_L1_headers()
    ext_hdr['RECIPE'] = json.dumps(stale)
    ext_hdr['RECIPE2'] = json.dumps(stale)
    ext_hdr['RECIPE3'] = json.dumps(stale)
    ext_hdr['NRECIPES'] = 3
    frame = data.Image(np.zeros((4, 4)), pri_hdr=pri_hdr, ext_hdr=ext_hdr)

    walker._set_recipe_header(frame, recipe1, prev_recipes=[recipe0])
    assert json.loads(frame.ext_hdr['RECIPE']) == recipe0, "RECIPE should hold first recipe in chain"
    assert json.loads(frame.ext_hdr['RECIPE2']) == recipe1, "RECIPE2 should hold second recipe in chain"
    assert frame.ext_hdr['NRECIPES'] == 2, "NRECIPES should reflect the chain length"
    assert 'RECIPE3' not in frame.ext_hdr, "Stale RECIPE3 not covered by prev_recipes should be cleared"

    # Calling it again for the same recipe/prev_recipes -- as happens once
    # per "calibs" step under jit_calib_id, potentially on a freshly derived
    # object that already inherited RECIPE/RECIPE2 from the call above --
    # must be idempotent, not append/duplicate.
    walker._set_recipe_header(frame, recipe1, prev_recipes=[recipe0])
    assert json.loads(frame.ext_hdr['RECIPE']) == recipe0
    assert json.loads(frame.ext_hdr['RECIPE2']) == recipe1
    assert frame.ext_hdr['NRECIPES'] == 2, "Repeated call for the same recipe should not duplicate entries"
    assert 'RECIPE3' not in frame.ext_hdr

    # Standalone recipe: just RECIPE, no RECIPE2/NRECIPES, regardless of what
    # was already in the header.
    walker._set_recipe_header(frame, recipe0)
    assert json.loads(frame.ext_hdr['RECIPE']) == recipe0
    assert 'RECIPE2' not in frame.ext_hdr
    assert 'NRECIPES' not in frame.ext_hdr


def test_read_prior_recipe_history():
    """
    Tests that _read_prior_recipe_history correctly reads back a recipe chain
    recorded in a saved FITS file's header, and returns an empty list when
    there's no (valid) recipe history to read.
    """
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    os.makedirs(datadir, exist_ok=True)

    old0 = {"name": "old_zero", "inputs": ["z.fits"], "steps": []}
    old1 = {"name": "old_one", "inputs": [], "steps": []}

    # File with a real 2-recipe chain recorded
    dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=1)
    image = dataset[0]
    image.filename = "cgi_priorhistory_l2a.fits"
    image.ext_hdr['RECIPE'] = json.dumps(old0)
    image.ext_hdr['RECIPE2'] = json.dumps(old1)
    image.ext_hdr['NRECIPES'] = 2
    dataset.save(filedir=datadir)
    history = walker._read_prior_recipe_history(image.filepath)
    assert history == [old0, old1]

    # Freshly mocked file: RECIPE is just the 'Mock' placeholder, not real JSON
    dataset2 = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=1)
    dataset2[0].filename = "cgi_nohistory_l2a.fits"
    dataset2.save(filedir=datadir)
    assert walker._read_prior_recipe_history(dataset2[0].filepath) == []


def test_run_recipe_preserves_prior_chain_headers():
    """
    Tests that run_recipe preserves RECIPE / RECIPE2 / NRECIPES inherited from
    a prior, separate processing chain when a new recipe starts from those
    files, appending the new recipe rather than deleting the old history.
    """
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    os.makedirs(datadir, exist_ok=True)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    os.makedirs(outputdir, exist_ok=True)

    # Create L2a files whose headers simulate the output of a previous 2-recipe chain
    l2a_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=2)
    fname_template = "cgi_stalehdr_{:03d}_l2a.fits"
    prior_recipe = {"name": "old_recipe", "inputs": [], "steps": []}
    for i, image in enumerate(l2a_dataset):
        image.filename = fname_template.format(i)
        image.ext_hdr['DATALVL'] = "L2a"
        image.ext_hdr['RECIPE'] = json.dumps(prior_recipe)
        image.ext_hdr['RECIPE2'] = json.dumps(prior_recipe)
        image.ext_hdr['NRECIPES'] = 2
    l2a_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l2a_dataset]

    # Minimal recipe with only a save step (no calibration required)
    recipe = {
        "name": "test_history_preserved",
        "template": False,
        "inputs": filelist,
        "outputdir": outputdir,
        "drpconfig": {},
        "steps": [{"name": "save"}]
    }

    output_filelist = walker.run_recipe(recipe, save_recipe_file=False)
    assert output_filelist is not None

    output_dataset = data.Dataset(output_filelist)
    for frame in output_dataset:
        assert json.loads(frame.ext_hdr['RECIPE']) == prior_recipe, "Prior RECIPE history should be preserved"
        assert json.loads(frame.ext_hdr['RECIPE2']) == prior_recipe, "Prior RECIPE2 history should be preserved"
        assert 'RECIPE3' in frame.ext_hdr, "New recipe should be appended as RECIPE3"
        current = json.loads(frame.ext_hdr['RECIPE3'])
        assert current['name'] == 'test_history_preserved'
        assert frame.ext_hdr['NRECIPES'] == 3


def test_run_recipe_ram_heavy_preserves_inputs():
    """
    End-to-end test (via run_recipe) that RAM-heavy mode preserves the actual
    recipe -- including the real input filenames -- across the frames it
    processes: the last frame (by input order) stores the full input
    filename list inline, and every other frame stores a compact pointer to
    that file instead of repeating the list, matching what _set_recipe_header
    does when called directly (see test_set_recipe_header_ram_heavy).
    """
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    os.makedirs(datadir, exist_ok=True)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    os.makedirs(outputdir, exist_ok=True)

    # Three L1 files with distinct, strictly ascending SCTSRT so which frame
    # is "last" (and becomes the anchor) is unambiguous.
    l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=3)
    fname_template = "cgi_ramheavy_{:03d}_l1.fits"
    base_time = datetime.datetime(2026, 1, 1)
    for i, image in enumerate(l1_dataset):
        image.filename = fname_template.format(i)
        image.ext_hdr['SCTSRT'] = (base_time + datetime.timedelta(seconds=i)).isoformat()
    l1_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l1_dataset]

    recipe = {
        "name": "test_ram_heavy_inputs",
        "template": False,
        "ram_heavy": True,
        "inputs": filelist,
        "outputdir": outputdir,
        "drpconfig": {},
        "steps": [{"name": "save", "keywords": {"ram_heavy_save": True}}]
    }

    output_filelist = walker.run_recipe(recipe, save_recipe_file=False)
    assert output_filelist is not None
    assert len(output_filelist) == 3

    output_dataset = data.Dataset(output_filelist)
    # Frames come back out in the same order they went in (no sorting step ran).
    last_filepath = filelist[-1]
    n_full, n_pointer = 0, 0
    for frame, orig_filepath in zip(output_dataset, filelist):
        stored = json.loads(frame.ext_hdr['RECIPE'])
        assert stored['name'] == 'test_ram_heavy_inputs'
        if orig_filepath == last_filepath:
            assert stored['inputs'] == filelist, "Last input frame should retain the full input filename list"
            n_full += 1
        else:
            assert stored['inputs'] == "See RECIPE header value in {0}".format(last_filepath), \
                "Non-last frames should point at the file holding the full input list, not repeat it"
            n_pointer += 1
    assert n_full == 1, "Exactly one frame (the anchor) should hold the full recipe"
    assert n_pointer == 2

    # Make sure that the walker's own helper function also correcgtly finds the input data
    anchor_output = [f for f, orig in zip(output_dataset, filelist) if orig == last_filepath][0]
    history = walker._read_prior_recipe_history(anchor_output.filepath)
    assert len(history) == 1
    assert history[0]['inputs'] == filelist


def test_run_recipe_chain_ram_heavy_first():
    """
    End-to-end test (via run_recipe, chained the way walk_corgidrp chains
    recipes -- calling run_recipe once per recipe, threading the same recipe
    dicts through as prev_recipes) where the *first* recipe in the chain is
    RAM-heavy. Checks that recipe0's real input filenames, and its compact
    pointer, both survive being folded into RECIPE/RECIPE2 by the second
    (non-RAM-heavy) recipe's run -- and that the pointer resolves to
    recipe0's actual anchor output file, which itself really does hold the
    full recipe0 (unlike a standalone RAM-heavy run with no downstream step
    to resolve "_recipe_anchor" -- see test_run_recipe_ram_heavy_preserves_inputs).
    """
    datadir = os.path.join(os.path.dirname(__file__), "simdata")
    os.makedirs(datadir, exist_ok=True)
    outputdir = os.path.join(os.path.dirname(__file__), "walker_output")
    os.makedirs(outputdir, exist_ok=True)

    # Three L1 files with distinct, strictly ascending SCTSRT so which frame
    # is "last" (and becomes the anchor) is unambiguous.
    l1_dataset = mocks.create_prescan_files(filedir=datadir, arrtype="SCI", numfiles=3)
    fname_template = "cgi_ramheavychain_{:03d}_l1.fits"
    base_time = datetime.datetime(2026, 1, 2)
    for i, image in enumerate(l1_dataset):
        image.filename = fname_template.format(i)
        image.ext_hdr['SCTSRT'] = (base_time + datetime.timedelta(seconds=i)).isoformat()
    l1_dataset.save(filedir=datadir)
    filelist = [frame.filepath for frame in l1_dataset]

    recipe0 = {
        "name": "ram_heavy_chain_recipe0",
        "template": False,
        "ram_heavy": True,
        "inputs": filelist,
        "outputdir": outputdir,
        "drpconfig": {},
        "steps": [{"name": "save", "keywords": {"ram_heavy_save": True}}]
    }
    recipe0_pristine = copy.deepcopy(recipe0)  # baseline before run_recipe mutates in "_recipe_anchor"

    # Recipe 0: standalone, RAM-heavy -- same as test_run_recipe_ram_heavy_preserves_inputs.
    output_filelist0 = walker.run_recipe(recipe0, save_recipe_file=False)
    assert output_filelist0 is not None and len(output_filelist0) == 3

    # Recipe 1: a second, ordinary (non-RAM-heavy) recipe chained onto recipe0's
    # outputs, the way walk_corgidrp calls run_recipe(recipe, prev_recipes=recipes[:i]).
    recipe1 = {
        "name": "chain_recipe1",
        "template": False,
        "inputs": output_filelist0,
        "outputdir": outputdir,
        "drpconfig": {},
        "steps": [{"name": "save", "keywords": {"suffix": "s2"}}]
    }
    output_filelist1 = walker.run_recipe(recipe1, save_recipe_file=False, prev_recipes=[recipe0])
    assert output_filelist1 is not None and len(output_filelist1) == 3

    output_dataset1 = data.Dataset(output_filelist1)
    last_input_filepath = filelist[-1]
    n_full, n_pointer = 0, 0
    for frame, orig_input_filepath in zip(output_dataset1, filelist):
        assert frame.ext_hdr['NRECIPES'] == 2

        stored_recipe1 = json.loads(frame.ext_hdr['RECIPE2'])
        assert stored_recipe1 == recipe1, "The second, non-RAM-heavy recipe is always stored in full"

        stored_recipe0 = json.loads(frame.ext_hdr['RECIPE'])
        assert stored_recipe0['name'] == 'ram_heavy_chain_recipe0'
        if orig_input_filepath == last_input_filepath:
            assert stored_recipe0['inputs'] == filelist, \
                "recipe0's real input filenames should survive chaining into RECIPE on the anchor frame"
            n_full += 1
        else:
            # By the time recipe1 runs, recipe0's "_recipe_anchor" has already
            # been resolved to its real output file (set inside recipe0's own
            # "save" step) -- so the pointer here should name that actual,
            # readable output file rather than falling back to the raw input.
            anchor_output_filepath = recipe0.get("_recipe_anchor")
            assert anchor_output_filepath is not None
            assert stored_recipe0['inputs'] == "See RECIPE header value in {0}".format(anchor_output_filepath), \
                "Non-anchor frames should point at recipe0's resolved output anchor, not repeat its input list"
            n_pointer += 1
    assert n_full == 1, "Exactly one frame (the anchor) should hold recipe0's full input list"
    assert n_pointer == 2

    # Make sure that the walker's own helper function also correcgtly finds the input data
    history = walker._read_prior_recipe_history(recipe0["_recipe_anchor"])
    assert len(history) == 1
    assert history[0]['name'] == recipe0_pristine['name']
    assert history[0]['inputs'] == filelist


def _temporal_recipe(tmp_path, level):
    """Prepare five native FITS exposures with a transient in the middle frame.

    Args:
        tmp_path (pathlib.Path): Directory for recipe inputs and outputs.
        level (str): L1 after bias subtraction and spatial masking, or L3.

    Returns:
        dict: Walker recipe with the temporal step enabled.
    """
    headers = mocks.create_default_L1_headers() if level == "L1" else mocks.create_default_L3_headers()
    primary, science = headers[:2]
    science.update(EMGAIN_C=100., EMGAIN_A=100., LSAMNAME="OPEN")
    inputs = []
    for index in range(5):
        pixels = np.full((8, 8), 10. + index)
        pixels[4, 4] += 20.  # A persistent feature that spatial interpolation would erase.
        image = data.Image(pixels, pri_hdr=primary.copy(), ext_hdr=science.copy(), err=np.ones_like(pixels))
        if level == "L1":
            image.ext_hdr.update(KGAINPAR=8.7, SAT_DN=11000.)
            image.add_extension_hdu("BIAS", data=np.arange(8.) + 1200.)
        if index == 2:
            image.data[4, 4] = 300.
            image.dq[1, 1] = 32 | 128  # Previously flagged saturated cosmic ray.
        image.save(filedir=str(tmp_path), filename=f"frame_{index}.fits")
        inputs.append(image.filepath)
    (tmp_path / "output").mkdir()
    return {
        "name": "temporal_cr", "inputs": inputs, "outputdir": str(tmp_path / "output"),
        "process_in_chunks": True, "drpconfig": {"chunk_size": 5},
        "steps": [{"name": "detect_cosmic_rays_temporal",
                   "keywords": {"min_frames": 5, "min_valid": 4, "cosm_tail": 2}}],
    }


@pytest.mark.parametrize("level", ["L1", "L3"])
def test_temporal_cr_recipe(tmp_path, level):
    """Check saved masks, L1 metadata and L3 interpolation.

    Args:
        tmp_path (pathlib.Path): Temporary recipe directory.
        level (str): L1 or L3.
    """
    recipe = _temporal_recipe(tmp_path, level)
    if level == "L3":
        recipe["steps"].append({"name": "replace_bad_pixels",
                                "keywords": {"method": "temporal", "min_donors": 4}})
    recipe["steps"].append({"name": "save"})
    hit = data.Image(walker.run_recipe(recipe, save_recipe_file=False)[2])
    assert hit.ext_hdr["DATALVL"] == level
    assert json.loads(hit.ext_hdr["RECIPE"])["steps"] == recipe["steps"]
    assert hit.dq[1, 1] == 32 | 128
    np.testing.assert_array_equal(hit.dq[4, 3:8], [0, 128, 128, 128, 0])
    if level == "L1":
        assert hit.data[4, 4] == 300.
        assert hit.ext_hdr["SAT_DN"] == 11000.
        np.testing.assert_array_equal(hit.hdu_list["BIAS"].data, np.arange(8.) + 1200.)
    else:
        assert hit.data[4, 4] == 32.  # Temporal median at the persistent feature.


@pytest.mark.parametrize("ram_heavy", [False, True])
@pytest.mark.parametrize("step_name", ["detect_cosmic_rays_temporal", "replace_bad_pixels"])
def test_temporal_requires_full_stack_before_any_step(tmp_path, ram_heavy, step_name):
    """Reject split stacks and header-only inputs unless the step is skipped.

    Args:
        tmp_path (pathlib.Path): Temporary recipe directory.
        ram_heavy (bool): Use headers only if true, otherwise split the stack.
        step_name (str): Temporal step to run on its own.
    """
    recipe = _temporal_recipe(tmp_path, "L3")
    if step_name == "replace_bad_pixels":
        recipe["steps"] = [{"name": step_name, "keywords": {"method": "temporal"}}]
    recipe.update(ram_heavy=ram_heavy, process_in_chunks=not ram_heavy, drpconfig={"chunk_size": 2})
    recipe["steps"].insert(0, {"name": "save", "keywords": {"ram_heavy_save": ram_heavy}})
    with pytest.raises(ValueError, match=f"{step_name} requires the full input stack"):
        walker.run_recipe(recipe, save_recipe_file=False)
    assert not os.listdir(recipe["outputdir"])
    recipe["steps"][1]["skip"] = True
    assert len(walker.run_recipe(recipe, save_recipe_file=False)) == len(recipe["inputs"])


if __name__ == "__main__":#
    test_l1_to_l2b_default_calibs()
    test_autoreducing()
    test_auto_template_identification()
    test_saving()
    test_skip_missing_calib()
    test_skip_missing_optional_calib()
    test_jit_calibs()
    test_generate_multiple_recipes()
    test_chained_recipe_intermediate_levels()
    test_cpgs_satspots()
    test_cpgs_one_satspot()
    test_pc_science_analog_satspots()
    test_guess_template_l1_absflux_pol()
    test_guess_template_l1_absflux_non_pol()
    test_guess_template_l1_pol_setup_dither()
    test_guess_template_l1_pol_setup_no_dither()
    test_guess_template_l1_pol_setup_no_dither_within_tolerance()
    test_load_user_template_when_exists()
    test_fallback_to_default_when_user_missing()
    test_template_not_found_raises_error()
    test_validation_mode_matching_structure()
    test_validation_mode_mismatched_structure_raises()
    test_validation_mode_disabled_allows_mismatch()
    test_user_template_in_autogen_recipe()
    test_user_template_wrong_name_loads_without_validation()
    test_user_template_wrong_name_rejected_with_validation()
    test_set_recipe_header()
    test_read_prior_recipe_history()
    test_run_recipe_preserves_prior_chain_headers()
    test_run_recipe_ram_heavy_preserves_inputs()
    test_run_recipe_chain_ram_heavy_first()

