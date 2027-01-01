import argparse
import os
import numpy as np
import astropy.time as time
from astropy.io import fits

from glob import glob

import corgidrp
import corgidrp.data as data
import corgidrp.mocks as mocks
import corgidrp.walker as walker
import corgidrp.caldb as caldb
import corgidrp.check as check


thisfile_dir = os.path.dirname(__file__) # this file's folder

def car119_check(input_path, output_path):
    """Run CAR119 re-processing for HOWFSC.

    Args:
        input_path (str or path): Path to the directory holding the data.
        output_path (str or path): Path for test output files.
    """

    # figure out paths for both II&T and DRP runs, assuming everything is located in the same relative location as in the TVAC Box drive
    l1_datadir1 = r'C:\Users\kjl0025\Northwestern University\Roman Coronagraph Data Share - CAR_119.2\L1' #os.path.join(input_path, "L1s", "V0112901001002001001")
    l1_datadir2 = r'E:\CAR119_Darks\CAR119\commissioning_L1'#os.path.join(input_path, "L1s", "V0112901001001001001")

    # define the raw science data to process
    l1_filelist2 = glob(os.path.join(l1_datadir2,"*.fits"))
    l1_filelist1 = glob(os.path.join(l1_datadir1,'**', "*.fits"), recursive=True)
    l1_filelist = l1_filelist1 + l1_filelist2

    main_output_dir = os.path.join(output_path, 'car119_inflectionCR_varweights')#"car119_output")
    if not os.path.exists(main_output_dir):
        os.makedirs(main_output_dir)
    #analog_output_dir = os.path.join(main_output_dir, "analog")
    #if not os.path.exists(analog_output_dir):
    #    os.makedirs(analog_output_dir)
    # delete contents of analog_output_dir
    # for f in glob(os.path.join(analog_output_dir, "*")):
    #     os.remove(f)

    
    # Initialize a connection to the calibration database
    # tmp_caldb_csv = os.path.join(corgidrp.config_folder, 'tmp_car119_caldb.csv')
    # corgidrp.caldb_filepath = tmp_caldb_csv
    # # remove any existing caldb file so that CalDB() creates a new one
    # if os.path.exists(corgidrp.caldb_filepath):
    #     os.remove(tmp_caldb_csv)
    # this_caldb = caldb.CalDB() # connection to cal DB

    ####### Run the DRP walker
    template1 = "l1_to_l2a_noisemap_1.json"
    template2 = "l1_to_l2a_noisemap_2.json"
    #walker.walk_corgidrp(l1_analog_filelist, "", analog_output_dir, template=analog_template)
    #walker.walk_corgidrp(l1_filelist, "", main_output_dir, template=template1)
    files2 = glob(os.path.join(main_output_dir, "*im1.fits"))
    walker.walk_corgidrp(files2, "", main_output_dir, template=template2)
    # # remove temporary caldb file
    # if os.path.exists(tmp_caldb_csv):
    #     os.remove(tmp_caldb_csv)

if __name__ == "__main__":
    # Use arguments to run the test. Users can then write their own scripts
    # that call this script with the correct arguments and they do not need
    # to edit the file. The arguments use the variables in this file as their
    # defaults allowing the user to edit the file if that is their preferred
    # workflow.
    #e2edata_dir = '/home/jwang/Desktop/CGI_TVAC_Data/'
    input_datadir = r'E:\CAR119_Darks\CAR119\commissioning_119_output'# '/Users/kevinludwick/Documents/Roman commissioning/CAR126_analysis'
    outputdir = input_datadir

    ap = argparse.ArgumentParser(description="run the l2a->l2a_noisemap end-to-end test")
    ap.add_argument("-d", "--input_datadir", default=input_datadir,
                    help="Path to CGI_TVAC_Data Folder [%(default)s]")
    ap.add_argument("-o", "--outputdir", default=outputdir,
                    help="directory to write results to [%(default)s]")
    args = ap.parse_args()
    
    input_datadir = args.input_datadir
    outputdir = args.outputdir

    car119_check(input_datadir, outputdir)