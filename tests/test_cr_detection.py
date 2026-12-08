from astropy.io import fits
import os

import corgidrp.data as data
import corgidrp.mocks as mocks
from corgidrp.mocks import get_pol_image_centers
from corgidrp.l1_to_l2a import detect_cosmic_rays, remove_sat_images
from corgidrp.detector import find_plateaus, calc_sat_fwc, detector_areas, cr_tail_length
from corgidrp.data import Image, Dataset
from corgidrp.spec import read_cent_wave

import numpy as np
from astropy.time import Time
from pathlib import Path
from scipy.ndimage import median_filter
from pytest import approx

from collections import Counter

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

pri_hdr, ext_hdr, errhdr, dqhdr = mocks.create_default_calibration_product_headers()
non_linearity_correction = data.NonLinearityCalibration(tvac_nonlin_data,pri_hdr=pri_hdr,ext_hdr=ext_hdr,input_dataset = dummy_dataset)
non_linearity_correction.save(filename = nonlin_fits_filepath)

# Make a dummy kgain calibration file
kgain = 8.7
k_gain = data.KGain(kgain, pri_hdr = pri_hdr, ext_hdr = ext_hdr, input_dataset = dummy_dataset)

# Metadata code from https://github.com/roman-corgi/cgi_iit_drp/blob/main/proc_cgi_frame_NTR/proc_cgi_frame/read_metadata.py

class ReadMetadataException(Exception):
    """Exception class for read_metadata module."""

# Set up to allow the metadata.yaml in the repo be the default
here = Path(os.path.dirname(os.path.abspath(__file__)))
meta_path = Path(here,'test_data','metadata.yaml')

class Metadata(object):
    """ II&T pipeline class to store metadata.

    B Nemati and S Miller - UAH - 03-Aug-2018

    Args:
        meta_path (str): Full path of metadta yaml.

    """

    def __init__(self, meta_path=meta_path):
        self.meta_path = meta_path

        #self.data = self.get_data()
        # self.frame_rows = self.data['frame_rows']
        # self.frame_cols = self.data['frame_cols']
        # self.geom = self.data['geom']

    ### not actually used here, so comment it out to avoid having to require yaml as an import
    # def get_data(self):
    #     """Read yaml data into dictionary.

    #     Returns:
    #         data (dict): Metadata dictionary.
    #     """
    #     with open(self.meta_path, 'r') as stream:
    #         data = yaml.safe_load(stream)
    #     return data

    def slice_section(self, frame, key):
        """Slice 2d section out of frame.

        Args:
            frame (array_like):
                Full frame consistent with size given in frame_rows, frame_cols.
            key (str):
                Keyword referencing section to be sliced; must exist in geom.

        Returns:
            section (array_like): Section of frame
        """
        rows, cols, r0c0 = self._unpack_geom(key)

        section = frame[r0c0[0]:r0c0[0]+rows, r0c0[1]:r0c0[1]+cols]
        if section.size == 0:
            raise ReadMetadataException('Corners invalid')
        return section

    def _unpack_geom(self, key):
        """Safely check format of geom sub-dictionary and return values.

        Args:
            key (str): Keyword referencing section to be sliced; must exist in geom.

        Returns:
            rows (int): Number of rows in section.
            cols (int): Number of columns in section.
            r0c0 (tuple): Initial row and column of section.
        """
        coords = self.geom[key]
        rows = coords['rows']
        cols = coords['cols']
        r0c0 = coords['r0c0']

        return rows, cols, r0c0

    #added in from MetadataWrapper
    def _imaging_area_geom(self):
        """Return geometry of imaging area in reference to full frame.

        Returns:
            rows_im (int): Number of rows corresponding to image frame.
            cols_im (int): Number of columns in section.
            r0c0_im (tuple): Initial row and column of section.
        """

        _, cols_pre, _ = self._unpack_geom('prescan')
        _, cols_serial_ovr, _ = self._unpack_geom('serial_overscan')
        rows_parallel_ovr, _, _ = self._unpack_geom('parallel_overscan')
        #_, _, r0c0_image = self._unpack_geom('image')
        fluxmap_rows, _, r0c0_image = self._unpack_geom('image')

        rows_im = self.frame_rows - rows_parallel_ovr
        cols_im = self.frame_cols - cols_pre - cols_serial_ovr
        r0c0_im = r0c0_image.copy()
        r0c0_im[0] = r0c0_im[0] - (rows_im - fluxmap_rows)

        return rows_im, cols_im, r0c0_im

    def imaging_slice(self, frame):
        """Select only the real counts from full frame and exclude virtual.

        Use this to transform mask and embed from acting on the full frame to
        acting on only the image frame.

        Args:
            frame (array_like):
                Full frame consistent with size given in frame_rows, frame_cols.

        Returns:
            slice (array_like):
                Science image area of full frame.
        """
        rows, cols, r0c0 = self._imaging_area_geom()

        slice = frame[r0c0[0]:r0c0[0]+rows, r0c0[1]:r0c0[1]+cols]

        return slice


## Copy-pasted II&T code from https://github.com/roman-corgi/cgi_iit_drp/blob/main/proc_cgi_frame_NTR/proc_cgi_frame/gsw_remove_cosmics.py ##

def find_plateaus_iit(streak_row, fwc, sat_thresh, plat_thresh, cosm_filter):
    """Find the beginning index of each cosmic plateau in a row.

    Note that i_beg is set at one pixel before first plateau pixel, as these
    pixels immediately neighboring the cosmic plateau are very often affected
    by the cosmic hit as well.

    Args:
        streak_row (float):
            Row with possible cosmics.
        fwc (float):
            Full well capacity of detector *in DNs*.  Note that this may require a
            conversion as FWCs are usually specified in electrons, but the image
            is in DNs at this point.
        sat_thresh (float):
            Multiplication factor for fwc that determines saturated cosmic pixels.
        plat_thresh (float):
            Multiplication factor for fwc that determines edges of cosmic plateu.
        cosm_filter (int):
            Minimum length in pixels of cosmic plateus to be identified.

    Returns:
        array_like, int:
            Index of plateau beginnings, or None if there is no plateau.

    """
    # Lowpass filter row to differentiate plateaus from standalone pixels
    # The way median_filter works, it will find cosmics that are cosm_filter-1
    # wide. Add 1 to cosm_filter to correct for this
    filtered = median_filter(streak_row, cosm_filter+1, mode='nearest')
    saturated = (filtered >= sat_thresh*fwc).nonzero()[0]

    if len(saturated) > 0:
        i_begs = np.array([])
        for i in range(len(saturated)):
            i_beg = saturated[i]
            while i_beg > 0 and streak_row[i_beg] >= plat_thresh*fwc:
                i_beg -= 1
            # unless saturated at col 0, shifts forward 1 to plateau start
            if streak_row[i_beg] < plat_thresh*fwc:
                i_beg += 1
            i_begs = np.append(i_begs, i_beg)

        return np.unique(i_begs).astype(int)
    else:
        return None

def remove_cosmics_iit(image, fwc, sat_thresh, plat_thresh, cosm_filter, cosm_box,
                   cosm_tail, meta=None, mode='image'):
    """Identify and remove saturated cosmic ray hits and tails.

    Use sat_thresh (interval 0 to 1) to set the threshold above which cosmics
    will be detected. For example, sat_thresh=0.99 will detect cosmics above
    0.99*fwc.

    Use plat_thresh (interval 0 to 1) to set the threshold under which cosmic
    plateaus will end. For example, if plat_thresh=0.85, once a cosmic is
    detected the beginning and end of its plateau will be determined where the
    pixel values drop below 0.85*fwc.

    Use cosm_filter to determine the smallest plateaus (in pixels) that will
    be identified. A reasonable value is 2.

    Args:
        image (array_like, float):
            Image area of frame (bias of zero).
        fwc (float):
            Full well capacity of detector *in DNs*.  Note that this may require a
            conversion as FWCs are usually specified in electrons, but the image
            is in DNs at this point.
        sat_thresh (float):
            Multiplication factor for fwc that determines saturated cosmic pixels.
        plat_thresh (float):
            Multiplication factor for fwc that determines edges of cosmic plateau.
        cosm_filter (int):
            Minimum length in pixels of cosmic plateaus to be identified.
        cosm_box (int):
            Number of pixels out from an identified cosmic head (i.e., beginning of
            the plateau) to mask out.
            For example, if cosm_box is 3, a 7x7 box is masked,
            with the cosmic head as the center pixel of the box.
        cosm_tail (int):
            Number of pixels in the row downstream of the end of a cosmic plateau
            to mask.  If cosm_tail is greater than the number of
            columns left to the end of the row from the cosmic
            plateau, the cosmic masking ends at the end of the row. Defaults to 10.
        meta (Metadata class instance):
            Metadata class instance, which is used to determine whether the
            beginning of a plateau is not in the image area, in which case no 
            cosmic ray masking should occur.  Only relevant when mode is 'full'.
            Defaults to None, in which case masking is allowed anywhere on the 
            input frame.
        mode (string):
            If 'image', an image-area input is assumed, and if the input
            tail length is longer than the length to the end of the image-area row,
            the mask is truncated at the end of the row.
            If 'full', a full-frame input is assumed, and if the input tail length
            is longer than the length to the end of the full-frame row, the masking
            continues onto the next row.  Defaults to 'image'.

    Returns:
        mask (array_like, int):
            Mask for pixels that have been set to zero.

    Notes
    -----
    This algorithm uses a row by row method for cosmic removal. It first finds
    streak rows, which are rows that potentially contain cosmics. It then
    filters each of these rows in order to differentiate cosmic hits (plateaus)
    from any outlier saturated pixels. For each cosmic hit it finds the leading
    ledge of the plateau and kills the plateau (specified by cosm_filter) and
    the tail (specified by cosm_tail).

    |<-------- streak row is the whole row ----------------------->|
     ......|<-plateau->|<------------------tail---------->|.........

    B Nemati and S Miller - UAH - 02-Oct-2018
    Kevin Ludwick - UAH - 2024

    """
    mask = np.zeros(image.shape, dtype=int)
    if meta is not None:
        if not isinstance(meta, Metadata):
            raise Exception('meta must be an instance of the Metadata class.')
    if meta is not None and mode=='full':
        im_num_rows = meta.geom['image']['rows']
        im_num_cols = meta.geom['image']['cols']
        im_starting_row = meta.geom['image']['r0c0'][0]
        im_ending_row = im_starting_row + im_num_rows
        im_starting_col = meta.geom['image']['r0c0'][1]
        im_ending_col = im_starting_col + im_num_cols
    else:
        im_starting_row = 0
        im_ending_row = mask.shape[0] - 1 # - 1 to get the index, not size
        im_starting_col = 0
        im_ending_col = mask.shape[1] - 1 # - 1 to get the index, not size

    # Do a cheap prefilter for rows that don't have anything bright
    max_rows = np.max(image, axis=1)
    i_streak_rows = (max_rows >= sat_thresh*fwc).nonzero()[0]

    for i in i_streak_rows:
        row = image[i]
        if i < im_starting_row or i > im_ending_row:
            continue
        # Find if and where saturated plateaus start in streak row
        i_begs = find_plateaus(row, fwc, sat_thresh, plat_thresh, cosm_filter)

        # If plateaus exist, kill the hit and the tail
        cutoffs = np.array([])
        ex_l = np.array([])
        if i_begs is not None:
            for i_beg in i_begs:
                if i_beg < im_starting_col or i_beg > im_ending_col:
                    continue
                # implement cosm_tail
                if i_beg+cosm_filter+cosm_tail+1 > mask.shape[1]:
                    ex_l = np.append(ex_l,
                            i_beg+cosm_filter+cosm_tail+1-mask.shape[1])
                    cutoffs = np.append(cutoffs, i+1)
                streak_end = int(min(i_beg+cosm_filter+cosm_tail+1,
                                mask.shape[1]))
                mask[i, i_beg:streak_end] = 1
                # implement cosm_box
                # can't have cosm_box appear in non-image pixels
                st_row = max(i-cosm_box, im_starting_row)
                end_row = min(i+cosm_box+1, im_ending_row+1)
                st_col = max(i_beg-cosm_box, im_starting_col)
                end_col = min(i_beg+cosm_box+1, im_ending_col+1)
                mask[st_row:end_row, st_col:end_col] = 1
                pass

        if mode == 'full' and len(ex_l) > 0:
            mask_rav = mask.ravel()
            for j in range(len(ex_l)):
                row = cutoffs[j]
                rav_ind = int(row * mask.shape[1] - 1)
                mask_rav[rav_ind:rav_ind + int(ex_l[j])] = 1

    return mask

def inject_cr(frame, xloc, yloc, plateau_length, fwc):
    """
    helper function to add in a cosmic ray at some specified location

    Args:
        frame (np.array): 2D frame to inject the cosmic ray into
        xloc (int): x location of where the injected cosmic ray should be
        yloc (int): y location of where the injected cosmic ray should be
        plateau_length (int): length of the saturated plateau in pixels
        fwc (float): the full well capacity of the detector
    """

    # add saturated plateau
    x_length = frame.shape[1]
    tail_start = np.min([xloc+plateau_length, x_length])
    frame[yloc, xloc:tail_start] += fwc

    # add tail
    if tail_start < x_length:
        tail_len = x_length-tail_start
        cr_tail = [fwc/(j+1) for j in range(tail_len)]
        frame[yloc, tail_start:] += cr_tail

## Run tests ##

###### create simulated data
datadir = os.path.join(os.path.dirname(__file__), "simdata")

detector_params = data.DetectorParams({}, date_valid=Time("2023-11-01 00:00:00"))

def test_iit_vs_corgidrp():
    """
    Generate mock raw data ('SCI' & 'ENG') and pass into prescan processing function.
    Check output dataset shapes, maintain pointers in the Dataset and Image class,
    and check that output is consistent with results II&T code.
    """

    fwc_em = detector_params.params['FWC_EM_E'] / kgain
    fwc_pp = detector_params.params['FWC_PP_E'] / kgain
    em_gain = 500

    fwc = np.min([fwc_em, fwc_pp*em_gain])
    sat_thresh = 0.99
    plat_thresh = 0.85
    cosm_filter = 2
    cosm_box = 3
    cosm_tail = 10
    mode = 'image'

    # create simulated data
    dataset = mocks.create_cr_dataset(nonlin_fits_filepath, filedir=datadir, numfiles=2,em_gain=em_gain, numCRs=5, plateau_length=10)

    iit_masks = []


    # II&T version
    for frame in dataset:

        cr_mask = remove_cosmics_iit(frame.data, fwc=fwc,
                                 sat_thresh=sat_thresh,
                                 plat_thresh=plat_thresh,
                                 cosm_filter=cosm_filter,
                                 cosm_box=cosm_box,
                                 cosm_tail=cosm_tail,
                                 mode=mode
                                 )

        iit_masks.append(cr_mask)
    iit_masks_arr = np.array(iit_masks)

    # corgidrp version
    crmasked_dataset = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh,
                                          plat_thresh, cosm_filter, cosm_box,
                                          cosm_tail, mode)
    corgi_crmask_bool = np.where(crmasked_dataset.all_dq>0,1,0)

    if not corgi_crmask_bool == approx(iit_masks_arr):
        raise Exception(f'Corgidrp and II&T functions do not result in the same CR masks.')

def test_crs_zeros_frame():
    """Verify detect_cosmics does not break for a frame of all zeros
    (should return all zeros)."""

    tol = 1e-13

    # create simulated data
    dataset = mocks.create_cr_dataset(nonlin_fits_filepath, filedir=datadir, numfiles=2,numCRs=5, plateau_length=10)

    # Overwrite data with zeros
    dataset.all_data[:,:,:] = 0.

    output_dataset = detect_cosmic_rays(dataset, detector_params)

    if output_dataset.all_dq != approx(0,abs=tol):
        raise Exception(f'Operating on all zero frames did not return all zero dq mask.')

def test_correct_headers():
    """
    Asserts "FWC_EM_E", "FWC_PP_E", and "SAT_DN" are tracked in the frame headers.
    """
    # create simulated data
    dataset = mocks.create_cr_dataset(nonlin_fits_filepath, filedir=datadir, numfiles=2,numCRs=5, plateau_length=10)
    output_dataset = detect_cosmic_rays(dataset, detector_params, k_gain)

    for frame in output_dataset:
        if not ("FWC_EM_E" in frame.ext_hdr):
            raise Exception("'FWC_EM_E' missing from frame header.")

        if not ("FWC_PP_E" in frame.ext_hdr):
            raise Exception("'FWC_PP_E' missing from frame header.")

        if not ("SAT_DN" in frame.ext_hdr):
            raise Exception("'SAT_DN' missing from frame header.")

def test_saturation_calc():
    """
    Asserts that FWC saturation threshold is calculated correctly.
    """
    sat_thresh = 0.99

    # fwc_em = fwc_pp * em_gain
    fwc_em = np.array([90000,90000])
    fwc_pp = np.array([90,90])
    em_gain = np.array([1000,1000])
    sat_fwcs = calc_sat_fwc(em_gain,fwc_pp,fwc_em,sat_thresh)

    expected = fwc_em * sat_thresh
    if not sat_fwcs == approx(expected):
        raise Exception(f"Saturation full-well capacity calculation incorrect when fwc_em = fwc_pp * em_gain. \nReturned {sat_fwcs} when {expected} was expected.")

    # fwc_em < fwc_pp * em_gain
    fwc_em = np.array([50000,50000])
    fwc_pp = np.array([90,90])
    em_gain = np.array([1000,1000])
    sat_fwcs = calc_sat_fwc(em_gain,fwc_pp,fwc_em,sat_thresh)

    expected = fwc_em * sat_thresh
    if not sat_fwcs == approx(expected):
        raise Exception(f"Saturation full-well capacity calculation incorrect when fwc_em < fwc_pp * em_gain. \nReturned {sat_fwcs} when {expected} was expected.")

    # fwc_em > fwc_pp * em_gain
    fwc_em = np.array([90000,90000])
    fwc_pp = np.array([50,50])
    em_gain = np.array([1000,1000])
    sat_fwcs = calc_sat_fwc(em_gain,fwc_pp,fwc_em,sat_thresh)

    expected = fwc_pp * em_gain * sat_thresh
    if not sat_fwcs == approx(expected):
        raise Exception(f"Saturation full-well capacity calculation incorrect when fwc_em > fwc_pp * em_gain. \nReturned {sat_fwcs} when {expected} was expected.")

    # fwc_em > fwc_pp * em_gain for first frame, fwc_em < fwc_pp * em_gain for second frame
    fwc_em = np.array([90000,50000])
    fwc_pp = np.array([500,90])
    em_gain = np.array([100,1000])
    sat_fwcs = calc_sat_fwc(em_gain,fwc_pp,fwc_em,sat_thresh)

    expected = np.array([49500.,49500.])
    if not sat_fwcs == approx(expected):
        raise Exception(f"Saturation full-well capacity calculation incorrect when frames have different fwc_em, fwc_pp, em_gain. \nReturned {sat_fwcs} when {expected} was expected.")


## Useful constructs from JPL II&T unit tests:

fwc = detector_params.params['FWC_PP_E']
fwcem = detector_params.params['FWC_EM_E']
cosm_filter = 2
plat_thresh = 0.85
sat_thresh = 0.99

# Create a bias subtracted image with cosmics that cover all corner cases
# Make a variety of plateaus
p_basic = np.array([fwc]*cosm_filter)  # Smallest allowed through filter
p_small = np.array([fwc]*(cosm_filter-1))  # Smaller than filter
p_large = np.array([fwc]*cosm_filter*10)  # Larger than filter
p_dip = np.append(p_basic, [plat_thresh*fwc, fwc])  # Shallow dip mid cosmic
p_dip_deep = np.hstack((p_basic, [0.], p_basic))  # Deep dip mid cosmic
p_uneven = np.array([fwc*sat_thresh, fwc, fwc*plat_thresh, fwc,
                     fwc*plat_thresh])  # Uneven cosmic
p_below_min = np.array([fwc*sat_thresh - 1]*cosm_filter)  # Below min value

# Create tail
# An exponential tail with no noise should be able to be perfectly removed
tail = np.exp(np.linspace(0, -10, 50)) * 0.1*fwc

# Create bias subtracted image

bs_dataset = mocks.create_cr_dataset(nonlin_fits_filepath, datadir,numfiles=1,numCRs=0)
bs_dataset.all_data[:,:,:] = 1.
im_width = bs_dataset.all_data.shape[-1]
i_streak_rows_t = np.array([0, im_width//2-1, im_width//2, im_width-1])
cosm_bs = np.append(p_basic, tail)
not_cosm_bs = np.append(p_below_min, tail)

streak_row = np.ones(bs_dataset.all_data.shape[-1])

bs_dataset_below_thresh = bs_dataset.copy()
bs_dataset_single_pix = bs_dataset.copy()
bs_dataset_two_cosm = bs_dataset.copy()

bs_dataset.all_data[0,i_streak_rows_t[0], 0:len(cosm_bs)] = cosm_bs
bs_dataset.all_data[0,i_streak_rows_t[1], 50:50+len(cosm_bs)] = cosm_bs
bs_dataset.all_data[0,i_streak_rows_t[1], 50+len(cosm_bs):50+len(cosm_bs)*2] = cosm_bs
bs_dataset.all_data[0,i_streak_rows_t[2], 51:51+len(cosm_bs)] = cosm_bs
bs_dataset.all_data[0,i_streak_rows_t[3], im_width-len(p_basic):] = p_basic
bs_dataset_below_thresh.all_data[0,im_width//2, 50:50+len(not_cosm_bs)] = not_cosm_bs
bs_dataset_single_pix.all_data[0,im_width//2, im_width//2] = fwc


def test_mask():
    """Assert correct elements are masked."""
    dataset = mocks.create_cr_dataset(nonlin_fits_filepath, filedir=datadir, numfiles=1,numCRs=0, plateau_length=10)
    dataset.all_data[:,:,:] = 1.
    dataset.all_data[0,1, 2:2+len(cosm_bs)] = cosm_bs
    check_mask = np.zeros_like(dataset.all_dq, dtype=int)
    c_tail = 6
    check_mask[0,1, 2:2+cosm_filter+c_tail+1] = 1 #add 1 to include last column in the slice
    dataset_masked = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh, plat_thresh, cosm_filter, cosm_box=0, cosm_tail=c_tail)
    if not np.where(dataset_masked.all_dq>0,1,0) == approx(check_mask):
        raise Exception("Incorrect pixels were masked.")

def test_mask_box():
    """Assert correct elements are masked, including the box around
    the cosmic head and the specified cosmic tail."""
    bs_image = np.ones((len(streak_row), 1000))
    bs_image_box = np.ones(bs_image.shape)
    bs_image_box[i_streak_rows_t[1], 50:50+len(cosm_bs)] = cosm_bs
    # these pixels surrounding the cosmic head would not get masked
    # unless cosm_box > 0; doesn't form a full box,
    # but the whole box should get masked
    bs_image_box[i_streak_rows_t[1]-2:i_streak_rows_t[1], 50-2:50+2+1] = 0.1*fwc #not big enough value
    check_mask = np.zeros_like(bs_image, dtype=int)
    check_mask[i_streak_rows_t[1]-2:i_streak_rows_t[1]+2+1,
                50-2:50+2+1] = 1
    # choose cosm_tail >= effective length of simulated tail
    # using cosm_filter=2 and cosm_tail=20:
    check_mask[i_streak_rows_t[1], 50:50+2+20+1] = 1
    check_mask = check_mask.astype(int)
    prihdr, exthdr = mocks.create_default_L1_headers()
    exthdr["EMGAIN_C"] = 3 # something > 1
    frame = data.Image(bs_image_box, pri_hdr=prihdr,
                    ext_hdr=exthdr)
    dataset = data.Dataset([frame])
    dataset_masked = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh,
                        plat_thresh, cosm_filter=2, cosm_box=0,
                        cosm_tail=20)

    assert not (np.array_equal(np.where(dataset_masked.all_dq>0,1,0)[0], check_mask)) # since cosm_box=0

    # now use cosm_box=2 to catch pixels surrounding head
    dataset_masked2 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh,
                        plat_thresh, cosm_filter=2, cosm_box=2,
                        cosm_tail=20)

    assert (np.array_equal(np.where(dataset_masked2.all_dq>0,1,0)[0], check_mask))


def test_mask_box_corners():
    """Assert correct elements are masked, including the box around
    the cosmic head, when cosmic heads appear in corners."""
    check_mask = np.zeros((10,10), dtype=int)
    image = np.zeros((10,10), dtype=float)
    # lower left corner (head #1)
    image[-1,0:4] = fwc
    # near lower left corner (head #2)
    image[-2,1:4] = fwc
    # upper right corner (head #3)
    image[0,-1] = fwc

    # cosmic head #1
    check_mask[-1,0:] = 1
    # tries for a 2x2 box around head in corner
    check_mask[-3:,0:2] = 1
    # cosmic head #2
    check_mask[-2,1:] = 1
    # tries for a 2x2 box around head
    check_mask[-4:,0:4] = 1
    # cosmic head #3 and attempted box around it
    check_mask[0:3,-3:] = 1
    prihdr, exthdr = mocks.create_default_L1_headers()
    exthdr["EMGAIN_C"] = 3 # something > 1
    frame = data.Image(image, pri_hdr=prihdr,
                    ext_hdr=exthdr)
    dataset = data.Dataset([frame])
    dataset_masked = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh,
                        plat_thresh, cosm_filter=2, cosm_box=2, pct_oversat_lim=50, cosm_tail=10)

    if not np.array_equal(np.where(dataset_masked.all_dq>0,1,0)[0], check_mask):
        raise Exception("Incorrect pixels were masked.")

def test_cosm_tail_2():
    """Assert correct elements are masked when 2 cosmic rays are in
    a single row.  cosm_box=0 for simplicity."""
    check_mask = np.zeros((10,10), dtype=int)
    image = np.zeros((10,10), dtype=float)
    # head #1
    image[-2,0:4] = fwc
    # head #2
    image[-2,6:9] = fwc

    # for cosm_filter=2 and cosm_tail=1:
    # head #1
    check_mask[-2,0:0+2+1+1] = 1
    # cosmic head #2
    check_mask[-2,6:6+2+1+1] = 1
    prihdr, exthdr = mocks.create_default_L1_headers()
    exthdr["EMGAIN_C"] = 3 # something > 1
    frame = data.Image(image, pri_hdr=prihdr,
                    ext_hdr=exthdr)
    dataset = data.Dataset([frame])
    dataset_masked = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh,
                        plat_thresh, cosm_filter=2, cosm_box=0,
                        cosm_tail=1)

    assert (np.array_equal(np.where(dataset_masked.all_dq>0,1,0)[0], check_mask))

    # for cosm_filter=2 and cosm_tail=3 (overlap due to masked tails):
    # head #1
    check_mask[-2,0:0+2+3+1] = 1
    # cosmic head #2
    check_mask[-2,6:6+2+3+1] = 1

    dataset_masked = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh,
                        plat_thresh, cosm_filter=2, cosm_box=0,
                        cosm_tail=3)

    assert (np.array_equal(np.where(dataset_masked.all_dq>0,1,0)[0], check_mask))

def test_cosm_tail_bleed_over():
    """Assert correct elements are masked when cosmic ray in
        a single row with bleed over into next row.  Assert that a cosmic 
        ray outside of image area (as in TVAC data) is detected."""
    im_num_rows = 1024
    im_num_cols = 1024
    im_starting_row = 13
    im_ending_row = im_starting_row + im_num_rows
    im_starting_col = 1088
    im_ending_col = im_starting_col + im_num_cols
    check_mask = np.zeros((1200,2200), dtype=int)
    image = np.zeros((1200,2200), dtype=float)
    # head (not saturating for easy distinguishing b/w cosmic and saturation flag values)
    image[im_ending_row-1,im_ending_col-4:im_ending_col-1] = sat_thresh*fwcem/8.7
    # not inside image area:
    image[-2,6:9] = fwc

    # cosmic head
    check_mask[im_ending_row-1,im_ending_col-4:] = 1
    # with cosm_tail=100, and (88-2) left in row after cosm_filter, 
    # so bleed 12-2 over next row
    check_mask[im_ending_row,0:10] = 1
    # cosm_box
    check_mask[im_ending_row-3:im_ending_row+2,
                im_ending_col-6:im_ending_col-1] = 1 # cosm_box=2
    # cosmic ray outside image area:
    # cosm_box
    check_mask[-2-2:, 6-2:6+2+1] = 1
    # cosmic tail, starting at 6+2+1=9
    check_mask[-2, 9:9+100] = 1
    
    prihdr, exthdr = mocks.create_default_L1_headers()
    exthdr["EMGAIN_C"] = 3 # something > 1
    frame = data.Image(image, pri_hdr=prihdr,
                    ext_hdr=exthdr)
    dataset = data.Dataset([frame])
    dataset_masked = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh,
                        plat_thresh, cosm_filter=2, cosm_box=2,
                        cosm_tail=100, mode='full')

    # cosmic ray is found by first finding saturation, so mask due to cosmic rays 
    # could be valued at 128 or 128+32
    assert (np.array_equal(np.where(dataset_masked.all_dq>=128,1,0)[0], check_mask))
    # saturated row 1200-2 outside of image area covered in saturation+cosmic ray mask:
    assert (1198 in np.where(dataset_masked.all_dq[0]==160)[0])

def test_i_begs():
    """Verify that function returns correct i_begs result."""
    beg = 50
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg:beg+len(cosm_bs)] = cosm_bs
    i_beg = find_plateaus(streak_row_copy, fwc, sat_thresh,
                            plat_thresh, cosm_filter)
    if not i_beg == beg:
        raise Exception("find_plateaus returned incorrect streak beginning.")

def test_left_edge_i_begs():
    """Verify that function returns correct i_begs result at left edge."""
    beg = 0
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg:len(cosm_bs)] = cosm_bs
    i_beg = find_plateaus(streak_row_copy, fwc, sat_thresh,
                            plat_thresh, cosm_filter)
    if not i_beg == np.array([beg]):
        raise Exception("find_plateaus returned incorrect streak beginning at left edge.")

def test_right_edge_i_begs():
    """Verify that function returns correct i_begs result at right edge."""
    cosm = p_basic
    beg = len(streak_row)-len(cosm)
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg:] = cosm
    i_beg = find_plateaus(streak_row_copy, fwc, sat_thresh,
                            plat_thresh, cosm_filter)
    if not i_beg == np.array([beg]):
        # print(streak_row)
        # print(i_beg,beg)
        raise Exception("find_plateaus returned incorrect streak beginning at right edge.")

def test_two_cosm_i_begs():
    """Verify that function returns correct i_begs result for two cosm."""
    beg1 = len(streak_row) - len(cosm_bs)*2
    beg2 = beg1 + len(cosm_bs)
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg1:beg1 + len(cosm_bs)] = cosm_bs
    streak_row_copy[beg2:beg2 + len(cosm_bs)] = cosm_bs

    i_begs = find_plateaus(streak_row_copy, fwc, sat_thresh,
                            plat_thresh, cosm_filter)
    if not np.array_equal(i_begs, np.array([beg1, beg2])):
        raise Exception("find_plateaus returned incorrect streak beginning for two CRs in one row.")

def test_p_small():
    """Verify that function ignores plateaus smaller than filter size."""
    cosm = np.append(p_small, tail)
    beg = 50
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg:beg+len(cosm)] = cosm
    i_beg = find_plateaus(streak_row_copy, fwc,
                            sat_thresh, plat_thresh,
                            cosm_filter)
    if not i_beg is None:
        raise Exception("find_plateaus did not ignore plateau smaller than filter size.")

def test_p_large():
    """Verify that function returns correct results for large plateaus."""
    cosm = np.append(p_large, tail)
    beg = 50
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg:beg+len(cosm)] = cosm
    i_beg = find_plateaus(streak_row_copy, fwc,
                            sat_thresh, plat_thresh,
                            cosm_filter)
    if not i_beg == np.array([beg]):
        raise Exception("find_plateaus returned incorrect streak beginning for large plateau.")

def test_p_dip():
    """Verify that function still recognizes a plateau with a dip."""
    cosm = np.append(p_dip, tail)
    beg = 50
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg:beg+len(cosm)] = cosm
    i_beg = find_plateaus(streak_row_copy, fwc,
                            sat_thresh, plat_thresh,
                            cosm_filter)
    if not i_beg == np.array([beg]):
        raise Exception("find_plateaus did not recognize plateau with a dip.")

def test_p_dip_deep():
    """Verify that the function recognizes plateau with a single pixel dip
    below plat_thresh and does not set the end at the dip."""
    cosm = np.append(p_dip_deep, tail)
    beg = 50
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg:beg+len(cosm)] = cosm
    i_beg = find_plateaus(streak_row_copy, fwc,
                            sat_thresh, plat_thresh,
                            cosm_filter)
    if not i_beg[0] == beg:
        raise Exception("find_plateaus returned incorrect result for plateau with a deep dip.")
    # also finds where the dip is when cosm_filter=2, and the dip is
    # 2 away, which is 1 before the next plateau
    if not i_beg[1] == beg+3:
        raise Exception("find_plateaus returned incorrect result for plateau with a deep dip.")

def test_p_uneven():
    """Verify that function still recognizes an uneven plateau."""
    cosm = np.append(p_uneven, tail)
    beg = 50
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg:beg+len(cosm)] = cosm
    i_beg = find_plateaus(streak_row_copy, fwc,
                            sat_thresh, plat_thresh,
                            cosm_filter)
    if not i_beg == np.array([beg]):
        raise Exception("find_plateaus returned incorrect streak beginning for uneven plateau.")

def test_p_below_min():
    """Verify that function ignores plateaus below saturation thresh."""
    cosm = np.append(p_below_min, tail)
    beg = 50
    streak_row_copy = streak_row.copy()
    streak_row_copy[beg:beg+len(cosm)] = cosm
    i_beg = find_plateaus(streak_row_copy, fwc,
                            sat_thresh, plat_thresh,
                            cosm_filter)
    if not i_beg is None:
        raise Exception("find_plateaus did not ignore plateau below sat threshold.")

def test_remove_sat_images():
    """Verify that function removes frames that are saturated over a percentage of frame."""
    err1 = np.ones([100, 100])
    dq = np.zeros([100, 100], dtype = int)
    prhd, exthd = mocks.create_default_L1_headers()
    errhd = fits.Header()
    errhd["CASE"] = "test"
    dqhd = fits.Header()
    dqhd["CASE"] = "test"

    sat_fwc = [35, 47, 89, 2]
    pct_sat = 85

    # Create fully saturated image
    full_sat_img = np.ones([100, 100])
    full_sat_img *= sat_fwc[0] + 15 # Make image saturated
    full_sat_image = data.Image(full_sat_img, err=err1, dq=dq, pri_hdr = prhd, ext_hdr = exthd)
    full_sat_image.filename = "full_sat_image.fits"

    # Create image just over sat pct lim
    sat_img = np.ones([100, 100])
    sat_img[:pct_sat, :] *= sat_fwc[1] + 4
    sat_img[99, 99] *= sat_fwc[1] + 4
    sat_image = data.Image(sat_img, err=err1, dq=dq, pri_hdr = prhd, ext_hdr = exthd)
    sat_image.filename = "sat_image.fits"

    # Create image at sat pct lim
    at_sat_img = np.ones([100, 100])
    at_sat_img[:pct_sat, :] *= sat_fwc[2] + 1
    at_sat_image = data.Image(at_sat_img, err=err1, dq=dq, pri_hdr = prhd, ext_hdr = exthd)
    at_sat_image.filename = "at_sat_image.fits"

    # Create not saturated image
    not_sat_img = np.ones([100, 100])
    not_sat_image = data.Image(not_sat_img, err=err1, dq=dq, pri_hdr = prhd, ext_hdr = exthd)
    not_sat_image.filename = "not_sat_image.fits"

    ds = data.Dataset([full_sat_image, sat_image, at_sat_image, not_sat_image])
    ds_out, fwcs_out = remove_sat_images(ds, sat_fwc, pct_sat)

    # Check output
    good_filenames = ["at_sat_image.fits", "not_sat_image.fits"]
    good_fwcs = [sat_fwc[2], sat_fwc[3]]

    assert Counter([i.filename for i in ds_out]) == Counter(good_filenames)
    assert Counter(good_fwcs) == Counter(fwcs_out)

def test_EM_gain_1():
    '''Verify that cosmic ray mask for EM gain 1 has no tails since no tail is made in the gain register in this case.  True even 
    if cosm_tail input not equal to 0.  Also, verify that fwc is used for EM gain of 1 instead of fwcem.'''
    cosmic_mask = np.zeros((10,10), dtype=int)
    sat_mask = cosmic_mask.copy()
    image = np.zeros((10,10), dtype=float)
    # head 
    image[-2,0:3] = fwc/8.7 
    # from cosmic hit: smaller impact on pixel above head; cosm_box would cover this even though the saturation mask wouldn't
    image[-3,0] = 0.8*fwc/8.7 

    # for cosm_filter=2, cosm_tail=0, cosm_box=1:
    # head 
    cosmic_mask[-2,0:0+2+1] = 128 #dq value for cosmic
    cosmic_mask[-3:,0:1+1] = 128 

    # saturation mask
    sat_mask[-2,0:3] = 32

    check_mask = sat_mask + cosmic_mask

    prihdr, exthdr = mocks.create_default_L1_headers()
    frame = data.Image(image, pri_hdr=prihdr,
                    ext_hdr=exthdr)
    dataset = data.Dataset([frame])
    dataset_masked = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                        plat_thresh=0.85, cosm_filter=2, cosm_box=1,
                        cosm_tail=1)

    assert (np.array_equal(dataset_masked[0].dq, check_mask))

def test_oversaturated_frames_are_marked_not_removed():
    """
    Tests that oversaturated frames are kept, marked bad, and skipped by CR detection.
    """
    # mock dataset, saturate enough of one frame to exceed pct_oversat_lim
    dataset = mocks.create_cr_dataset(nonlin_fits_filepath, filedir=datadir, numfiles=2, numCRs=0)
    num_oversat_rows = int(np.ceil(dataset[0].data.shape[0] * 0.25))
    dataset[0].data[:num_oversat_rows, :] = 1e9

    output_dataset = detect_cosmic_rays(dataset, detector_params, k_gain, pct_oversat_lim=20)
    # saturated frame should stay in the dataset, but be marked bad for later rejection.
    assert len(output_dataset) == len(dataset)
    assert output_dataset[0].ext_hdr['IS_BAD'] is True
    assert output_dataset[1].ext_hdr.get('IS_BAD', False) is False

    # since CR detection was skipped for this frame it should only flag saturated pixels
    assert np.any(output_dataset[0].dq > 0)
    assert not np.all(output_dataset[0].dq > 0)
    assert np.all(np.bitwise_and(output_dataset[0].dq, 128) == 0)

def test_iwa_masking():
    """
    Test that for a given coronagraphic observation, the coronagraph IWA is excluded correctly from cosmic ray masking
    """
    # useful parameters for data construction
    kgain = detector_params.params['KGAINPAR']
    fwc_em = detector_params.params['FWC_EM_E'] / kgain
    fwc_pp = detector_params.params['FWC_PP_E'] / kgain
    fwc = np.min([fwc_em, 500 * fwc_pp])

    # construct and define the iwa radius for NFOV in band 1F
    platescale = 0.0218
    mirror_diam = 2.36 
    iwa = 3
    iwa_arcsec = iwa * ((read_cent_wave("1F")[0] * 1e-9) / mirror_diam) * 206265
    iwa_pix = int(round(iwa_arcsec / platescale))

    # DQ flag for cosmic rays
    cr_dq = 128

    # baseline: test that an injected cr outside the IWA gets flagged
    dataset_baseline = mocks.create_cr_dataset(nonlin_fits_filepath, numfiles=1, em_gain=500, numCRs=0)
    frame_baseline = dataset_baseline[0]
    # inject cr somewhere outside IWA
    inject_cr(frame_baseline.data, 300, 700, 2, fwc)
    # set appropriate headers
    frame_baseline.ext_hdr['CFAMNAME'] = '1F'
    frame_baseline.ext_hdr['DPAMNAME'] = 'IMAGING'
    frame_baseline.ext_hdr['LSAMNAME'] = 'NFOV'
    output_dataset_baseline = detect_cosmic_rays(dataset_baseline, detector_params, k_gain, coronagraph_iwa_radius=3)
    # check the output DQ to ensure the cosmic ray placed outside the IWA is flagged
    dq_baseline = output_dataset_baseline.all_dq[0]
    assert (dq_baseline[700, 300] & cr_dq) != 0

    # inject cr at image center for imaging mode, assert it is not flagged
    dataset_cor = mocks.create_cr_dataset(nonlin_fits_filepath, numfiles=1, em_gain=500, numCRs=0)
    frame_cor = dataset_cor[0]
    # inject cr in the image center
    inject_cr(frame_cor.data, 512, 512, 2, fwc)
    # set appropriate headers
    frame_cor.ext_hdr['CFAMNAME'] = '1F'
    frame_cor.ext_hdr['DPAMNAME'] = 'IMAGING'
    frame_cor.ext_hdr['LSAMNAME'] = 'NFOV'
    output_dataset_cor = detect_cosmic_rays(dataset_cor, detector_params, k_gain, coronagraph_iwa_radius=3)
    dq_cor = output_dataset_cor.all_dq[0]

    # inject cr at pol spots for WP1, assert it is not flagged
    dataset_wp1 = mocks.create_cr_dataset(nonlin_fits_filepath, numfiles=1, em_gain=500, numCRs=0)
    frame_wp1 = dataset_wp1[0]
    # inject cr at the center of the ordinary/extraordinary beams
    center_ord_wp1, center_ext_wp1 = get_pol_image_centers(7.5, 0)
    inject_cr(frame_wp1.data, center_ord_wp1[0], center_ord_wp1[1], 2, fwc)
    inject_cr(frame_wp1.data, center_ext_wp1[0], center_ext_wp1[1], 2, fwc)
    # set appropriate headers
    frame_wp1.ext_hdr['CFAMNAME'] = '1F'
    frame_wp1.ext_hdr['DPAMNAME'] = 'POL0'
    frame_wp1.ext_hdr['LSAMNAME'] = 'NFOV'
    output_dataset_wp1 = detect_cosmic_rays(dataset_wp1, detector_params, k_gain, coronagraph_iwa_radius=3)
    dq_wp1 = output_dataset_wp1.all_dq[0]

    # inject cr at pol spots for WP2, assert it is not flagged
    dataset_wp2 = mocks.create_cr_dataset(nonlin_fits_filepath, numfiles=1, em_gain=500, numCRs=0)
    frame_wp2 = dataset_wp2[0]
    # inject cr at the center of the ordinary/extraordinary beams
    center_ord_wp2, center_ext_wp2 = get_pol_image_centers(7.5, 45)
    inject_cr(frame_wp2.data, center_ord_wp2[0], center_ord_wp2[1], 2, fwc)
    inject_cr(frame_wp2.data, center_ext_wp2[0], center_ext_wp2[1], 2, fwc)
    # set appropriate headers
    frame_wp2.ext_hdr['CFAMNAME'] = '1F'
    frame_wp2.ext_hdr['DPAMNAME'] = 'POL45'
    frame_wp2.ext_hdr['LSAMNAME'] = 'NFOV'
    output_dataset_wp2 = detect_cosmic_rays(dataset_wp2, detector_params, k_gain, coronagraph_iwa_radius=3)
    dq_wp2 = output_dataset_wp2.all_dq[0]

    # check the appropriate IWAs for all three test datasets are not flagged for cosmic rays
    img_shape = frame_cor.data.shape
    y, x = np.ogrid[:img_shape[0], :img_shape[1]]
    # create iwa regions for each dataset
    r_cor = r = np.sqrt((y - 512)**2 + (x - 512)**2)
    iwa_region_cor = r_cor < iwa_pix
    r_wp1_ord = np.sqrt((y - center_ord_wp1[1])**2 + (x - center_ord_wp1[0])**2)
    r_wp1_ext = np.sqrt((y - center_ext_wp1[1])**2 + (x - center_ext_wp1[0])**2)
    iwa_region_wp1 = (r_wp1_ord < iwa_pix) | (r_wp1_ext < iwa_pix)
    r_wp2_ord = np.sqrt((y - center_ord_wp2[1])**2 + (x - center_ord_wp2[0])**2)
    r_wp2_ext = np.sqrt((y - center_ext_wp2[1])**2 + (x - center_ext_wp2[0])**2)
    iwa_region_wp2 = (r_wp2_ord < iwa_pix) | (r_wp2_ext < iwa_pix)
    # check that no cr_flags fall inside the iwa for all three datasets
    cr_flags_cor = (dq_cor & cr_dq).astype(bool)
    assert not cr_flags_cor[iwa_region_cor].any() # regular imaging
    cr_flags_wp1 = (dq_wp1 & cr_dq).astype(bool)
    assert not cr_flags_wp1[iwa_region_wp1].any() # pol WP1
    cr_flags_wp2 = (dq_wp2 & cr_dq).astype(bool)
    assert not cr_flags_wp2[iwa_region_wp2].any() # pol WP2
    
def test_median_filter_mode():
    '''
    Test median_filter_mode > 0 and cosm_thresh vs sat_thresh.
    '''
    cosmic_mask = np.zeros((10,12), dtype=int)
    sat_mask = cosmic_mask.copy()
    image = np.zeros((10,12), dtype=float)
    # head 
    image[8,0:3] = 0.8*fwcem/8.7 
    cosmic_mask[8,0:3] = 128
    # tail trail
    image[8,3:5] = fwcem/8.7/10 
    cosmic_mask[8,3:5] = 128
    # saturation and CR masks will catch
    image[7,0] = fwcem/8.7 
    sat_mask[7,0] = 32
    cosmic_mask[7,0] = 128

    # another cosmic ray, non-saturating (to be detected when median_filter_mode = 2
    image[3:5, 5:7] = fwcem/8.7/13
    # add 1 for cosm_box=1 
    cosmic_mask[3-1:5+1, 5:7+1+1] = 128
    # and 1 for usual precursor to tail
    cosmic_mask[3:5, 7+1+1] = 128

    check_mask = sat_mask + cosmic_mask

    prihdr, exthdr = mocks.create_default_L1_headers()
    frame = data.Image(image, pri_hdr=prihdr,
                    ext_hdr=exthdr)
    dataset = data.Dataset([frame])
    dataset[0].ext_hdr['EMGAIN_C'] = 1000 # something other than 1 so that cosm_tail is not overidden and set to 0
    # cosm_tail is tail trail length (e.g., 2) when median_filter_mode > 0
    dataset_masked1 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                        plat_thresh=0.85, cosm_filter=2, cosm_box=1, median_filter_mode=1,
                        cosm_tail=2, median_filter_size=(3,3))

    # non-saturating CR not caught
    assert not (np.array_equal(dataset_masked1[0].dq, check_mask))
    # all others caught
    assert (np.array_equal(dataset_masked1[0].dq[6:, :6], check_mask[6:, :6]))

    # tail trail will not get flagged in this case (nor the non-saturating CR)
    dataset_masked1 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                            plat_thresh=0.85, cosm_filter=2, cosm_box=1, median_filter_mode=1,
                            cosm_tail=0, median_filter_size=(3,3))

    # non-saturating CR not caught
    assert not (np.array_equal(dataset_masked1[0].dq[:, 5:], check_mask[:, 5:]))
    # everything else caught except for tail trail
    assert (np.array_equal(dataset_masked1[0].dq[6:, :3], check_mask[6:, :3]))
    assert not (np.array_equal(dataset_masked1[0].dq[-2, 3:5], check_mask[-2, 3:5]))

    # all will get caught this time 
    dataset_masked2 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                            plat_thresh=0.85, cosm_filter=2, cosm_box=1, median_filter_mode=2,
                            cosm_tail=2, cosm_thresh=1/14, median_filter_size=(3,3))

    # these will match despite cosm_tail=2 since that doesn't apply to median_filter_mode=2 when it is catching non-saturating CRs which have no tail
    assert np.array_equal(dataset_masked2[0].dq, check_mask)

def test_cosm_tail_auto():
    '''
    Test cosm_tail = \'auto\' and median_filter_histogram_nbins.
    '''

    cosmic_mask = np.zeros((100,100), dtype=int)
    sat_mask = cosmic_mask.copy()
    image = np.zeros((100,100), dtype=float)
    # head 
    image[8,0:3] = 0.8*fwcem/8.7 
    cosmic_mask[8,0:3] = 128
    # tail trail: physically, from 3 to 5
    image[8,3:5] = fwcem/8.7/10 
    cosmic_mask[8,3:5] = 128
    # saturation and CR masks will catch
    image[7,0] = fwcem/8.7 
    sat_mask[7,0] = 32
    cosmic_mask[7,0] = 128

    check_mask = sat_mask + cosmic_mask

    prihdr, exthdr = mocks.create_default_L1_headers()
    frame = data.Image(image, pri_hdr=prihdr,
                    ext_hdr=exthdr)
    dataset = data.Dataset([frame])
    dataset[0].ext_hdr['EMGAIN_C'] = 1000 
    # cosm_tail will be 1000*33/1000 = 33 given auto factor below and gain
    # median_filter_mode=2, but cosm_thresh still 0.95 by default, so same result whether 1 or 2
    dataset_masked1 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                        plat_thresh=0.85, cosm_filter=2, cosm_box=1, median_filter_mode=1, 
                        cosm_tail='auto', median_filter_size=(3,3), cosm_tail_auto_factor=33/1000)
    dataset_masked2 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                            plat_thresh=0.85, cosm_filter=2, cosm_box=1, median_filter_mode=2, 
                            cosm_tail='auto', median_filter_size=(3,3), cosm_tail_auto_factor=33/1000)
    assert np.array_equal(dataset_masked1[0].dq, dataset_masked2[0].dq)

    # equal arrays up to the tail trail part
    assert (np.array_equal(dataset_masked1[0].dq[:, :3], check_mask[:, :3]))
    # now the dq should be masked according to auto-selected tail length
    # Tail trail would begin at end of CR which was above threshold, so the 33-long tail begins at 3, not at 5 (where our physical tail ends) 

    assert (dataset_masked1[0].dq[8, 5:3+33] == 128).all()

    # now tail trail mask of 40 pixels since we use 40/1000
    dataset_masked1 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                            plat_thresh=0.85, cosm_filter=2, cosm_box=1, median_filter_mode=2, 
                            cosm_tail='auto', median_filter_size=(3,3), cosm_tail_auto_factor=40/1000)
    assert (dataset_masked1[0].dq[8, 5:3+40] == 128).all()

    # now let median_filter_histogram_nbins be so small that no local min can be found, which results in no masking
    dataset_masked1 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                                plat_thresh=0.85, cosm_filter=2, cosm_box=1, median_filter_mode=1, 
                                cosm_tail='auto', median_filter_size=(3,3), median_filter_histogram_nbins=2)
    # just one saturated pixel gets flagged; no cosmic flagging 
    assert dataset_masked1[0].dq.max() == 32

def test_cosm_thresh():
    '''
    Test cosm_thresh parameter.
    '''
    cosmic_mask = np.zeros((10,12), dtype=int)
    sat_mask = cosmic_mask.copy()
    image = np.zeros((10,12), dtype=float)
    # head 
    image[8,0:3] = 0.8*fwcem/8.7 
    cosmic_mask[8,0:3] = 128
    # tail trail
    image[8,3:5] = fwcem/8.7/10 
    cosmic_mask[8,3:5] = 128
    # saturation and CR masks will catch
    image[7,0] = fwcem/8.7 
    sat_mask[7,0] = 32
    cosmic_mask[7,0] = 128

    # another cosmic ray, non-saturating (to be detected when median_filter_mode = 2
    image[3:5, 5:7] = fwcem/8.7/13
    # add 1 for cosm_box=1 
    cosmic_mask[3-1:5+1, 5:7+1+1] = 128
    # and 1 for usual precursor to tail
    cosmic_mask[3:5, 7+1+1] = 128

    check_mask = sat_mask + cosmic_mask

    prihdr, exthdr = mocks.create_default_L1_headers()
    frame = data.Image(image, pri_hdr=prihdr,
                    ext_hdr=exthdr)
    dataset = data.Dataset([frame])
    dataset[0].ext_hdr['EMGAIN_C'] = 1000 # something other than 1 so that cosm_tail is not overidden and set to 0
    # traditional mode (median_filter_mode=0), cosm_thresh not its default value but instead 1.01, t0o high for these CRs to be caught
    dataset_masked1 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                        plat_thresh=0.85, cosm_filter=2, cosm_box=1, median_filter_mode=0,
                        cosm_tail=2, median_filter_size=(3,3), cosm_thresh=1.01)

    assert (dataset_masked1[0].dq != 128).all()

    # median_filter_mode = 2; cosm_thresh not its default value but instead 1.01, too high for the non-saturating CR to be caught
    dataset_masked1 = detect_cosmic_rays(dataset, detector_params, k_gain, sat_thresh=0.99,
                        plat_thresh=0.85, cosm_filter=2, cosm_box=1, median_filter_mode=2,
                        cosm_tail=2, median_filter_size=(3,3), cosm_thresh=1.01)

    # non-saturating CR not caught
    assert not (np.array_equal(dataset_masked1[0].dq, check_mask))
    # all others caught
    assert (np.array_equal(dataset_masked1[0].dq[6:, :6], check_mask[6:, :6]))

if __name__ == "__main__":
    test_median_filter_mode()
    test_cosm_tail_auto()
    test_cosm_thresh()
    test_cosm_tail_bleed_over()
    test_EM_gain_1()
    test_iit_vs_corgidrp()
    test_crs_zeros_frame()
    test_correct_headers()
    test_saturation_calc()
    test_mask()
    test_i_begs()
    test_left_edge_i_begs()
    test_right_edge_i_begs()
    test_two_cosm_i_begs()
    test_p_small()
    test_p_large()
    test_p_dip()
    test_p_dip_deep()
    test_p_uneven()
    test_p_below_min()
    test_mask_box()
    test_mask_box_corners()
    test_cosm_tail_2()
    test_remove_sat_images()
    test_oversaturated_frames_are_marked_not_removed()
    test_iwa_masking()


def _model_test_dataset(nframes=5, gain=480., shape=(100, 100), seed=0, sat_spot=None):
    """Frames with read noise and a bright static 'dark hole' scene (Gaussian speckle) in DN."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    scene = 3000. * np.exp(-((yy - 50) ** 2 + (xx - 30) ** 2) / (2 * 2.0 ** 2))   # PSF-like source
    frames = []
    for i in range(nframes):
        prihdr, exthdr = mocks.create_default_L1_headers()
        img = scene + rng.normal(0, 15., shape)
        frame = data.Image(img, pri_hdr=prihdr, ext_hdr=exthdr)
        frame.ext_hdr['EMGAIN_C'] = gain
        frame.ext_hdr['EMGAIN_A'] = gain
        frames.append(frame)
    return data.Dataset(frames), scene


def test_cr_tail_length_model():
    '''The empirical tail length grows with row charge and with lower thresholds.'''
    from corgidrp.detector import cr_tail_length
    assert cr_tail_length(0) == 0
    assert cr_tail_length(1e3) < cr_tail_length(1e4) < cr_tail_length(1e5)
    assert cr_tail_length(1e4, 50) <= cr_tail_length(1e4, 20) <= cr_tail_length(1e4, 5)
    # tabulated value at a table node
    assert cr_tail_length(10 ** 4.393, 20) == 17


def test_temporal_detection_model_masking_in_dark_hole_not_scene():
    '''cr_detection='temporal' with cr_masking='model' finds a CR on top of a bright static source, masks every CR row and its tail,
    and does not flag the static source itself.'''
    dataset, scene = _model_test_dataset()
    # CR on frame 2, three rows tall, sitting on the static source (row 49-51, cols 28-32)
    cr = np.zeros_like(scene)
    cr[49:52, 28:33] = 9000.
    tail = 2000. * np.exp(-np.arange(1, 40) / 4.)
    for r in range(49, 52):
        cr[r, 33:72] += tail
    dataset[2].data = dataset[2].data + cr
    out = detect_cosmic_rays(dataset, detector_params, k_gain, cr_detection='temporal', cr_masking='model')
    dq = out[2].dq & 128
    assert (dq[49:52, 28:33] == 128).all()            # CR head masked inside the bright scene
    for r in range(49, 52):                            # every row gets a tail mask
        L = cr_tail_length(
            (cr[r, 28:33]).sum() + 0., 20)
        assert (dq[r, 33:33 + min(L, 10)] == 128).all()
    # other frames: the static source is not flagged
    for i in (0, 1, 3, 4):
        assert (out[i].dq & 128).sum() == 0
    assert "cr_detection = 'temporal', cr_masking = 'model'" in str(out[2].ext_hdr['HISTORY']).replace('\n', '')


def test_temporal_detection_full_frame_tail_into_overscan():
    '''Full-frame input: CRs are searched in the image area and tails may run into the serial overscan.'''
    rows, cols = detector_areas['SCI']['frame_rows'], detector_areas['SCI']['frame_cols']
    r0, c0 = detector_areas['SCI']['image']['r0c0']
    nc = detector_areas['SCI']['image']['cols']
    rng = np.random.default_rng(3)
    frames = []
    for i in range(3):
        prihdr, exthdr = mocks.create_default_L1_headers()
        img = rng.normal(0, 15., (rows, cols))
        f = data.Image(img, pri_hdr=prihdr, ext_hdr=exthdr)
        f.ext_hdr['EMGAIN_C'] = 480.; f.ext_hdr['EMGAIN_A'] = 480.
        f.ext_hdr['ARRTYPE'] = 'SCI'
        frames.append(f)
    ds = data.Dataset(frames)
    rr, cc = r0 + 500, c0 + nc - 3        # CR head 3 px before the image-area right edge
    ds[1].data[rr, cc - 2:cc + 1] = 12000.
    ds[1].data[rr, cc + 1:cc + 40] += 3000. * np.exp(-np.arange(1, 40) / 6.)
    ds[0].data[5, 10] = 20000.            # bright pixel in the prescan: must not be flagged as a CR
    out = detect_cosmic_rays(ds, detector_params, k_gain, cr_detection='temporal', cr_masking='model')
    dq = out[1].dq & 128
    assert (dq[rr, cc - 2:cc + 6] == 128).all()        # mask continues past the image area
    assert (out[0].dq[5, 10] & 128) == 0


def test_temporal_detection_fixed_masking():
    '''cr_detection='temporal' with cr_masking='fixed' masks a cosm_box box around the brightest pixel,
    which reaches further from the cosmic ray than the one-pixel dilation of cr_masking='model'.'''
    dataset, scene = _model_test_dataset()
    dataset[2].data[49:52, 28:33] += 9000.
    fixed = detect_cosmic_rays(dataset, detector_params, k_gain, cr_detection='temporal', cr_masking='fixed',
                               cosm_box=3, cosm_tail=5)
    model = detect_cosmic_rays(dataset, detector_params, k_gain, cr_detection='temporal', cr_masking='model')
    dq_fixed, dq_model = fixed[2].dq & 128, model[2].dq & 128
    assert (dq_fixed[49:52, 28:33] == 128).all()
    assert (dq_fixed[49:52, 33:38] == 128).all()             # 5-pixel tail after each row
    assert dq_fixed[[47, 53], 25:36].any()                    # box of 3 around the brightest pixel
    assert not dq_model[[47, 53]].any()                       # model: one-pixel dilation only
    for i in (0, 1, 3, 4):
        assert (fixed[i].dq & 128).sum() == 0


def test_threshold_detection_model_masking():
    '''cr_detection='threshold' with cr_masking='model': the plateau search only detects (no cosm_box box,
    no cosm_tail tail) and the mask is the one-pixel dilation plus the model tail of the row.'''
    image = np.zeros((20, 200))
    image[8, 10:14] = 0.99 * fwcem / 8.7
    prihdr, exthdr = mocks.create_default_L1_headers()
    frame = data.Image(image, pri_hdr=prihdr, ext_hdr=exthdr)
    frame.ext_hdr['EMGAIN_C'] = 1000.
    frame.ext_hdr['EMGAIN_A'] = 1000.
    out = detect_cosmic_rays(data.Dataset([frame]), detector_params, k_gain, cosm_filter=2,
                             cr_masking='model')
    dq = out[0].dq & 128
    assert (dq[8, 10:30] == 128).all()        # plateau and model tail (the tail is at least 17 pixels here)
    assert not dq[[5, 6, 10, 11]].any()       # no cosm_box box, only the one-pixel dilation


def test_per_frame_gain_and_auto_tail():
    '''With cosm_tail='auto', each frame uses its own EM gain (previously the first/last frame's was reused).'''
    frames = []
    for g in (100., 1000.):
        image = np.zeros((20, 200))
        image[8, 0:3] = 0.8 * fwcem / 8.7
        prihdr, exthdr = mocks.create_default_L1_headers()
        f = data.Image(image, pri_hdr=prihdr, ext_hdr=exthdr)
        f.ext_hdr['EMGAIN_C'] = g
        f.ext_hdr['EMGAIN_A'] = g
        frames.append(f)
    ds = data.Dataset(frames)
    out = detect_cosmic_rays(ds, detector_params, k_gain, sat_thresh=0.99, plat_thresh=0.85, cosm_filter=2,
                             cosm_box=0, median_filter_mode=1, cosm_tail='auto', median_filter_size=(3, 3),
                             cosm_tail_auto_factor=40 / 1000)
    n0 = (out[0].dq[8] & 128 > 0).sum()
    n1 = (out[1].dq[8] & 128 > 0).sum()
    assert n1 - n0 == 40 - 4

