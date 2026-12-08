# Place to put detector-related utility functions

import numpy as np
from scipy import interpolate
from scipy.ndimage import gaussian_filter as gauss
from scipy.ndimage import median_filter, vectorized_filter

from scipy import ndimage
from scipy.signal import convolve2d
import astropy.io.fits as fits
from astropy.convolution import convolve_fft
import photutils.centroids as centr
from photutils.aperture import CircularAperture
import warnings

import corgidrp.data as data

def get_relgains(frame, em_gain, non_lin_correction):
    """
    For a given bias subtracted frame of dn counts, return a same sized
    array of relative gain values.

    This algorithm contains two interpolations:

    - A 2d interpolation to find the relative gain curve for a given EM gain
    - A 1d interpolation to find a relative gain value for each given dn
      count value.

    Both of these interpolations are linear, and both use their edge values as
    constant extrapolations for out of bounds values.

    Parameters:
        frame (array_like): Array of dn count values.
        em_gain (float): Detector EM gain.
        non_lin_correction (corgi.drp.NonLinearityCorrection): A NonLinearityCorrection calibration file.

    Returns:
        array_like: Array of relative gain values.
    """
    if non_lin_correction is None: # then no correction
        return np.ones_like(frame) 
    
    # Column headers are gains, row headers are dn counts
    gain_ax = non_lin_correction.data[0, 1:]
    count_ax = non_lin_correction.data[1:, 0]
    # Array is relative gain values at a given dn count and gain
    relgains = non_lin_correction.data[1:, 1:]

    #MMB Note: This check is maybe better placed in the code that is saving the non-linearity correction file?
    # Check for increasing axes
    if np.any(np.diff(gain_ax) <= 0):
        raise ValueError('Gain axis (column headers) must be increasing')
    if np.any(np.diff(count_ax) <= 0):
        raise ValueError('Counts axis (row headers) must be increasing')
    # Check that curves (data in columns) contain or straddle 1.0
    if (np.min(relgains, axis=0) > 1).any() or \
       (np.max(relgains, axis=0) < 1).any():
        raise ValueError('Gain curves (array columns) must contain or '
                              'straddle a relative gain of 1.0')

    # Create interpolation for em gain (x), counts (y), and relative gain (z).
    # Note that this defaults to using the edge values as fill_value for
    # out of bounds values (same as specified below in interp1d)
    f = interpolate.RectBivariateSpline(gain_ax,
                                    count_ax,
                                    relgains.T,
                                    kx=1,
                                    ky=1,
    )
    # Get the relative gain curve for the given gain value
    relgain_curve = f(em_gain, count_ax)[0]

    # Create interpolation for dn counts (x) and relative gains (y). For
    # out of bounds values use edge values
    ff = interpolate.interp1d(count_ax, relgain_curve, kind='linear',
                              bounds_error=False,
                              fill_value=(relgain_curve[0], relgain_curve[-1]))
    # For each dn count, find the relative gain
    counts_flat = ff(frame.ravel())

    return counts_flat.reshape(frame.shape)

detector_areas= {
    'SCI' : {
        'frame_rows' : 1200,
        'frame_cols' : 2200,
        'image' : {
            'rows': 1024,
            'cols': 1024,
            'r0c0': [13, 1088]
            },
        'prescan' : {
            'rows': 1200,
            'cols': 1088,
            'r0c0': [0, 0],
            'col_start': 800,
            'col_end': 1000,
            },
        'prescan_reliable' : {
            'rows': 1200,
            'cols': 200,
            'r0c0': [0, 800]
            },
        'parallel_overscan' : {
            'rows': 163,
            'cols': 1056,
            'r0c0': [1037, 1088]
            },
        'serial_overscan' : {
            'rows': 1200,
            'cols': 56,
            'r0c0': [0, 2144]
            },
        },
    'ENG' :{
        'frame_rows' : 2200,
        'frame_cols' : 2200,
        'image' : {
            'rows': 1024,
            'cols': 1024,
            'r0c0': [13, 1088]
            },
        'prescan' : {
            'rows': 2200,
            'cols': 1088,
            'r0c0': [0, 0],
            'col_start': 800,
            'col_end': 1000,
            },
        'prescan_reliable' : {
            'rows': 2200,
            'cols': 200,
            'r0c0': [0, 800]
            },
        'parallel_overscan' : {
            'rows': 1163,
            'cols': 1056,
            'r0c0': [1037, 1088]
            },
        'serial_overscan' : {
            'rows': 2200,
            'cols': 56,
            'r0c0': [0, 2144]
            },
        },
    'ENG_EM' :{
        'frame_rows' : 2200,
        'frame_cols' : 2200,
        'image' : { # combined lower and upper
            'rows': 2048,
            'cols': 1024,
            'r0c0': [13, 1088]
            },
        'lower_image' : {
            'rows': 1024,
            'cols': 1024,
            'r0c0': [13, 1088]
            },
        'upper_image' : {
            'rows': 1024,
            'cols': 1024,
            'r0c0': [1037, 1088]
            },
        'prescan' : {
            'rows': 2200,
            'cols': 1088,
            'r0c0': [0, 0],
            'col_start': 800,
            'col_end': 1000
            },
        'prescan_reliable' : {
            'rows': 2200,
            'cols': 200,
            'r0c0': [0, 800]
            },
        'parallel_overscan' : {
            'rows': 130,
            'cols': 1056,
            'r0c0': [2070, 1088]
            },
        'serial_overscan' : {
            'rows': 2200,
            'cols': 56,
            'r0c0': [0, 2144]
            },
        },
    'ENG_CONV' :{
        'frame_rows' : 2200,
        'frame_cols' : 2200,
        'image' : { # combined lower and upper
            'rows': 2048,
            'cols': 1024,
            'r0c0': [13, 48]
            },
        'lower_image' : {
            'rows': 1024,
            'cols': 1024,
            'r0c0': [13, 48]
            },
        'upper_image' : {
            'rows': 1024,
            'cols': 1024,
            'r0c0': [1037, 48]
            },
        # 'prescan' is actually the serial_overscan region, but the code needs to take
        # the bias from the largest serial non-image region, and the code identifies
        # this region as the "prescan", so we have the prescan and serial_overscan
        # names flipped for this reason.
        'prescan' : {
            'rows': 2200,
            'cols': 1128,
            'r0c0': [0, 1072],
            'col_start': 1200,
            'col_end': 1400
            },
        'prescan_reliable' : {
            # not sure if these are good in the eng_conv case where the geometry is
            # flipped relative to the other cases, but these cols would where the
            # good, reliable cols used for getting row-by-row bias
            # would be
            'rows': 2200,
            'cols': 200,
            'r0c0': [0, 1200]
            },
        'parallel_overscan' : {
            'rows': 130,
            'cols': 1056,
            'r0c0': [2070, 16]
            },
        'serial_overscan' : {
            'rows': 2200,
            'cols': 16,
            'r0c0': [0, 0]
            },
        }
    }


def slice_section(frame, arrtype, key, detector_regions=None):

    """
    Slice 2d section out of frame

    Ported from II&T read_metadata.py

    Args:
        frame (np.ndarray): Full frame consistent with size given in frame_rows, frame_cols
        arrtype (str): Keyword referencing the observation type (e.g. 'ENG' or 'SCI')
        key (str): Keyword referencing section to be sliced; must exist in detector_areas
        detector_regions (dict): a dictionary of detector geometry properties.  Keys should be as found in detector_areas in detector.py.  Defaults to that dictionary.

    Returns:
        np.ndarray: a 2D array of the specified detector area
    """
    if detector_regions is None:
            detector_regions = detector_areas
    rows = detector_regions[arrtype][key]['rows']
    cols = detector_regions[arrtype][key]['cols']
    r0c0 = detector_regions[arrtype][key]['r0c0']

    section = frame[r0c0[0]:r0c0[0]+rows, r0c0[1]:r0c0[1]+cols]
    if section.size == 0:
        raise Exception('Corners invalid. Tried to slice shape of {0} from {1} to {2} rows and {3} columns'.format(frame.shape, r0c0, rows, cols))
    return section

def embed(data, arrtype, key, pad_val=0, detector_regions=None):
        '''
        Embed subframe data into a full frame with a specified value per pixel everywhere else. 
        
        Args:
            data (np.ndarray):  Subframe data to embed
            arrtype (str): Keyword referencing the observation type (e.g. 'ENG' or 'SCI')
            key (str): Keyword referencing section to be sliced; must exist in detector_areas
            pad_val (float): Value to fill in each pixel outside the subframe region
            detector_regions (dict): a dictionary of detector geometry properties.  Keys should be as found in detector_areas in detector.py.  Defaults to that dictionary.

        Returns:
            np.ndarray: a 2D array of the full detector area with embedded subframe
        '''
        if detector_regions is None:
            detector_regions = detector_areas
        ff_rows = detector_regions[arrtype]['frame_rows']
        ff_cols = detector_regions[arrtype]['frame_cols']
        full_frame = pad_val*np.ones((ff_rows, ff_cols))
        rows, cols, r0c0 = unpack_geom(arrtype, key, detector_regions)
        try:
            full_frame[r0c0[0]:r0c0[0]+rows, r0c0[1]:r0c0[1]+cols] = data
        except Exception:
            raise Exception('Data does not fit in selected section')
        return full_frame

def unpack_geom(arrtype, key, detector_regions=None):
    """Safely check format of geom sub-dictionary and return values.

    Args:
        arrtype (str): Keyword referencing the observation type (e.g. 'ENG' or 'SCI')
        key (str): Desired section
        detector_regions (dict): a dictionary of detector geometry properties.  Keys should be as found in detector_areas in detector.py.  Defaults to that dictionary.

    Returns:
        tuple:
            - rows (int): Number of rows of frame
            - cols (int): Number of columns of frame
            - r0c0 (tuple): Tuple of (row position, column position) of corner closest to (0,0)
    """
    if detector_regions is None:
        detector_regions = detector_areas
    coords = detector_regions[arrtype][key]
    rows = coords['rows']
    cols = coords['cols']
    r0c0 = coords['r0c0']

    return rows, cols, r0c0

def imaging_area_geom(arrtype, detector_regions=None):
    """Return geometry of imaging area (including shielded pixels)
    in reference to full frame.  Different from normal image area.

    Args:
        arrtype (str): Keyword referencing the observation type (e.g. 'ENG' or 'SCI')
        detector_regions (dict): a dictionary of detector geometry properties.  Keys should be as found in detector_areas in detector.py.  Defaults to that dictionary.

    Returns:
        tuple:
            - rows (int): Number of rows of imaging area
            - cols (int): Number of columns of imaging area
            - r0c0 (tuple): Tuple of (row position, column position) of corner closest to (0,0)
    """
    if detector_regions is None:
        detector_regions = detector_areas
    _, cols_pre, _ = unpack_geom(arrtype, 'prescan', detector_regions)
    _, cols_serial_ovr, _ = unpack_geom(arrtype, 'serial_overscan', detector_regions)
    rows_parallel_ovr, _, _ = unpack_geom(arrtype, 'parallel_overscan', detector_regions)
    #_, _, r0c0_image = self._unpack_geom('image')
    fluxmap_rows, _, r0c0_image = unpack_geom(arrtype, 'image', detector_regions)

    rows_im = detector_regions[arrtype]['frame_rows'] - rows_parallel_ovr
    cols_im = detector_regions[arrtype]['frame_cols'] - cols_pre - cols_serial_ovr
    r0c0_im = r0c0_image.copy()
    r0c0_im[0] = r0c0_im[0] - (rows_im - fluxmap_rows)

    return rows_im, cols_im, r0c0_im

def imaging_slice(arrtype, frame, detector_regions=None):
    """Select only the real counts from full frame and exclude virtual.
    Includes shielded pixels.

    Use this to transform mask and embed from acting on the full frame to
    acting on only the image frame.

    Args:
        arrtype (str): Keyword referencing the observation type (e.g. 'ENG' or 'SCI')
        frame (array_like): Input frame
        detector_regions (dict): a dictionary of detector geometry properties.  Keys should be as found in detector_areas in detector.py.  Defaults to that dictionary.

    Returns:
        array_like: Imaging slice
    """
    rows, cols, r0c0 = imaging_area_geom(arrtype, detector_regions)
    sl = frame[r0c0[0]:r0c0[0]+rows, r0c0[1]:r0c0[1]+cols]
    return sl

def flag_cosmics(cube, fwc, sat_thresh, plat_thresh, cosm_filter, cosm_box,
                   cosm_tail, mode='image', detector_regions=None, arrtype='SCI'):
    """Identify and remove saturated cosmic ray hits and tails.

    Use sat_thresh (interval 0 to 1) to set the threshold above which cosmics
    will be detected. For example, sat_thresh=0.99 will detect cosmics above
    0.99*fwc.

    Use plat_thresh (interval 0 to 1) to set the threshold under which cosmic
    plateaus will end. For example, if plat_thresh=0.85, once a cosmic is
    detected the beginning and end of its plateau will be determined where the
    pixel values drop below 0.85*fwc.

    Use cosm_filter to determine the smallest plateaus (in pixels) that will
    be identified. A reasonable value is 1 or 2.  

    Args:
        cube (array_like, float):
            3D cube of image data (bias of zero).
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
            plateau, the cosmic masking ends at the end of the row.
        mode (string):
            If 'image', an image-area input is assumed, and if the input
            tail length is longer than the length to the end of the image-area row,
            the mask is truncated at the end of the row.
            If 'full', a full-frame input is assumed, and if the input tail length
            is longer than the length to the end of the full-frame row, the masking
            continues onto the next row.  Defaults to 'image'.
        detector_regions: (dict):  
            A dictionary of detector geometry properties.  Keys should be as 
            found in detector_areas in detector.py. Defaults to detector_areas in detector.py.
        arrtype (string):
            'ARRTYPE' from the header associated with the input data cube.  Defaults to 'SCI'.

    Returns:
        array_like, int:
            Mask for pixels that have been set to zero.

    Notes
    -----
    This algorithm uses a row by row method for cosmic removal. It first finds
    streak rows, which are rows that potentially contain cosmics. It then
    filters each of these rows in order to differentiate cosmic hits (plateaus)
    from any outlier saturated pixels. For each cosmic hit it finds the leading
    ledge of the plateau and kills the plateau (specified by cosm_filter) and
    the tail (specified by cosm_tail).

    ::

        |<-------- streak row is the whole row ----------------------->|
         ......|<-plateau->|<------------------tail---------->|.........

    B Nemati and S Miller - UAH - 02-Oct-2018
    Kevin Ludwick - UAH - 2024

    """
    mask = np.zeros(cube.shape, dtype=int)

    if detector_regions is None:
        detector_regions = detector_areas

    im_starting_row = 0
    im_ending_row = mask.shape[1] - 1 # - 1 to get the index, not size
    im_starting_col = 0
    im_ending_col = mask.shape[2] - 1 # - 1 to get the index, not size

    # Do a cheap prefilter for rows that don't have anything bright
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        max_rows = np.nanmax(cube, axis=-1,keepdims=True)
    ji_streak_rows = np.transpose(np.array((max_rows >= sat_thresh*fwc).nonzero()[:-1]))

    for j,i in ji_streak_rows:
        row = cube[j,i]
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
                if i_beg+cosm_filter+cosm_tail+1 > mask.shape[2]:
                    ex_l = np.append(ex_l,
                            i_beg+cosm_filter+cosm_tail+1-mask.shape[2])
                    cutoffs = np.append(cutoffs, i+1)
                streak_end = int(min(i_beg+cosm_filter+cosm_tail+1,
                                mask.shape[2]))
                mask[j, i, i_beg:streak_end] = 1
                # implement cosm_box
                # can't have cosm_box appear in non-image pixels
                st_row = max(i-cosm_box, im_starting_row)
                end_row = min(i+cosm_box+1, im_ending_row+1)
                st_col = max(i_beg-cosm_box, im_starting_col)
                end_col = min(i_beg+cosm_box+1, im_ending_col+1)
                mask[j, st_row:end_row, st_col:end_col] = 1
                pass

        if mode == 'full' and len(ex_l) > 0:
            mask_rav = mask[j].ravel()
            for k in range(len(ex_l)):
                row = cutoffs[k]
                rav_ind = int(row * mask.shape[2] - 1)
                mask_rav[rav_ind:rav_ind + int(ex_l[k])] = 1


    return mask

def find_plateaus(streak_row, fwc, sat_thresh, plat_thresh, cosm_filter):
    """Find the beginning index of each cosmic plateau in a row.

    Args:
        streak_row (array_like, float):
            Row with possible cosmics.
        fwc (float):
            Full well capacity of detector *in DNs*.  Note that this may require a
            conversion as FWCs are usually specified in electrons, but the image
            is in DNs at this point.
        sat_thresh (float):
            Multiplication factor for fwc that determines saturated cosmic pixels.
        plat_thresh (float):
            Multiplication factor for fwc that determines edges of cosmic plateau.
        cosm_filter (float):
            Minimum length in pixels of cosmic plateaus to be identified.

    Returns:
        array_like, int:
            Index of plateau beginnings, or None if there is no plateau.
    """
    # Lowpass filter row to differentiate plateaus from standalone pixels
    # The way median_filter works, it will find cosmics that are cosm_filter-1
    # wide. Add 1 to cosm_filter to correct for this
    #filtered = median_filter(streak_row, cosm_filter+1, mode='nearest')
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        # relevant for median_filter_mode = 2 when flagging non-saturating 
        # cosmic rays (marks pixels already flagged as NaN); behaves slightly differently 
        # from median_filter in that it averages the two middle elements instead of taking median value
        if np.isnan(streak_row).any(): 
            filtered = vectorized_filter(streak_row, function=np.nanmedian, size=cosm_filter+1, mode='nearest')
        else: # maintain same previous behavior for cases when median_filter_mode != 2 by using median_filter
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
    
def calc_sat_fwc(emgain_arr,fwcpp_arr,fwcem_arr,sat_thresh):
	"""Calculates the lowest full well capacity saturation threshold for each frame.

    Args:
        emgain_arr (np.array): 1D array of the EM gain value for each frame.
        fwcpp_arr (np.array): 1D array of the full-well capacity in the image
            frame (before em gain readout) value for each frame.
        fwcem_arr (np.array): 1D array of the full-well capacity in the EM gain
            register for each frame.
        sat_thresh (float): Multiplier for the full-well capacity to determine
            what qualifies as saturation. A reasonable value is 0.99

    Returns:
        np.array: lowest full well capacity saturation threshold for frames
    """
	possible_sat_fwcs_arr = np.append((emgain_arr * fwcpp_arr)[:,np.newaxis], fwcem_arr[:,np.newaxis],axis=1)
	sat_fwcs = sat_thresh * np.min(possible_sat_fwcs_arr,axis=1)

	return sat_fwcs

def nan_flags(dataset,threshold=1):
    """Replaces each DQ-flagged pixel (>= the given threshold) in the dataset with np.nan.

    Args:
        dataset (corgidrp.data.Dataset): input dataset.
        threshold (int, optional): DQ threshold to replace with nans. Defaults to 1.

    Returns:
        corgidrp.data.Dataset: dataset with flagged pixels replaced.
    """

    dataset_out = dataset.copy()

    # mask bad pixels
    bad = np.where(dataset_out.all_dq >= threshold)
    dataset_out.all_data[bad] = np.nan

    new_error = np.zeros_like(dataset_out.all_data)
    new_error[bad] = np.nan
    dataset_out.add_error_term(new_error, 'DQ flagged')
    
    return dataset_out

def flag_nans(dataset,flag_val=1):
    """Assigns a DQ flag to each nan pixel in the dataset.

    Args:
        dataset (corgidrp.data.Dataset): input dataset.
        flag_val (int, optional): DQ value to assign. Defaults to 1.

    Returns:
        corgidrp.data.Dataset: dataset with nan values flagged.
    """

    dataset_out = dataset.copy()

    # mask bad pixels
    bad = np.isnan(dataset_out.all_data)
    dataset_out.all_dq[bad] = flag_val

    return dataset_out

def ENF(g, Nem):
    """Returns the extra-noise function (ENF).
    
    Args:
        g (float): EM gain.  >= 1.
        Nem (int): Number of gain register cells.
    
    Returns:
        float : ENF, extra-noise function
    """
    return np.sqrt(2*(g-1)*g**(-(Nem+1)/Nem) + 1/g) 


# ---------------------------------------------------------------------------
# Empirical cosmic-ray model, built from 250,000 cosmic rays in the CAR114-117 on-orbit data
# (dark hole excluded). Every detector row of a cosmic ray has its own serial tail (from the EM
# register) whose amplitude depends on the charge in that row, in DN, and hardly on the EM gain.
# CR_TAIL_TABLE[i, j] is the number of columns after the row's bright end over which the mean
# tail still exceeds CR_TAIL_THRESH_DN[i], for a row charge of 10**CR_TAIL_LOG10Q[j] DN.
# ---------------------------------------------------------------------------
CR_TAIL_LOG10Q = np.array([2.228, 2.362, 2.644, 2.882, 3.133, 3.382, 3.631, 3.882, 4.143, 4.393,
                           4.613, 4.833, 5.08, 5.344])
CR_TAIL_THRESH_DN = np.array([100, 50, 30, 20, 10, 5, 3])
CR_TAIL_TABLE = np.array([
    [0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 10, 14, 18, 21],
    [0, 0, 1, 2, 2, 3, 5, 6, 9, 11, 15, 24, 33, 46],
    [1, 1, 2, 2, 3, 5, 6, 8, 11, 14, 21, 41, 54, 91],
    [2, 2, 2, 3, 4, 6, 8, 10, 13, 17, 30, 64, 89, 116],
    [2, 2, 4, 5, 6, 8, 11, 13, 17, 28, 61, 131, 206, 210],
    [4, 4, 5, 7, 9, 11, 13, 17, 29, 56, 127, 299, 299, 299],
    [4, 5, 7, 9, 11, 13, 17, 23, 47, 94, 222, 299, 299, 299]], dtype=float)


def cr_tail_length(row_charge_dn, tail_threshold_dn=20):
    """Number of pixels of serial tail to mask after one row of a cosmic ray (from CR_TAIL_TABLE).

    Args:
        row_charge_dn (float): charge (DN, bias subtracted) in this row of the cosmic ray.
        tail_threshold_dn (float): mask the tail until its expected mean excess drops below this (DN).
            Interpolated in log between the tabulated thresholds, 3 to 100 DN.

    Returns:
        int: number of pixels after the row's bright end to mask.
    """
    if row_charge_dn <= 0:
        return 0
    threshold = float(np.clip(tail_threshold_dn, CR_TAIL_THRESH_DN.min(), CR_TAIL_THRESH_DN.max()))
    log_charge = np.log10(row_charge_dn)
    lengths = [np.interp(log_charge, CR_TAIL_LOG10Q, row, left=0, right=row[-1]) for row in CR_TAIL_TABLE]
    # interpolate between thresholds in log; the table is ordered by decreasing threshold
    length = np.interp(np.log10(threshold), np.log10(CR_TAIL_THRESH_DN[::-1]), lengths[::-1])
    return int(np.ceil(length))


def robust_sigma(x):
    """Gaussian-equivalent standard deviation from the median absolute deviation of the finite values
    below the 99th percentile."""
    x = np.asarray(x)[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    x = x[x <= np.percentile(x, 99)]
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def cr_noise_map(scene_dn, read_sigma_dn, emgain, kgain, residual=None, variability=None):
    """Noise (DN) of each pixel of a frame about a static scene.

    Read noise, plus the EM-amplified shot noise of the scene, plus a term proportional to the scene
    for frame-to-frame changes of the scene (pointing jitter, wavefront drift).

    Args:
        scene_dn (np.ndarray): static scene (DN, bias and background subtracted).
        read_sigma_dn (float): read noise (DN).
        emgain (float): EM gain.
        kgain (float): k gain (e-/DN).
        residual (np.ndarray): frame minus scene (DN). Used to measure the variability when that is None.
        variability (float): fractional frame-to-frame variability of the scene. If None, it is measured
            from the scatter of residual / scene in bright scene pixels, minus the expected shot and read noise.

    Returns:
        tuple: (noise map in DN, variability used)
    """
    scene = np.clip(scene_dn, 0, None)
    excess_noise_factor_sq = 2.0 - 1.0 / max(emgain, 1.0)
    variance = read_sigma_dn ** 2 + excess_noise_factor_sq * (emgain / kgain) * scene
    if variability is None:
        variability = 0.0
        if residual is not None:
            bright = scene > 30 * read_sigma_dn
            if bright.sum() >= 50:
                ratio = residual[bright] / scene[bright]
                measured = 1.4826 * np.median(np.abs(ratio - np.median(ratio)))
                expected = np.median(np.sqrt(variance[bright]) / scene[bright])
                variability = float(np.sqrt(max(measured ** 2 - expected ** 2, 0)))
    return np.sqrt(variance + (variability * scene) ** 2), variability


def detect_cosmics_temporal(residual, noise_dn, emgain, kgain, seed_nsigma=10, seed_electrons=25,
                            grow_nsigma=4, grow_electrons=3):
    """Find cosmic rays as positive outliers of one frame from the static scene of its repeats.

    Hysteresis segmentation: seed pixels above max(seed_nsigma * noise, seed_electrons) are grown
    into the connected (8-neighbour) pixels above max(grow_nsigma * noise, grow_electrons). This keeps
    whole multi-row heads and oblique tracks. Electron thresholds are converted with emgain / kgain.

    Args:
        residual (np.ndarray): frame minus static scene (DN).
        noise_dn (np.ndarray or float): noise of each pixel (DN), e.g. from cr_noise_map. Set it to
            infinity where no detection is wanted.
        emgain (float): EM gain of the frame.
        kgain (float): k gain (e-/DN).
        seed_nsigma (float): seed threshold in units of the noise.
        seed_electrons (float): seed threshold in electrons before EM gain.
        grow_nsigma (float): grow threshold in units of the noise.
        grow_electrons (float): grow threshold in electrons before EM gain.

    Returns:
        np.ndarray: boolean map of the cosmic-ray pixels.
    """
    dn_per_electron = emgain / kgain
    seed = residual > np.maximum(seed_nsigma * noise_dn, seed_electrons * dn_per_electron)
    grow = seed | (residual > np.maximum(grow_nsigma * noise_dn, grow_electrons * dn_per_electron))
    labels, n_regions = ndimage.label(grow, structure=np.ones((3, 3)))
    keep = np.zeros(n_regions + 1, bool)
    keep[labels[seed]] = True
    keep[0] = False
    return keep[labels]


def _cosmic_ray_rows(core, residual):
    """Yield (row, columns, residual values) for every row of every connected (8-neighbour) cosmic ray."""
    labels, _ = ndimage.label(core, structure=np.ones((3, 3)))
    for number, region in enumerate(ndimage.find_objects(labels), start=1):
        in_ray = labels[region] == number
        for row_offset in np.nonzero(in_ray.any(axis=1))[0]:
            row = region[0].start + row_offset
            columns = np.nonzero(in_ray[row_offset])[0] + region[1].start
            yield row, columns, residual[row, columns]


def mask_cosmics_model(core, residual, tail_threshold_dn=20, dilation=1):
    """Mask detected cosmic rays with the empirical model.

    The cosmic-ray pixels are dilated by `dilation` pixels and every row of each cosmic ray gets a serial
    tail after its bright end (the last pixel at least half the row's peak), of length
    cr_tail_length(charge of that row, tail_threshold_dn). Tails may run past the image area.

    Args:
        core (np.ndarray): boolean map of the detected cosmic-ray pixels.
        residual (np.ndarray): frame (DN), scene subtracted where available, used for each row's charge.
        tail_threshold_dn (float): see cr_tail_length.
        dilation (int): dilation (pixels) of the cosmic-ray pixels.

    Returns:
        np.ndarray: boolean mask.
    """
    mask = ndimage.binary_dilation(core, np.ones((3, 3)), iterations=int(dilation)) if dilation else core.copy()
    for row, columns, values in _cosmic_ray_rows(core, residual):
        length = cr_tail_length(values.sum(), tail_threshold_dn)
        if length > 0:
            bright_end = columns[values >= 0.5 * values.max()].max()
            mask[row, bright_end + 1:bright_end + 1 + length] = True
    return mask


def mask_cosmics_fixed(core, residual, box, tail):
    """Mask detected cosmic rays with a fixed box and tail, like flag_cosmics does for plateaus.

    Masks the cosmic-ray pixels, a (2 * box + 1) square centred on the brightest pixel of each cosmic
    ray, and `tail` pixels after the last pixel of each of its rows.

    Args:
        core (np.ndarray): boolean map of the detected cosmic-ray pixels.
        residual (np.ndarray): frame (DN), used to find the brightest pixel of each cosmic ray.
        box (int): half-width (pixels) of the box around the brightest pixel.
        tail (int): tail length (pixels).

    Returns:
        np.ndarray: boolean mask.
    """
    mask = core.copy()
    labels, _ = ndimage.label(core, structure=np.ones((3, 3)))
    for number, region in enumerate(ndimage.find_objects(labels), start=1):
        values = np.where(labels[region] == number, residual[region], -np.inf)
        row, col = np.add(np.unravel_index(np.argmax(values), values.shape), (region[0].start, region[1].start))
        mask[max(row - box, 0):row + box + 1, max(col - box, 0):col + box + 1] = True
    for row, columns, _ in _cosmic_ray_rows(core, residual):
        mask[row, columns.max() + 1:columns.max() + 1 + tail] = True
    return mask
