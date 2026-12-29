# Place to put detector-related utility functions

from numbers import Integral, Real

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
from corgidrp.spec import read_cent_wave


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


def coronagraph_iwa_mask(header, shape, radius=None, platescale=0.0218, pol_beams_sep_diam=7.5,
                         pol_beams_alignment_angle_wp1=0, pol_beams_alignment_angle_wp2=45):
    """Identify pixels inside the coronagraph inner working angle for L1 CR searches.

    Args:
        header (astropy.io.fits.Header): Science extension header.
        shape (tuple): Image dimensions ``(n_rows, n_cols)``.
        radius (float): Radius in lambda/D. Defaults to 3 for NFOV and 5.9 for WFOV.
        platescale (float): Detector scale in arcseconds per pixel.
        pol_beams_sep_diam (float): Separation of the polarization beams in arcseconds.
        pol_beams_alignment_angle_wp1 (float): POL0 beam angle in degrees.
        pol_beams_alignment_angle_wp2 (float): POL45 beam angle in degrees.

    Returns:
        numpy.ndarray: Boolean mask of shape ``(n_rows, n_cols)`` with True
        inside the protected region.
    """
    mode = header.get("LSAMNAME")
    prism = header.get("DPAMNAME")
    if radius is None:
        radius = {"NFOV": 3, "WFOV": 5.9}.get(mode, 0)
    if radius <= 0 or mode == "OPEN" or header.get("CFAMNAME") == "DARK" or prism not in ("IMAGING", "POL0", "POL45"):
        return np.zeros(shape, dtype=bool)

    wavelength = read_cent_wave(header["CFAMNAME"])[0] * 1e-9
    radius_pixels = round(radius * (wavelength / 2.36) * 206265 / platescale)
    cx, cy = header.get("EACQ_COL"), header.get("EACQ_ROW")
    if not cx or not cy:
        cx, cy = 512, 512
    y, x = np.ogrid[:shape[0], :shape[1]]
    if prism == "IMAGING":
        return (x - cx)**2 + (y - cy)**2 < radius_pixels**2

    angle = pol_beams_alignment_angle_wp1 if prism == "POL0" else pol_beams_alignment_angle_wp2
    dx = round(pol_beams_sep_diam * np.cos(np.deg2rad(angle)) / (2 * platescale))
    dy = round(pol_beams_sep_diam * np.sin(np.deg2rad(angle)) / (2 * platescale))
    ordinary = (x - (cx - dx))**2 + (y - (cy + dy))**2 < radius_pixels**2
    extraordinary = (x - (cx + dx))**2 + (y - (cy - dy))**2 < radius_pixels**2
    return ordinary | extraordinary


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


def _temporal_groups(dataset):
    """Group native exposures by visit and configuration, retaining input indices.

    Each visit has one roll, so changes in measured orientation do not split it.

    Args:
        dataset (corgidrp.data.Dataset): Exposures on a common detector grid.

    Returns:
        tuple: Lists of comparable frame indices and a mapping of skipped indices to reasons.
    """
    # Group by the commanded gain and pointing. Applied gain and measured
    # FSM positions fluctuate even in a single stable CAR exposure sequence.
    science_keys = ["EXPTIME", "EMGAIN_C", "BUNIT", "ARRTYPE", "OPMODE", "FRMTYPE",
                    "CFAMNAME", "FPAMNAME", "FSAMNAME", "LSAMNAME", "SPAMNAME",
                    "DPAMNAME", "DETPIX0X", "DETPIX0Y", "EACQ_ROW", "EACQ_COL"]
    exclusions = ("IS_BAD", "SATSPOTS", "ISACQ", "SPBAL", "ISHOWFSC", "ISPC", "FSMRSTR")
    skipped = {}
    for index, frame in enumerate(dataset):
        primary, header = frame.pri_hdr, frame.ext_hdr
        reason = next((key for key in exclusions if header.get(key)), None)
        if reason or (header.get("NUM_FR") or 1) > 1:
            skipped[index] = reason or "combined exposure"
            continue
        settings = (header.get("EXPTIME"), header.get("EMGAIN_C"))
        if (not primary.get("VISITID") or header.get("SATSPOTS") is None
                or any(not isinstance(v, Real) or not np.isfinite(v) or v <= 0 for v in settings)):
            skipped[index] = "missing visit or exposure settings"

    # KGAINPAR affects the conversion only in DN. BUNIT is itself a split
    # key, so the first frame identifies the units of the whole group.
    in_dn = np.array([frame.ext_hdr.get("BUNIT") == "DN" for frame in dataset])
    groups = []
    for dn in np.unique(in_dn):
        keys = science_keys + ["KGAINPAR"] if dn else science_keys
        partitions, _ = dataset.split_dataset(
            prihdr_keywords=["VISITID", "TARGET", "PSFREF"], exthdr_keywords=keys,
            return_indices=True, group_missing=True)
        for indices in partitions:
            if in_dn[indices[0]] == dn:
                eligible = [i for i in indices.tolist() if i not in skipped]
                if eligible:
                    groups.append(eligible)
    return groups, skipped


def detect_cosmic_rays_temporal(input_dataset, sigma=6.0, min_frames=20, min_valid=16,
                                cosm_tail=8, seed_existing_cr=False, skip_coronagraph_iwa=True,
                                min_excess_electrons=None, max_band_samples=2**20):
    """Flag positive temporal outliers and serial tails in native detector coordinates.

    Run on bias-subtracted L1 exposures after spatial CR detection or on
    individual calibrated frames before interpolation and registration.
    Each pass recomputes the reference using the remaining unflagged samples.
    Each pixel is compared with its within-group median. The scale is 1.4826
    times the median absolute deviation, floored at the median positive
    combined ERR for L2b and L3. Only finite, DQ-zero samples participate.
    Pixels with no usable scale or too few samples cannot seed detections.

    Args:
        input_dataset (corgidrp.data.Dataset): Complete groups of 2-D exposures.
            SCI and DQ have shape ``(n_frames, n_rows, n_cols)``. ERR has shape
            ``(n_frames, n_layers, n_rows, n_cols)`` with combined uncertainty
            in layer 0.
        sigma (float): Strict upper threshold in noise scales. Defaults to 6.
        min_frames (int): Minimum comparable exposures per group. Defaults to 20.
        min_valid (int): Minimum usable exposures per pixel. Defaults to 16.
        cosm_tail (int): Additional columns to the right of each hit for EM
            gain above unity. Defaults to 8. Zero disables growth.
        seed_existing_cr (bool): Also extend existing CR flags. Repeated passes
            can extend previously masked tails again. Defaults to False.
        skip_coronagraph_iwa (bool): Protect the L1 inner working angle. Defaults to True.
        min_excess_electrons (float): Additional minimum excess above the median
            in input electrons. Defaults to 15 at L1 and L2a with EM gain above
            unity and zero otherwise. Set to zero for the sigma test alone.
            Conversion to DN requires a positive KGAINPAR in the SCI header.
        max_band_samples (int): Target number of pixel samples per band across
            all frames in a group. Defaults to 2**20 (1,048,576). Lower values
            reduce temporary memory use down to one full row per frame.

    Returns:
        corgidrp.data.Dataset: Copy with the same array shapes and frame order,
        additional CR flags in DQ, and updated processing history.

    Raises:
        ValueError: For invalid options, non-image stacks or an unavailable
            conversion from input electrons to SCI units.
    """

    # Check the detection thresholds, sample counts and tail length.
    if not 0 < sigma < np.inf:
        raise ValueError("sigma must be finite and positive")
    if min_excess_electrons is not None and not 0 <= min_excess_electrons < np.inf:
        raise ValueError("min_excess_electrons must be finite and nonnegative")
    if not 3 <= min_valid <= min_frames:
        raise ValueError("Require 3 <= min_valid <= min_frames")
    if not isinstance(cosm_tail, Integral) or cosm_tail < 0:
        raise ValueError("cosm_tail must be a nonnegative integer")
    if not isinstance(max_band_samples, Integral) or max_band_samples < 1:
        raise ValueError("max_band_samples must be a positive integer")

    if np.ndim(input_dataset.all_data) != 3:
        raise ValueError("Temporal masking requires a stack of 2-D exposures")

    # Keep the original frame order and leave short or excluded groups unchanged.
    groups, skipped = _temporal_groups(input_dataset)
    dataset = input_dataset.copy()
    cr_flag = data.get_flag_to_value_map()["pixel_affected_by_cosmic_ray"]
    for indices in groups:
        n_frames = len(indices)
        if n_frames < min_frames:
            for index in indices:
                skipped[index] = f"only {n_frames} comparable exposures"
            continue

        # A group shares one commanded gain, but the measured or applied gain
        # can vary from frame to frame. Use the best available value for each.
        header = dataset[indices[0]].ext_hdr
        level = header.get("DATALVL")
        gains = np.full(n_frames, header["EMGAIN_C"], dtype=float)
        for i, index in enumerate(indices):
            frame_header = dataset[index].ext_hdr
            for key in ("EMGAIN_M", "EMGAIN_A"):
                value = frame_header.get(key)
                if isinstance(value, Real) and np.isfinite(value) and value > 0:
                    gains[i] = value
                    break
        em_active = (gains > 1) & (header.get("ARRTYPE") != "ENG_CONV")

        # At low counts, MAD can reflect read noise alone. Require an extra
        # 15 input electrons by default for early EM exposures.
        if min_excess_electrons is None:
            default_excess = 15.0 if level in ("L1", "L2a") else 0.0
            min_excess = np.where(em_active, default_excess, 0.0)
        else:
            min_excess = np.full(n_frames, min_excess_electrons, dtype=float)

        # Convert the per-frame floor (n_frames,) to the group's SCI units.
        unit = header.get("BUNIT")
        if min_excess.any():
            if unit == "DN":
                kgain = header.get("KGAINPAR")
                if not isinstance(kgain, Real) or not np.isfinite(kgain) or kgain <= 0:
                    raise ValueError("Temporal masking in DN requires positive KGAINPAR or min_excess_electrons=0")
                min_excess = min_excess * gains / kgain
            elif unit == "detected EM electron":
                min_excess *= gains
            elif unit == "photoelectron/s":
                min_excess /= header["EXPTIME"]
            elif unit not in ("detected electron", "photoelectron"):
                raise ValueError(f"Cannot convert min_excess_electrons to BUNIT={unit!r}")

        # Restrict both hits and tails to the science image. At L1, protect
        # the same inner working angle as the spatial cosmic-ray detector.
        height, width = dataset.all_data.shape[1:]
        row0, col0 = 0, 0
        region = detector_areas.get(header.get("ARRTYPE"))
        if region and (height, width) == (region["frame_rows"], region["frame_cols"]):
            height, width, (row0, col0) = unpack_geom(header["ARRTYPE"], "image")
        columns = slice(col0, col0 + width)
        protected = None
        if level == "L1" and skip_coronagraph_iwa:
            protected = coronagraph_iwa_mask(header, (height, width))

        core_counts = np.zeros(n_frames, dtype=int)
        tail_counts = np.zeros_like(core_counts)
        tested = mad_only = 0
        tail_length = min(int(cosm_tail), width - 1) if em_active.any() else 0

        # One row across all frames contains n_frames * width samples.
        # Round the sample budget (8 MiB per float64 array by default) down
        # to whole rows, keeping at least one even if it exceeds the budget.
        # This keeps each pixel's time series and each CR tail in one band.
        band_height = max(1, max_band_samples // (n_frames * width))
        for start in range(0, height, band_height):
            stop = min(start + band_height, height)
            rows = slice(row0 + start, row0 + stop)
            science = np.asarray(dataset.all_data[indices, rows, columns], dtype=float)
            dq = dataset.all_dq[indices, rows, columns]
            good = (dq == 0) & np.isfinite(science)
            if protected is not None:
                good &= ~protected[start:stop]

            # Reduce (n_frames, band_rows, width) over time at each detector
            # pixel. Defects and crop padding can leave a pixel entirely empty.
            samples = np.where(good, science, np.nan)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
                center = np.nanmedian(samples, axis=0)
                noise = 1.4826 * np.nanmedian(np.abs(samples - center), axis=0)

                # L1 and L2a ERR lack shot noise. At later levels, use the
                # median positive combined ERR as a lower bound where available.
                err_floor = np.zeros_like(center)
                if level in ("L2b", "L3"):
                    errors = np.asarray(dataset.all_err[indices, 0, rows, columns], dtype=float)
                    usable = good & np.isfinite(errors) & (errors > 0)
                    err_floor = np.nanmedian(np.where(usable, errors, np.nan), axis=0)
                    noise = np.fmax(noise, err_floor)

            # Select pixels with enough valid frames and a usable noise estimate.
            supported = (good.sum(axis=0) >= min_valid) & np.isfinite(noise) & (noise > 0)

            # Use the larger of the sigma threshold and the minimum excess.
            threshold = np.maximum(sigma * noise, min_excess[:, None, None])

            # Identify cosmic rays in each frame relative to the temporal median.
            hits = good & supported & (science > center + threshold)

            # Record diagnostics for FITS HISTORY before growing tails.
            tested += np.count_nonzero(supported)
            mad_only += np.count_nonzero(supported & ~(err_floor > 0))
            core_counts += hits.sum(axis=(1, 2))

            # Grow once toward increasing column from the original seeds.
            # A one-sided window stops at the row edge and counts overlaps once.
            if tail_length:
                seeds = hits
                if seed_existing_cr:
                    prior = (dq & cr_flag) != 0
                    if protected is not None:
                        prior &= ~protected[start:stop]
                    seeds = hits | prior
                grown = ndimage.maximum_filter1d(
                    seeds, tail_length + 1, axis=-1, origin=tail_length // 2, mode="constant")
                tails = grown & good & ~hits & em_active[:, None, None]
                tail_counts += tails.sum(axis=(1, 2))
                hits |= tails
            dq[hits] |= cr_flag
            dataset.all_dq[indices, rows, columns] = dq

        # Record group support and the number of new flags in each frame.
        for i, index in enumerate(indices):
            history = dataset[index].ext_hdr.add_history
            history(f"Temporal CR mask applied to group of {n_frames} frames.")
            history(f"Tested {tested} pixels ({mad_only} without an ERR floor).")
            history(f"Min excess={min_excess[i]:.8g} {header.get('BUNIT', 'SCI units')}. "
                    f"New hits={core_counts[i]}, tails={tail_counts[i]}.")

    for index, reason in skipped.items():
        dataset[index].ext_hdr.add_history(f"Skipped temporal cosmic rays: {reason}.")
    dataset.update_after_processing_step(
        f"Checked temporal cosmic rays at {sigma} sigma with cosm_tail={cosm_tail}, "
        f"min_frames={min_frames}, min_valid={min_valid}, seed_existing_cr={seed_existing_cr}, "
        f"skip_coronagraph_iwa={skip_coronagraph_iwa}, min_excess_electrons={min_excess_electrons}.")
    return dataset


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
