# A file that holds the functions that transmogrify l3 data to l4 data 
import warnings
from numbers import Integral
import numpy as np
import os
import pyklip.rdi
from pyklip.klip import rotate, collapse_data
import scipy.ndimage
import astropy.wcs
from astropy.wcs import WCS

import corgidrp
from corgidrp import data
from corgidrp import check
from corgidrp.detector import _temporal_groups
from corgidrp.combine import derotate_arr, prop_err_dq, combine_subexposures
from corgidrp import star_center
from corgidrp.klip_fm import meas_klip_thrupt
from corgidrp.corethroughput import get_1d_ct
from astropy.io import fits
from scipy.ndimage import shift
from numpy.lib.stride_tricks import sliding_window_view
from corgidrp import spec
from corgidrp.spec import compute_psf_centroid, create_wave_cal, read_cent_wave, get_shift_correlation, star_pos_spec
from corgidrp.spec import DEFAULT_SPEC_EXTRACT_HEIGHTS
from corgidrp import pol
from corgidrp import fluxcal
from astropy.io.fits.verify import VerifyWarning
from astropy.wcs import FITSFixedWarning
from pytest import approx

def _nanmedian_filter_vectorized(arr, kernelsize):
    """Compute nanmedian over a sliding spatial window for every pixel in arr.

    Works for any array dimensionality; the spatial axes are assumed to be the
    last two.

    Args:
        arr (numpy.ndarray): input array with NaN at bad-pixel locations.
        kernelsize (int): side length of the square median-filter window.

    Returns:
        numpy.ndarray: filtered array of the same shape as arr.
    """
    half_k = kernelsize // 2
    pad = [(0, 0)] * (arr.ndim - 2) + [(half_k, half_k), (half_k, half_k)]
    padded = np.pad(arr, pad, mode='constant', constant_values=np.nan)
    windows = sliding_window_view(padded, (kernelsize, kernelsize), axis=(-2, -1))
    flat = windows.reshape(windows.shape[:-2] + (-1,))   # (..., H, W, k*k)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        return np.nanmedian(flat, axis=-1)


def _temporal_median(values, donors, min_donors):
    """Compute medians over time only at pixels with enough finite donors.

    Args:
        values (numpy.ndarray): SCI with shape ``(frames, ..., rows, cols)`` or
            ERR with shape ``(frames, layers, ..., rows, cols)`` for one group.
        donors (numpy.ndarray): Boolean mask of eligible samples at affected
            pixels, shaped like SCI with a singleton layer axis for ERR.
        min_donors (int): Minimum number of finite samples per pixel and layer.

    Returns:
        numpy.ndarray: Medians with the frame axis removed and NaN where
        the group has insufficient support.
    """
    valid = donors & np.isfinite(values)
    supported = valid.sum(axis=0) >= min_donors
    median = np.full(supported.shape, np.nan, dtype=values.dtype)
    if supported.any():
        samples = np.where(valid[:, supported], values[:, supported], np.nan)
        median[supported] = np.nanmedian(samples, axis=0)
    return median


def replace_bad_pixels(input_dataset, kernelsize=3, dq_thresh=1, vectorized_threshold=0.01,
                       fill_value=0, method="spatial", min_donors=5):
    """Interpolate over bad pixels and fill any remaining NaNs.

    Temporal replacement uses finite, DQ-zero samples at the same detector
    pixel within a visit and exposure configuration. Run it before distortion
    correction or registration. Each ERR layer is interpolated separately.
    Satellite-spot frames, other excluded exposures and pixels with too few
    donors use the spatial median. Both methods use the original masked data.

    Args:
        input_dataset (corgidrp.data.Dataset): input L3 dataset with bad pixels
        kernelsize (int, optional): Size of median filter window in pixels. Defaults to 3.
        dq_thresh (int, optional): Minimum DQ value for a pixel to be replaced. Defaults to 1.
        vectorized_threshold (float, optional): Bad-pixel fraction above which a
            full-array vectorized nanmedian filter is used instead of a sparse
            per-pixel loop. The vectorized path is faster when many pixels are
            bad; the sparse path is faster when very few are. Defaults to 0.01.
        fill_value (float, optional): Value used for all NaNs remaining in the
            image and error arrays after interpolation, including pre-existing
            NaNs. Defaults to 0.
        method (str, optional): Use a local median (``"spatial"``, the default)
            or try the temporal median first (``"temporal"``).
        min_donors (int, optional): Minimum valid exposures for a temporal
            median at each pixel. Defaults to 5.

    Returns:
        corgidrp.data.Dataset: A copy with bad image and error values interpolated
            where possible and remaining NaNs filled. The bad pixel map is unchanged.

    Raises:
        ValueError: If the method is unknown or the temporal donor count is invalid.
    """
    if method not in ("spatial", "temporal"):
        raise ValueError("method must be 'spatial' or 'temporal'")
    if method == "temporal" and (not isinstance(min_donors, Integral) or min_donors < 1):
        raise ValueError("min_donors must be a positive integer")

    dataset = input_dataset.copy()
    im_data = dataset.all_data
    im_err = dataset.all_err

    im_dq_bool = dataset.all_dq >= dq_thresh
        
    im_data[im_dq_bool] = np.nan
    # Broadcast dq mask across the error-layer axis (axis 1 of im_err)
    im_err[:] = np.where(im_dq_bool[:, np.newaxis], np.nan, im_err)

    bp_count = int(np.sum(im_dq_bool))
    im_replaced = im_data.copy()
    err_replaced = im_err.copy()

    spatial_mask = im_dq_bool
    temporal_count = 0
    if method == "temporal" and bp_count:
        groups, _ = _temporal_groups(dataset)
        for indices in groups:
            # A flagged sample needs at least min_donors other exposures.
            if len(indices) <= min_donors:
                continue

            # Restrict donors to affected locations and exclude every DQ flag,
            # even when dq_thresh selects only a subset of flags for repair.
            affected = im_dq_bool[indices].any(axis=0)
            if not affected.any():
                continue
            science = im_data[indices]
            donors = affected & (dataset.all_dq[indices] == 0) & np.isfinite(science)
            image_median = _temporal_median(science, donors, min_donors)
            error_median = _temporal_median(im_err[indices], donors[:, None], min_donors)

            # Keep the masked originals intact for spatial interpolation.
            for i in indices:
                np.copyto(im_replaced[i], image_median, where=im_dq_bool[i])
                np.copyto(err_replaced[i], error_median, where=im_dq_bool[i])

        temporal_count = np.count_nonzero(im_dq_bool & np.isfinite(im_replaced))
        spatial_mask = im_dq_bool & (np.isnan(im_replaced) | np.isnan(err_replaced).any(axis=1))

    # Fill only missing values, since SCI and individual ERR layers can have
    # different numbers of valid donors.
    if spatial_mask.any():
        bad_fraction = np.count_nonzero(spatial_mask) / spatial_mask.size
        if bad_fraction >= vectorized_threshold:
            # Vectorized path: fast for high bad-pixel fractions.
            # Applies a full-array sliding-window nanmedian, then copies results
            # only at bad-pixel locations.
            im_filtered = _nanmedian_filter_vectorized(im_data, kernelsize)
            err_filtered = _nanmedian_filter_vectorized(im_err, kernelsize)
            np.copyto(im_replaced, im_filtered, where=spatial_mask & np.isnan(im_replaced))
            np.copyto(err_replaced, err_filtered, where=spatial_mask[:, None] & np.isnan(err_replaced))
        else:
            # Sparse path: fast for low bad-pixel fractions.
            # Visits only bad-pixel locations; O(n_bad) nanmedian calls instead
            # of O(n_total).
            # im_data axes: (n_frames, [extra...], H, W)
            # im_err  axes: (n_frames, n_err, [extra...], H, W)
            half_k = kernelsize // 2
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                for idx in np.argwhere(spatial_mask):
                    row, col = int(idx[-2]), int(idx[-1])
                    r0 = max(0, row - half_k)
                    r1 = min(im_data.shape[-2], row + half_k + 1)
                    c0 = max(0, col - half_k)
                    c1 = min(im_data.shape[-1], col + half_k + 1)

                    frame_idx = int(idx[0])
                    mid = tuple(int(x) for x in idx[1:-2])

                    data_prefix = (frame_idx,) + mid
                    if np.isnan(im_replaced[tuple(idx)]):
                        im_replaced[tuple(idx)] = np.nanmedian(im_data[data_prefix][r0:r1, c0:c1])

                    for e in range(im_err.shape[1]):
                        err_prefix = (frame_idx, e) + mid
                        if np.isnan(err_replaced[err_prefix + (row, col)]):
                            err_replaced[err_prefix + (row, col)] = np.nanmedian(
                                im_err[err_prefix][r0:r1, c0:c1]
                            )

    image_nan_mask = np.isnan(im_replaced)
    error_nan_mask = np.isnan(err_replaced)
    image_fill_count = int(np.count_nonzero(image_nan_mask))
    error_fill_count = int(np.count_nonzero(error_nan_mask))
    im_replaced[image_nan_mask] = fill_value
    err_replaced[error_nan_mask] = fill_value

    history_msg = f"Interpolated over {bp_count} bad pixels with median filter size {kernelsize}."
    if method == "temporal":
        spatial_count = bp_count - temporal_count - np.count_nonzero(im_dq_bool & image_nan_mask)
        history_msg = (f"Replaced {temporal_count} image pixels by temporal median (min_donors={min_donors}) "
                       f"and {spatial_count} by spatial median (size {kernelsize}).")
    if image_fill_count or error_fill_count:
        history_msg += (
            f" Filled {image_fill_count} remaining image NaNs and "
            f"{error_fill_count} remaining error NaNs with {fill_value}."
        )
    dataset.update_after_processing_step(history_msg,
                                         new_all_data=im_replaced,
                                         new_all_err=err_replaced)

    return dataset


def distortion_correction(input_dataset, astrom_calibration):
    """ 
    Applies the distortion correction to the dataset. The function assumes bad 
    pixels have been corrected beforehand. Furthermore it also applies the distortion 
    correction to the error maps.
    

    Args:
        input_dataset (corgidrp.data.Dataset): a dataset of Images (L3-level)
        astrom_calibration (corgidrp.data.AstrometricCalibration): an AstrometricCalibration calibration file to model the distortion

    Returns:
        corgidrp.data.Dataset: a version of the input dataset with the distortion correction applied
    """
    undistorted_dataset = input_dataset.copy()
    distortion_coeffs = astrom_calibration.distortion_coeffs[:-1]
    distortion_order = int(astrom_calibration.distortion_coeffs[-1])

    undistorted_ims = []
    undistorted_errs = []

    # apply the distortion correction to each image in the dataset
    for undistorted_data in undistorted_dataset:

        im_data = undistorted_data.data
        im_err = undistorted_data.err
        is_pol_data = len(im_data.shape) == 3 and im_data.shape[0] == 2
        num_iterations = 2 if is_pol_data else 1 #handle pol Image (2,1024,1024) so loop twice to correct both frames
        undistorted_image_list = []
        undistorted_errors_list = []

        for pol_idx in range(num_iterations):
            # extract appropriate data slice
            if is_pol_data:
                im_data_single = im_data[pol_idx]
                im_err_single = im_err[:, pol_idx]
            else:
                im_data_single = im_data
                im_err_single = im_err

            imgsizeX, imgsizeY = im_data_single.shape

            # set image size to the largest axis if not square image
            imgsize = np.max([imgsizeX, imgsizeY])

            yorig, xorig = np.indices(im_data_single.shape)
            y0, x0 = imgsize // 2, imgsize // 2
            yorig -= y0
            xorig -= x0
            ### compute the distortion map based on the calibration file passed in
            fitparams = (distortion_order + 1)**2

                # reshape the coefficient arrays
            x_params = distortion_coeffs[:fitparams]
            x_params = x_params.reshape(distortion_order+1, distortion_order+1)

            total_orders = np.arange(distortion_order+1)[:,None] + np.arange(distortion_order+1)[None,:]
            x_params = x_params / 500**(total_orders)

                # evaluate the legendre polynomial at all pixel positions
            x_corr = np.polynomial.legendre.legval2d(xorig.ravel(), yorig.ravel(), x_params)
            x_corr = x_corr.reshape(xorig.shape)

            distmapX = x_corr - xorig

                # reshape and evaluate the same way for the y coordinates
            y_params = distortion_coeffs[fitparams:]
            y_params = y_params.reshape(distortion_order+1, distortion_order+1)
            y_params = y_params /500**(total_orders)

            y_corr = np.polynomial.legendre.legval2d(xorig.ravel(), yorig.ravel(), y_params)
            y_corr = y_corr.reshape(yorig.shape)
            distmapY = y_corr - yorig

            # apply the distortion grid to the image indeces and map the image
            gridx, gridy = np.meshgrid(np.arange(imgsize), np.arange(imgsize))
            gridx = gridx - distmapX
            gridy = gridy - distmapY

            undistorted_image = scipy.ndimage.map_coordinates(im_data_single, [gridy, gridx])

            # undistort the errors
            if len(im_err_single.shape) == 2:
                undistorted_errors = scipy.ndimage.map_coordinates(im_err_single, [gridy, gridx])
            else:
                undistorted_errors = []
                for err in im_err_single:
                    und_err = scipy.ndimage.map_coordinates(err, [gridy, gridx])
                    undistorted_errors.append(und_err)

            undistorted_image_list.append(undistorted_image)
            undistorted_errors_list.append(undistorted_errors)
        # stack results back now that individual frames are undistorted
        if is_pol_data:
            undistorted_image = np.stack(undistorted_image_list)    #shape (2,1024,1024)
            undistorted_errors = [np.stack([undistorted_errors_list[0][i],
                                             undistorted_errors_list[1][i]])
                                  for i in range(len(undistorted_errors_list[0]))]  #shape (1,2,1024,1024)
        else:
            undistorted_image = undistorted_image_list[0] #shape (1024,1024)
            undistorted_errors = undistorted_errors_list[0] #shape (1,1024,1024)
        undistorted_ims.append(undistorted_image)
        undistorted_errs.append(undistorted_errors)
    history_msg = 'Distortion correction completed'

    undistorted_dataset.update_after_processing_step(history_msg, new_all_data=np.array(undistorted_ims),
                                                       new_all_err=np.array(undistorted_errs))


    return undistorted_dataset


def find_star(input_dataset,
              star_coordinate_guess=None,
              thetaOffsetGuess=0,
              satellite_spot_parameters=None,
              drop_satspots_frames=True,
              subtract_no_offset_frames=True,
              pri_split_keywords = None,
              ext_split_keywords = None):
    """
    Determines the star position within a coronagraphic dataset by analyzing frames that
    contain satellite spots (indicated by ``SATSPOTS=1`` in the image header). The
    function computes the median of all science frames (``SATSPOTS=0``) and the median
    of the DM-offset satellite spot frames (``SATSPOTS=1``), then estimates the star
    location based on these median images and the initial guess provided.

    Unocculted-star observations, identified by ``FPAMNAME`` values starting with ``OPEN``
    or ``ND``, skip satellite-spot analysis. Their ``STARLOCX`` and ``STARLOCY`` values
    are left unchanged and are not populated if missing.

    When ``subtract_no_offset_frames=True`` (default), satellite spot data is expected in
    three sequential equal-sized groups, all tagged ``SATSPOTS=1`` and ordered by their
    ``SCTSRT`` header timestamp (filename order is used as a fallback):

        1. No-offset frames (first third): DM has no probe offset; no satellite spots,
           only speckles/PSF.
        2. Positive-offset frames (middle third): DM at +1.0 probe offset; spots present.
        3. Negative-offset frames (last third): DM at -1.0 probe offset; spots present.

    The median of the no-offset frames is passed as ``img_ref`` to
    ``star_center_from_satellite_spots``, which uses it to suppress static speckles and
    astrophysical sources when estimating the star center.

    When ``subtract_no_offset_frames=False``, all ``SATSPOTS=1`` frames are treated as
    offset (spot-bearing) frames and ``img_ref`` is set to zeros (no background
    subtraction). No three-group structure is assumed or required.

    The star's (x, y) location is stored in each frame's extension header under
    ``STARLOCX`` and ``STARLOCY``.

    In case of polarimetric data, the star location is estimated on the first slice and
    the second slice is aligned on it. POL 0 and POL 45 are processed independantly

    You can replace many of the default settings for by adjusting the satellite_spot_parameters
    dictionary. You only need to replace the parameters of interest and the rest will stay as defaults.

    satellite_spot_parameters of the form:
         offset : dict
                Parameters for estimating the offset of the star center:

                spotSepPix : float
                    Expected (model-based) separation of the satellite spots from the star.
                    Units: pixels.
                roiRadiusPix : float
                    Radius of the region of interest around each satellite spot.
                    Units: pixels.
                probeRotVecDeg : array_like
                    Angles (degrees CCW from x-axis) specifying the position of satellite spot pairs.
                nSubpixels : int
                    Number of subpixels across for calculating region-of-interest mask edges.
                nSteps : int
                    Number of points in grid search along each direction.
                stepSize : float
                    Step size for the grid search.
                    Units: pixels.
                nIter : int
                    Number of iterations refining the radial separation.

            separation : dict
                Parameters for estimating the separation of satellite spots from the star:

                spotSepPix : float
                    Expected separation between star and satellite spots.
                    Units: pixels.
                roiRadiusPix : float
                    Radius of the region of interest around each satellite spot.
                    Units: pixels.
                probeRotVecDeg : array_like
                    Angles (degrees CCW from x-axis) specifying the position of satellite spot pairs.
                nSubpixels : int
                    Number of subpixels across for calculating region-of-interest mask edges.
                nSteps : int
                    Number of points in grid search along each direction.
                stepSize : float
                    Step size for the grid search.
                    Units: pixels.
                nIter : int
                    Number of iterations refining the radial separation.



    Args:
        input_dataset (corgidrp.data.Dataset):
            A dataset of L3-level frames. Frames should be labeled in their primary
            headers with ``SATSPOTS=0`` (science frames) or ``SATSPOTS=1``
            (satellite spot frames). When ``subtract_no_offset_frames=True``, the total
            number of ``SATSPOTS=1`` frames must be divisible by 3, reflecting the
            no-offset / positive-offset / negative-offset acquisition groups.
        star_coordinate_guess (tuple of float or None, optional):
            Initial guess for the star's (x, y) location as absolute coordinates.
            If ``None``, defaults to the center of the median satellite spot image.
            Defaults to None.
        thetaOffsetGuess (float, optional):
            Initial guess for any angular rotation of the star center
            (in degrees, for example). Defaults to 0.
        satellite_spot_parameters (dict, optional):
            Dictionary containing tuning parameters for spot separation and offset estimation. The dictionary
            can contain the following keys and structure. Only provided parameters will be changed,
            otherwise defaults for the mode will be used:
            If None, default parameters corresponding to the specified observing_mode will be used.
        drop_satspots_frames (bool, optional):
            If True, frames with satellite spots (``SATSPOTS=1``) will be removed from
            the returned dataset. Defaults to True.
        subtract_no_offset_frames (bool, optional):
            If True, the ``SATSPOTS=1`` frames are assumed to follow the three-group
            acquisition structure (no-offset / +offset / -offset). The median of the
            no-offset frames is passed as ``img_ref`` to
            ``star_center_from_satellite_spots`` so that it can suppress static speckles
            and astrophysical sources internally. If False, all ``SATSPOTS=1`` frames are
            used as the offset median and ``img_ref`` is set to zeros; no three-group
            structure is assumed. Defaults to True.
        pri_split_keywords (list of str, optional):
            List of primary header keywords to use for splitting the dataset into subsets.
            If None, defaults to ['VISITID']. Defaults to None.
        ext_split_keywords (list of str, optional):
            List of extension header keywords to use for splitting the dataset into subsets.
            If None, defaults to ['DPAMNAME']. Defaults to None.



    Returns:
        corgidrp.data.Dataset:
            The original dataset, augmented with the star's (x, y) location stored in
            the extension header (``ext_hdr``) of each frame under the keys
            ``STARLOCX`` and ``STARLOCY``.

    Raises:
        AssertionError:
            If any frames have an invalid ``SATSPOTS`` keyword (not 0 or 1), or if
            the frames do not all share the same observing mode (as determined by
            the ``FSMPRFL`` keyword).
        ValueError:
            If ``subtract_no_offset_frames=True`` and the number of ``SATSPOTS=1``
            frames is not divisible by 3.

    Notes:
        • This function merges the science frames (for reference) and the DM-offset
          satellite spot frames (for analysis) by taking a median image of each set.
        • The star center is computed using the median images and the
          ``star_center.star_center_from_satellite_spots`` routine.
        • This routine can fail, if the guess position is off by more than a few pixels.
          More than 2 pixels on any axis leads almost systematically to failure
          A significantly wrong guess of the angle offset can also lead to failure.
    """

    # Copy input dataset

    dataset = input_dataset.copy()

    satellite_spot_parameters_defaults = star_center.satellite_spot_parameters_defaults

    if pri_split_keywords is None:
        pri_split_keywords = ['VISITID']

    if ext_split_keywords is None:
        ext_split_keywords = ['DPAMNAME']

    # Separate the dataset into frames with and without satellite spots
    split_datasets, unique_vals = dataset.split_dataset(prihdr_keywords=pri_split_keywords, exthdr_keywords=ext_split_keywords)
    out_frames = []
    for val, split_dataset in  zip(unique_vals, split_datasets):
        # skip unocculted frames with FPAMNAME='OPEN_12','OPEN_34', 'ND225', or 'ND475'
        fpamnames = [
            str(frame.ext_hdr.get('FPAMNAME',
                                  frame.ext_hdr.get('FPSAMNAME', ''))).strip().upper()
            for frame in split_dataset.frames
        ]
        if_unocculted_star = (
            len(fpamnames) > 0
            and all(fpamname.startswith(('OPEN', 'ND')) for fpamname in fpamnames)
        )
        if if_unocculted_star:
            for frame in split_dataset:
                if drop_satspots_frames and frame.ext_hdr.get("SATSPOTS", 0) == 1:
                    # if this is a satellite-spot frame, drop it.
                    continue
                frame.ext_hdr['HISTORY'] = (
                    f"find_star skipped for unocculted-star FPAMNAME={frame.ext_hdr.get('FPAMNAME', '')}."
                )
                out_frames.append(frame)
            continue

        observing_mode = []
        sci_frames = []
        sat_spot_frames = []
        for frame in split_dataset.frames:
            satspots = frame.ext_hdr["SATSPOTS"]
            if satspots == 0:
                sci_frames.append(frame)
                observing_mode.append(frame.ext_hdr['FSMPRFL'])
            elif satspots == 1:
                sat_spot_frames.append(frame)
                observing_mode.append(frame.ext_hdr['FSMPRFL'])
            else:
                raise AssertionError("Input frames do not have a valid SATSPOTS keyword.")

        assert all([mode == observing_mode[0] for mode in observing_mode]), \
            "All frames should have the same observing mode."

        observing_mode = observing_mode[0]

        if subtract_no_offset_frames:
            # Split sat spot frames into the three acquisition groups by SCTSRT order.
            # Data collection order: N no-offset frames, N +offset frames, N -offset frames.
            if len(sat_spot_frames) % 3 != 0:
                raise ValueError(
                    f"Expected the number of SATSPOTS=1 frames to be divisible by 3 "
                    f"(no-offset / +offset / -offset groups), but got {len(sat_spot_frames)}."
                )
            if all('SCTSRT' in f.ext_hdr for f in sat_spot_frames):
                sat_spot_frames_sorted = sorted(sat_spot_frames, key=lambda f: f.ext_hdr['SCTSRT'])
            else:
                sat_spot_frames_sorted = sorted(sat_spot_frames, key=lambda f: f.filename)
            n_per_group = len(sat_spot_frames_sorted) // 3
            no_offset_frames = sat_spot_frames_sorted[:n_per_group]
            offset_frames = sat_spot_frames_sorted[n_per_group:]
        else:
            offset_frames = sat_spot_frames

        sci_dataset = data.Dataset(sci_frames)
        offset_dataset = data.Dataset(offset_frames)

        tuningParamDict = satellite_spot_parameters_defaults[observing_mode]
        # See if the satellite spot parameters are provided, if not used defaults
        if satellite_spot_parameters is not None:
            tuningParamDict = star_center.update_parameters(tuningParamDict, satellite_spot_parameters)
        # Compute median images. When subtract_no_offset_frames is True, use the
        # no-offset median as img_ref so star_center_from_satellite_spots handles
        # the background subtraction internally; otherwise use the science median.
        img_sat_spot = np.nanmedian(offset_dataset.all_data, axis=0)
        if subtract_no_offset_frames:
            img_ref = np.nanmedian(data.Dataset(no_offset_frames).all_data, axis=0)
        else:
            img_ref = np.zeros_like(img_sat_spot)

        # if polarimetry
        if 'POL0' in val  or 'POL45' in val: 
            # Compute median images and find star on both slices
            star_xy_list = []
            for i in [0,1]: #for i in range(0, len(unique_vals))
                img_ref_slice = img_ref[i]
                img_sat_spot_slice = img_sat_spot[i]
                # Default star_coordinate_guess to center of img_sat_spot if None
                if star_coordinate_guess is None:
                    star_coordinate_guess = (img_sat_spot_slice.shape[1] // 2, img_sat_spot_slice.shape[0] // 2)

                star_xy, list_spots_xy = star_center.star_center_from_satellite_spots(
                    img_ref=img_ref_slice,
                    img_sat_spot=img_sat_spot_slice,
                    star_coordinate_guess=star_coordinate_guess,
                    thetaOffsetGuess=thetaOffsetGuess,
                    satellite_spot_parameters=tuningParamDict,
                )
                star_xy_list.append(star_xy)
                
            #align second slice on first slice and drop satellite spot images if necessary
            shift_value = np.flip(star_xy_list[0]-star_xy_list[1])
            for frame in split_dataset:
                if not drop_satspots_frames or frame.ext_hdr["SATSPOTS"] == 0:
                    aligned_slice = shift(frame.data[1], shift_value)
                    frame.data[1] = aligned_slice
                    frame.ext_hdr['STARLOCX'] =star_xy_list[0][0]
                    frame.ext_hdr['STARLOCY'] =star_xy_list[0][1]
                    frame.ext_hdr['HISTORY'] = (
                                    f"Satellite spots analyzed. Star location at x={star_xy_list[0][0]} "
                                    f"and y={star_xy_list[0][1]}."
                                )

                    out_frames.append(frame)
        else :

            # Default star_coordinate_guess to center of img_sat_spot if None
            if star_coordinate_guess is None:
                star_coordinate_guess = (img_sat_spot.shape[1] // 2, img_sat_spot.shape[0] // 2)

            # Find star center
            star_xy, list_spots_xy = star_center.star_center_from_satellite_spots(
                img_ref=img_ref,
                img_sat_spot=img_sat_spot,
                star_coordinate_guess=star_coordinate_guess,
                thetaOffsetGuess=thetaOffsetGuess,
                satellite_spot_parameters=tuningParamDict,
            )
            if drop_satspots_frames:
                processed_dataset = sci_dataset

            for frame in split_dataset:
                if not drop_satspots_frames or frame.ext_hdr["SATSPOTS"] == 0:
                    frame.ext_hdr['STARLOCX'] =star_xy[0]
                    frame.ext_hdr['STARLOCY'] =star_xy[1]
                    frame.ext_hdr['HISTORY'] = (
                                    f"Satellite spots analyzed. Star location at x={star_xy[0]} "
                                    f"and y={star_xy[1]}."
                                )

                    out_frames.append(frame)

    processed_dataset = data.Dataset(out_frames)
    return processed_dataset


def do_psf_subtraction(input_dataset, 
                       ct_calibration=None,
                       reference_star_dataset=None,
                       outdir=None,fileprefix="",
                       measure_klip_thrupt=True,
                       measure_1d_core_thrupt=True,
                       cand_locs=None,
                       kt_seps=None,
                       kt_pas=None,
                       kt_snr=20.,
                       num_processes=None,
                       dq_thresh=1,
                       **klip_kwargs
                       ):
    
    """
    Perform PSF subtraction on the dataset. Optionally using a reference star dataset.
    TODO: 
        Propagate error correctly
        Use corgidrp.combine.combine_images() to do time collapse?
        What info is missing from output dataset headers?
        Add comments to new ext header cards
        Make sure psfsub test output data gets saved in a reasonable place
        Update output filename to: CGI_<Last science target VisitID>_<Last science target TimeUTC>_L<>.fits
        
    Args:
        input_dataset (corgidrp.data.Dataset): a dataset of Images (L3-level)
        ct_calibration (corgidrp.data.CoreThroughputCalibration, optional): core throughput calibration object. Required 
            if measuring KLIP throughput or 1D core throughput. Defaults to None.
        reference_star_dataset (corgidrp.data.Dataset, optional): a dataset of Images of the reference 
            star. If not provided, references will be searched for in the input dataset.
        outdir (str or path, optional): path to output directory. Defaults to "KLIP_SUB".
        fileprefix (str, optional): prefix of saved output files. Defaults to "".
        measure_klip_thrupt (bool, optional): Whether to measure KLIP throughput via injection-recovery. Separations 
            and throughput levels for each separation and KL mode are saved in Dataset[0].hdu_list['KL_THRU'].
            Defaults to True.
        measure_1d_core_thrupt (bool, optional): Whether to measure the core throughput as a function of separation. 
            Separations and throughput levels for each separation are saved in Dataset[0].hdu_list['CT_THRU'].
            Defaults to True.
        cand_locs (list of tuples, optional): Locations of known off-axis sources, so we don't inject a fake 
            PSF too close to them. This is a list of tuples (sep_pix,pa_degrees) for each source. Defaults to [].
        kt_seps (np.array, optional): Separations (in pixels from the star center) at which to inject fake 
            PSFs for KLIP throughput calibration. If not provided, a linear spacing of separations between the IWA & OWA 
            will be chosen.
        kt_pas (np.array, optional): Position angles (in degrees counterclockwise from north/up) at which to inject fake 
            PSFs at each separation for KLIP throughput calibration. Defaults to [0.,90.,180.,270.].
        kt_snr (float, optional): SNR of fake signals to inject during KLIP throughput calibration. Defaults to 20.
        num_processes (int): number of processes for parallelizing the PSF subtraction
        dq_thresh (int): DQ threshold for considering a pixel bad. Defaults to 1.
        klip_kwargs: Additional keyword arguments to be passed to pyKLIP fm.klip_dataset, as defined `here <https://pyklip.readthedocs.io/en/latest/pyklip.html#pyklip.fm.klip_dataset>`. 
            'mode', e.g. ADI/RDI/ADI+RDI, is chosen autonomously if not specified. 'annuli' defaults to 1. 'annuli_spacing' 
            defaults to 'constant'. 'subsections' defaults to 1. 'movement' defaults to 1. 'numbasis' defaults to [1,4,8,16],
            'time_collapse' defaults to 'mean'.

    Returns:
        corgidrp.data.Dataset: a version of the input dataset with the PSF subtraction applied (L4-level)

    """

    sci_dataset = input_dataset.copy()
    
    # Need CT calibration object to measure KLIP throughput and 1D core throughput
    if measure_klip_thrupt or measure_1d_core_thrupt:
        assert ct_calibration != None

    # Use input reference dataset if provided
    if not reference_star_dataset is None:
        ref_dataset = reference_star_dataset.copy()

    # Try getting PSF references via the "PSFREF" header kw
    else:
        split_datasets, unique_vals = sci_dataset.split_dataset(prihdr_keywords=["PSFREF"])
        unique_vals = np.array(unique_vals)

        if 0 in unique_vals:
            sci_dataset = split_datasets[int(np.nonzero(np.array(unique_vals) == 0)[0].item())]
        else:
            raise UserWarning('No science files found in input dataset.')

        if 1 in unique_vals:
            ref_dataset = split_datasets[int(np.nonzero(np.array(unique_vals) == 1)[0].item())]
        else:
            ref_dataset = None

    assert len(sci_dataset) > 0, "Science dataset has no data."

    # Suggest nan pixels to be replaced
    if np.any(np.isnan(sci_dataset.all_data)):
        print('NOTE: NaNs present in science data which may cause unexpected results. We suggest running replace_bad_pixels()')
    if not reference_star_dataset is None:
        if np.any(np.isnan(ref_dataset.all_data)):
            print('NOTE: NaNs present in reference data which may cause unexpected results. We suggest running replace_bad_pixels()')
    
    if 'mode' not in klip_kwargs.keys():
        # Choose PSF subtraction mode if unspecified
        if not ref_dataset is None and len(sci_dataset)==1:
            klip_kwargs['mode'] = 'RDI' 
        elif not ref_dataset is None:
            klip_kwargs['mode'] = 'ADI+RDI'
        else:
            klip_kwargs['mode'] = 'ADI' 
    else: assert klip_kwargs['mode'] in ['RDI','ADI+RDI','ADI'], f"Mode {klip_kwargs['mode']} is not configured."

    if 'numbasis' not in klip_kwargs.keys():
        klip_kwargs['numbasis'] = [1,4,8,16]
    elif isinstance(klip_kwargs['numbasis'],int):
        klip_kwargs['numbasis'] = [klip_kwargs['numbasis']]

    if 'annuli' not in klip_kwargs.keys():
        klip_kwargs['annuli'] = 1

    if 'annuli_spacing' not in klip_kwargs.keys():
        klip_kwargs['annuli_spacing'] = 'constant'

    if 'subsections' not in klip_kwargs.keys():
        klip_kwargs['subsections'] = 1

    if 'movement' not in klip_kwargs.keys():
        klip_kwargs['movement'] = 1
    
    if 'time_collapse' not in klip_kwargs.keys():
        klip_kwargs['time_collapse'] = 'mean'
    
    # Set up outdir
    if outdir is None: 
        outdir = os.path.join(corgidrp.config_folder, 'KLIP_SUB')
    
    outdir_mode = os.path.join(outdir,klip_kwargs['mode'])
    if not os.path.exists(outdir_mode):
        os.makedirs(outdir_mode)

    # Initialize pyklip dataset class
    pyklip_dataset = data.PyKLIPDataset(sci_dataset,psflib_dataset=ref_dataset)
    
    # Run pyklip
    pyklip.parallelized.klip_dataset(pyklip_dataset, outputdir=outdir_mode,
                            **klip_kwargs,
                            calibrate_flux=False,psf_library=pyklip_dataset._psflib,
                            fileprefix=fileprefix, numthreads=num_processes,
                            skip_derot=True
                            )
    
    dq_out_collapsed, err_out_collapsed = prop_err_dq(sci_dataset,
                                                      ref_dataset,
                                                      klip_kwargs['mode'],
                                                      dq_thresh)

    # Derotate & align PSF subtracted frames
    # pyklip_dataset.output shape: (len numbasis, n_pa_aper_degs, n_wls, y, x)

    output = pyklip_dataset.output
    collapsed_frames = []
    for nn,numbasis in enumerate(klip_kwargs['numbasis']):
        frames = []

        # Make a dataset for derotation
        for rr in range(output.shape[1]):
            psfsub_frame_data = output[nn,rr]

            # Remove wavelength axis if only one is present
            if len(psfsub_frame_data) == 1:
                psfsub_frame_data = psfsub_frame_data[0]

            # Add relevant info from the pyklip headers:
            pri_hdr = sci_dataset[rr].pri_hdr.copy()
            ext_hdr = sci_dataset[rr].ext_hdr.copy() 
            err_hdr = sci_dataset[rr].err_hdr.copy()   
            dq_hdr = sci_dataset[rr].dq_hdr.copy()

            result_fpath = os.path.join(outdir_mode,f'{fileprefix}-KLmodes-all.fits')   
            pyklip_hdr = fits.getheader(result_fpath)
            skip_kws = ['PSFCENTX','PSFCENTY','CREATOR','CTYPE3']
            for kw, val, comment in pyklip_hdr._cards:
                if not kw in skip_kws:
                    ext_hdr.set(kw,val,comment)

            # Record KLIP algorithm explicitly
            pri_hdr.set('KLIP_ALG',klip_kwargs['mode'])
            
            # Add info from pyklip to ext_hdr
            ext_hdr['STARLOCX'] = pyklip_hdr['PSFCENTX']
            ext_hdr['STARLOCY'] = pyklip_hdr['PSFCENTY']

            if "HISTORY" in sci_dataset[rr].ext_hdr.keys():
                history_str = str(sci_dataset[rr].ext_hdr['HISTORY'])
                ext_hdr['HISTORY'] = ''.join(history_str.split('\n'))
            
            frame = data.Image(psfsub_frame_data,
                        pri_hdr=pri_hdr, ext_hdr=ext_hdr, 
                        err_hdr=err_hdr, dq_hdr=dq_hdr
                        )
            frames.append(frame)

        dataset_for_derotation = data.Dataset(frames)

        # Derotate and time collapse
        derotated_output_dataset = northup(dataset_for_derotation,use_wcs=False,
                                           rot_center='starloc',
                                           new_center=pyklip_dataset.output_centers[0]
                                           )
        centers_for_derotation = pyklip_dataset.output_centers[0]

        # Assign derotated dq and err maps
        derotated_output_dataset.all_dq[:] = dq_out_collapsed
        derotated_output_dataset.all_err[:] = err_out_collapsed

        collapsed_psfsub_data = collapse_data(derotated_output_dataset.all_data, 
                                              pixel_weights=None, axis=0, 
                                              collapse_method=klip_kwargs['time_collapse'])

        # Get the WCS from the derotated_output_dataset
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FITSFixedWarning)
            wcs_hdr = WCS(derotated_output_dataset[0].ext_hdr)
        # update WCS solutions
        ext_hdr['CD1_1'] = wcs_hdr.wcs.cd[0, 0]
        ext_hdr['CD1_2'] = wcs_hdr.wcs.cd[0, 1]
        ext_hdr['CD2_1'] = wcs_hdr.wcs.cd[1, 0]
        ext_hdr['CD2_2'] = wcs_hdr.wcs.cd[1, 1]
    
        collapsed_frame = data.Image(collapsed_psfsub_data,
                        pri_hdr=pri_hdr, ext_hdr=ext_hdr, 
                        err_hdr=err_hdr, dq_hdr=dq_hdr,
                        err=err_out_collapsed,
                        dq=dq_out_collapsed
                        )
        
        #collapsed_frame.filename = sci_dataset.frames[-1].filename
    
        collapsed_frames.append(collapsed_frame)

    # Make a dataset containing the result from each KLmode
    # NOTE: product of psfsubtraction should take: CGI_<Last science target VisitID>_<Last science target TimeUTC>_L<>.fits
    # upgrade to L4 should be done by a serpate receipe
    collapsed_dataset = data.Dataset(collapsed_frames)

    # let fits save handle NAXIS info in the err/dq headers.
    for err_key in list(sci_dataset[0].err_hdr): 
        if 'NAXIS' in err_key: 
            del sci_dataset[0].err_hdr[err_key]
    for dq_key in list(sci_dataset[0].dq_hdr): 
        if 'NAXIS' in dq_key: 
            del sci_dataset[0].dq_hdr[dq_key]
    
    # average/delete header keywords as L4 involves combination of multiple frames
    pri_hdr, ext_hdr, _, _ = check.merge_headers(
        collapsed_dataset,
        last_frame_keywords = ['VISITID', 'MJDEND', 'SCTEND'],
        # the first frame in collapsed dataset seems to contain the correct WCS, so
        # propagate that one
        first_frame_keywords = ['MJDSRT', 'SCTSRT', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2',
                                'CRPIX1', 'CRPIX2','NORTHANG'],
        invalid_keywords=[
            # Primary header keywords
            'FILETIME', 'PA_V3', 'PA_APER',
            'SVB_1', 'SVB_2', 'SVB_3', 'ROLL', 'PITCH', 'YAW',
            'WBJ_1', 'WBJ_2', 'WBJ_3',
            # Extension header keywords
            'DATETIME', 'FTIMEUTC', 'DATATYPE'
        ],
        averaged_keywords=[
            'EXCAMT', 'NOVEREXP', 'PROXET',
            'FCMPOS','FSMSG1', 'FSMSG2', 'FSMSG3', 'FSMX', 'FSMY',
            'SB_FP_DX', 'SB_FP_DY', 'SB_FS_DX', 'SB_FS_DY',
            'Z2AVG', 'Z2RES', 'Z2VAR', 'Z3AVG', 'Z3RES', 'Z3VAR',
            'Z4AVG', 'Z4RES', 'Z5AVG', 'Z5RES',
            'Z6AVG', 'Z6RES', 'Z7AVG', 'Z7RES', 'Z8AVG', 'Z8RES',
            'Z9AVG', 'Z9RES', 'Z10AVG', 'Z10RES', 'Z11AVG', 'Z11RES',
            'Z12AVG', 'Z13AVG', 'Z14AVG'
        ]
    )

    frame = data.Image(
            collapsed_dataset.all_data,
            pri_hdr=pri_hdr, ext_hdr=ext_hdr, 
            err=collapsed_dataset.all_err[np.newaxis,:,0,:,:],
            dq=collapsed_dataset.all_dq,
            err_hdr=sci_dataset[0].err_hdr,
            dq_hdr=sci_dataset[0].dq_hdr,
        )
    
    frame.filename = sci_dataset.frames[-1].filename
    
    dataset_out = data.Dataset(
        [frame]
    )
    
    history_msg = f'PSF subtracted via pyKLIP {klip_kwargs["mode"]}.'
    dataset_out.update_after_processing_step(history_msg)
    
    if measure_klip_thrupt:
        
        # Determine flux of objects to inject (units?)

        # Use same KLIP parameters
        klip_params = klip_kwargs.copy()
        klip_params['outdir'] = outdir
        klip_params['fileprefix'] = fileprefix,
        
        if cand_locs is None:
            cand_locs = []

        klip_thpt = meas_klip_thrupt(sci_dataset,ref_dataset, # pre-psf-subtracted dataset
                            dataset_out,
                            ct_calibration,
                            klip_params,
                            kt_snr,
                            cand_locs = cand_locs, # list of (sep_pix,pa_deg) of known off axis source locations
                            seps=kt_seps,
                            pas=kt_pas,
                            num_processes=num_processes
                            )
        thrupt_hdr = fits.Header()
        # Core throughput values on EXCAM wrt pixel (0,0) (not a "CT map", which is
        # wrt FPM's center 
        # thrupt_hdr['COMMENT'] = ('KLIP Throughput and retrieved FWHM as a function of separation for each KLMode '
        #                         '(r, KL1, KL2, ...) = (data[0], data[1], data[2]). The last axis contains the'
        #                         'KL throughput in the 0th index and the FWHM in the 1st index')
        thrupt_hdr['COMMENT'] = ('array of shape (N,n_seps,2), where N is 1 + the number of KL mode truncation choices and n_seps '
            'is the number of separations (in pixels from the star center) sampled. Index 0 contains the separations sampled (twice, to fill up the last axis of dimension 2), and each following index '
            'contains the dimensionless KLIP throughput and FWHM in pixels measured at each separation for each KL mode '
            'truncation choice. An example for 4 KL mode truncation choices, using r1 and r2 for separations and n_seps=2: '
            '[ [[r1,r1],[r2,r2]], '
            '[[KL_thpt_r1_KL1, FWHM_r1_KL1],[KL_thpt_r2_KL1, FWHM_r2_KL1]], '
            '[[KL_thpt_r1_KL2, FWHM_r1_KL2],[KL_thpt_r2_KL2, FWHM_r2_KL2]], '
            '[[KL_thpt_r1_KL3, FWHM_r1_KL3],[KL_thpt_r2_KL3, FWHM_r2_KL3]], '
            '[[KL_thpt_r1_KL4, FWHM_r1_KL4],[KL_thpt_r2_KL4, FWHM_r2_KL4]] ]')
        thrupt_hdr['UNITS'] = 'Separation: EXCAM pixels. KLIP throughput: values between 0 and 1. FWHM: EXCAM pixels'
        thrupt_hdu_list = [fits.ImageHDU(data=klip_thpt, header=thrupt_hdr, name='KL_THRU')]
        
        dataset_out[0].hdu_list.extend(thrupt_hdu_list)
    
        # Save throughput as an extension on the psf-subtracted Image

        # Add history msg
        history_msg = f'KLIP throughput measured and saved to Image class HDU List extension "KL_THRU".'
        dataset_out.update_after_processing_step(history_msg)

    if measure_1d_core_thrupt:
        
        # Use the same separations as for KLIP throughput
        if measure_klip_thrupt:
            seps = dataset_out[0].hdu_list['KL_THRU'].data[0,:,0]
        else:
            seps = np.array([5.,10.,15.,20.,25.,30.,35.])

        ct_1d = get_1d_ct(ct_calibration,dataset_out[0],seps)

        ct_hdr = fits.Header()
        # Core throughput values on EXCAM wrt pixel (0,0) (not a "CT map", which is
        # wrt FPM's center 
        ct_hdr['COMMENT'] = ('KLIP Throughput as a function of separation for each KLMode '
                                '(r, KL1, KL2, ...) = (data[0], data[1], data[2])')
        ct_hdr['UNITS'] = 'Separation: EXCAM pixels. CT throughput: values between 0 and 1.'
        ct_hdu_list = [fits.ImageHDU(data=ct_1d, header=ct_hdr, name='CT_THRU')]
        
        dataset_out[0].hdu_list.extend(ct_hdu_list)
        # Save throughput as an extension on the psf-subtracted Image

        # Add history msg
        history_msg = f'1D CT throughput measured and saved to Image class HDU List extension "CT_THRU".'
        dataset_out.update_after_processing_step(history_msg)
            
    return dataset_out


def northup(input_dataset,use_wcs=True,rot_center='im_center',new_center=None):
    """
    Derotate the Image, ERR, and DQ data by the angle offset to make the FoV up to North. 
    The northup function looks for 'STARLOCX' and 'STARLOCY' for the star location. If not, it uses the center of the FoV as the star location.
    With use_wcs=True it uses WCS infomation to calculate the north position angle, or use just 'PA_APER' header keyword if use_wcs is False (not recommended).
    TODO: Update pixel locations that are saved in the header!
    TODO: Add tests for behavior of new_center
    
    Args:
        input_dataset (corgidrp.data.Dataset): a dataset of Images (L3-level) - now handles pol datasets shapes
        use_wcs: if you want to use WCS to correct the north position angle, set True (default). 
	    rot_center: 'im_center', 'starloc', or manual coordinate (x,y). 'im_center' uses the center of the image. 'starloc' refers to 'STARLOCX' and 'STARLOCY' in the header. 
        new_center: location (xy) to move the center to after rotation.

    Returns:
        corgidrp.data.Dataset: North is up, East is left
    
    """
    # make a copy 
    processed_dataset = input_dataset.copy()
    new_all_data = []; new_all_err = []; new_all_dq = []
    for processed_data in processed_dataset:
        ## image extension ##
        sci_hd = processed_data.ext_hdr
        sci_data = processed_data.data
        
        ylen, xlen = sci_data.shape[-2:] 
        
        # See if it's pol data (each array is 3D since has two pol modes)
        is_pol = sci_data.ndim == 3
        if is_pol:
            num_pols = sci_data.shape[0] # set number of pol modes (nominally 2)
        
        # define the center for rotation
        if rot_center == 'im_center':
            xcen, ycen = [(xlen-1) // 2, (ylen-1) // 2]
        elif rot_center == 'starloc':
            try:
                xcen, ycen = sci_hd['STARLOCX'], sci_hd['STARLOCY'] 
            except KeyError:
                warnings.warn('"STARLOCX/Y" missing from ext_hdr. Rotating about center of array.')
                xcen, ycen = [(xlen-1) // 2, (ylen-1) // 2]
        else:
            xcen = rot_center[0]
            ycen = rot_center[1]

        if is_pol:
            if 'NAXIS3' in sci_hd:
                del sci_hd['NAXIS3']
            sci_hd['NAXIS'] = 2

        # Calculate CD matrix if it does not exist
        if not 'CD1_1' in sci_hd.keys():
            sci_hd['CD1_1'] = sci_hd['CDELT1'] * sci_hd['PC1_1']
            sci_hd['CD1_2'] = sci_hd['CDELT1'] * sci_hd['PC1_2']
            sci_hd['CD2_1'] = sci_hd['CDELT2'] * sci_hd['PC2_1']
            sci_hd['CD2_2'] = sci_hd['CDELT2'] * sci_hd['PC2_2']

            sci_hd['PC1_1'] = sci_hd['CD1_1']
            sci_hd['PC1_2'] = sci_hd['CD1_2']
            sci_hd['PC2_1'] = sci_hd['CD2_1']
            sci_hd['PC2_2'] = sci_hd['CD2_2']

            sci_hd['CDELT1'] = 1.
            sci_hd['CDELT2'] = 1.


        # look for WCS solutions
        if use_wcs is True:
            rotation_angle = -np.rad2deg(np.arctan2(-sci_hd['CD1_2'], sci_hd['CD2_2'])) # Compute North Position Angle from the WCS solutions

        else:
            print('WARNING: using "NORTHANG" instead of WCS to estimate the north position angle')
            # read the NORTHANG angle parameter, assuming this info is recorded in the extended header as requested
            rotation_angle = processed_data.ext_hdr['NORTHANG']

        #Make 2D WCS header for derotation. 
        sci_hd_2D = sci_hd.copy()
        if 'NAXIS3' in sci_hd_2D:
            del sci_hd_2D['NAXIS3']
        sci_hd_2D['NAXIS'] = 2
        with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=fits.verify.VerifyWarning)
                warnings.filterwarnings("ignore", category=FITSFixedWarning)
                astr_hdr = WCS(sci_hd_2D)
        
        sci_derot = derotate_arr(sci_data, rotation_angle, xcen,ycen,astr_hdr=astr_hdr,new_center=new_center) # astr_hdr is corrected at above lines
        
        new_all_data.append(sci_derot)
        log = f'FoV rotated by {rotation_angle}deg counterclockwise around center {xcen, ycen}'
        sci_hd['HISTORY'] = log

        # update WCS solutions
        sci_hd['CD1_1'] = astr_hdr.wcs.cd[0, 0]
        sci_hd['CD1_2'] = astr_hdr.wcs.cd[0, 1]
        sci_hd['CD2_1'] = astr_hdr.wcs.cd[1, 0]
        sci_hd['CD2_2'] = astr_hdr.wcs.cd[1, 1]
        processed_data.ext_hdr = sci_hd

        #update CPIX/STARLOC
        if sci_hd['CRPIX1'] != xcen or sci_hd['CRPIX2'] != ycen:
            crpix1_rot, crpix2_rot = corgidrp.spec.rotate_points((sci_hd['CRPIX1'], sci_hd['CRPIX2']), np.deg2rad(rotation_angle), (xcen, ycen))
            sci_hd['CRPIX1'] = crpix1_rot
            sci_hd['CRPIX2'] = crpix2_rot
        if 'STARLOCX' in sci_hd and 'STARLOCY' in sci_hd:
            starlocx_rot, starlocy_rot = corgidrp.spec.rotate_points((sci_hd['STARLOCX'], sci_hd['STARLOCY']), np.deg2rad(rotation_angle), (xcen, ycen))
            sci_hd['STARLOCX'] = starlocx_rot
            sci_hd['STARLOCY'] = starlocy_rot

        #############
        ## HDU ERR ##
        err_data = processed_data.err
        err_derot = derotate_arr(err_data,rotation_angle, xcen,ycen,new_center=new_center) # err data shape is 1x1024x1024
        new_all_err.append(err_derot)

        #############
        ## HDU DQ ##
        # all DQ pixels must have integers
        dq_data = processed_data.dq

        dq_derot = derotate_arr(dq_data,rotation_angle,xcen,ycen,
                                is_dq=True,new_center=new_center)

        new_all_dq.append(dq_derot)
        ############
    history_msg = 'North is Up and East is Left'
    processed_dataset.update_after_processing_step(history_msg, new_all_data=np.array(new_all_data),
                                                   new_all_err=np.array(new_all_err), new_all_dq=np.array(new_all_dq))

    return processed_dataset


# Half-height of the stamp used to register a broadband prism image against a model template.
# Also used by tests/test_spec.py::test_template_headers_complete
BROADBAND_PRISM_HALFHEIGHT = 38

# Half-height of the stamp used to register a narrowband prism image against its template.
# The narrowband streak is only a few pixels long, so this matches the historical default.
NARROWBAND_PRISM_HALFHEIGHT = 10

def _select_broadband_group(band):
    """
    Return the index of the broadband filter group among the CFAM filter groups.

    Args:
        band (numpy.ndarray of str): uppercased CFAMNAME of each split group

    Returns:
        int: index into band of the broadband group
    """
    broadband = [b for b in ("3F", "3", "2F", "2") if b in band]
    if len(broadband) != 1:
        raise AttributeError("Expected exactly one broadband filter group (3F/3/2F/2), "
                             "but found CFAMNAME groups {0}".format(list(band)))
    return int(np.nonzero(band == broadband[0])[0].item())

def _fit_zeropoint_position(offset_dataset, template_dataset, nb_filter, use_model_template,
                            spec_filter_offset, xcent_guess = None, ycent_guess = None,
                            bb_nb_dx = None, bb_nb_dy = None, halfheight = None):
    """
    Fit the wavelength zeropoint position from one group of frames.

    Args:
        offset_dataset (corgidrp.data.Dataset): frames to centroid, either the offset satellite spot
            frames taken through the narrowband filter or, on the model template path, the broadband
            science frames themselves
        template_dataset (corgidrp.data.Dataset): template frames to register against
        nb_filter (str): narrowband CFAM filter defining the zeropoint wavelength, "3D" or "2C"
        use_model_template (bool): True if template_dataset is a noiseless model of a dispersed star
        spec_filter_offset (corgidrp.data.SpecFilterOffset): CFAM filter-wedge image offsets
        xcent_guess (float): initial x guess for the centroid fit of all frames
        ycent_guess (float): initial y guess for the centroid fit of all frames
        bb_nb_dx (float): narrowband to broadband x offset overriding the lookup table
        bb_nb_dy (float): narrowband to broadband y offset overriding the lookup table
        halfheight (int): half-height of the centroid fitting stamp; None selects the default
            for the registration strategy in use

    Returns:
        float: zeropoint wavelength in nm
        float: zeropoint x position, and its uncertainty
        float: zeropoint y position, and its uncertainty
    """
    if xcent_guess is not None and ycent_guess is not None:
        initial_cent = {"xcent": np.repeat(xcent_guess, len(offset_dataset)),
                        "ycent": np.repeat(ycent_guess, len(offset_dataset))}
    else:
        initial_cent = None
    # A broadband image registers against a model template spanning the whole band 3 trace, so it
    # needs a much taller stamp than the short narrowband streak.
    if halfheight is None:
        halfheight = BROADBAND_PRISM_HALFHEIGHT if use_model_template else NARROWBAND_PRISM_HALFHEIGHT
    spot_centroids = compute_psf_centroid(dataset = offset_dataset, template_dataset = template_dataset,
                                          initial_cent = initial_cent, halfheight = halfheight)
    cen_wave, _, _, _ = read_cent_wave(nb_filter)
    if use_model_template:
        # No CFAM filter-wedge correction applies here.
        xcent_temp, ycent_temp, wv0x_temp, wv0y_temp = spec.read_template_zeropoint(template_dataset[0])
        x0 = np.mean(spot_centroids.xfit) + (wv0x_temp - xcent_temp)
        y0 = np.mean(spot_centroids.yfit) + (wv0y_temp - ycent_temp)
    elif bb_nb_dx is not None and bb_nb_dy is not None:
        x0 = np.mean(spot_centroids.xfit) + bb_nb_dx
        y0 = np.mean(spot_centroids.yfit) + bb_nb_dy
    else:
        # Correct the centroid for the filter-to-filter image offset, so that the coordinates
        # (x0,y0) correspond to the wavelength location in the broadband filter.
        xoff_nb, yoff_nb = spec_filter_offset.get_offsets(nb_filter)
        xoff_bb, yoff_bb = spec_filter_offset.get_offsets(nb_filter[0])
        x0 = np.mean(spot_centroids.xfit) + (xoff_bb - xoff_nb)
        y0 = np.mean(spot_centroids.yfit) + (yoff_bb - yoff_nb)
    x0err = np.sqrt(np.sum(spot_centroids.xfit_err**2)/len(spot_centroids.xfit_err))
    y0err = np.sqrt(np.sum(spot_centroids.yfit_err**2)/len(spot_centroids.yfit_err))
    return cen_wave, x0, x0err, y0, y0err

def _resolve_model_template(frame_subset, host_sptype):
    """
    Find the model template matching the mask configuration and the star of a group of frames.

    Args:
        frame_subset (corgidrp.data.Dataset): broadband prism frames of one group
        host_sptype (str): assumed spectral type of the star, or None to look up its name

    Returns:
        corgidrp.data.Dataset: the one-frame model template dataset
        str: the assumed spectral type of the star
        str: the narrowband CFAM filter whose central wavelength defines the zeropoint
    """
    sptype = spec.get_star_spectral_type(frame_subset[0].pri_hdr["TARGET"], sptype = host_sptype)
    template_dataset, _ = spec.get_template_dataset(frame_subset, host_sptype = sptype)
    nb_filter = spec.NARROWBAND_FILTER[frame_subset[0].ext_hdr["CFAMNAME"].upper()[0]]
    return template_dataset, sptype, nb_filter

def _stamp_wave_zeropoint(frame, cen_wave, x0, x0err, y0, y0err, dimx, dimy):
    """
    Write the wavelength zeropoint keywords into a frame's extension header.

    Args:
        frame (corgidrp.data.Image): frame to stamp, modified in place
        cen_wave (float): zeropoint wavelength in nm
        x0 (float): zeropoint x position in EXCAM pixels
        x0err (float): uncertainty of x0
        y0 (float): zeropoint y position in EXCAM pixels
        y0err (float): uncertainty of y0
        dimx (int): x dimension of the frame the zeropoint was measured in
        dimy (int): y dimension of the frame the zeropoint was measured in
    """
    frame.ext_hdr["WAVLEN0"] = cen_wave
    frame.ext_hdr["WV0_X"] = x0
    frame.ext_hdr["WV0_XERR"] = x0err
    frame.ext_hdr["WV0_Y"] = y0
    frame.ext_hdr["WV0_YERR"] = y0err
    frame.ext_hdr["WV0_DIMX"] = dimx
    frame.ext_hdr["WV0_DIMY"] = dimy

def determine_wave_zeropoint(input_dataset, spec_filter_offset, template_dataset = None, subtract_no_offset_frames=True, additional_frame_sep_prikeys = None, additional_frame_sep_extkeys = None, tolerance = None, xcent_guess = None, ycent_guess = None, bb_nb_dx = None, bb_nb_dy = None, return_all = False, host_sptype = None, allow_template_fallback = True, zeropoint_halfheight = None):
    """
    A procedure for estimating the centroid of the zero-point image
    (satellite spot or PSF) taken through the narrowband filter (2C or 3D) and slit.

    If the dataset contains no narrowband frames, the broadband frames are
    instead registered against a noiseless model template of a dispersed star of
    matching spectral type and optical configuration.  The template carries both
    its own broadband centroid and the zeropoint position, so their difference
    transfers the fitted centroid to the zeropoint. 

    Args:
        input_dataset (corgidrp.data.Dataset): Dataset containing 2-D PSF or satellite spot images taken through the narrowband filter and slit.
        spec_filter_offset (corgidrp.data.SpecFilterOffset): instance of SpecFilterOffset calibration class
        template_dataset (corgidrp.data.Dataset): dataset of the template PSF, if None, a simulated PSF from the data/spectroscopy/template 
                                                  path is taken
        subtract_no_offset_frames (bool, optional): If True, the ''SATSPOTS=1'' frames are assumed to follow the three-group acquisition structure 
        (no-offset / +offset / -offset). The no-offset median is subtracted from the offset median before star-center estimation to suppress static speckles and 
        astrophysical sources. If False, all ''SATSPOTS=1'' frames are used directly as the offset (spot-bearing) median with no background subtraction and no 
        three-group structure assumed. Defaults to True.
        additional_frame_sep_prikeys (list of str, optional): Additional primary header keywords (apart from VISITID) used to separate frames before zeropoint calculation. Default is None.
        additional_frame_sep_extkeys (list of str, optional): Extension header keywords used to separate frames before zeropoint calculation. Default is None.
        tolerance (dict): we can split the dataset with a certain tolerance, if we split the dataset according to the FSMX/Y dithering, 
                          we use a tolerance, default is 5 mas. 
        xcent_guess (float): initial x guess for the centroid fit for all frames
        ycent_guess (float): initial y guess for the centroid fit for all frames
        bb_nb_dx (float): horizontal image offset between the narrowband and broadband filters, in EXCAM pixels. 
                          This will override the offset in the existing lookup table. 
        bb_nb_dy (float): vertical image offset between the narrowband and broadband filters, in EXCAM pixels. 
                          This will override the offset in the existing lookup table. 
        return_all (boolean): if false (default) returns only the broad band science frames, if true it returns all (including narrow band) frames
        host_sptype (str): MK spectral type of the host star, overriding the lookup of the TARGET name in
                           corgidrp/data/spectroscopy/standard_star_sptypes.csv. Only used on the
                           model-template fallback path.
        allow_template_fallback (boolean): if True (default) a dataset without narrowband frames is
                           registered against a model template; if False such a dataset raises.
        zeropoint_halfheight (int): half-height of the centroid fitting stamp, in EXCAM pixels.
                           Default None takes BROADBAND_PRISM_HALFHEIGHT on the model template path
                           and NARROWBAND_PRISM_HALFHEIGHT otherwise. The stamp must be tall enough
                           to contain the dispersed trace being registered.

    Returns:
        corgidrp.data.Dataset: the returned science dataset without the satellite spots images and the wavelength zeropoint 
                               information as header keywords, which is WAVLEN0, WV0_X, WV0_XERR, WV0_Y, WV0_YERR, WV0_DIMX, WV0_DIMY
    """
    dataset = input_dataset.copy()
    dpamname = dataset.frames[0].ext_hdr["DPAMNAME"]
    if not dpamname.startswith("PRISM"):
        raise AttributeError("This is not a spectroscopic observation. but {0}".format(dpamname))
    fpamname = dataset.frames[0].ext_hdr["FPAMNAME"]
    # FPAM settings that pass an unocculted star, i.e. no coronagraph focal-plane mask in the beam.
    if str(fpamname).strip().upper().startswith(("OPEN", "ND")):
        if subtract_no_offset_frames:
            warnings.warn("The dataset has FPAMNAME = {0}, indicating that this is a non-coronagraphic "
                          "spectroscopy observation, setting subtract_no_offset_frames = False".format(fpamname))
            subtract_no_offset_frames = False

    # Assumed that only narrowband filter (includes sat spots) frames are taken to fit the zeropoint.
    # Split the dataset into one sub-dataset per CFAM filter; band holds the corresponding filter names.
    cfam_datasets, band = dataset.split_dataset(exthdr_keywords=["CFAMNAME"])
    band = np.array([s.upper() for s in band])
    with_science = True
    use_model_template = False
    narrowband_present = bool(np.any(np.isin(band, ("3D", "2C"))))

    if not narrowband_present:
        # No narrowband frame to centroid: fall back to registering the broadband frames against a
        # noiseless model template of a dispersed star.
        if not allow_template_fallback:
            raise AttributeError("No narrowband frames found in input dataset")
        if not str(fpamname).strip().upper().startswith(("OPEN", "ND")):
            raise AttributeError("No narrowband frames found in input dataset, and the model-template "
                                 "wavelength zeropoint fallback is only valid for unocculted "
                                 "observations (FPAMNAME = {0})".format(fpamname))
        use_model_template = True
        sci_index = _select_broadband_group(band)
        # The broadband frames serve as both the zeropoint frames and the science frames.
        sat_dataset = cfam_datasets[sci_index]
        sci_dataset = sat_dataset
        nb_filter = "3D" if band[sci_index].startswith("3") else "2C"
    elif len(band) < 2:
        # Only one filter group, and it is the narrowband one, so there are no science frames
        with_science = False
        print("Narrowband frames only, no separate science filter group in input dataset")

    if narrowband_present and "3D" in band:
        sat_dataset = cfam_datasets[int(np.nonzero(band == "3D")[0].item())]
        if with_science:
            non_narrowband_bands = band[band != "3D"]
            if len(non_narrowband_bands) == 1:
                # only one non-narrowband group: use it directly
                sci_index = int(np.nonzero(band != "3D")[0].item())
            else:
                # Several non-narrowband groups present, e.g. the filter-sweep sub-bands
                # 3A/3B/3C/3E alongside the broadband filter. Select only the broadband filter.
                sci_index = _select_broadband_group(band)
            sci_dataset = cfam_datasets[sci_index]
    elif narrowband_present:
        sat_dataset = cfam_datasets[int(np.nonzero(band == "2C")[0].item())]
        if with_science:
            sci_dataset = cfam_datasets[int(np.nonzero(band != "2C")[0].item())]

    # Model templates used, as (file name, spectral type) pairs, for the processing history
    model_templates_used = []
    if use_model_template and template_dataset is not None:
        model_templates_used.append((os.path.basename(str(template_dataset[0].filepath)), host_sptype))

    # Default is split satspot/science dataset according to VISITID
    pri_keys = ["VISITID"]
    ext_keys = additional_frame_sep_extkeys
                
    if additional_frame_sep_prikeys is not None:
        pri_keys = ["VISITID"] + additional_frame_sep_prikeys
    #in case the dataset is split according to FSM values there should be a tolerance added, default is 5 mas
    with_fsm = [False, None, None]
    if ext_keys is not None and ('FSMX' in ext_keys or 'FSMY' in ext_keys):
        if 'FSMX' in ext_keys:
           indx = ext_keys.index('FSMX') + len(pri_keys)
        if 'FSMY' in ext_keys:
           indy = ext_keys.index('FSMY') + len(pri_keys)
        with_fsm = [True, indx, indy]
        if 'FSMX' in ext_keys:
            if tolerance is None:
                tolerance = {"FSMX": 5}
            else:
                if tolerance.get("FSMX") is None:   
                   tolerance["FSMX"] = 5
        if 'FSMY' in ext_keys:
            if tolerance is None:
                tolerance = {"FSMY": 5}
            else:
                if tolerance.get("FSMY") is None:   
                   tolerance["FSMY"] = 5
    
    satspot_dataset, keywords_sat = sat_dataset.split_dataset(prihdr_keywords=pri_keys, exthdr_keywords=ext_keys, tolerances = tolerance)
    if with_science:
        science_dataset, keywords_sci = sci_dataset.split_dataset(prihdr_keywords=pri_keys, exthdr_keywords=ext_keys, tolerances = tolerance)
        
    all_science_frames = []
    matched_sci_keywords = []

    # One zeropoint fit per group of zeropoint frames, on every path: the narrowband satellite spot
    # frames of an occulted star when they are present, and otherwise the unocculted broadband
    # frames themselves, which the model template path assigns to both sat_dataset and sci_dataset.
    # Only the subtract_no_offset_frames branch is specific to occulted data, since it is forced
    # off above for an unocculted star.
    for matched_index, keyword in enumerate(keywords_sat):

        if subtract_no_offset_frames:
            satspot_subset = satspot_dataset[int(matched_index)]
            satspot_frames = []
            for frame in satspot_subset:
                satspot_frames.append(frame)
            # Split sat spot frames into the three acquisition groups by SCTSRT order.
            # Data collection order: N no-offset frames, N +offset frames, N -offset frames.
            if len(satspot_frames) % 3 != 0:
                raise ValueError(f"Expected the number of refstar SATSPOTS=1 frames to be divisible by 3 "
                    f"(no-offset / +offset / -offset groups), but got {len(satspot_frames)}.")
            if all('SCTSRT' in f.ext_hdr for f in satspot_frames):
                satspot_frames_sorted = sorted(satspot_frames, key=lambda f: f.ext_hdr['SCTSRT'])
            else:
                satspot_frames_sorted = sorted(satspot_frames, key=lambda f: f.filename)
            n_per_group = len(satspot_frames_sorted) // 3
            no_offset_frames = satspot_frames_sorted[:n_per_group]
            offset_frames = satspot_frames_sorted[n_per_group:]
 
            img_no_offset = np.nanmedian(data.Dataset(no_offset_frames).all_data, axis=0)
            for frame in data.Dataset(offset_frames):
                frame.data = frame.data - img_no_offset

            offset_dataset = data.Dataset(offset_frames)

        else:
            satspot_subset = satspot_dataset[int(matched_index)]
            offset_dataset = satspot_subset

        group_template = template_dataset
        if not use_model_template:
            nb_filter = offset_dataset[0].ext_hdr["CFAMNAME"]
        elif template_dataset is None:
            # The template is resolved per group, because the groups of one dataset can differ in
            # star and in FPAM setting, as the dim and bright visits of an ND filter calibration do.
            group_template, group_sptype, nb_filter = _resolve_model_template(offset_dataset, host_sptype)
            model_templates_used.append((os.path.basename(str(group_template[0].filepath)), group_sptype))
        cen_wave, x0, x0err, y0, y0err = _fit_zeropoint_position(
            offset_dataset, group_template, nb_filter, use_model_template, spec_filter_offset,
            xcent_guess = xcent_guess, ycent_guess = ycent_guess, bb_nb_dx = bb_nb_dx, bb_nb_dy = bb_nb_dy,
            halfheight = zeropoint_halfheight)
        if return_all or with_science == False:
            science_subset = offset_dataset

        if with_science:
            # we also have to check whether the visitid is the same and the FSM values are within the tolerance
            if with_fsm[0]:
                matched_index_sci = []
                for i, key in enumerate(keywords_sci):
                    is_match = []
                    for k, ks in enumerate(key):
                        if k == with_fsm[1]:
                            if np.abs(float(ks) - float(keyword[k])) < list(tolerance.values())[0]:
                                is_match.append(True)
                            else:
                                is_match.append(False)
                        elif k == with_fsm[2]:
                            if np.abs(float(ks) - float(keyword[k])) < list(tolerance.values())[1]:
                                is_match.append(True)
                            else:
                                is_match.append(False)
                        else:
                            if ks == keyword[k]:
                                is_match.append(True)
                            else:
                                is_match.append(False)
                    if not False in is_match:
                        matched_index_sci.append(i)
            else:
                matched_index_sci = [i for i, key in enumerate(keywords_sci) if key == keyword]
            science_subset = science_dataset[int(matched_index_sci[0])]
            matched_sci_keywords.append(keyword)

        science_frames = []
        for frame in science_subset:
            _stamp_wave_zeropoint(frame, cen_wave, x0, x0err, y0, y0err,
                                  offset_dataset[0].ext_hdr['NAXIS1'], offset_dataset[0].ext_hdr['NAXIS2'])
            science_frames.append(frame)

        all_science_frames += science_frames

    # Apply model template registration to science frames whose group has no narrowband frames.
    # The narrowband_present flag is dataset-wide, and is True here because some other group
    # does have narrowband frames, so the wholesale model template registration path above was not taken.
    # When narrowband_present is False, the for loop above already applied the broadband template fallback, 
    # so this loop would find nothing to do.
    if with_science and narrowband_present and allow_template_fallback:
        for sci_index, keyword in enumerate(keywords_sci):
            if keyword in matched_sci_keywords:
                continue
            science_subset = science_dataset[int(sci_index)]
            group_fpam = science_subset[0].ext_hdr["FPAMNAME"]
            if not str(group_fpam).strip().upper().startswith(("OPEN", "ND")):
                warnings.warn("no narrowband frames matching the science frames of group {0}, and the "
                              "broadband template wavelength zeropoint fallback is only valid for unocculted "
                              "observations (FPAMNAME = {1}); these frames are dropped".format(
                                  keyword, group_fpam))
                continue
            group_template, group_sptype, group_nb_filter = _resolve_model_template(science_subset, host_sptype)
            cen_wave, x0, x0err, y0, y0err = _fit_zeropoint_position(
                science_subset, group_template, group_nb_filter, True, spec_filter_offset,
                xcent_guess = xcent_guess, ycent_guess = ycent_guess,
                halfheight = zeropoint_halfheight)
            for frame in science_subset:
                _stamp_wave_zeropoint(frame, cen_wave, x0, x0err, y0, y0err,
                                      science_subset[0].ext_hdr['NAXIS1'], science_subset[0].ext_hdr['NAXIS2'])
                all_science_frames.append(frame)
            model_templates_used.append((os.path.basename(str(group_template[0].filepath)), group_sptype))

    sci_dataset = data.Dataset(all_science_frames)
    history_msg = "wavelength zeropoint values added to header"
    if len(model_templates_used) > 0:
        history_msg += ("; frames without matching narrowband frames were registered against the broadband "
                        "template(s) {0}, and the CFAM filter-wedge offset was not applied for those".format(
                            ", ".join("{0} of spectral type {1}".format(name, sptype)
                                      for name, sptype in dict.fromkeys(model_templates_used))))
    sci_dataset.update_after_processing_step(history_msg)
    return sci_dataset


def add_wavelength_map(input_dataset, disp_model, pixel_pitch_um = 13.0, ntrials = 1000):
    """
    add_wavelength_map adds the wavelength map + error and the position lookup table as extensions to the frames
    
    Args:
        input_dataset (corgidrp.data.Dataset): a dataset of spectroscopy Images (L3-level)
        disp_model (corgidrp.data.DispersionModel): dispersion model of the corresponding band
        pixel_pitch_um (float): EXCAM pixel pitch in microns, default: 13.0
        ntrials (int): number of trials when applying a Monte Carlo error propagation to estimate the uncertainties of the
                       values in the wavelength calibration map

    Returns:
        corgidrp.data.Dataset: dataset with appended wavelength map and error
    """
    dataset = input_dataset.copy()
    
    for frames in dataset:
        #get the corgidrp.data.Dataset:wavelength zeropoint information from the input science frames header
        head = frames.ext_hdr
        wave_zero = {
        'wavlen': head['WAVLEN0'],
        'x' : head['WV0_X'],
        'xerr': head['WV0_XERR'],
        'y': head['WV0_Y'],
        'yerr': head['WV0_YERR'],
        'shapex': head['WV0_DIMX'],
        'shapey': head['WV0_DIMY']
        }
    
        wave_map, wave_err, pos_lookup, x_refwav, y_refwav = create_wave_cal(disp_model, wave_zero, pixel_pitch_um = pixel_pitch_um, ntrials = ntrials)
        wave_hdr = fits.Header()
        wave_hdr["BUNIT"] = "nm"
        wave_hdr["REFWAVE"] = disp_model.ext_hdr["REFWAVE"]
        wave_hdr["XREFWAV"] = x_refwav
        wave_hdr["YREFWAV"] = y_refwav
        wave_err_hdr = fits.Header()
        wave_err_hdr["BUNIT"] = "nm"
        frames.add_extension_hdu("WAVE" ,data = wave_map, header = wave_hdr)
        frames.add_extension_hdu("WAVE_ERR", data = wave_err, header = wave_err_hdr)
        pos_hdu = fits.BinTableHDU(data = pos_lookup, header = fits.Header(), name = "POSLOOKUP")
        frames.hdu_list.append(pos_hdu.copy())
        frames.hdu_names.append("POSLOOKUP")
    
    history_msg = "wavelength map and position lookup table extension added"
    dataset.update_after_processing_step(history_msg)
    return dataset

def find_spec_star(input_dataset, r_lamD=3, phi_deg=0):
    """ 
      Find the position of the star using the information from the satellite
      spot. The position of the satellite spot on EXCAM is given by the
      zero-point solution. Using the information of the commanded position of
      the satellite spot with respect the occulted star, one can infer the
      location of the occulted star.
      The relative of the satellite spot with respect the occulted star is given
      in polar coordinates. The radial distance of the satellite spot is measured
      in units lambda/D, with lambda the band reference wavelength, either 730 nm
      (band 3) or 660 nm (band 2), and D=2.4 m. The polar angle is measured in
      degrees, with 0 degrees meaning +X and 90 degrees meaning +Y. The polar
      coordinates of the satellite spot are translated into (X,Y) EXCAM pixel
      coordinates, which can then be subtracted from the zero-point solution to
      infer the location of the occulted star.
    
    Args:
        input_dataset (corgidrp.data.Dataset): a dataset of spectroscopy Images (L3-level)
        r_lamD (float): Radial distance of the satellite spot on EXCAM with respect
        the occulted star in units of lambda/D.
        phi_deg (float): Polar angle of the satellite spot on EXCAM with respect
        the occulted star in degrees, with 0 degrees meaning +X and 90 degrees
        meaning +Y.

    Returns:
        corgidrp.data.Dataset: Dataset with updated keywords recording the satellite position
          in EXCAM pixels.
    """
    
    dataset = input_dataset.copy()
    dataset = star_pos_spec(dataset, r_lamD = r_lamD, phi_deg = phi_deg)
    
    history_msg = "star position on EXCAM added to the header"
    dataset.update_after_processing_step(history_msg)
    return dataset

def extract_spec(input_dataset, halfwidth = 2, halfheight = None, apply_weights = False,
                 redheight = None, blueheight = None):
    """
    extract an optionally error weighted 1D - spectrum and wavelength information of a point source from a box around
    the wavelength zero point with units photoelectron/s/bin.

    Args:
        input_dataset (corgidrp.data.Dataset):
        halfwidth (int): The width of the fitting region is 2 * halfwidth + 1 pixels across dispersion
        halfheight (int or None): The height of the fitting region is 2 * halfheight + 1 pixels along
            dispersion. Default None: with no height keywords at all the extents are taken from the
            DPAMNAME-keyed table corgidrp.spec.DEFAULT_SPEC_EXTRACT_HEIGHTS (PRISM2: redheight 10,
            blueheight 28; PRISM3: redheight 13, blueheight 37), which span the band 3 bandpass about
            the wavelength zero point. Passing halfheight forces a symmetric box and suppresses those
            defaults.
        apply_weights (boolean): if true a weighted sum is calculated using 1/error^2 as weights.
        redheight (int or None): the box extends this many pixels from the zeropoint toward longer
            wavelength (red), overriding the DPAMNAME default. If only one of
            redheight/blueheight is given, the other is filled from the DPAMNAME default.
        blueheight (int or None): extent from the zeropoint toward shorter wavelength (blue), px.

    Returns:
        corgidrp.data.Dataset: dataset containing the spectral 1D data, error and corresponding wavelengths
    """
    dataset = input_dataset.copy()
    clipped_filenames = []
    first_frame_history = None
    heights_seen = set()

    for image in dataset:
        # Resolve this frame's along-dispersion extents. Precedence, highest first: explicit
        # redheight/blueheight; explicit halfheight (symmetric box); the DPAMNAME-keyed defaults
        # in corgidrp.spec.DEFAULT_SPEC_EXTRACT_HEIGHTS.
        if halfheight is not None and redheight is None and blueheight is None:
            redheight_frame, blueheight_frame, halfheight_frame = None, None, int(halfheight)
            height_source = "user-specified halfheight"
        else:
            dpamname = image.ext_hdr['DPAMNAME']
            key = str(dpamname).strip().upper()
            if key not in DEFAULT_SPEC_EXTRACT_HEIGHTS:
                raise AttributeError("PRISM2 and PRISM3 are the only valid DPAM settings for prism "
                                     "spectroscopy, not " + str(dpamname))
            default_red, default_blue = DEFAULT_SPEC_EXTRACT_HEIGHTS[key]
            halfheight_frame = None
            if redheight is None and blueheight is None:
                redheight_frame, blueheight_frame = int(default_red), int(default_blue)
                height_source = "DPAMNAME {0} default".format(dpamname)
            else:
                # fill the missing side from the prism default rather than silently falling back
                # to a symmetric box
                redheight_frame = default_red if redheight is None else redheight
                blueheight_frame = default_blue if blueheight is None else blueheight
                if redheight is None or blueheight is None:
                    warnings.warn("extract_spec received only one of redheight/blueheight, extracting "
                                  "with redheight {0} and blueheight {1} pixels".format(
                                      redheight_frame, blueheight_frame))
                redheight_frame, blueheight_frame = int(redheight_frame), int(blueheight_frame)
                height_source = "user-specified"
        asymmetric = redheight_frame is not None

        xcent_round, ycent_round = (int(np.rint(image.ext_hdr["WV0_X"])), int(np.rint(image.ext_hdr["WV0_Y"])))
        wave_map = image.hdu_list["WAVE"].data
        if asymmetric:
            # Read which along-dispersion (+/-Y) direction is red (longer wavelength) from the
            # WAVE map, then set an asymmetric box: redheight toward red, blueheight toward blue.
            wave_above = wave_map[min(ycent_round + 1, wave_map.shape[0] - 1), xcent_round]
            wave_below = wave_map[max(ycent_round - 1, 0), xcent_round]
            if wave_above > wave_below:
                ylo, yhi = ycent_round - blueheight_frame, ycent_round + redheight_frame
            else:
                ylo, yhi = ycent_round - redheight_frame, ycent_round + blueheight_frame
        else:
            ylo, yhi = ycent_round - halfheight_frame, ycent_round + halfheight_frame

        # clip to the array: an unclipped negative ylo silently yields an empty cutout
        nrows = image.data.shape[-2]
        ylo_req, yhi_req = ylo, yhi
        ylo, yhi = int(np.clip(ylo_req, 0, nrows - 1)), int(np.clip(yhi_req, 0, nrows - 1))
        if yhi <= ylo:
            raise ValueError("the extraction box of {0} does not overlap the frame: WV0_Y {1}, "
                             "requested rows {2}:{3}, frame has {4} rows".format(
                                 image.filename, ycent_round, ylo_req, yhi_req, nrows))
        if (ylo, yhi) != (ylo_req, yhi_req):
            warnings.warn("the requested extraction rows {0}:{1} of {2} do not fit the {3} row frame, "
                          "clipping to rows {4}:{5} ({6} of {7} requested bins)".format(
                              ylo_req, yhi_req, image.filename, nrows, ylo, yhi,
                              yhi - ylo + 1, yhi_req - ylo_req + 1))
            clipped_filenames.append(image.filename)
        heights_seen.add((redheight_frame, blueheight_frame, halfheight_frame))
        if first_frame_history is None:
            first_frame_history = (height_source, redheight_frame, blueheight_frame, halfheight_frame,
                                   ylo_req, yhi_req, ylo, yhi)

        image_cutout = image.data[ylo:yhi + 1,
                                  xcent_round - halfwidth:xcent_round + halfwidth + 1]
        dq_cutout = image.dq[ylo:yhi + 1,
                                  xcent_round - halfwidth:xcent_round + halfwidth + 1]
        wave_cal_map_cutout = wave_map[ylo:yhi + 1,
                                                          xcent_round - halfwidth:xcent_round + halfwidth + 1]
        wave_err_cutout = image.hdu_list["WAVE_ERR"].data[ylo:yhi + 1,
                                                          xcent_round - halfwidth:xcent_round + halfwidth + 1]
        err_cutout = image.err[:,ylo:yhi + 1,
                                  xcent_round - halfwidth:xcent_round + halfwidth + 1]
        if "ALGO_THRU" in image.hdu_list:
            # ALGO_THRU is always one value per frame row (l3_to_l4.py:2164), so it aligns with ylo:yhi
            algo_thru_cutout = np.asarray(image.hdu_list["ALGO_THRU"].data)[ylo:yhi + 1]
        else:
            algo_thru_cutout = np.ones(image_cutout.shape[0])
        bad_ind = np.where(dq_cutout > 0)
        image_cutout[bad_ind] = np.nan
        err_cutout[:, bad_ind[0], bad_ind[1]] = np.nan
        wave = np.mean(wave_cal_map_cutout, axis=1)
        wave_err = np.mean(wave_err_cutout, axis=1)
        err = np.sqrt(np.nansum(np.square(err_cutout), axis=2))
        # dq collpase: keep all flags on
        dq_collapse = np.bitwise_or.reduce(dq_cutout, axis=1)
 
        if apply_weights:
            err_cutout[0][err_cutout[0] == 0] = np.nan
            whts = 1./np.square(err_cutout[0])
            spec = np.nansum(image_cutout * whts, axis = 1) / np.nansum (whts, axis = 1) * (2 * halfwidth + 1)
            err[0] = 1./np.sqrt(np.nansum(whts, axis = 1))
            algo_thru_spec = np.nanmean(algo_thru_cutout[:,None] * whts, axis = 1) / np.nanmean (whts, axis = 1) 
            weight_str = "weights applied"
        else:
            spec = np.nansum(image_cutout, axis=1)
            algo_thru_spec = algo_thru_cutout
            weight_str = "no weights applied"
        
        spec_header = fits.Header()
        spec_header['BUNIT'] = "photoelectron/s/bin"
        image.add_extension_hdu("SPEC", data = spec, header=spec_header)
        image.add_extension_hdu("SPEC_ERR", data = err, header=spec_header)
        image.add_extension_hdu("SPEC_DQ", data = dq_collapse, header=None)
        wave_header = fits.Header()
        wave_header['BUNIT'] = 'nm'
        image.add_extension_hdu("SPEC_WAVE", data = wave, header=wave_header)
        image.add_extension_hdu("SPEC_WAVE_ERR", data = wave_err, header=wave_header)
        del(image.hdu_list["POSLOOKUP"])
        # update algo_thru extension to match the extracted spectrum, if it exists
        if "ALGO_THRU" in image.hdu_list:
            image.hdu_list["ALGO_THRU"].data = algo_thru_spec
    if len(heights_seen) > 1:
        warnings.warn("the frames of this dataset were extracted with different box heights, most "
                      "likely because of mixed DPAMNAME values, so the SPEC extensions have "
                      "different lengths")
    # the boxes are homogeneous apart from the warning above, so report the first frame
    height_source, redheight_frame, blueheight_frame, halfheight_frame, ylo_req, yhi_req, ylo, yhi = first_frame_history
    if redheight_frame is not None:
        history_msg = ("spectral extraction within a box of half width of {0}, redheight {1}, blueheight {2} "
                       "({3}), rows {4}:{5}, and with ".format(
                           halfwidth, redheight_frame, blueheight_frame, height_source, ylo, yhi) + weight_str)
    else:
        history_msg = ("spectral extraction within a box of half width of {0}, half height of {1} "
                       "({2}), rows {3}:{4}, and with ".format(
                           halfwidth, halfheight_frame, height_source, ylo, yhi) + weight_str)
    if clipped_filenames:
        history_msg += (", the box was clipped from the requested rows {0}:{1} to the array bounds "
                        "for {2} frame(s)".format(ylo_req, yhi_req, len(clipped_filenames)))
    dataset.update_after_processing_step(history_msg)
    return dataset


def align_2d_frames(input_dataset, center='first_frame'):
    """
    Aligns a dataset of 2D images by recentering them using the STARLOCX and STARLOCY header keywords

    Args:
        input_dataset (corgidrp.data.Dataset): the L3-level dataset of 2D images with STARLOCX and STARLOCY
        center (str or tuple): Can be one of three options. 
                                1. 'first_frame' (default) - aligns all frames to the STARLOCX/Y of the first frame
                                2. 'im_center' - aligns all frames to the center of the image
                                3. (x,y) tuple - aligns all frames to the provided (x,y) pixel location
    
    Returns:
        corgidrp.data.Dataset: L3 dataset where all the images are registered to the same pixel
    """
    output_dataset = input_dataset.copy()
    if center == 'first_frame':
        x_ref = output_dataset[0].ext_hdr['STARLOCX']
        y_ref = output_dataset[0].ext_hdr['STARLOCY']
    elif center == 'im_center':
        x_ref = output_dataset[0].data.shape[-1] // 2
        y_ref = output_dataset[0].data.shape[-2] // 2
    elif isinstance(center, tuple) and len(center) == 2:
        x_ref = center[0]
        y_ref = center[1]
    else:
        raise ValueError("center parameter must be 'first_frame', 'im_center', or a tuple of (x,y) pixel coordinates")
    
    new_center = (x_ref, y_ref)
    for i, frame in enumerate(output_dataset):
        # use the deortation with angle=0 to do recentering
        old_starx = frame.ext_hdr['STARLOCX']
        old_stary = frame.ext_hdr['STARLOCY']
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=fits.verify.VerifyWarning)
            warnings.filterwarnings("ignore", category=FITSFixedWarning)
            astr_hdr = WCS(frame.ext_hdr)
        new_data = derotate_arr(frame.data, 0, old_starx, old_stary, new_center=new_center, 
                                        astr_hdr=astr_hdr, is_dq=False)
        new_err = derotate_arr(frame.err, 0, old_starx, old_stary, new_center=new_center, is_dq=False)
        new_dq = derotate_arr(frame.dq, 0, old_starx, old_stary, new_center=new_center, is_dq=True)
        # update arrays, but ensure we are writing memory in place
        frame.data[:] = new_data
        frame.err[:] = new_err
        frame.dq[:] = new_dq
        frame.ext_hdr['STARLOCX'] = x_ref
        frame.ext_hdr['STARLOCY'] = y_ref
        frame.ext_hdr['CRPIX1'] += (x_ref - old_starx)
        frame.ext_hdr['CRPIX2'] += (y_ref - old_stary)
    
    history_msg = f"Images aligned to pixel location x={x_ref}, y={y_ref}."
    output_dataset.update_after_processing_step(history_msg)

    return output_dataset

def align_polarimetry_frames(input_dataset):  
    """
    Aligns the frames by centering them on STARLOC
    
    Args:
        input_dataset (corgidrp.data.Dataset): the L3-level dataset of polarimetry images with STARLOCX and STARLOCY 

    Returns:
        corgidrp.data.Dataset: L3 dataset where all the images are registered to the same pixel


    """
    processed_dataset = input_dataset.copy()
    starloc0 = (processed_dataset.frames[0].ext_hdr['STARLOCX'],processed_dataset.frames[0].ext_hdr['STARLOCY'])

    for frame in processed_dataset:
        # skip the unocculted frames, whhch don't need to be aligned. 
        if frame.ext_hdr['FPAMNAME'].startswith(('OPEN', 'ND')):
            continue
        
        starloc = (frame.ext_hdr['STARLOCX'],frame.ext_hdr['STARLOCY'])
        if starloc != starloc0:
            shift_value = (starloc0[1] - starloc[1] , starloc0[0] - starloc[0])
            frame.data[0] = shift( frame.data[0], shift_value)
            frame.data[1] = shift( frame.data[1], shift_value)
            frame.ext_hdr['STARLOCX'] = starloc0[0]
            frame.ext_hdr['STARLOCY'] = starloc0[1]
        frame.ext_hdr['CRPIX1'] = starloc0[0]
        frame.ext_hdr['CRPIX2'] = starloc0[1]

    history_msgs = "Images centered on star location."

    history_msg = (
        f"Image centered on star location at x={starloc0[0]} "
        f"and y={starloc0[1]}."
    )
    processed_dataset.update_after_processing_step(
        history_msgs)

    
    return processed_dataset


def subtract_stellar_polarization(input_dataset, system_mueller_matrix_cal, nd_mueller_matrix_cal):
    """
    Takes in polarimetric L3 images and their unocculted polarimetric observations,
    computes and subtracts off the stellar polarization component from each image.

    Args:
        input_dataset (corgidrp.data.Dataset): a dataset of L3 images, must include unocculted observations
                                               taken with both wollastons at the same telescope rotation angle. All frames for the
                                               same target star must have the same x and y dimensions
        system_mueller_matrix_cal (corgidrp.data.MuellerMatrix): mueller matrix calibration of the system without a ND filter
        nd_mueller_matrix_cal (corgidrp.data.NDMuellerMatrix): mueller matrix calibration of the system with the ND filter used for unocculted observations

    Returns:
        corgidrp.data.Dataset: The input data with stellar polarization removed, excluding the unocculted observations
    """
    # check that the data is at the L3 level, and only polarimetric observations are inputted
    dataset = input_dataset.copy()
    for frame in dataset:
        if frame.ext_hdr['DATALVL'] != "L3":
            err_msg = "{0} needs to be L3 data, but it is {1} data instead".format(frame.filename, frame.ext_hdr['DATALVL'])
            raise ValueError(err_msg)
        if frame.ext_hdr['DPAMNAME'] not in ['POL0', 'POL45']:
            raise ValueError("{0} must be a polarimetric observation".format(frame.filename))
        
    # split the dataset by the target star
    split_datasets, unique_vals = dataset.split_dataset(prihdr_keywords=['TARGET'])

    # process each target star
    updated_frames = []
    for target_dataset in split_datasets:
        # split further based on if the observation is unocculted or not, and the wollaston used
        coron_frames = []
        unocculted_pol0_frames = []
        unocculted_pol45_frames = []
        target_name = target_dataset.frames[0].pri_hdr['TARGET']
        for frame in target_dataset:
            if frame.ext_hdr['FPAMNAME'] == 'ND225' or frame.ext_hdr['FPAMNAME'] == 'ND475':
                # unocculted observations, separate by wollaston
                if frame.ext_hdr['DPAMNAME'] == 'POL0':
                    unocculted_pol0_frames.append(frame)
                else:
                    unocculted_pol45_frames.append(frame)
            else:
                # coronagraphic observation
                coron_frames.append(frame)
        
        # make sure input dataset contains unocculted frames taken with both wollastons
        if len(unocculted_pol0_frames) == 0:
            raise ValueError(f"Input dataset must contain unocculted POL0 frame(s) for target {target_name}")
        if len(unocculted_pol45_frames) == 0:
            raise ValueError(f"Input dataset must contain unocculted POL45 frame(s) for target {target_name}")
        
        unocculted_pol0_img = combine_subexposures(data.Dataset(unocculted_pol0_frames), collapse="median")[0]
        unocculted_pol45_img = combine_subexposures(data.Dataset(unocculted_pol45_frames), collapse="median")[0]

        # construct image for each polarization to pass into aper_phot function in order to obtain flux
        I_0_img = data.Image(unocculted_pol0_img.data[0], 
                             err=unocculted_pol0_img.err[:,0,:,:], 
                             pri_hdr=unocculted_pol0_img.pri_hdr.copy(),
                             ext_hdr=unocculted_pol0_img.ext_hdr.copy())
        I_90_img = data.Image(unocculted_pol0_img.data[1], 
                             err=unocculted_pol0_img.err[:,1,:,:], 
                             pri_hdr=unocculted_pol0_img.pri_hdr.copy(),
                             ext_hdr=unocculted_pol0_img.ext_hdr.copy())
        I_45_img = data.Image(unocculted_pol45_img.data[0], 
                             err=unocculted_pol45_img.err[:,0,:,:], 
                             pri_hdr=unocculted_pol45_img.pri_hdr.copy(),
                             ext_hdr=unocculted_pol45_img.ext_hdr.copy())
        I_135_img = data.Image(unocculted_pol45_img.data[1], 
                             err=unocculted_pol45_img.err[:,1,:,:], 
                             pri_hdr=unocculted_pol45_img.pri_hdr.copy(),
                             ext_hdr=unocculted_pol45_img.ext_hdr.copy())
        # calculate flux
        I_0_flux, I_0_flux_err = fluxcal.aper_phot(I_0_img, encircled_radius=5)
        I_90_flux, I_90_flux_err = fluxcal.aper_phot(I_90_img, encircled_radius=5)
        I_45_flux, I_45_flux_err = fluxcal.aper_phot(I_45_img, encircled_radius=5)
        I_135_flux, I_135_flux_err = fluxcal.aper_phot(I_135_img, encircled_radius=5)
        
        ## construct I, Q, U components after instrument with ND filter
        # I = I_0 +I_90
        I_nd = I_0_flux + I_90_flux
        # Q = I_0 - I_90
        Q_nd = I_0_flux - I_90_flux
        # U = I_45 - I_135
        U_nd = I_45_flux - I_135_flux
        # assume V is basically 0
        V_nd = 0
        # construct stokes vector after instrument with ND filter
        S_nd = [I_nd, Q_nd, U_nd, V_nd]

        # S_nd = M_nd * R(pa_aper_deg) * S_in
        # invert M_nd * R(pa_aper_deg) to recover S_in
        pa_aper_deg = unocculted_pol0_img.pri_hdr['PA_APER']
        total_system_mm_nd = nd_mueller_matrix_cal.data @ pol.rotation_mueller_matrix(pa_aper_deg)
        system_nd_inv = np.linalg.pinv(total_system_mm_nd)
        S_in = system_nd_inv @ S_nd

        # propagate errors to find uncertainty of S_in
        I_nd_var = I_0_flux_err**2 + I_90_flux_err**2
        Q_nd_var = I_nd_var
        U_nd_var = I_45_flux_err**2 + I_135_flux_err**2
        v_nd_var = 0
        # construct covariance matrix for S_nd
        C_nd = np.array([[I_nd_var, 0, 0, 0],
                         [0, Q_nd_var, 0, 0],
                         [0, 0, U_nd_var, 0],
                         [0, 0, 0, v_nd_var]])
        # solve for covariance matrix of input stokes vector
        # C_in = pinv(M) * C_nd * pinv(M)^T, plus first-order contribution from ND MM uncertainty
        # For S_in = M^{-1} @ S_nd, the MM error contribution per output component i is:
        # sum_{j,k} (M^{-1}_{ij})^2 * sigma^2_{M_{jk}} * S_in[k]^2
        # NOTE: same unrotated-S_in caveat as the forward-propagation step below (ND transform is M_nd @ R).
        C_in = system_nd_inv @ C_nd @ system_nd_inv.T
        nd_mm_var = np.nan_to_num(nd_mueller_matrix_cal.err[0]**2, nan=0.0)
        S_in_sq_for_nd = S_in**2
        for i in range(4):
            C_in[i, i] += np.sum((system_nd_inv[i, :]**2)[:, np.newaxis] * nd_mm_var * S_in_sq_for_nd[np.newaxis, :])
        # contract back to just the variance
        S_in_var = np.array([
            C_in[0,0],
            C_in[1,1],
            C_in[2,2],
            C_in[3,3]
        ])
        S_in_err = np.sqrt(S_in_var)

        # subtract stellar polarization from the rest of the frames
        for frame in coron_frames:
            # propagate S_in back through the non-ND system mueller matrix to calculate star polarization as observed with coronagraph mask
            frame_pa_aper_deg = frame.pri_hdr['PA_APER']
            total_system_mm = system_mueller_matrix_cal.data @ pol.rotation_mueller_matrix(frame_pa_aper_deg)
            S_out = total_system_mm @ S_in
            # construct I0, I45, I90, and I135 back from stokes vector
            I_0_star = (S_out[0] + S_out[1]) / 2
            I_90_star = (S_out[0] - S_out[1]) / 2
            I_45_star = (S_out[0] + S_out[2]) / 2
            I_135_star = (S_out[0] - S_out[2]) / 2

            # propagate errors back to the new intensity terms for the unocculted star, assuming independence
            # First-order propagation for S_out = M @ S_in:
            # Var(S_out[i]) = sum_j [ Var(M[i,j]) * S_in[j]^2 + M[i,j]^2 * Var(S_in[j]) ]
            # nan_to_num handles fixed MM elements (NaN errors -> zero contribution, correct by definition)
            # NOTE: variance uses the unrotated S_in, but the true transform is M_sys @ R(PA_APER) @ S_in,
            # so Q/U variance is slightly misattributed for strongly-polarized targets (MC: <1% error in
            # this function's <1%-polarization regime, ~14-17% at 50%). Refinement: propagate against R @ S_in.
            system_mm_var = np.nan_to_num(system_mueller_matrix_cal.err[0]**2, nan=0.0)
            system_mm_sq = (system_mueller_matrix_cal.data)**2
            S_in_sq = S_in**2
            S_out_var = (system_mm_var @ S_in_sq) + (system_mm_sq @ S_in_var)
            I_0_star_err = np.sqrt(S_out_var[0] + S_out_var[1]) / 2
            I_90_star_err = I_0_star_err
            I_45_star_err = np.sqrt(S_out_var[0] + S_out_var[2]) / 2
            I_135_star_err = I_45_star_err

            with warnings.catch_warnings():
                # catch divide by zero warnings
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                # calculate normalized difference for the specific wollaston
                if frame.ext_hdr['DPAMNAME'] == 'POL0':
                    normalized_diff = (I_0_star - I_90_star) / (I_0_star + I_90_star)
                    # error
                    normalized_diff_err = normalized_diff * np.sqrt(
                        (np.sqrt(I_0_star_err**2 + I_90_star_err**2) / (I_0_star - I_90_star))**2 +
                        (np.sqrt(I_0_star_err**2 + I_90_star_err**2) / (I_0_star + I_90_star))**2
                    )
                else:
                    normalized_diff = (I_45_star - I_135_star) / (I_45_star + I_135_star)
                    # error
                    normalized_diff_err = normalized_diff * np.sqrt(
                        (np.sqrt(I_45_star_err**2 + I_135_star_err**2) / (I_45_star - I_135_star))**2 +
                        (np.sqrt(I_45_star_err**2 + I_135_star_err**2) / (I_45_star + I_135_star))**2
                    )
            # subtract
            sum = frame.data[0] + frame.data[1]
            diff = frame.data[0] - frame.data[1]
            diff -= sum * normalized_diff
            frame.data[0] = (sum + diff) / 2
            frame.data[1] = (sum - diff) / 2

            # propagate errors for the subtraction
            sum_err = np.sqrt(frame.err[0,0,:,:]**2 + frame.err[0,1,:,:]**2)
            diff_err = sum_err
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                # error propagation for diff - sum * normalized_diff
                diff_err = np.sqrt(diff_err**2 + 
                                (sum * normalized_diff * np.sqrt((sum_err/sum)**2 + (normalized_diff_err/normalized_diff)**2))**2
                            )
            frame.err[0,0,:,:] = np.sqrt(sum_err**2 + diff_err**2) / 2
            frame.err[0,1,:,:] = frame.err[0,0,:,:]
            
            updated_frames.append(frame)

    updated_dataset = data.Dataset(updated_frames)
    history_msg = f"Subtracted Apparent Stellar Polarization, stellar Q value: {S_in[1]}, stellar Q err: {S_in_err[1]}, \
    stellar U value: {S_in[2]}, stellar U err: {S_in_err[2]}."
    updated_dataset.update_after_processing_step(history_msg)
    return updated_dataset

def combine_polarization_states(input_dataset,
                                system_mueller_matrix_cal,
                                ct_calibration,
                                svd_threshold=1e-5,
                                use_wcs=True,
                                rot_center='im_center',
                                reference_star_dataset=None,
                                measure_klip_thrupt=True,
                                measure_1d_core_thrupt=True,
                                cand_locs=None,
                                kt_seps=None,
                                kt_pas=None,
                                kt_snr=20.,
                                num_processes=None,
                                **klip_kwargs):
    """
    Takes in a L3 polarimetric dataset, performs PSF subtraction on total intensity, calculates
    and returns the on-sky Stokes datacube
    TODO: determine how to propagate DQ extension through matrix inversion

    Args:
        input_dataset (corgidrp.data.Dataset): a dataset of polarimetric Images (L3-level), should be of the same size and same target
        system_mueller_matrix_cal (corgidrp.data.MuellerMatrix): mueller matrix calibration of the instrument
        svd_threshold (float, optional): The threshold for singular values in the SVD inversion. Defaults to 1e-5 (semi-arbitrary).
        use_wcs (bool, optional): Uses WCS coordinates to rotate northup, defaults to true. If false, uses PA_APER header instead.
        rot_center (string, optional): Define the center to rotate the images with respect to. Options are 'im_center', 'starloc',
            or manual coordinate (x,y). 'im_center' uses the center of the image. 'starloc' refers to 'STARLOCX' and 'STARLOCY' in the header.
        ct_calibration (corgidrp.data.CoreThroughputCalibration, optional): For PSF Subtraction. core throughput calibration object. Required 
            if measuring KLIP throughput or 1D core throughput. Defaults to None.
        reference_star_dataset (corgidrp.data.Dataset, optional): For PSF Subtraction. a dataset of Images of the reference 
            star. If not provided, references will be searched for in the input dataset.
        measure_klip_thrupt (bool, optional): For PSF Subtraction. Whether to measure KLIP throughput via injection-recovery. Separations 
            and throughput levels for each separation and KL mode are saved in Dataset[0].hdu_list['KL_THRU']. 
            Defaults to False.
        measure_1d_core_thrupt (bool, optional): For PSF Subtraction. Whether to measure the core throughput as a function of separation. 
            Separations and throughput levels for each separation are saved in Dataset[0].hdu_list['CT_THRU'].
            Defaults to True.
        cand_locs (list of tuples, optional): For PSF Subtraction. Locations of known off-axis sources, so we don't inject a fake 
            PSF too close to them. This is a list of tuples (sep_pix,pa_degrees) for each source. Defaults to [].
        kt_seps (np.array, optional): For PSF Subtraction. Separations (in pixels from the star center) at which to inject fake 
            PSFs for KLIP throughput calibration. If not provided, a linear spacing of separations between the IWA & OWA 
            will be chosen.
        kt_pas (np.array, optional): For PSF Subtraction. Position angles (in degrees counterclockwise from north/up) at which to inject fake 
            PSFs at each separation for KLIP throughput calibration. Defaults to [0.,90.,180.,270.].
        kt_snr (float, optional): For PSF Subtraction. SNR of fake signals to inject during KLIP throughput calibration. Defaults to 20.
        num_processes (int): For PSF Subtraction. number of processes for parallelizing the PSF subtraction
        klip_kwargs: For PSF Subtraction. Additional keyword arguments to be passed to pyKLIP fm.klip_dataset, as defined `here <https://pyklip.readthedocs.io/en/latest/pyklip.html#pyklip.fm.klip_dataset>`. 
            'mode', e.g. ADI/RDI/ADI+RDI, is chosen autonomously if not specified. 'annuli' defaults to 1. 'annuli_spacing' 
            defaults to 'constant'. 'subsections' defaults to 1. 'movement' defaults to 1. 'numbasis' defaults to [1] if no
            reference star dataset is provided, and [len(reference_star_dataset)] otherwise, numbasis must be of length 1 only
            for this step function.

    Returns:
        corgidrp.data.Dataset: Dataset consisting of a 4xnxm on-sky Stokes datacube, where the first dimension corresponds to IQUV
            with I being the PSF-subtracted total intensity. 
    """

    dataset = input_dataset.copy()
    # construct total intensity for PSF subtraction
    total_intensity_frames = []
    for frame in dataset:
        # check that the data is at the L3 level, and only polarimetric observations are inputted
        if frame.ext_hdr['DATALVL'] != "L3":
            err_msg = "{0} needs to be L3 data, but it is {1} data instead".format(frame.filename, frame.ext_hdr['DATALVL'])
            raise ValueError(err_msg)
        if frame.ext_hdr['DPAMNAME'] not in ['POL0', 'POL45']:
            raise ValueError("{0} must be a polarimetric observation".format(frame.filename))
        
        # sum orthogonal polarization axis to obtain total intensity
        total_intensity_data = frame.data[0] + frame.data[1]
        # error propagation
        total_intensity_err = np.sqrt(frame.err[:,0,:,:]**2 + frame.err[:,1,:,:]**2)
        # dq propagation with bitwise or
        total_intensity_dq = frame.dq[0] | frame.dq[1]
        # construct image
        total_intensity_img = data.Image(total_intensity_data,
                                         pri_hdr=frame.pri_hdr.copy(),
                                         ext_hdr=frame.ext_hdr.copy(),
                                         err=total_intensity_err,
                                         err_hdr=frame.err_hdr.copy(),
                                         dq=total_intensity_dq,
                                         dq_hdr=frame.dq_hdr.copy())
        total_intensity_img.filename = frame.pri_hdr['FILENAME']
        total_intensity_frames.append(total_intensity_img)
    # add reference star dataset to total intensity dataset as well for psf subtraction
    if reference_star_dataset is not None:
        ref_data = reference_star_dataset.copy()
        for frame in ref_data:
            # sum polarized slices if reference data is taken with wollaston in place
            if frame.ext_hdr['DPAMNAME'] in ['POL0', 'POL45']:
                # sum orthogonal polarization axis to obtain total intensity
                total_intensity_data = frame.data[0] + frame.data[1]
                # error propagation
                total_intensity_err = np.sqrt(frame.err[:,0,:,:]**2 + frame.err[:,1,:,:]**2)
                # dq propagation with bitwise or
                total_intensity_dq = frame.dq[0] | frame.dq[1]
                # construct image
                total_intensity_img = data.Image(total_intensity_data,
                                                pri_hdr=frame.pri_hdr.copy(),
                                                ext_hdr=frame.ext_hdr.copy(),
                                                err=total_intensity_err,
                                                err_hdr=frame.err_hdr.copy(),
                                                dq=total_intensity_dq,
                                                dq_hdr=frame.dq_hdr.copy())
                total_intensity_img.filename = frame.pri_hdr['FILENAME']
                total_intensity_frames.append(total_intensity_img)
            else:
                total_intensity_frames.append(frame)
    total_intensity_dataset = data.Dataset(total_intensity_frames)

    for frame in total_intensity_dataset:
        frame.ext_hdr['NAXIS'] = 2
    if 'NAXIS3' in frame.ext_hdr:   
        del frame.ext_hdr['NAXIS3']

    # ensure only one KL basis is used for PSF subtraction, so that only one image is returned
    if 'numbasis' in klip_kwargs:
        if isinstance(klip_kwargs['numbasis'], list) and len(klip_kwargs['numbasis']) > 1:
            # raise error if multiple KL basis is passed in
            raise ValueError('Only one KL basis should be used for PSF subtraction')
    else:
        # set default values is numbasis is not passed into klip_kwargs
        if reference_star_dataset is None:
            # default to one if no reference star dataset is provided
            klip_kwargs['numbasis'] = 1
        else:
            # set to the length of the reference star dataset if one is provided
            klip_kwargs['numbasis'] = len(reference_star_dataset)

    # perform PSF subtraction on total intensity
    with warnings.catch_warnings():
        # suppress astropy warnings
        warnings.filterwarnings('ignore', category=VerifyWarning)
        warnings.filterwarnings('ignore', category=FITSFixedWarning)
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        psf_subtracted_dataset = do_psf_subtraction(total_intensity_dataset,
                                                    ct_calibration=ct_calibration,
                                                    measure_klip_thrupt=measure_klip_thrupt,
                                                    measure_1d_core_thrupt=measure_1d_core_thrupt,
                                                    cand_locs=cand_locs,
                                                    kt_seps=kt_seps,
                                                    kt_pas=kt_pas,
                                                    kt_snr=kt_snr,
                                                    num_processes=num_processes,
                                                    **klip_kwargs)
    psf_subtracted_intensity = psf_subtracted_dataset.frames[0]
    # derotate input polarimetric data to North-up East-left
    with warnings.catch_warnings():
        # suppress astropy warnings
        warnings.filterwarnings('ignore', category=VerifyWarning)
        warnings.filterwarnings('ignore', category=FITSFixedWarning)
        derotated_dataset = northup(dataset, use_wcs=use_wcs, rot_center=rot_center)

    # construct polarimetric measurement matrix and output intensity vector
    dataset_size = len(derotated_dataset)
    image_size_y = psf_subtracted_intensity.data.shape[1]
    image_size_x = psf_subtracted_intensity.data.shape[2]
    measurement_matrix = np.zeros(shape=(2 * dataset_size, 4))
    output_intensities = np.zeros(shape = (2 * dataset_size, image_size_y, image_size_x))
    # err propagation
    output_intensities_cov = np.zeros(shape = (2 * dataset_size, 2 * dataset_size, image_size_y, image_size_x))
    # system mueller matrix calibration
    system_mm = system_mueller_matrix_cal.data
    for i in range(dataset_size):
        # fill in output intensity vector
        output_intensities[2*i] = derotated_dataset.frames[i].data[0]
        output_intensities[(2*i)+1] = derotated_dataset.frames[i].data[1]
        # fill in diagonal terms of the cov matrix
        output_intensities_cov[2*i,2*i,:,:] = derotated_dataset.frames[i].err[0,0,:,:]**2
        output_intensities_cov[(2*i)+1,(2*i)+1,:,:] = derotated_dataset.frames[i].err[0,1,:,:]**2
        ## fill in measurement matrix
        # PA_APER rotation matrix
        pa_aper_deg = derotated_dataset.frames[i].pri_hdr['PA_APER']
        rotation_mm = pol.rotation_mueller_matrix(pa_aper_deg)
        if derotated_dataset.frames[i].ext_hdr['DPAMNAME'] == 'POL0':
            # use correct polarizer mueller matrix depending on wollaston used
            # o and e denotes ordinary and extraordinary axis of the wollaston
            polarizer_mm_o = pol.lin_polarizer_mueller_matrix(0)
            polarizer_mm_e = pol.lin_polarizer_mueller_matrix(90)
        else:
            polarizer_mm_o = pol.lin_polarizer_mueller_matrix(45)
            polarizer_mm_e = pol.lin_polarizer_mueller_matrix(135)
        # construct full mueller matrix with PA_APER angle and wollaston
        total_mm_o = polarizer_mm_o @ system_mm @ rotation_mm
        total_mm_e = polarizer_mm_e @ system_mm @ rotation_mm
        # row at current index of the measurement matrix corresponds to the first row of the full system mueller matrix
        measurement_matrix[2*i] = total_mm_o[0]
        measurement_matrix[(2*i)+1] = total_mm_e[0]
    
    # invert measurement matrix to obtain on-sky Stokes datacube
    # if S is the on-sky Stokes vector, M is the measurement matrix, and I is the output intensity vector
    # compute the measurement matrix pseudoinverse using SVD
    u,s,v=np.linalg.svd(measurement_matrix, full_matrices=False)
    # limit the singular values to improve the conditioning of the inversion
    s[s < svd_threshold] = svd_threshold
    measurement_matrix_inv = np.dot(v.transpose(), np.dot(np.diag(s**-1), u.transpose()))
    # measurement matrix inverse is of size (i, j) where i is 4 and j is the number of output intensities gathered from the input dataset
    # output intensity vector is of size (j, y, x), where y and x are spatial coordinates
    # calling einsum with the input 'ij,jyx->iyx' computes the matrix multiplication of the measurement matrix invese and
    # the output intensity vector at each point (y,x) for all points in space in order to recover the Stokes datacube of size (4, y, x)
    stokes_datacube = np.einsum('ij,jyx->iyx', measurement_matrix_inv, output_intensities)

    # replace I component of the Stokes datacube with the PSF subtracted intensity
    stokes_datacube[0] = psf_subtracted_intensity.data[0]

    # construct final error terms for output Stokes datacube
    stokes_cov = np.einsum('ij,jkyx,kl->ilyx', measurement_matrix_inv, output_intensities_cov, measurement_matrix_inv.T)
    output_err = np.zeros(shape=(1,4,image_size_y,image_size_x))
    output_err[0,0] = psf_subtracted_intensity.err[0]
    output_err[0,1] = np.sqrt(stokes_cov[1, 1])
    output_err[0,2] = np.sqrt(stokes_cov[2, 2])
    output_err[0,3] = np.sqrt(stokes_cov[3, 3])

    #TODO: propagate DQ extension through matrix inversion, add DQ extension and header to output frame

    # Delete additional headers from stokes data cube (after combined headers have been done in 
    # do_psf_subtraction)
    pri_hdr, ext_hdr, err_hdr, dq_hdr = check.merge_headers(
        psf_subtracted_dataset,
        invalid_keywords=[
            'DPAM_H', 'DPAM_V', 'DPAMNAME', 'DPAMSP_H', 'DPAMSP_V',
        ],
    )
    ext_hdr['CTYPE3'] = 'STOKES'


    # construct output
    output_frame = data.Image(stokes_datacube,
                              pri_hdr=pri_hdr,
                              ext_hdr=ext_hdr,
                              err=output_err,
                              err_hdr=err_hdr)
    
    output_frame.filename = dataset.frames[-1].filename
    output_frame.pri_hdr['FILENAME'] = output_frame.filename

    updated_dataset = data.Dataset([output_frame])

    #Append the KL_THRU HDU if it exists in the psf_subtracted_dataset
    if 'KL_THRU' in psf_subtracted_dataset.frames[0].hdu_list:
        updated_dataset.frames[0].hdu_list.append(psf_subtracted_dataset.frames[0].hdu_list['KL_THRU'])
    if 'CT_THRU' in psf_subtracted_dataset.frames[0].hdu_list:
        updated_dataset.frames[0].hdu_list.append(psf_subtracted_dataset.frames[0].hdu_list['CT_THRU'])

    history_msg = f"Combined polarization states, performed PSF subtraction, and rotated data north-up. Final output size: {output_frame.data.shape}"
    updated_dataset.update_after_processing_step(history_msg)
    return updated_dataset


def spec_psf_subtraction(input_dataset,mask_pl_pixels=3,bg_threshold=5,poly_order=5,sigma_injplanet=1.5):
    '''
    RDI PSF subtraction for spectroscopy mode.
    Assumes the reference images are marked with PSFREF=True in the primary header
    and that they all have the same alignment.

    Args:
        input_dataset (corgidrp.data.Dataset): L3 dataset containing the science and reference images.
        mask_pl_pixels (int, optional): No. of pixels to mask on either side of planet position. Default value is 3 pixels.
        bg_threshold (int, optional): Threshold to identify detector rows with reference psf using no. of std deviations from median. Default value is 5.
        poly_order (int, optional): Order of polynomial used to scale down reference star psf to target star psf. Default value is 5. 
        sigma_injplanet (float, optional): Standard deviation of injected gaussian planet for throughput calcs from injection-recovery tests. Default value is 1.5 pixels.
    
    Returns:
        corgidrp.data.Dataset: dataset containing the PSF-subtracted science images
    
    '''
    #TODO This is a simplistic implementation of spec PSF subtraction. More accurate implementation left for a future version.
    dataset = input_dataset.copy()
    input_datasets, values = dataset.split_dataset(prihdr_keywords=["PSFREF"])
    if values != [0,1] and values != [1,0]:
        raise ValueError("PSFREF keyword must be present in the primary header and be either 0 or 1 for all images")
    ref_index = values.index(True)
    ref_frame_list = ''
    for frame in input_datasets[ref_index]:
        ref_frame_list += str(frame.filename) + ', '
    ref_frame_list = ref_frame_list[:-2] # remove last comma and space
    mean_ref_dset = combine_subexposures(input_datasets[ref_index], num_frames_per_group=None, collapse="mean", num_frames_scaling=False)
    # undo any NaN assignments in the image since we FFT below
    nan_inds = np.where(np.isnan(mean_ref_dset[0].data))
    if len(nan_inds[0]) > 0:
        mean_ref_dset[0].data[nan_inds] = np.mean(input_datasets[ref_index].all_data[:,nan_inds[0],nan_inds[1]], axis=0)
    mean_ref = mean_ref_dset[0].copy()
    all_data = []
    all_dq = []
    all_err = []
    image_list = []
    algothru_hdr = fits.Header()
    # spectral core throughput values on EXCAM wrt pixel STARLOCX 
    algothru_hdr['COMMENT'] = ('PSF Sub Algorithm Throughput as a function of wavelength')
    algothru_hdr['UNITS'] = 'Algo throughput: values between 0 and 1 as a function of wavelength channel'
    for frame in input_datasets[1-ref_index]:    
        # compute shift between frame and mean_ref 
        shift = get_shift_correlation(frame.data, mean_ref.data)
        # shift mean_ref to be on top of frame data
        shifted_ref = np.roll(mean_ref.data, (shift[0], shift[1]), axis=(0,1))
        # rescale wavelengh bands to match
        ref_col_mean = np.mean(shifted_ref,axis=1)
        ref_col_mean[ref_col_mean==0] = 1 # prevent div by 0

        frame_datcopy = np.copy(frame.data)
        ref_copy = np.copy(shifted_ref)

        #Identify planet position
        planet_pos = int(frame.ext_hdr['WV0_X'])
        # Masking pixels about planet location for dataset copy and reference.
        if mask_pl_pixels > 0:
            frame_datcopy[:,planet_pos-mask_pl_pixels:planet_pos+mask_pl_pixels+1] = np.nan
            ref_copy[:,planet_pos-mask_pl_pixels:planet_pos+mask_pl_pixels+1] = np.nan

        #Calculate mean for each row for both ref and science.
        avg_peak_ref = np.nanmean(ref_copy,axis=1)
        avg_peak_dat = np.nanmean(frame_datcopy,axis=1)
        #Find background median and std deviation from first 10 rows/wvs at top and bottom edge of image
        bg_std = np.std(np.concatenate((avg_peak_ref[:10],avg_peak_ref[-10:])))
        bg_median = np.median(np.concatenate((avg_peak_ref[:10],avg_peak_ref[-10:])))

        #Use boxcar mean of row-by-row avg to identify wavelengths with the ref star speckles.
        cumulatsum = np.cumsum(np.insert(avg_peak_ref, 0, 0))
        boxcar_mean = (cumulatsum[5:] - cumulatsum[:-5]) / 5
        ref_psf_wvs = np.where(boxcar_mean > (bg_median + bg_threshold * bg_std))[0] 
        try:
            start = ref_psf_wvs[0]
            end = ref_psf_wvs[-1]
        except:
            raise Exception('Background threshold is too high. Algorithm could not identify rows/wavelengths with reference psf')
        if start==end:
            raise Exception('Found only one row/wavelength with reference psf. Please check your background threshold.')

        #Find rows where peak of ref star psf lies between start and end wavelengths. Next, we find col with brightest speckle in each row. 
        #Rank the cols such that col with brightest peak across most rows is #1, brightest peak across second-most rows is #2, and so on. We prefer to use brightest col, but that might be difficult if that col is at edge of image.
        #Reference was masked earlier to ensure chosen slice is not on same slices as masked planet psf.
        row_peak_arr = np.nanargmax(ref_copy[start:end,:], axis=1)
        values, counts = np.unique(row_peak_arr, return_counts=True)
        best_peak = values[np.argmax(counts)]
        if best_peak < 5 or best_peak > frame_datcopy.shape[1]-5:  #If reference star speckles peak at edge of image, raise exception
            warnings.warn("Ref star speckles are brightest at edge of image. Please manually verify if reference is shifted properly. Regardless, proceeding with a less-optimal psf subtraction using adjacent speckles which may be fainter.")
            if best_peak < 5:
                delta_peak = 5-best_peak
                best_peak = best_peak + delta_peak
            elif best_peak > frame_datcopy.shape[1]-5:
                delta_peak = best_peak - (frame_datcopy.shape[1]-5)
                best_peak = best_peak - delta_peak
        
        #Now calculate mean for 10-pixel centered on best slice for each wav for both ref and science. This mean is used to scale down ref star psf for psfsub.
        avg_peak_ref = np.nanmean(ref_copy[:,best_peak-5:best_peak+5],axis=1)
        avg_peak_dat = np.nanmean(frame_datcopy[:,best_peak-5:best_peak+5],axis=1)

        #Improve median background estimate. Used to identify sites for injection/recovery tests
        bg_median = np.median(np.concatenate((avg_peak_ref[:10],avg_peak_ref[-10:])))

        if poly_order < 4:
            warnings.warn("NOTE: Order of scaling polynomial seems too low, psf subtraction might be poor.")
        # Fit a nth order function to mean across wavelengths to scale down ref star psf. Only do this for wvs identified above
        pixel_arr = np.arange(start,end)
        polyfn_dat = np.polyfit(pixel_arr,avg_peak_dat[start:end],deg=poly_order)
        polyarr_dat = np.polyval(polyfn_dat, pixel_arr)

        polyfn_ref = np.polyfit(pixel_arr,avg_peak_ref[start:end],deg=poly_order)
        polyarr_ref = np.polyval(polyfn_ref, pixel_arr)
        polyarr_ref[polyarr_ref==0] = 1 # prevent div by 0

        scale = np.nanmean(frame_datcopy,axis=1)/ref_col_mean
        scale[start:end] = polyarr_dat/polyarr_ref
        shifted_scaled_ref = shifted_ref*scale[:,None]
    
        shifted_refdq = np.roll(mean_ref.dq, (shift[0], shift[1]), axis=(0,1))
        # at this point in the pipeline, the err is mainly shot noise, so multiplying the err is appropriate
        # shifting may throw off err at the edges of the frame, but those pixels aren't used anyways
        shifted_scaled_referr = np.roll(mean_ref.err[0], (shift[0], shift[1]), axis=(0,1))*scale[:,None]

        # subtract the shifted, scaled ref from the frame
        orig_frame = frame.data.copy()
        frame.data -= shifted_scaled_ref

        amplitude = np.max(frame.data[:,planet_pos]) #Amplitude of planet psf test for injection-recovery tests for throughput calculation

        # Find best position for injection/recovery tests. Since planet is already masked in frame_datcopy, we only need to mask the slices that correspond with peak reference psf.
        frame_datcopy[:,best_peak-5:best_peak+5] = np.nan
        col_avg = np.nanmean(frame_datcopy,axis=0)
        
        injection_cols = np.where(np.logical_and(np.isfinite(col_avg), col_avg > bg_median))[0]
        cols_mask = (abs(injection_cols-planet_pos)>mask_pl_pixels) * (abs(injection_cols-best_peak)>5) * (injection_cols-mask_pl_pixels > 0) * (injection_cols + mask_pl_pixels < frame_datcopy.shape[1])
        injection_cols = injection_cols[cols_mask]
        if len(injection_cols) == 0:
            warnings.warn("Choosing columns with speckle flux lower than median background for injection-recovery tests. This could bias throughput calculations.")
            injection_cols = np.where(np.isfinite(col_avg))[0]
            cols_mask = (abs(injection_cols-planet_pos)>mask_pl_pixels) * (abs(injection_cols-best_peak)>5) * (injection_cols-mask_pl_pixels > 0) * (injection_cols + mask_pl_pixels < frame_datcopy.shape[1])
            injection_cols = injection_cols[cols_mask]
        
        # determine the throughput at the estimated source position
        # This is a rough guess at the throughput. Want to make this more accurate
        with warnings.catch_warnings():
            # catch divide by zero warnings
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            through = []
            for i in range(0,min(len(injection_cols),5)):
                injection_site = injection_cols[i]
                through.append(spec_throughput(orig_frame, shifted_ref, injection_site = injection_site, sigma_injplanet = sigma_injplanet, best_peak_col = best_peak, start_row=start, end_row=end, poly_order=poly_order, amplitude=amplitude, mask_pl_pixels=mask_pl_pixels))
            through = np.array(through)
            through = np.nanmedian(through,axis=0)
            through[through>1] = 1
        # Save algorithm throughput as an extension on the psf-subtracted Image
        frame.add_extension_hdu('ALGO_THRU', data = np.array(through), header = algothru_hdr)

        # update the dq and err arrays
        frame.dq = np.bitwise_or.reduce([frame.dq, shifted_refdq], axis=0)
        frame.add_error_term(shifted_scaled_referr, 'spec ref image err after alignment and matching spec image waveband scale')
        all_data.append(frame.data)
        all_dq.append(frame.dq)
        all_err.append(frame.err)
        image_list.append(frame)

    out_dataset = data.Dataset(image_list)
    
    # Add history msg
    thru_msg = f'Algorithm throughput measured and saved to Image class HDU List extension ALGO_THRU. '
    
    with warnings.catch_warnings():
        # suppress astropy warnings
        warnings.filterwarnings('ignore', category=VerifyWarning)
        history_msg = thru_msg + f'RDI PSF subtraction applied using averaged reference image. Files used to make the reference image: {0}'.format(str(mean_ref_dset[0].ext_hdr['FILE*']))
        out_dataset.update_after_processing_step(history_msg)
    return out_dataset

def spec_throughput(orig_frame, shifted_ref, injection_site, sigma_injplanet, best_peak_col, start_row, end_row, poly_order=5, amplitude=0.02, mask_pl_pixels=3):
    '''
    Calculates spectroscopy PSF subtraction algorithmic throughput.
    
    Args:
        orig_frame (corgidrp.data.Image): Science data frame from spec_psf_subtraction.
        shifted_ref (corgidrp.data.Image): Shifted reference frame from spec_psf_subtraction.
        injection_site (int): Column with peak of injected planet psf.
        sigma_injplanet (float): Standard deviation of injected gaussian planet for throughput calcs from injection-recovery tests.
        best_peak_col (int): Column with peak of reference star speckles.
        start_row (int): Start row location of ref star speckles.
        end_row (int): End row location of ref star speckles.
        poly_order (int, optional): Order of polynomial used to scale down reference star psf to target star psf. Default value is 5.
        amplitude (float, optional): Amplitude of planet psf. Default value is 0.02.
        mask_pl_pixels (int, optional): No. of pixels to mask on either side of planet position. Also used to define pixels where planet is injected. Default value is 3 pixels. 

    Returns:
        Algorithmic throughput as a function of wavelength.
    '''

    sigma = sigma_injplanet
    x0 = injection_site

    #Inject fake gaussian to dataset copy to determine throughput
    x = np.arange(x0 - mask_pl_pixels,x0 + mask_pl_pixels)
    gaussian_planet = amplitude * np.exp(-((x - x0)**2) / (2 * sigma**2))

    frame_copy = np.copy(orig_frame)

    orig_frame[:,x0-mask_pl_pixels:x0+mask_pl_pixels] = orig_frame[:,x0-mask_pl_pixels:x0+mask_pl_pixels] + gaussian_planet
    frame_copy[:,x0-mask_pl_pixels:x0+mask_pl_pixels] = frame_copy[:,x0-mask_pl_pixels:x0+mask_pl_pixels] + gaussian_planet
    inj_planet = np.ones(frame_copy.shape[0]) * np.max(frame_copy[:,x0-mask_pl_pixels:x0+mask_pl_pixels],axis=1)

    if mask_pl_pixels > 0:
        frame_copy[:,x0-mask_pl_pixels:x0+mask_pl_pixels] = np.nan

    avg_peak_ref = np.nanmean(shifted_ref[:,best_peak_col-5:best_peak_col+5],axis=1)
    avg_peak_dat = np.nanmean(frame_copy[:,best_peak_col-5:best_peak_col+5],axis=1)

    pixel_arr = np.arange(start_row,end_row)
    polyfn_dat = np.polyfit(pixel_arr,avg_peak_dat[start_row:end_row],deg=poly_order)
    polyarr_dat = np.polyval(polyfn_dat, pixel_arr)

    polyfn_ref = np.polyfit(pixel_arr,avg_peak_ref[start_row:end_row],deg=poly_order)
    polyarr_ref = np.polyval(polyfn_ref, pixel_arr)

    ref_col_mean = np.mean(shifted_ref,axis=1)
    ref_col_mean[ref_col_mean==0] = 1 # prevent div by 0
    polyarr_ref[polyarr_ref==0] = 1 # prevent div by 0

    scale = np.nanmean(frame_copy,axis=1)/ref_col_mean
    scale[start_row:end_row]= polyarr_dat/polyarr_ref
    shifted_scaled_ref = shifted_ref*scale[:,None]

    # make same 
    orig_frame-= shifted_scaled_ref
    postimg_signal = np.max(orig_frame[:,x0-mask_pl_pixels:x0+mask_pl_pixels],axis=1)

    through = (postimg_signal/inj_planet)
    return through


def combine_spec(input_dataset, collapse="mean", num_frames_scaling=True):
    '''
    combination of psf subtracted frames for spectroscopy mode.
    Assumes they all have the same alignment.

    Args:
        input_dataset (corgidrp.data.Dataset): L3 spectroscopy dataset.
        collapse (str): "mean" or "median". (default: mean) 
        num_frames_scaling (bool): Multiply by number of frames in sequence in order to ~conserve photons (default: True)
        
    Returns:
        corgidrp.data.Dataset: dataset containing one frame of the PSF-subtracted science images
    
    '''
    dataset = input_dataset.copy()

    # Here we change header keywords for both spec mode datasets (coron/non-coron)
    # average/delete header keywords as L4 involves combination of multiple frames
    pri_hdr_comb, ext_hdr_comb, _, _ = corgidrp.check.merge_headers(input_dataset, 
    last_frame_keywords=['VISITID', 'MJDEND', 'SCTEND'],
    first_frame_keywords=['MJDSRT','SCTSRT','CD1_1', 'CD1_2', 'CD2_1', 'CD2_2', 'CRPIX1', 'CRPIX2','NORTHANG'],
    deleted_keywords=['CDELT1','CDELT2','FILE0'] + corgidrp.check.deleted_keywords_default, #we re-add FILE0 below
    invalid_keywords=[
                    #Primary header keywords
                    'FILETIME', 'PA_V3', 'PA_APER','SVB_1', 'SVB_2', 'SVB_3', 
                    'ROLL', 'PITCH', 'YAW', 'WBJ_1', 'WBJ_2', 'WBJ_3',
                    #Extension header keywords
                    'DATETIME', 'FTIMEUTC','DATATYPE'],
    averaged_keywords=['EXCAMT','NOVEREXP','PROXET',
                    'FCMPOS','FSMSG1', 'FSMSG2', 'FSMSG3', 'FSMX', 'FSMY',
                    'SB_FP_DX', 'SB_FP_DY', 'SB_FS_DX', 'SB_FS_DY',
                    'Z2AVG', 'Z3AVG', 'Z4AVG', 'Z5AVG', 'Z6AVG', 'Z7AVG', 'Z8AVG', 'Z9AVG',
                    'Z10AVG', 'Z11AVG', 'Z12AVG', 'Z13AVG', 'Z14AVG',
                    'Z2RES', 'Z3RES', 'Z4RES', 'Z5RES', 'Z6RES', 'Z7RES', 'Z8RES', 'Z9RES',
                    'Z10RES', 'Z11RES',
                    'Z2VAR', 'Z3VAR','WAVELEN0','WV0_X','WV0_Y','WV0_XERR','WV0_YERR']) 
    #combine frames                       
    dataset = combine_subexposures(dataset, collapse=collapse, num_frames_scaling=num_frames_scaling, combine_other_hdus=True)
    #certain headers are added in combine_subexposures, we manually add them in
    drpnfile = dataset[0].ext_hdr['DRPNFILE']
    num_fr = dataset[0].ext_hdr['NUM_FR']
    # incorporate modified headers in L4 dataset
    for frame in dataset:
        frame.pri_hdr = pri_hdr_comb
        frame.ext_hdr = ext_hdr_comb
        frame.ext_hdr['DRPNFILE'] = drpnfile
        frame.ext_hdr['NUM_FR'] = num_fr
        frame._record_parent_filenames(input_dataset)
    
    history_msg = f"Combined psf subtracted spectroscopy frames by applying {collapse}, result is a dataset with one frame"
    dataset.update_after_processing_step(history_msg)
    return dataset


def update_to_l4(input_dataset, corethroughput_cal, flux_cal):
    """
    Updates the data level to L4. Only works on L3 data.

    Currently only checks that data is at the L3 level

    Args:
        input_dataset (corgidrp.data.Dataset): a dataset of Images (L3-level)
        corethroughput_cal (corgidrp.data.CoreThroughputCalibration): a CoreThroughputCalibration calibration file. Can be None
        flux_cal (corgidrp.data.FluxCalibration): a FluxCalibration calibration file. Cannot be None

    Returns:
        corgidrp.data.Dataset: same dataset now at L4-level
    """
    # check that we are running this on L1 data
    for orig_frame in input_dataset:
        if orig_frame.ext_hdr['DATALVL'] != "L3":
            err_msg = "{0} needs to be L3 data, but it is {1} data instead".format(orig_frame.filename, orig_frame.ext_hdr['DATALVL'])
            raise ValueError(err_msg)

    # we aren't altering the data
    updated_dataset = input_dataset.copy(copy_data=False)

    for frame in updated_dataset:
        # update header
        frame.ext_hdr['DATALVL'] = "L4"
        if corethroughput_cal is not None:
            frame.ext_hdr['CTCALFN'] = corethroughput_cal.filename.split("/")[-1] #Associate the ct calibration file
        else:
            frame.ext_hdr['CTCALFN'] = ''
        frame.ext_hdr['FLXCALFN'] = flux_cal.filename.split("/")[-1] #Associate the flux calibration file
        # update filename convention. The file convention should be
        # "CGI_[datalevel_*]" so we should be same just replacing the just instance of L1
        frame.filename = frame.filename.replace("_l3_", "_l4_", 1)
        #updating filename in the primary header
        frame.pri_hdr['FILENAME'] = frame.filename

    history_msg = "Updated Data Level to L4"
    updated_dataset.update_after_processing_step(history_msg)

    return updated_dataset

def update_to_l4_pol(input_dataset, corethroughput_cal, flux_cal_pol0, flux_cal_pol45):
    """
    Updates the data level to L4 for polarimetry data. Only works on L3 data.

    Calls update_to_l4 for shared logic, then replaces the single FLXCALFN header
    with separate FLXCLF0 (POL0) and FLXCLF45 (POL45) headers.

    Args:
        input_dataset (corgidrp.data.Dataset): a dataset of Images (L3-level)
        corethroughput_cal (corgidrp.data.CoreThroughputCalibration): a CoreThroughputCalibration calibration file. Can be None
        flux_cal_pol0 (corgidrp.data.FluxcalFactor): the POL0 FluxcalFactor calibration file
        flux_cal_pol45 (corgidrp.data.FluxcalFactor): the POL45 FluxcalFactor calibration file

    Returns:
        corgidrp.data.Dataset: same dataset now at L4-level
    """
    updated_dataset = update_to_l4(input_dataset, corethroughput_cal, flux_cal_pol0)

    for frame in updated_dataset:
        del frame.ext_hdr['FLXCALFN']
        frame.ext_hdr['FLXCLF0'] = flux_cal_pol0.filename.split("/")[-1]
        frame.ext_hdr['FLXCLF45'] = flux_cal_pol45.filename.split("/")[-1]

    return updated_dataset
