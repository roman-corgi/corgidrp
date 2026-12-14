import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.ndimage import label, binary_erosion, binary_dilation

from corgidrp import check
import corgidrp.data as data
from corgidrp.data import Image
from corgidrp.detector import slice_section, detector_areas
from corgidrp.sorting import extract_datetime
from corgidrp.calibrate_nonlin import nonlin_kgain_dataset_2_stack
from corgidrp.darks import mean_combine

# Dictionary with constant kgain calibration parameters
kgain_params_default= {
# ROI constants
'rowroi1': 9,
'rowroi2': 1000,
'colroi1': 1199,
'colroi2': 2000,

# read noise bins range limits
'rn_bins1': -200,
'rn_bins2': 201,

# maximum DN value to be included in PTC
'max_DN_val': 13000,

# number of bins in the signal variables
'signal_bins_N': 400,
}

def check_kgain_params(kgain_params):
    """ Checks integrity of kgain parameters in the dictionary kgain_params. 
    
    Args:
        kgain_params (dict):  Dictionary of parameters used for calibrating the k gain.
    """
    
    if 'rowroi1' not in kgain_params:
        raise ValueError('Missing parameter:  rowroi1.')
    if 'rowroi2' not in kgain_params:
        raise ValueError('Missing parameter:  rowroi2.')
    if 'colroi1' not in kgain_params:
        raise ValueError('Missing parameter:  colroi1.')
    if 'colroi2' not in kgain_params:
        raise ValueError('Missing parameter:  colroi2.')
    if 'rn_bins1' not in kgain_params:
        raise ValueError('Missing parameter:  rn_bins1.')
    if 'rn_bins2' not in kgain_params:
        raise ValueError('Missing parameter:  rn_bins2.')
    if 'max_DN_val' not in kgain_params:
        raise ValueError('Missing parameter:  max_DN_val.')
    if 'signal_bins_N' not in kgain_params:
        raise ValueError('Missing parameter:  signal_bins_N.')

    if not isinstance(kgain_params['rowroi1'], (float, int)):
        raise TypeError('rowroi1 is not a number')
    if not isinstance(kgain_params['rowroi2'], (float, int)):
        raise TypeError('rowroi2 is not a number')
    if not isinstance(kgain_params['colroi1'], (float, int)):
        raise TypeError('colroi1 is not a number')
    if not isinstance(kgain_params['colroi2'], (float, int)):
        raise TypeError('colroi2 is not a number')
    if not isinstance(kgain_params['rn_bins1'], (float, int)):
        raise TypeError('rn_bins1 is not a number')
    if not isinstance(kgain_params['rn_bins2'], (float, int)):
        raise TypeError('rn_bins2 is not a number')
    if not isinstance(kgain_params['max_DN_val'], (float, int)):
        raise TypeError('max_DN_val is not a number')
    if not isinstance(kgain_params['signal_bins_N'], (float, int)):
        raise TypeError('signal_bins_N is not a number')

# Dictionary with constant parameters of the plateau method (method='plateau')
plateau_params_default = {
# pupil pixels: image-area pixels above this fraction of the 99th-percentile
# level of the mean frame
'pupil_frac': 0.5,
# number of pixels eroded from every pupil edge (struts included) to get the
# plateau pixels
'edge_margin': 4,
# limits of the level of the plateau pixels, in units of the median level of
# the eroded pupil
'plateau_min': 0.7,
'plateau_max': 1.4,
# dark reference pixels: more than dark_margin pixels away from the pupil and
# within box_margin pixels of the bounding box of the pupil
'dark_margin': 8,
'box_margin': 20,
# minimum number of plateau pixels and of dark reference pixels
'min_pixels': 1000,
# clipping limit of the standard deviations, in robust standard deviations
'clip_nsigma': 5,
# signal range in DN of the exposure sets included in the PTC fit. Below the
# lower limit the shot noise is small compared with the read noise that is
# subtracted. The upper limit avoids deviations from linearity at high counts
'min_signal': 800,
'max_signal': 6000,
# exposure sets with more than this fraction of flagged (NaN) plateau pixels
# are not included in the PTC fit: when part of the pupil reaches the
# saturation threshold of the cosmic ray detection, most of the pupil is
# flagged, and the pixels that are left are a biased selection
'max_flagged_frac': 0.01,
# number of bootstrap resamplings for the uncertainty of the PTC gradient
'n_boot': 2000,
}

def check_plateau_params(plateau_params):
    """ Checks integrity of the parameters of the plateau method in the
    dictionary plateau_params.

    Args:
        plateau_params (dict):  Dictionary of parameters used for calibrating
          the k gain with the plateau method.
    """
    for key in plateau_params_default:
        if key not in plateau_params:
            raise ValueError('Missing parameter:  {0}.'.format(key))
        if (isinstance(plateau_params[key], bool) or
                not isinstance(plateau_params[key], (float, int))):
            raise TypeError('{0} is not a number'.format(key))
    if plateau_params['min_signal'] >= plateau_params['max_signal']:
        raise ValueError('max_signal must be greater than min_signal')
    if plateau_params['plateau_min'] >= plateau_params['plateau_max']:
        raise ValueError('plateau_max must be greater than plateau_min')

class CalKgainException(Exception):
    """Exception class for calibrate_kgain."""

################### function defs #####################
    
def ptc_bin2(frame_in, mean_frame, binwidth, max_DN):
    """ 
    frame_in is a bias-corrected frame trimmed to the ROI. mean_frame is 
    the scaled high SNR mean frame made from the >=30 frames of uniform 
    exposure time, binwidth is an integer equal to the width of each bin, 
    max_DN is an integer equal to the maximum DN value to be included in 
    the bins.
       
    Args:
      frame_in (np.array): bias corrected frame
      mean_frame (np.array): mean frame of uniform exposure time
      binwidth (int): width of each bin
      max_DN (int): maximum DN value
      
    Returns:
      np.array: mean array
      np.array: mean array
    """
    # calculate the size of output arrays
    rows, cols = frame_in.shape
    out_rows, out_cols = rows // binwidth, cols // binwidth
    
    local_mean_array = np.zeros((out_rows, out_cols))
    local_noise_array = np.zeros((out_rows, out_cols))
        
    # Define the bin edges
    row_bins = np.arange(1, rows + 1, binwidth)
    col_bins = np.arange(1, cols + 1, binwidth)
        
    tot_bins = len(row_bins) * len(col_bins)
    DN_bin = max_DN / tot_bins
        
    # Flatten the arrays for easier indexing
    mean_flat = mean_frame.flatten()
    frame_in_flat = frame_in.flatten()
        
    DN_val = 0
    for m in range(len(row_bins) - 1):
        for n in range(len(col_bins) - 1):
            DN_val += DN_bin
                
            # Create masks based on DN values
            mean_idx = (mean_flat >= DN_val) & (mean_flat < (DN_val + DN_bin))
                
            # Ensure that there is at least one element to calculate mean and std
            if np.any(mean_idx):
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', category=RuntimeWarning)
                    local_mean_array[m, n] = np.nanmean(frame_in_flat[mean_idx])
                    local_noise_array[m, n] = np.nanstd(frame_in_flat[mean_idx])
            else:
                local_mean_array[m, n] = 0
                local_noise_array[m, n] = 0
        
    return local_mean_array, local_noise_array

def diff2std(diff_frame, detector_regions=None):
    """
    calculate the standard deviation of the frame difference, 
    diff_frame within the ROI row and column boundaries.
    
    Args:
      diff_frame (np.array): frame diffference
      detector_regions (dict): a dictionary of detector geometry properties.
        Keys should be as found in detector_areas in detector.py.  Defaults to
        that dictionary. 
      
    Returns:
      np.array: standard deviation of frame difference
    """
        
    selected_area = slice_section(diff_frame, 'SCI', 'prescan_reliable',
        detector_regions)
    std_value = np.nanstd(selected_area.reshape(-1), ddof=1)
    # dividing by sqrt(2) since we want std of one frame
    return std_value / np.sqrt(2)
    
def gauss(x, A, mean, sigma):
    """
    Gauss function. Called by sgaussfit.
    
    Args:
      x (np.array): input array
      A (float): amplitude
      mean (float): mean value
      sigma (float): sigma
    
    Returns:
      np.array: Gauss function
    """
    return A * np.exp(-0.5 * ((x - mean) ** 2) / (sigma ** 2))
    
def sgaussfit(xdata, ydata, gaussinp):
    """
    Find fitting parameters to Gauss function. Called by Single_peakfit. 
    gaussinp is an array containing initial values of A, mean, sigma.
    
    Args:
      xdata (np.array): input x array
      ydata (np.array): input y array
      gaussinp (np.array): initial guess array
    
    Returns:
      np.array: fit parameters
      np.array: fit parameters
    """
    popt, pcov = curve_fit(gauss, xdata, ydata, p0=gaussinp)
    sse = np.sum((ydata - gauss(xdata, *popt)) ** 2)
    return popt, lambda params: (sse, gauss(xdata, *params))
    
def Single_peakfit(xdata, ydata):
    """
    Fit Gauss function to x, y data. Returns mean and sigma. Only sigma 
    is used in main code call.
    
    Args:
      xdata (np.array): x data
      ydata (np.array): y data
    
    Returns:
      float: sigma
    """
    astart = np.nanmax(ydata)
    mustart = xdata[np.argmax(ydata)]
    sigmastart = 10
    sgaussinp = [astart, mustart, sigmastart]
    
    estimates, model = sgaussfit(xdata, ydata, sgaussinp)
    a1, mu1, sigma = estimates

    return sigma
    
def histc_roi(frame, rn_bins, detector_regions=None):
    """
    Histogram of pixel values of frame within the ROI and bins defined in 
    rn_bins. Returns the counts in each bin.
    
    Args:
      frame (np.array): frame
      rn_bins (int): histogram bins
      detector_regions (dict): a dictionary of detector geometry properties.
        Keys should be as found in detector_areas in detector.py.  Defaults to
        that dictionary.      
    
    Returns:
      np.array: counts in each bin
    """
    selected_area = slice_section(frame, 'SCI', 'prescan_reliable',
        detector_regions)
    data_reshaped = selected_area.ravel()
    counts, _ = np.histogram(data_reshaped, bins=rn_bins)
      
    return counts
    
def calculate_mode(arr):
    """
    calculates histogram of an array
    
    Args:
      arr (np.array): input array
    
    Returns:
      np.array: bin center values
      np.array: bin center counts
    """
    counts, bin_edges = np.histogram(arr)
    # Calculate bin centers (values)
    values = (bin_edges[:-1] + bin_edges[1:]) / 2
    max_count_index = np.argmax(counts)
    return values[max_count_index], counts[max_count_index]

def sigma_clip(data, sigma=2.5, max_iters=6):
    """
    Perform sigma-clipping on the data.
      
    Args:
       data (np.array): The input data to be sigma-clipped.
       sigma (float): The number of standard deviations to use for clipping.
       max_iters (int): The maximum number of iterations to perform.
    
    Returns:
      np.ndarray: The sigma-clipped data.
      np.ndarray: A boolean mask where True indicates a clipped value.
    """
    data = np.asarray(data)
    clipped_data = data.copy()
      
    for i in range(max_iters):
        mean = np.nanmean(clipped_data)
        std = np.nanstd(clipped_data)
        mask = np.abs(clipped_data - mean) > sigma * std
        if not np.any(mask):
            break
        clipped_data = clipped_data[~mask]
        
    return clipped_data, mask
    
################### functions of the plateau method #####################

def clipped_std(values, num_stds=5):
    """
    Standard deviation of the finite values of an array, after leaving out
    the values more than num_stds robust standard deviations away from the
    median (e.g., residual cosmic rays).

    Args:
      values (np.array): values to take the standard deviation of
      num_stds (float): clipping limit in robust standard deviations

    Returns:
      float: clipped standard deviation. NaN if there are fewer than two
        finite values.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return np.nan
    med = np.median(values)
    sigma = 1.4826 * np.median(np.abs(values - med))
    if sigma > 0:
        values = values[np.abs(values - med) < num_stds * sigma]
    return values.std(ddof=1)

def sci_image_area(frame, detector_regions=None):
    """
    Image area of a SCI frame. If detector_regions does not define the image
    area (e.g., a dictionary that only redefines the prescan), the image area
    in detector_areas in detector.py is used.

    Args:
      frame (np.array): full SCI frame
      detector_regions (dict): a dictionary of detector geometry properties.
        Keys should be as found in detector_areas in detector.py.  Defaults to
        that dictionary.

    Returns:
      np.array: image area of the frame
    """
    if detector_regions is None or 'image' not in detector_regions['SCI']:
        detector_regions = detector_areas
    return slice_section(frame, 'SCI', 'image', detector_regions)

def pupil_plateau_masks(image, pupil_frac=0.5, edge_margin=4,
                        plateau_limits=(0.7, 1.4)):
    """
    Pupil pixels and pupil-plateau pixels of a pupil image.
    Pupil: pixels above pupil_frac times the 99th-percentile level of the
    image. Plateau: pupil pixels at least edge_margin pixels away from any
    pupil edge (struts included) whose level is within plateau_limits times
    the median level of those pixels. Pixels that are not finite belong to
    neither.

    Args:
      image (np.array): image area of a bias-subtracted (mean) pupil frame
      pupil_frac (float): fraction of the 99th-percentile level of the image
        above which a pixel belongs to the pupil
      edge_margin (int): number of pixels eroded from every pupil edge to get
        the plateau
      plateau_limits (tuple): (low, high) limits of the level of the plateau
        pixels, in units of the median level of the eroded pupil

    Returns:
      np.array: boolean mask of the pupil pixels
      np.array: boolean mask of the plateau pixels
    """
    image = np.asarray(image, dtype=float)
    filled = np.where(np.isfinite(image), image, -np.inf)
    pupil = filled > pupil_frac * np.nanpercentile(image, 99)
    # drop isolated bright pixels: the pupil segments between struts are large
    labels, num_labels = label(pupil)
    if num_labels > 1:
        sizes = np.bincount(labels.ravel())
        keep = np.flatnonzero(sizes >= 50)
        pupil = np.isin(labels, keep[keep != 0])
    eroded = binary_erosion(pupil, iterations=int(edge_margin))
    if not eroded.any():
        raise CalKgainException('No pupil found in the mean frame: no pixels '
            'are left after eroding the pupil mask.')
    level = np.median(image[eroded])
    plateau = (eroded & (filled > plateau_limits[0] * level) &
               (filled < plateau_limits[1] * level))
    return pupil, plateau

def dark_reference_mask(pupil, dark_margin=8, box_margin=20):
    """
    Dark image-area pixels around a pupil image: pixels more than dark_margin
    pixels away from the pupil and within box_margin pixels of the bounding
    box of the pupil.

    Args:
      pupil (np.array): boolean mask of the pupil pixels
      dark_margin (int): minimum distance in pixels between a dark reference
        pixel and the pupil
      box_margin (int): the dark reference pixels lie within this many pixels
        of the bounding box of the pupil

    Returns:
      np.array: boolean mask of the dark reference pixels
    """
    rows, cols = np.where(pupil)
    box_margin = int(box_margin)
    box = np.zeros(pupil.shape, dtype=bool)
    box[max(rows.min() - box_margin, 0):rows.max() + box_margin + 1,
        max(cols.min() - box_margin, 0):cols.max() + box_margin + 1] = True
    return box & ~binary_dilation(pupil, iterations=int(dark_margin))

def fit_ptc_gradient(signal, shot_noise, min_signal, max_signal, n_boot=2000):
    """
    Fit the photon transfer curve on log-log axes. Shot noise follows
    log10(noise) = 0.5*log10(signal) - 0.5*log10(kgain), so the fitted
    gradient should be 0.50, and the intercept with the gradient forced to
    0.50 gives the k gain.

    Args:
      signal (np.array): mean signal of each exposure set in DN
      shot_noise (np.array): shot noise of each exposure set in DN (NaN where
        it is undefined)
      min_signal (float): minimum signal in DN of the fitted points
      max_signal (float): maximum signal in DN of the fitted points
      n_boot (int): number of bootstrap resamplings for the uncertainty of the
        gradient

    Returns:
      dict: 'gradient' and 'gradient_err' (the larger of the uncertainty from
        the fit and the one from the bootstrap), 'intercept' (of the fit with
        a free gradient), 'kgain' and 'kgain_err' (e-/DN, with the gradient
        forced to 0.50), 'fitted' (boolean array, True for the fitted points)
        and 'num_points' (number of fitted points)
    """
    signal = np.asarray(signal, dtype=float)
    shot_noise = np.asarray(shot_noise, dtype=float)
    with np.errstate(invalid='ignore'):
        good = (np.isfinite(shot_noise) & (shot_noise > 0) &
                (signal > min_signal) & (signal < max_signal))
    if good.sum() < 4:
        raise CalKgainException('Fewer than four exposure sets have a signal '
            'within the fit range ({0}, {1}) DN.'.format(min_signal, max_signal))
    x, y = np.log10(signal[good]), np.log10(shot_noise[good])

    gradient, intercept = np.polyfit(x, y, 1)
    resid = y - (gradient * x + intercept)
    fit_err = np.sqrt(np.sum(resid**2) / (x.size - 2) /
                      np.sum((x - x.mean())**2))
    # seeded, so that the result is reproducible
    rng = np.random.default_rng(121)
    boot = []
    for _ in range(int(n_boot)):
        inds = rng.integers(0, x.size, x.size)
        if np.unique(x[inds]).size > 1:
            boot.append(np.polyfit(x[inds], y[inds], 1)[0])
    gradient_err = max(fit_err, np.std(boot)) if len(boot) > 1 else fit_err

    # gradient forced to 0.50: noise = sqrt(signal / kgain)
    forced = y - 0.5 * x
    kgain = 10**(-2 * forced.mean())
    kgain_err = kgain * 2 * np.log(10) * forced.std(ddof=1) / np.sqrt(x.size)
    return {'gradient': gradient, 'gradient_err': gradient_err,
            'intercept': intercept, 'kgain': kgain, 'kgain_err': kgain_err,
            'fitted': good, 'num_points': int(good.sum())}

def plateau_ptc(cal_list, mean_frame, index_offsets, index_pairs,
                plateau_params=None, detector_regions=None):
    """
    Photon transfer curve, k gain and read noise with the plateau method.

    1. Pixel selection from the mean frame (see pupil_plateau_masks and
       dark_reference_mask): plateau pixels of the pupil and dark reference
       pixels around the pupil, both in the image area.
    2. For each exposure set, the same frame differences as in the binned
       method. Total noise: standard deviation of each difference over the
       plateau pixels, clipped, divided by sqrt(2) and combined in quadrature
       over the differences. Signal: mean of the plateau pixels.
    3. Read noise: the same statistic over the dark reference pixels, combined
       in quadrature over all sets. The prescan is not used, because
       image-area pixels can be noisier than the prescan.
    4. Shot noise = sqrt(total noise^2 - read noise^2), one point per
       exposure set.
    5. Gradient of log10(shot noise) against log10(signal) for the sets with a
       signal within the fit range, and with no more than a small fraction of
       flagged (NaN) plateau pixels. The k gain is the intercept with the
       gradient forced to 0.50 (see fit_ptc_gradient).

    Args:
      cal_list (np.array): 4-D array with the bias-subtracted full frames of
        each exposure set (sets, frames, rows, columns)
      mean_frame (np.array): mean of the full frames used to build the mean
        frame
      index_offsets (list): offsets from the end of an exposure set of the
        frames used in the frame differences, as in calibrate_kgain
      index_pairs (list): pairs of indices of the frames that are subtracted,
        as in calibrate_kgain
      plateau_params (dict): parameters of the plateau method. Defaults to
        plateau_params_default included in this file.
      detector_regions (dict): a dictionary of detector geometry properties.
        Keys should be as found in detector_areas in detector.py.  Defaults to
        that dictionary.

    Returns:
      dict: 'kgain' and 'kgain_err' (e-/DN), 'read_noise' and 'read_noise_err'
        (DN), 'gradient' and 'gradient_err', 'intercept', 'num_points'
        (exposure sets in the fit), 'fitted' (True for the exposure sets in
        the fit), 'signal', 'total_noise', 'shot_noise' and 'dark_noise' (one
        value per exposure set in DN), 'flagged_frac' (fraction of flagged
        plateau pixels in each exposure set), 'pupil_mask', 'plateau_mask'
        and 'dark_mask' (boolean masks in the image area)
    """
    if plateau_params is None:
        plateau_params = plateau_params_default
    check_plateau_params(plateau_params)

    # 1. pixel selection from the mean frame
    mean_image = sci_image_area(mean_frame, detector_regions)
    pupil, plateau = pupil_plateau_masks(mean_image,
        pupil_frac=plateau_params['pupil_frac'],
        edge_margin=plateau_params['edge_margin'],
        plateau_limits=(plateau_params['plateau_min'],
                        plateau_params['plateau_max']))
    dark = dark_reference_mask(pupil, plateau_params['dark_margin'],
        plateau_params['box_margin'])
    if (plateau.sum() < plateau_params['min_pixels'] or
            dark.sum() < plateau_params['min_pixels']):
        raise CalKgainException('Too few plateau pixels ({0}) or dark '
            'reference pixels ({1}).'.format(plateau.sum(), dark.sum()))

    # 2. and 3. noise of the frame differences, set by set
    clip_nsigma = plateau_params['clip_nsigma']
    signal, total_noise, dark_noise, flagged_frac = [], [], [], []
    for frames_set in cal_list:
        nFrames = len(frames_set)
        frames = [sci_image_area(frames_set[nFrames - offset], detector_regions)
            for offset in index_offsets]
        plateau_var, dark_var = [], []
        for j, k in index_pairs:
            frame_diff = frames[j] - frames[k]
            plateau_var.append(clipped_std(frame_diff[plateau], clip_nsigma)**2 / 2)
            dark_var.append(clipped_std(frame_diff[dark], clip_nsigma)**2 / 2)
        plateau_values = [sci_image_area(frame, detector_regions)[plateau]
            for frame in frames_set]
        flagged_frac.append(np.mean(np.isnan(plateau_values)))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            signal.append(np.nanmean([np.nanmean(values) for values
                in plateau_values]))
            total_noise.append(np.sqrt(np.nanmean(plateau_var)))
            dark_noise.append(np.sqrt(np.nanmean(dark_var)))
    signal = np.array(signal)
    total_noise = np.array(total_noise)
    dark_noise = np.array(dark_noise)
    flagged_frac = np.array(flagged_frac)
    read_noise = np.sqrt(np.nanmean(dark_noise**2))
    read_noise_err = np.nanstd(dark_noise, ddof=1) / np.sqrt(dark_noise.size)

    # 4. and 5. shot noise, gradient and k gain
    shot_var = total_noise**2 - read_noise**2
    with np.errstate(invalid='ignore'):
        shot_noise = np.sqrt(np.where(shot_var > 0, shot_var, np.nan))
    # sets with too many flagged plateau pixels are not fitted
    shot_noise_fit = np.where(flagged_frac <= plateau_params['max_flagged_frac'],
        shot_noise, np.nan)
    result = fit_ptc_gradient(signal, shot_noise_fit, plateau_params['min_signal'],
        plateau_params['max_signal'], plateau_params['n_boot'])
    result.update({'read_noise': read_noise, 'read_noise_err': read_noise_err,
        'signal': signal, 'total_noise': total_noise, 'shot_noise': shot_noise,
        'dark_noise': dark_noise, 'flagged_frac': flagged_frac,
        'pupil_mask': pupil, 'plateau_mask': plateau, 'dark_mask': dark})
    return result

def plot_plateau_ptc(ptc_result, plot_outdir='figures', show_plot=False,
                     verbose=False):
    """
    Figures of the plateau method: the pixel selection and the photon transfer
    curve with the fitted gradient and the forced 0.50 gradient.

    Args:
      ptc_result (dict): output of plateau_ptc
      plot_outdir (str): output directory to store the figures
      show_plot (bool): display the plots
      verbose (bool): display diagnostic print messages
    """
    # Avoid issues with importing matplotlib on headless servers without GUI
    # support without proper configuration
    import matplotlib.pyplot as plt

    fname = 'kgain_plateau_pixels'
    selection = np.zeros(ptc_result['pupil_mask'].shape)
    selection[ptc_result['pupil_mask']] = 1
    selection[ptc_result['dark_mask']] = 2
    selection[ptc_result['plateau_mask']] = 3
    plt.figure()
    plt.imshow(selection, aspect='equal', cmap='viridis')
    cbar = plt.colorbar(ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(['not used', 'pupil, not plateau', 'dark reference', 'plateau'])
    plt.title('Pixel selection of the plateau method')
    plt.savefig(f'{plot_outdir}/{fname}')
    if verbose:
        print(f'Figure {fname} stored in {plot_outdir}')
    if show_plot:
        plt.show()
    plt.close()

    fname = 'kgain_ptc'
    order = np.argsort(ptc_result['signal'])
    signal = ptc_result['signal'][order]
    fitted = ptc_result['fitted'][order]
    kgain = ptc_result['kgain']
    plt.figure(figsize=(10, 7))
    plt.plot(signal, ptc_result['total_noise'][order], 'o-',
             label='Shot Noise + Read Noise')
    plt.plot(signal, ptc_result['shot_noise'][order], 's', label='Shot Noise')
    plt.plot(signal[fitted], ptc_result['shot_noise'][order][fitted], 'k+',
             label='Fitted Points')
    plt.plot(signal, np.sqrt(signal / kgain), 'k-',
             label='Forced 0.50 Gradient')
    plt.plot(signal, 10**(ptc_result['gradient'] * np.log10(signal) +
             ptc_result['intercept']), 'r:', label='Fitted gradient = '
             f"{ptc_result['gradient']:.3f} +/- {ptc_result['gradient_err']:.3f}")
    plt.axhline(y=ptc_result['read_noise'], color='k', linestyle='--')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Signal (DN)')
    plt.ylabel('Noise (DN)')
    plt.title(f'PTC curve fit, plateau method. Fitted k gain = {kgain:.2f} e/DN, '
              f"read noise = {ptc_result['read_noise']:.1f} DN = "
              f"{ptc_result['read_noise'] * kgain:.1f} e")
    plt.grid(True)
    plt.legend(loc='upper left')
    plt.savefig(f'{plot_outdir}/{fname}')
    if verbose:
        print(f'Figure {fname} stored in {plot_outdir}')
    if show_plot:
        plt.show()
    plt.close()

def make_kgain_product(dataset_kgain, kgain, kgain_err, ptc, rn_e, rn_err_e,
                       extra_keywords=None, extra_history=None):
    """
    Create the KGain calibration product from the results of calibrate_kgain.

    Args:
      dataset_kgain (corgidrp.Dataset): the dataset used to calibrate the k
        gain
      kgain (float): k gain in e-/DN
      kgain_err (float): uncertainty of the k gain in e-/DN
      ptc (np.array): 2 column array with the photon transfer curve
      rn_e (float): read noise in electrons
      rn_err_e (float): uncertainty of the read noise in electrons
      extra_keywords (dict): (Optional) keywords and values, or (value,
        comment), added to the extension header
      extra_history (str): (Optional) entry added to the history of the
        extension header

    Returns:
      corgidrp.data.KGain: the k gain calibration product
    """
    invalid_krn_keywords = data.typical_cal_invalid_keywords + ['EXPTIME', 'EMGAIN_C', 'EMGAIN_A', 'HVCBIAS']
    # Remove specific keywords
    for key in ['PROGNUM', 'EXECNUM', 'CAMPAIGN', 'SEGMENT', 'OBSNUM']:
        if key in invalid_krn_keywords:
            invalid_krn_keywords.remove(key)
    prihdr, exthdr, errhdr, dqhdr = check.merge_headers(dataset_kgain, invalid_keywords=invalid_krn_keywords)
    # Read noise and error
    exthdr['RN'] = rn_e
    exthdr['RN_ERR'] = rn_err_e
    exthdr['RN_UNIT'] = 'detected electron'
    if extra_keywords is not None:
        for key, value in extra_keywords.items():
            exthdr[key] = value

    # Update history
    exthdr['HISTORY'] = f"Kgain and read noise derived from a set of frames on {exthdr['DATETIME']}"
    if extra_history is not None:
        exthdr['HISTORY'] = extra_history

    k_gain = data.KGain(kgain, err = kgain_err, ptc = ptc, pri_hdr = prihdr, ext_hdr = exthdr, input_dataset=dataset_kgain)

    return k_gain

######################### start of main code #############################

def calibrate_kgain(dataset_kgain, 
                    n_cal=10, n_mean=30, min_val=800, max_val=3000, binwidth=68,
                    make_plot=False,plot_outdir='figures', show_plot=False,
                    logspace_start=-1, logspace_stop=4, logspace_num=200,
                    verbose=False, detector_regions=None, kgain_params=None, apply_dq = True,
                    dataset_copy=True, method='binned', plateau_params=None):
    """
    kgain (e-/DN) is calculated from the means and variances
    within the defined minimum and maximum mean values. A photon transfer curve
    is plotted from the std dev and mean values from the bins. 

    Two methods are available (see the argument method). In the default one,
    'binned', the pixels of the region of interest are binned by signal level,
    the read noise comes from the prescan, and the k gain is the mode of the
    values from the bins with a mean value between min_val and max_val. In the
    'plateau' method, the shot noise comes from the pixels on the plateau of
    the pupil only, one point per exposure set, the read noise comes from dark
    pixels of the image area next to the pupil, and the k gain comes from a
    fit of the photon transfer curve with the gradient forced to 0.50. The
    fitted gradient, which should be 0.50, is recorded as a consistency check.

    Args:
      dataset_kgain (corgidrp.Dataset): The frames in the dataset are
        bias-subtracted. The dataset contains frames belonging to two different
        sets -- Mean frame and a large array of unity gain frames.
        Mean frame: Unity gain frames with constant exposure time. These frames
        are used to create a mean pupil image. The mean frame is used to select
        pixels in each frame of the large array of unity gain frames (see next)
        to calculate its mean signal. In general, it is expected that at least
        30 frames or more will be taken for this set. In TVAC, 30 frames, each
        with an exposure time of 5.0 sec were taken.
        Large array of unity gain frames: Set of unity gain frames with subsets
        of equal exposure times. Data for each subset should be taken sequentially:
        Each subset must have at least 5 frames. All frames for a subset are taken
        before moving to the next subset. Two of the subsets have the same (repeated)
        exposure time. These two subsets are not contiguous: The first subset is
        taken near the start of the data collection and the second one is taken
        at the end of the data collection (see TVAC example below). Two subsets with 
        the same exposure time are not strictly needed for k gain calibration, but they are needed 
        for nonlinearity calibration, and the same visit will be used to cover both 
        k gain and nonlinearity calibrations, so there should be two unity gain frame subsets
        with the same exposure time. The mean
        signal of these two subsets is used to correct for illumination
        brightness/sensor sensitivity drifts in nonlinearity calibration 
        for all the frames in the whole set,
        depending on when the frames were taken. There should be no other repeated
        exposure time among the subsets. In TVAC, a total of 110 frames were taken
        within this category. The 110 frames consisted of 22 subsets, each with
        5 frames. All 5 frames had the same exposure time. The exposure times in
        TVAC in seconds were, each repeated 5 times to collect 5 frames in each
        subset -- 0.077, 0.770, 1.538, 2.308, 3.077, 3.846, 4.615, 5.385, 6.154,
        6.923, 7.692, 8.462, 9.231, 10.000, 11.538, 10.769, 12.308, 13.077,
        13.846, 14.615, 15.385, and 1.538 (again).
      n_cal (int):
        Minimum number of sub-stacks used to calibrate K-Gain. The default value
        is 10.
      n_mean (int):
        Minimum number of frames used to generate the mean frame. The default value
        is 30.
      min_val (int): 
        Minimum value (in DN) of mean values from sub-stacks to use in calculating 
        kgain. (> 400 recommended)  
      max_val (int):
        Maximum value (in DN) of mean values from sub-stacks to use in calculating 
        kgain. Choose value that avoids large deviations from linearity at high 
        counts. (< 6,000 recommended)
      binwidth (int):
        (Optional) Width of each bin for calculating std devs and means from each 
        sub-stack in dataset_kgain. Maximum value of binwidth is 800. Notice that small 
        values increase computation time.
        (minimum 10; binwidth between 65 and 75 recommended)
      make_plot (bool): (Optional) generate and store plots. Default is True.
      plot_outdir (str): (Optional) Output directory to store figues. Default is
        'figures'. The default directory is not tracked by git.
      show_plot (bool): (Optional) display the plots. Default is False.
      logspace_start (int): log plot min value in np.logspace.
      logspace_stop (int): log plot max value in np.logspace.
      logspace_num (int): Number of elements in np.logspace.
      verbose (bool): (Optional) display various diagnostic print messages.
        Default is False. 
      detector_regions (dict): a dictionary of detector geometry properties.
        Keys should be as found in detector_areas in detector.py.  Defaults to
        that dictionary.
      kgain_params (dict): (Optional) Dictionary containing row and col specifications
        for the region of interest (indicated by 'rowroi1','rowroi2','colroi1',and 'colroi2').
        The 'roi' needs one square region specified, and 'back' needs two square regions, 
        where a '1' ending indicates the smaller of two values, and a '2' ending indicates the larger 
        of two values.  The coordinates of the square region are specified by matching 
        up as follows: (rowroi1, colroi1), (rowroi2, colroi1), etc. 
        Also must contain:
        'rn_bins1': lower bound of counts histogram for fitting or read noise
        'rn_bins2': upper bound of counts histogram for fitting or read noise 
        'max_DN_val': maximum DN value to be included in photon transfer curve (PTC)
        'signal_bins_N': number of bins in the signal variables of PTC curve
        Defaults to kgain_params_default included in this file.
      apply_dq (bool): consider the dq mask (from cosmic ray detection) or not
      dataset_copy (bool): flag indicating whether the input dataset will be 
        preserved after this function is executed or not.  If False, the output 
        dataset will be the input dataset modified, and the input and output datasets 
        will be identical.  This is useful when handling a large dataset and when 
        the input dataset is not needed afterwards. Defaults to True.
      method (str): method used to derive the photon transfer curve, the k
        gain and the read noise: 'binned' (default) or 'plateau'. With
        'plateau': min_val, max_val, binwidth and the logspace arguments are
        not used (the signal range of the fit is in plateau_params); the
        photon transfer curve of the output has one row per exposure set
        (signal and total noise of the plateau pixels in DN); the read noise
        in the header (RN) is the standard deviation of dark image-area
        pixels, and not the Gaussian fit to the prescan; and the extension
        header has four more keywords: PTCMETH ('plateau'), PTCGRAD (fitted
        gradient of the shot noise in the photon transfer curve), PTCGRERR
        (its uncertainty) and PTCNSETS (number of exposure sets in the fit).
      plateau_params (dict): (Optional) Dictionary with the parameters of the
        plateau method. Only used if method is 'plateau'. Must contain:
        'pupil_frac': pupil pixels are the image-area pixels above this
        fraction of the 99th-percentile level of the mean frame
        'edge_margin': number of pixels eroded from every pupil edge (struts
        included) to get the plateau pixels
        'plateau_min', 'plateau_max': limits of the level of the plateau
        pixels, in units of the median level of the eroded pupil
        'dark_margin', 'box_margin': the dark reference pixels are more than
        dark_margin pixels away from the pupil and within box_margin pixels
        of the bounding box of the pupil
        'min_pixels': minimum number of plateau pixels and of dark reference
        pixels
        'clip_nsigma': clipping limit of the standard deviations, in robust
        standard deviations
        'min_signal', 'max_signal': signal range in DN of the exposure sets
        included in the fit of the photon transfer curve
        'max_flagged_frac': exposure sets with more than this fraction of
        flagged (NaN) plateau pixels are not included in the fit
        'n_boot': number of bootstrap resamplings for the uncertainty of the
        gradient
        Defaults to plateau_params_default included in this file.

    Returns:
      corgidrp.data.KGain: kgain estimate from the least-squares fit to the photon
        transfer curve (in e-/DN). The expected value of kgain for EXCAM with
        flight readout sequence should be between 8 and 9 e-/DN
    """
    if kgain_params is None:
        kgain_params = kgain_params_default
        
    check_kgain_params(kgain_params)

    if method not in ['binned', 'plateau']:
        raise CalKgainException("method must be 'binned' or 'plateau'")
    if plateau_params is None:
        plateau_params = plateau_params_default
    if method == 'plateau':
        check_plateau_params(plateau_params)

    if detector_regions is None:
        detector_regions = detector_areas

    # cast dataset objects into np arrays for convenience
    #cal_list, mean_frame_list, actual_gain = kgain_dataset_2_list(dataset_kgain, apply_dq = apply_dq)
    cal_list, mean_frame_list, _, _, _, actual_gains, _, truncated_set_len = nonlin_kgain_dataset_2_stack(dataset_kgain, apply_dq = apply_dq, cal_type='kgain', dataset_copy=dataset_copy)
    split_arr = np.arange(0,len(cal_list[0]), truncated_set_len)[1:]
    cal_list = np.array(np.split(cal_list[0], split_arr))
    actual_gain = np.nanmean(actual_gains)
    # check number of frames, unique EM value, exposure times and datetimes
    tmp = cal_list[0]
    for idx in range(4):
        try:
            tmp = tmp[idx]
        except:
            pass
    if idx != 3:
        raise CalKgainException('cal_list must be 4-D (i.e., a stack of '
                '3-D sub-stacks)')
    if len(cal_list) < n_cal:
        raise CalKgainException(f'Number of sub-stacks in cal_list must '
                'be more than {n_cal}.')
    if len(cal_list) < 20 :
        print('Number of sub-stacks in cal_list is less than 20, '
        'which is the recommended minimum number for a good fit ')
    for i in range(len(cal_list)):
        check.threeD_array(cal_list[i], 'cal_list['+str(i)+']', TypeError)
        if len(cal_list[i]) < 5:
            raise CalKgainException(f'A sub-stack in cal_list was found with less than 5 '
            'frames, which is the required minimum number per sub-stack')
        if i > 0:
            if len(cal_list[i-1]) != len(cal_list[i]):
                raise CalKgainException('All sub-stacks must have the '
                            'same number of frames and frame shape.')
    tmp = mean_frame_list[0]
    for idx in range(3):
        try:
            tmp = tmp[idx]
        except:
            pass
    if idx != 2:    
        raise CalKgainException('mean_frame_list must be 3-D (i.e., a stack of '
                '2-D sub-stacks')
    if len(mean_frame_list) < n_mean:
        raise CalKgainException(f'Number of sub-stacks in mean_frame_list must '
                'be equal to or greater than {n_mean}.')

    check.real_positive_scalar(actual_gain, 'actual_gain', TypeError)
    if actual_gain != 1:
        raise CalKgainException('Actual gain must equal 1.')
    check.positive_scalar_integer(min_val, 'min_val', TypeError)
    check.positive_scalar_integer(max_val, 'max_val', TypeError)
    if min_val >= max_val:
        raise CalKgainException('max_val must be greater than min_val')
    check.positive_scalar_integer(binwidth, 'binwidth', TypeError)
    if binwidth < 10:
        raise CalKgainException('binwidth must be >= 10.')
    if binwidth > 800:
        raise CalKgainException('binwidth must be < 800.')
    if not isinstance(logspace_start, (float, int)):
        raise TypeError('logplot1 is not a number')
    if not isinstance(logspace_stop, (float, int)):
        raise TypeError('logplot2 is not a number')
    if not isinstance(logspace_num, (float, int)):
        raise TypeError('logplot3 is not a number')
    
    # get relevant constants
    rowroi1 = kgain_params['rowroi1']
    rowroi2 = kgain_params['rowroi2']
    colroi1 = kgain_params['colroi1']
    colroi2 = kgain_params['colroi2']
    rn_bins1 = kgain_params['rn_bins1']
    rn_bins2 = kgain_params['rn_bins2']
    max_DN_val = kgain_params['max_DN_val']
    signal_bins_N = kgain_params['signal_bins_N']

    if make_plot is True:
        # Avoid issues with importing matplotlib on headless servers without GUI
        # support without proper configuration
        import matplotlib.pyplot as plt
        # Output directory
        if os.path.exists(plot_outdir) is False:
            os.mkdir(plot_outdir)
            if verbose:
                print('Output directory for figures created in ', os.getcwd())
    
    # NOTE: binwidth must be <= rowroi and colroi
    rowroi = slice(rowroi1,rowroi2)
    colroi = slice(colroi1,colroi2)
    
    averages = []
    deviations = []
    read_noise = []
    deviations_shot = []
    #mean_signals = []
    
    rn_bins = np.array(range(rn_bins1, rn_bins2))
    bin_locs = rn_bins[0:-1]

    max_DN = max_DN_val; # maximum DN value to be included in PTC
    nrow = len(cal_list[0][0])
    ncol = len(cal_list[0][0][0])
    
    # prepare "good mean frame"
    bp_maps = []
    for frame in mean_frame_list:
        bad_rows, bad_cols = np.where(np.isnan(frame))
        bp_map = np.zeros(frame.shape).astype(int)
        bp_map[bad_rows, bad_cols] = 1
        bp_maps.append(bp_map)
    good_mean_frame, _, _, _ = mean_combine(mean_frame_list, bp_maps)
    
    # Slice the good_mean_frame array
    frame_slice = good_mean_frame[rowroi, colroi]
    
    # If requested, create a figure and plot the sliced frame
    if make_plot:
        fname = 'kgain_mean_frame'
        plt.figure()
        # 'viridis' is a common colormap
        plt.imshow(frame_slice, aspect='equal', cmap='viridis')
        plt.colorbar()
        plt.title('Good quality mean frame')
        plt.savefig(f'{plot_outdir}/{fname}')
        if verbose:
            print(f'Figure {fname} stored in {plot_outdir}')
        if show_plot:
            plt.show()
        plt.close()
    
    nFrames = len(cal_list[0]) # number of frames in an exposure set
    nSets = len(cal_list) # number of exposure sets
    
    # Start with specific offset indices for list comprehension in jj loop
    index_offsets = [2, 3, 1, 4, 5]
    
    # Start with specific index pairs for list comprehension in jj loop
    index_pairs = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]
    # if nFrames>5, then append additional terms to index_pairs
    if nFrames > 5:
        # append offsets
        index_offsets += [i for i in range(4, nFrames - 1)]
        
        # append index pairs (i, i + 1) for i from 4 to len(frames) - 2
        index_pairs += [(i, i + 1) for i in range(4, nFrames - 1)]
    
    if method == 'plateau':
        # shot noise from the plateau pixels of the pupil, one point per
        # exposure set, and read noise from dark image-area pixels
        ptc_result = plateau_ptc(cal_list, good_mean_frame, index_offsets,
            index_pairs, plateau_params, detector_regions)
        kgain = ptc_result['kgain']
        kgain_err = ptc_result['kgain_err']
        if verbose:
            print('Plateau method: {0} plateau pixels, {1} dark reference '
                'pixels, {2} exposure sets in the fit'.format(
                ptc_result['plateau_mask'].sum(), ptc_result['dark_mask'].sum(),
                ptc_result['num_points']))
            print('PTC gradient: {0:.3f} +/- {1:.3f}'.format(
                ptc_result['gradient'], ptc_result['gradient_err']))
        if make_plot:
            plot_plateau_ptc(ptc_result, plot_outdir, show_plot, verbose)
        # read noise in electrons, with the same error propagation as in the
        # binned method
        rn_e = ptc_result['read_noise'] * kgain
        rn_err_e = np.sqrt((kgain*ptc_result['read_noise_err'])**2 +
            (ptc_result['read_noise']*kgain_err)**2)
        # PTC array: signal and total noise of each exposure set
        order = np.argsort(ptc_result['signal'])
        ptc = np.column_stack([ptc_result['signal'][order],
            ptc_result['total_noise'][order]])
        extra_keywords = {
            'PTCMETH': ('plateau', 'method used to derive the PTC and k gain'),
            'PTCGRAD': (ptc_result['gradient'], 'fitted gradient of the shot noise in the PTC'),
            'PTCGRERR': (ptc_result['gradient_err'], 'uncertainty of PTCGRAD'),
            'PTCNSETS': (ptc_result['num_points'], 'number of exposure sets in the PTC fit'),
            }
        extra_history = ('Plateau method: shot noise from pupil-plateau pixels, '
            'read noise from dark image-area pixels')
        return make_kgain_product(dataset_kgain, kgain, kgain_err, ptc, rn_e,
            rn_err_e, extra_keywords, extra_history)

    for jj in range(nSets):
        if verbose:
            print(jj)
        
        # multi-frame analysis method 
        frames = [cal_list[jj][nFrames - offset] for offset in index_offsets]
        fr_bp_maps = [] 
        for frame in frames:
            bad_rows, bad_cols = np.where(np.isnan(frame))
            bp_map = np.zeros(frame.shape).astype(int)
            bp_map[bad_rows, bad_cols] = 1
            fr_bp_maps.append(bp_map)
        
        # Calculate frame differences 
        frames_diff = [frames[j] - frames[k] for j, k in index_pairs]
        # calculate read noise with std from prescan
        rn_std = [diff2std(frames_diff[x], detector_regions) for x 
            in range(len(frames_diff))]
        
        counts_diff = [histc_roi(frames_diff[x], rn_bins, detector_regions) for x 
            in range(len(frames_diff))]
        
        # calculate read noise from prescan with Gaussian fit
        rn_gauss = [Single_peakfit(bin_locs,counts_diff[x])/np.sqrt(2) for x 
            in range(len(frames_diff))]
        
        # split each frame up into bins, take std and mean of each region
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            #mean_frames_mean_curr0 = np.nanmean(frames, axis=0) 
            mean_frames_mean_curr0, _, _, _ = mean_combine(frames, fr_bp_maps)
        mean_frames_mean_curr = np.nanmean(mean_frames_mean_curr0[rowroi,colroi])
        
        # Calculate the means
        mean_good_mean_frame_roi = np.nanmean(good_mean_frame[rowroi,colroi])
    
        # Compute the scaling factor
        scaling_factor = mean_frames_mean_curr / mean_good_mean_frame_roi
    
        # Apply the scaling to the selected ROI in good_mean_frame
        good_mean_frame_scaled = scaling_factor * good_mean_frame[rowroi,colroi]
        
        # calculate means and stdevs using good_mean_frame_scaled logical indexing
        local_mean_arrays = [ptc_bin2(frame[rowroi, colroi], 
                            good_mean_frame_scaled, 
                            binwidth, max_DN)[0] for frame in frames]
        
        local_noise_arrays = [ptc_bin2(frame[rowroi, colroi], 
                            good_mean_frame_scaled, 
                            binwidth, max_DN)[1] for frame in frames_diff]
        std_diffs = local_noise_arrays / np.sqrt(2)
        
        averages0 = [array.reshape(-1, 1) for array in local_mean_arrays]
        averages.extend(averages0)
        deviations0 = [array.reshape(-1, 1) for array in std_diffs]
        deviations.extend(deviations0)
        
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=DeprecationWarning)
            added_deviations_shot_arr = [
                    np.sqrt(np.square(np.reshape(std_diffs[x], 
                    shape=(-1, 1))) - complex(rn_std[x])**2)
                    for x in range(len(rn_std))
                    ]
        
        deviations_shot.extend(added_deviations_shot_arr)

        read_noise.extend(rn_std)
        
    averages = np.concatenate([arr.flatten() for arr in averages])
    deviations = np.concatenate([arr.flatten() for arr in deviations])
    deviations_shot = np.concatenate([arr.flatten() for arr in deviations_shot])
    averages_deviations_vector = np.column_stack((averages, np.abs(deviations_shot)))
    
    # Generate linearly spaced bins
    signal_bins = np.linspace(np.nanmin(averages), np.nanmax(averages), signal_bins_N)
    signal_bins = np.insert(signal_bins, 0, 0)  # Insert 0 at the beginning
    
    # Initialize containers for the results
    binned_averages_compiled = []
    binned_averages_error = []
    binned_shot_deviations_compiled = []
    binned_deviations_error = []
    binned_total_deviations = []

    # Loop through each bin, excluding the first which is just 0
    for b in range(1, len(signal_bins)):
        average_bool = (averages_deviations_vector[:, 0] > signal_bins[b-1]) & (averages_deviations_vector[:, 0] < signal_bins[b])
    
        # Filter data within the current bin
        current_binned_averages = averages_deviations_vector[:, 0][average_bool]
        current_binned_deviations = averages_deviations_vector[:, 1][average_bool]
        current_binned_total_deviations = deviations[average_bool]
    
        # Compute statistics if there are data points within the bin
        if current_binned_averages.size > 0:
            binned_averages_compiled.append(np.mean(current_binned_averages))
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                binned_averages_error.append(np.std(current_binned_averages, ddof=1) / np.sqrt(current_binned_averages.size))
            binned_shot_deviations_compiled.append(np.mean(current_binned_deviations))
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                binned_deviations_error.append(np.std(current_binned_deviations, ddof=1) / np.sqrt(current_binned_averages.size))
            binned_total_deviations.append(np.mean(current_binned_total_deviations))
        else:
            # Append NaN or some other placeholder if no data points in the bin
            binned_averages_compiled.append(np.nan)
            binned_averages_error.append(np.nan)
            binned_shot_deviations_compiled.append(np.nan)
            binned_deviations_error.append(np.nan)
            binned_total_deviations.append(np.nan)

    # Convert lists to numpy arrays
    compiled_binned_averages = np.array(binned_averages_compiled)
    compiled_binned_shot_deviations = np.array(binned_shot_deviations_compiled)
    compiled_binned_total_deviations = np.array(binned_total_deviations)
    
    compiled_binned_deviations_error = np.array(binned_deviations_error)
    
    # define bounds for linearity fit
    # lower bound indices should include as many data points as possible
    # upper bound indices should avoid nonlin region
    lower_bound = np.nanmin(np.where(compiled_binned_averages > min_val)[0])
    upper_bound = np.nanmax(np.where(compiled_binned_averages < max_val)[0])
    
    # Logarithmic transformation of specific array segments
    logged_averages = np.log10(compiled_binned_averages[lower_bound:upper_bound])
    logged_deviations = np.log10(compiled_binned_shot_deviations[lower_bound:upper_bound])
    
    # Find indices of NaN's
    nan_dev = np.isnan(logged_deviations)
    nan_avg = np.isnan(logged_averages)
    
    # Filter out NaN's from the data
    logged_deviations = logged_deviations[~nan_dev & ~nan_avg]
    logged_averages = logged_averages[~nan_dev & ~nan_avg]
    
    # Calculate the error factor
    logged_deviations_error_factor = compiled_binned_deviations_error / compiled_binned_shot_deviations
    logged_deviations_error_factor = logged_deviations_error_factor[lower_bound:upper_bound]
    logged_deviations_error_factor = logged_deviations_error_factor[~nan_dev & ~nan_avg]
    
    # Calculate the logged deviations error
    logged_deviations_error = logged_deviations_error_factor * logged_deviations
    
    # Create a mask for non-NaN values
    non_nan_mask = ~np.isnan(logged_deviations_error)

    # Use the mask to filter out NaN values
    y_err = logged_deviations_error[non_nan_mask]
    x_vals = logged_averages[non_nan_mask]
    y_vals = logged_deviations[non_nan_mask]
    
    # make array of kgain values from variance and mean values
    # equation: k_gain = mean / signal variance
    kgain_arr = 10**(x_vals)/(10**y_vals)**2
    
    if make_plot:
        fname = 'kgain_histogram'
        plt.figure()
        # 'auto' lets matplotlib decide the number of bins
        plt.hist(kgain_arr, bins='auto', log=True)
        plt.title('Histogram of kgain values')
        plt.savefig(f'{plot_outdir}/{fname}')
        if verbose:
            print(f'Figure {fname} stored in {plot_outdir}')
        if show_plot:
            plt.show()
        plt.close()
    
    if make_plot:
        fname = 'kgain_vs_mean'
        plt.figure()
        plt.plot(10**x_vals, kgain_arr, marker='o', linestyle='-', color='b', label='kgain')
        # Set y-axis range
        plt.ylim(6, 11)
        # Add a horizontal line at y = 10
        plt.axhline(y=8.7, color='r', linestyle='--', label='y = 8.7')
        # Add a grid
        plt.grid(True)
        plt.title('kgain versus mean')
        plt.savefig(f'{plot_outdir}/{fname}')
        if verbose:
            print(f'Figure {fname} stored in {plot_outdir}')
        if show_plot:
            plt.show()
        plt.close()
    
    kgain_clipped, _ = sigma_clip(kgain_arr)
    mode_kgain,_ = calculate_mode(kgain_clipped)

    # adopt 'mode_kgain' as the final value to return
    kgain = mode_kgain

    if make_plot:
        fname = 'kgain_clipped_histogram'
        plt.figure()
        # 'auto' lets matplotlib decide the number of bins
        plt.hist(kgain_clipped, bins='auto', log=True)
        plt.title('Histogram of clipped kgain values')
        plt.savefig(f'{plot_outdir}/{fname}')
        if verbose:
            print(f'Figure {fname} stored in {plot_outdir}')
        if show_plot:
            plt.show()
        plt.close()
    
    # parameter for plot
    parm1 = -0.5*np.log10(kgain)
    
    # Gaussian read noise value in DN
    mean_rn_gauss_DN = np.nanmean(rn_gauss)
    mean_rn_gauss_e = mean_rn_gauss_DN * kgain
    
    mean_rn_std_DN = np.nanmean(read_noise)
    mean_rn_std_e = mean_rn_std_DN * kgain
    
    # If requested, plotting
    if make_plot:
        fname = 'kgain_ptc'
        # Create log-spaced averages for plotting
        full_range_averages = np.logspace(logspace_start, logspace_stop, logspace_num)
        
        plt.figure(num=3, figsize=(20, 10))
        
        # Main data plots
        plt.plot(compiled_binned_averages, compiled_binned_total_deviations, 
                 label='Shot Noise + Read Noise')
        # Assuming `lower_bound` is 6
        plt.plot(compiled_binned_averages, 
                 compiled_binned_shot_deviations, label='Shot Noise')
        plt.errorbar(10**logged_averages, 10**logged_deviations, 
                     yerr=10**(logged_deviations_error), color='gray', 
                     label='Fitted Points')
        
        # Extra lines
        plt.plot(10**full_range_averages, 
                 10**(full_range_averages * 0.50 + parm1), 
                 'k-', label='Forced 0.50 Gradient')
        
        # Reference lines and text annotations
        plt.axhline(y=mean_rn_std_DN, color='k', linestyle='--')
        plt.axvline(x=95000, color='k', linestyle='--')
        plt.text(2, 1.5, f'Fitted k gain = {np.round(kgain,1)} e/DN', fontsize=15)
        plt.text(2, 10, 
                 f'Read noise (Gaussian fit) = {np.round(mean_rn_gauss_DN,1)} DN = {mean_rn_gauss_e} e', 
                 fontsize=15)
        plt.text(2, 8, f'Read noise (Std) = {np.round(mean_rn_std_DN,1)} DN = {np.round(mean_rn_std_e,1)} e', 
                 fontsize=15)
        
        # Scaling and labeling
        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('Signal (DN)')
        plt.ylabel('Noise (DN)')
        plt.title('PTC curve fit')
        plt.grid(True)
        
        # Setting axis limits
        plt.xlim([1, 20000])
        plt.ylim([1, 1000])
        
        # Legend and aesthetics
        plt.legend(loc='upper left')
        
        plt.gca().tick_params(axis='both', which='major', labelsize=18)
        
        # Adjust figure position
        plt.gcf().set_dpi(100)
        plt.gcf().set_size_inches(20, 10)
        
        plt.savefig(f'{plot_outdir}/{fname}')
        if verbose:
            print(f'Figure {fname} stored in {plot_outdir}')
        if show_plot:
            plt.show()
        plt.close()
    
    # prepare PTC array
    ptc_list = [compiled_binned_averages, 
                compiled_binned_total_deviations]
    ptc = np.column_stack(ptc_list)

    # rn err depends on spread of data that determines rn and the error in kgain,
    # so use error propagation to find error in (rn in DN)*kgain
    kgain_err = np.nanstd(kgain_clipped)
    rn_err_DN = np.nanstd(rn_gauss)
    rn_err_e = np.sqrt((kgain*rn_err_DN)**2 + (mean_rn_gauss_DN*kgain_err)**2)

    # Read noise (Gaussian fit) and its error, header keywords and history
    k_gain = make_kgain_product(dataset_kgain, kgain, kgain_err, ptc,
        mean_rn_gauss_e, rn_err_e)
    
    return k_gain
