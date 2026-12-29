r"""Generate noiseless unocculted-normalized default throughput calibrations.

Run with the optional corgisim/PROPER environment, for example::

    python corgidrp/data/generate_default_ct.py --workers 12

Imaging uses extra radii near both working angles (B1_NFOV_RADII and
WFOV_RADII). SPEC and SPECROT use five evenly spaced radii from MODES.
Pass --radial-samples to use a uniform grid instead. For example, to sample
B1 NFOV at every integer separation from 3 through 9 λ₀/D, run::

    python corgidrp/data/generate_default_ct.py --modes b1_nfov \
        --radial-samples 7 --output-dir /path/to/calibrations

To use custom 48x48 actuator voltages in volts, repeat --dm-solutions for
each mode being overridden and supply its calibration reference date::

    python corgidrp/data/generate_default_ct.py --modes b1_nfov \
        --dm-solutions b1_nfov dm1.fits dm2.fits --valid-date 2027-01-02 \
        --output-dir /path/to/calibrations

An explicit date produces dated filenames; an ordinary regeneration retains
the five canonical default filenames and their 2026-12-05 reference epoch.
Caldb selects the nearest reference epoch, rather than enforcing a valid-from
interval. Generated files are not automatically installed in the user's caldb.

Only optical propagation is simulated; no detector noise is added. The source
spectrum is G2V, weighted by the CorgiSim instrument bandpass. All off-axis PSFs
share the normalization of a reference with only the FPM removed. SPEC and
SPECROT are slitless and undispersed. Positions outside the actual FPM bowtie
are excluded before propagation. Per-position and per-wavelength results are cached for resuming.

PROPER, roman_preflight_proper >= 3 and corgisim are generation-only dependencies.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
from astropy.io import fits
from astropy.time import Time, TimeDelta
from scipy.ndimage import shift

# Ensure a checkout, rather than the environment's editable installation, is used.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ['CORGIDRP_DO_NOT_AUTO_INIT_CALDB'] = '1'

# Each mode specifies the PROPER coronagraph, filter, DM prefix and radial limits.
# Edit the last two values to change that mode's uniform sampling limits
# in λ₀/D, where λ₀ is the PROPER reference wavelength for the band (SIMLAM0).
MODES = {
    'b1_nfov': ('hlc_band1', '1F', 'hlc_nfov_band1', 3., 9.),
    'b1_wfov': ('spc-wide_band1', '1F', 'spc_wfov_band1', 6., 20.),
    'b4_wfov': ('spc-wide_band4', '4F', 'spc_wfov_band4', 6., 20.),
    'b3_spec': ('spc-spec_band3', '3F', 'spc_spec_band3', 3., 9.),
    'b3_specrot': ('spc-spec_band3_rotated', '3F', 'spc_spec_rot_band3', 3., 9.),
}
# CAR 122 showed steep transitions on both sides of the nominal 3–9 λ₀/D
# working region. Edit these source separations to change the B1 NFOV default.
# Stay inside the 9.7 λ₀/D field stop. Beyond it, measured core positions
# turn back toward the mask and overlap the brighter, in-field PSFs.
B1_NFOV_RADII = (2.5, 2.75, 3., 3.25, 3.5, 3.75, 4., 4.5, 6., 7.5, 8.,
                 8.5, 8.75, 9., 9.25, 9.5)
# B1 and B4 share the WFOV mask in λ₀/D. Sample the 6 and 20 λ₀/D
# transitions at 0.25 λ₀/D intervals inside the transmitting annulus.
WFOV_RADII = (5.75, 6., 6.25, 6.5, 6.75, 7., 7.5, 9.5, 13., 16.5, 18.5,
              19., 19.25, 19.5, 19.75, 20., 20.25)
DEFAULT_VALID_DATE = '2026-12-05T00:00:00.000'
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / 'default_calibs'


def load_dm_solution(path):
    """Read one PROPER actuator-voltage solution and its provenance.

    Args:
        path (str or pathlib.Path): FITS primary array, in volts.

    Returns:
        dict: Resolved path, independent data array, and input-file SHA256.

    Raises:
        ValueError: The solution is not a finite real 48x48 voltage array.
        OSError: The file cannot be opened.
    """
    path = Path(path).expanduser().resolve()
    voltages, header = fits.getdata(path, header=True)
    voltages = np.asarray(voltages)
    if (voltages.shape != (48, 48) or not np.issubdtype(voltages.dtype, np.number)
            or np.iscomplexobj(voltages) or not np.all(np.isfinite(voltages))):
        raise ValueError(f'DM solution {path} must contain a finite real 48x48 actuator-voltage array.')
    if str(header.get('BUNIT', 'V')).strip().lower() not in ('v', 'volt', 'volts'):
        raise ValueError(f'DM solution {path} must be in volts, not {header["BUNIT"]!r}.')
    return {'path': path, 'data': voltages.copy(),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def parse_arguments(argv=None):
    """Validate generation options before importing optional optical models.

    Args:
        argv (list of str, optional): Command-line arguments; defaults to sys.argv.

    Returns:
        argparse.Namespace: Options including loaded per-mode DM overrides.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--cache-dir', type=Path, default=Path('/tmp/corgidrp-1127-sims'))
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--radial-samples', type=int,
                        help='Override the default grid with N equally spaced radii including '
                             'both limits in MODES (minimum 2).')
    parser.add_argument('--wavelengths', type=int, default=5)
    parser.add_argument('--valid-date', metavar='UTC_ISO',
                        help='UTC calibration reference epoch; explicit dates produce dated filenames.')
    parser.add_argument('--dm-solutions', nargs=3, action='append', default=[],
                        metavar=('MODE', 'DM1_FITS', 'DM2_FITS'),
                        help='Override one mode with 48x48 DM voltage FITS files; repeat for other modes.')
    args = parser.parse_args(argv)
    if (args.radial_samples is not None and args.radial_samples < 2) or args.wavelengths < 2 or args.workers < 1:
        parser.error('Use at least two radii/wavelengths and one worker.')
    if len(args.modes) != len(set(args.modes)):
        parser.error('Each --modes entry must be unique.')
    if args.dm_solutions and args.valid_date is None:
        parser.error('Custom --dm-solutions require an explicit --valid-date.')
    args.dated = args.valid_date is not None
    try:
        args.valid_date = Time(args.valid_date or DEFAULT_VALID_DATE, format='isot', scale='utc')
    except ValueError:
        parser.error('--valid-date must be an ISO UTC date or timestamp (YYYY-MM-DD[THH:MM:SS.sss]).')
    overrides = {}
    for mode, dm1_path, dm2_path in args.dm_solutions:
        if mode not in MODES:
            parser.error(f'Unknown --dm-solutions mode {mode!r}; choose from {", ".join(MODES)}.')
        if mode not in args.modes:
            parser.error(f'DM override for unselected mode {mode!r}. Include it in --modes.')
        if mode in overrides:
            parser.error(f'Duplicate --dm-solutions for mode {mode!r}.')
        try:
            overrides[mode] = tuple(load_dm_solution(path) for path in (dm1_path, dm2_path))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    args.dm_solutions = overrides
    return args


def calibration_filename(mode, valid_date, dated=False):
    """Name a default or dated calibration without replacing another epoch.

    Args:
        mode (str): Key in MODES.
        valid_date (astropy.time.Time): UTC calibration reference epoch.
        dated (bool): Include the epoch in the filename.

    Returns:
        str: FITS filename.
    """
    suffix = f'_{valid_date.utc.isot.replace(":", ".")}' if dated else ''
    return f'corethroughput_unocc_{mode}{suffix}.fits'


def set_calibration_date(header, date_valid):
    """Set a synthetic observation epoch without changing creation metadata.

    Args:
        header (astropy.io.fits.Header): Header to update after construction.
        date_valid (astropy.time.Time): UTC reference epoch used by caldb.
    """
    date_valid = date_valid.utc
    date_end = date_valid + TimeDelta(60., format='sec')
    for keyword in ('SCTSRT', 'DATETIME', 'FTIMEUTC'):
        header[keyword] = date_valid.isot
    header['SCTEND'] = date_end.isot
    header['MJDSRT'] = float(date_valid.mjd)
    header['MJDEND'] = float(date_end.mjd)


def cache_key(mode, model, parameters, wavelengths, weights, offsets, size, oversampling):
    """Identify optical inputs independently of calibration date and filename.

    Args:
        mode (str): Key in MODES.
        model (module): Optical model with __version__ and dm_version attributes.
        parameters (dict): PROPER settings, including dm1_v and dm2_v arrays.
        wavelengths (numpy.ndarray): Wavelength samples in microns.
        weights (numpy.ndarray): Normalized photon weights.
        offsets (numpy.ndarray): Simulated source offsets in reference lambda/D.
        size (int): Detector image width in pixels.
        oversampling (int): Linear pixel integration factor.

    Returns:
        str: Twelve-character SHA256 cache identifier.
    """
    digest = hashlib.sha256(repr((mode, model.__version__, model.dm_version, size,
                                  oversampling, wavelengths.tolist(), weights.tolist())).encode())
    for number in (1, 2):
        digest.update(parameters[f'dm{number}_v'].tobytes())
    digest.update(np.asarray(offsets, dtype='<f8').tobytes())
    digest.update(repr(sorted((key, value) for key, value in parameters.items()
                              if not isinstance(value, np.ndarray))).encode())
    return digest.hexdigest()[:12]


def sample_offsets(mode, mask=None, radial_samples=None):
    """Choose source offsets, excluding blocked spectroscopy positions.

    Args:
        mode (str): Key in MODES.
        mask (numpy.ndarray, optional): Actual spectroscopy FPM transmission.
        radial_samples (int, optional): Override the mode's grid with this many uniform radii.

    Returns:
        numpy.ndarray: One (x, y) pair in λ₀/D per transmitted source position.
    """
    _, _, _, inner_radius, outer_radius = MODES[mode]
    if mode == 'b1_nfov' and radial_samples is None:
        radii = B1_NFOV_RADII
    elif mode in ('b1_wfov', 'b4_wfov') and radial_samples is None:
        radii = WFOV_RADII
    else:
        radii = np.linspace(inner_radius, outer_radius, radial_samples or 5)
    if mask is None:
        # Imaging samples eight azimuths at each radius.
        angles = np.arange(0., 360., 45.)
    else:
        # Probe the mask at 6 λ₀/D only to find the bowtie axis. At each
        # requested radius, try the axis and ±20 degrees in both lobes.
        angles = np.arange(180.)
        center = np.array(mask.shape) // 2
        # PROPER maps source_y to native FPM x and source_x to native FPM y.
        x = np.rint(center[1] + 6. / .05 * np.sin(np.deg2rad(angles))).astype(int)
        y = np.rint(center[0] + 6. / .05 * np.cos(np.deg2rad(angles))).astype(int)
        valid_angles = angles[mask[y, x] > .5]
        if not len(valid_angles):
            raise ValueError('No transmitted bowtie angles in the supplied FPM.')
        axis = np.rad2deg(np.angle(np.mean(np.exp(2j * np.deg2rad(valid_angles))))) / 2 % 180
        angles = np.array([axis - 20, axis, axis + 20, axis + 160, axis + 180, axis + 200])
    offsets = []
    for radius in radii:
        for angle in angles:
            x_offset = radius * np.cos(np.deg2rad(angle))
            y_offset = radius * np.sin(np.deg2rad(angle))
            if mask is not None:
                x = int(round(mask.shape[1] // 2 + y_offset / .05))
                y = int(round(mask.shape[0] // 2 + x_offset / .05))
                if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x] > .5):
                    continue
            offsets.append((x_offset, y_offset))
    return np.asarray(offsets)


def propagate(task):
    """Propagate and pixel-integrate one broadband source position.

    Args:
        task (tuple): Output cache path, wavelengths, weights, and PROPER inputs.

    Returns:
        str: Path of the cached broadband intensity image.
    """
    import proper
    import roman_preflight_proper as model
    import multiprocessing

    # PROPER's cubic interpolation consults cpu_count(), not OMP_NUM_THREADS.
    # Native threads inside every process otherwise multiply the worker count.
    multiprocessing.cpu_count = lambda: 1
    proper.use_fftw = proper.use_ffti = False

    path, wavelengths, weights, parameters, size, oversampling = task
    if Path(path).exists():
        return path
    sys.path.insert(0, model.lib_dir)
    image = np.zeros((size, size))
    backends = set()
    for index, (wavelength, weight) in enumerate(zip(wavelengths, weights)):
        wave_path = Path(path).with_suffix(f'.wave{index}.fits')
        if wave_path.exists():
            intensity = fits.getdata(wave_path)
            backends.add(fits.getheader(wave_path)['FFTBACK'])
        else:
            field, _ = proper.prop_run('roman_preflight', wavelength, 1024,
                                       QUIET=True, PASSVALUE=parameters)
            intensity = (np.abs(field)**2).reshape(size, oversampling, size, oversampling).sum(axis=(1, 3))
            backend = 'NUMPY'
            temporary_path = wave_path.with_name(f'.{wave_path.name}.{os.getpid()}.tmp')
            fits.writeto(temporary_path, intensity, header=fits.Header({'FFTBACK': backend}), overwrite=True)
            os.replace(temporary_path, wave_path)
            backends.add(backend)
        image += weight * intensity
    temporary_path = Path(path).with_name(f'.{Path(path).name}.{os.getpid()}.tmp')
    fits.writeto(temporary_path, image, header=fits.Header({'FFTBACK': ','.join(sorted(backends))}), overwrite=True)
    os.replace(temporary_path, path)
    return path


def main(argv=None):
    """Generate requested modes using isolated configuration and optical caches.

    Args:
        argv (list of str, optional): Command-line arguments; defaults to sys.argv.
    """
    args = parse_arguments(argv)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import corgidrp
    corgidrp.config_folder = str(args.cache_dir / 'config')
    corgidrp.config_filepath = str(args.cache_dir / 'config/corgidrp.cfg')
    corgidrp.default_cal_dir = str(args.cache_dir / 'config/default_calibs')
    corgidrp.caldb_filepath = str(args.cache_dir / 'config/caldb.csv')
    corgidrp.image_dtype = np.float32
    Path(corgidrp.default_cal_dir).mkdir(parents=True, exist_ok=True)
    from corgidrp import data, mocks
    from corgidrp.corethroughput import normalize_ct_calibration
    from corgisim import instrument, scene, outputs
    import roman_preflight_proper as model
    from synphot import Observation
    from packaging.version import Version
    if Version(model.__version__) < Version('3.0'):
        raise ValueError('roman_preflight_proper >= 3.0 is required for SPECROT orientation.')

    source = scene.Scene({'Vmag': 10., 'spectral_type': 'G2V', 'magtype': 'vegamag', 'ref_flag': False})
    size, oversampling, stamp_size = 257, 3, 51
    tasks, configurations = [], {}
    for mode in args.modes:
        cor_type, bandpass, dm_prefix, _, _ = MODES[mode]
        parameters = {'cor_type': cor_type, 'use_errors': 1, 'polaxis': 10,
                      'use_dm1': 1, 'use_dm2': 1, 'use_lyot_stop': 1, 'use_field_stop': 1,
                      'use_fpm': 1, 'output_dim': size * oversampling,
                      'final_sampling_m': 13e-6 / oversampling, 'small_spc_grid': 0}
        if mode in args.dm_solutions:
            dm_solutions = args.dm_solutions[mode]
        else:
            dm_solutions = tuple(load_dm_solution(Path(model.lib_dir) / 'examples/dm_solutions' /
                                                 f'{dm_prefix}_ni_3e-8_dm{number}_v.fits')
                                 for number in (1, 2))
        for number, solution in enumerate(dm_solutions, 1):
            parameters[f'dm{number}_v'] = solution['data']
        optics = instrument.CorgiOptics('spec' if 'spec' in mode else 'excam', bandpass,
                                       optics_keywords={key: value for key, value in parameters.items()
                                                        if key != 'final_sampling_m'}, if_quiet=True)
        edges = np.linspace(optics.lam_um.min(), optics.lam_um.max(), args.wavelengths + 1)
        wavelengths = (edges[:-1] + edges[1:]) / 2
        observation = Observation(source.stellar_spectrum, optics.bp)
        weights = np.array([observation.countrate(area=optics.area,
                            waverange=[lower*1e4, upper*1e4]).value
                            for lower, upper in zip(edges[:-1], edges[1:])])
        weights /= weights.sum()
        mask = None
        if 'spec' in mode:
            mask_path = ('spc_20200628_specrot/FPM_SPC-20200628_res20.fits' if mode.endswith('rot')
                         else 'spc_20200617_spec/fpm_0.05lamD.fits')
            mask = fits.getdata(Path(model.data_dir) / mask_path)
        offsets = sample_offsets(mode, mask, args.radial_samples)
        # A new date can reuse identical optics; changed DM voltages cannot.
        key = cache_key(mode, model, parameters, wavelengths, weights, offsets, size, oversampling)
        cache = args.cache_dir / f'{mode}-{key}'
        cache.mkdir(exist_ok=True)
        # Keep the larger reference independent of the off-axis grid and
        # its cache. The 100–150 pixel sky annulus must fit on all sides.
        reference_size = 321 if mask is None else size
        reference_params = dict(parameters, use_fpm=0, source_x_offset=0., source_y_offset=0.,
                                output_dim=reference_size * oversampling)
        reference_key = cache_key(mode, model, reference_params, wavelengths, weights, [],
                                  reference_size, oversampling)
        reference_path = str(args.cache_dir / f'{mode}-reference-{reference_key}.fits')
        paths = [reference_path]
        tasks.append((reference_path, wavelengths, weights, reference_params, reference_size, oversampling))
        for index, offset in enumerate(offsets, start=1):
            params = parameters.copy()
            params['source_x_offset'], params['source_y_offset'] = offset
            path = str(cache / f'{index:04d}.fits')
            paths.append(path)
            tasks.append((path, wavelengths, weights, params, size, oversampling))
        configurations[mode] = (paths, offsets, optics, wavelengths, weights, dm_prefix, mask, dm_solutions)
        print(f'{mode}: {len(offsets)} off-axis PSFs + unocculted reference', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, path in enumerate(executor.map(propagate, tasks), 1):
            print(f'Propagated {index}/{len(tasks)}: {path}', flush=True)

    for mode, (paths, offsets, optics, wavelengths, weights, dm_prefix, mask, dm_solutions) in configurations.items():
        reference = fits.getdata(paths[0])
        ref_y, ref_x = np.unravel_index(np.argmax(reference), reference.shape)
        # Compare positions in a common pixel frame even for different array sizes.
        origin_y, origin_x = np.array([ref_y, ref_x]) - np.array(reference.shape) // 2 + size // 2
        cube, locations = [], []
        for path in paths[1:]:
            image = fits.getdata(path)
            peak_y, peak_x = np.unravel_index(np.argmax(image), image.shape)
            # Center the entire optical stamp, retaining its relative flux.
            from photutils.centroids import centroid_com
            half = 3
            local = image[peak_y-half:peak_y+half+1, peak_x-half:peak_x+half+1]
            cx, cy = centroid_com(local)
            center_x, center_y = peak_x - half + cx, peak_y - half + cy
            centered = shift(image, (peak_y-center_y, peak_x-center_x), order=3, mode='constant')
            radius = stamp_size // 2
            stamp = centered[peak_y-radius:peak_y+radius+1, peak_x-radius:peak_x+radius+1]
            if stamp.shape != (stamp_size, stamp_size):
                raise ValueError('PSF stamp extends beyond the simulated image.')
            cube.append(np.maximum(stamp, 0))
            locations.append((512. + center_x-origin_x, 512. + center_y-origin_y))
        pri, ext, _, _ = mocks.create_default_L3_headers()
        pri['TARGET'] = 'SIMULATED_G2V'
        cor_type, bandpass, _, _, _ = MODES[mode]
        for prefix, values in [('SPAM', outputs.write_headers_SPAM(cor_type)),
                               ('LSAM', outputs.write_headers_LSAM(cor_type, True)),
                               ('FPAM', outputs.write_headers_FPAM(cor_type, bandpass, True, '0')),
                               # The simulator's header helper otherwise assigns a slit
                               # to SPECROT even when no slit is propagated.
                               ('FSAM', outputs.write_headers_FSAM(cor_type, bandpass, 'None', 'None',
                                                                   'spec' not in mode))]:
            for suffix, value in zip(('_H', '_V', 'NAME', 'SP_H', 'SP_V'), values):
                ext[prefix+suffix] = value
        ext['CFAMNAME'], ext['DPAMNAME'] = bandpass, 'IMAGING'
        ext['PLTSCALE'] = 21.8
        ext['STARLOCX'], ext['STARLOCY'] = 512., 512.
        ext['BUNIT'] = 'photoelectron/s'
        ext['EXTNAME'] = 'PSFCUBE'
        set_calibration_date(ext, args.valid_date)
        timestamp = data.format_ftimeutc(args.valid_date.isot)
        pri['FILENAME'] = f'cgi_0200001001001001001_{timestamp}_l3_.fits'
        parent = data.Image(np.zeros((1, 1)), pri_hdr=pri.copy(), ext_hdr=ext.copy())
        parent.filename = pri['FILENAME']
        position_array = np.asarray(locations).T
        extensions = [fits.ImageHDU(np.vstack([position_array, np.zeros(len(cube))]), name='CTEXCAM'),
                      fits.ImageHDU(np.array([ext['FPAM_H'], ext['FPAM_V']]), name='CTFPAM'),
                      fits.ImageHDU(np.array([ext['FSAM_H'], ext['FSAM_V']]), name='CTFSAM')]
        calibration = data.CoreThroughputCalibration(np.array(cube), pri_hdr=pri, ext_hdr=ext,
                           input_hdulist=extensions, input_dataset=data.Dataset([parent]))
        reference_header = ext.copy()
        for suffix, value in zip(('_H', '_V', 'NAME', 'SP_H', 'SP_V'),
                                 outputs.write_headers_FPAM(cor_type, bandpass, False, '0')):
            reference_header['FPAM'+suffix] = value
        reference_header['STARLOCX'], reference_header['STARLOCY'] = float(ref_x), float(ref_y)
        reference_header['DETPIX0X'], reference_header['DETPIX0Y'] = 512. - ref_x, 512. - ref_y
        reference_image = data.Image(reference, pri_hdr=pri.copy(), ext_hdr=reference_header)
        calibration = normalize_ct_calibration(calibration, reference_image)
        calibration.ext_hdr['CTMODE'] = mode.upper()
        calibration.ext_hdr['CTCENX'], calibration.ext_hdr['CTCENY'] = 512., 512.
        calibration.ext_hdr['CTCOORD'] = ('PIXEL0', 'Zero-based EXCAM pixel centers')
        calibration.ext_hdr['SIMMODEL'] = f'roman_preflight_proper {model.__version__}'
        calibration.ext_hdr['SIMDMVER'] = str(model.dm_version)
        calibration.ext_hdr['SIMDM'] = ('CUSTOM' if mode in args.dm_solutions else f'{dm_prefix}_ni_3e-8')
        calibration.ext_hdr['SIMSPEC'] = 'G2V'
        calibration.ext_hdr['SIMERR'] = 1
        calibration.ext_hdr['SIMPOL'] = 10
        calibration.ext_hdr['SIMOVER'] = oversampling
        calibration.ext_hdr['SIMSIZE'] = size
        calibration.ext_hdr['SIMREFSZ'] = reference.shape[0]
        calibration.ext_hdr['SIMNRAD'] = len(np.unique(np.round(np.hypot(*offsets.T), 10)))
        calibration.ext_hdr['SIMLAM0'] = (float(optics.lam0_um), 'Reference wavelength for SIMOFFS in microns')
        calibration.ext_hdr['SIMGEN'] = 'generate_default_ct.py'
        calibration.ext_hdr['SIMHASH'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        backends = {fits.getheader(path).get('FFTBACK', 'NUMPY') for path in paths}
        calibration.ext_hdr['SIMFFT'] = ','.join(sorted(backends))
        calibration.ext_hdr['HISTORY'] = 'Noiseless broadband optical propagation; no detector simulation.'
        # Merged parent headers can replace timestamps, so stamp the final product.
        set_calibration_date(calibration.ext_hdr, args.valid_date)
        set_calibration_date(calibration.hdu_list['UNOCPSF'].header, args.valid_date)
        creation_time = Time.now().isot
        calibration.ext_hdr['DRPCTIME'] = creation_time
        calibration.pri_hdr['FILETIME'] = creation_time
        calibration.hdu_list['UNOCPSF'].header['DRPCTIME'] = creation_time
        for number, solution in enumerate(dm_solutions, 1):
            calibration.ext_hdr[f'DM{number}FILE'] = solution['path'].name
            calibration.ext_hdr[f'DM{number}HASH'] = solution['sha256']
            calibration.add_extension_hdu(f'SIMDM{number}', solution['data'], header=fits.Header({
                'BUNIT': 'V', 'FILENAME': solution['path'].name, 'SHA256': solution['sha256']}))
        calibration.add_extension_hdu('SIMWAVE', np.vstack([wavelengths, weights]),
                                     header=fits.Header({'BUNIT': 'micron, photon weight'}))
        calibration.add_extension_hdu('SIMOFFS', offsets.T,
                                     header=fits.Header({'BUNIT': 'model reference lambda/D'}))
        if mask is not None:
            calibration.add_extension_hdu('SIMFPM', mask, header=fits.Header([
                ('BUNIT', 'transmission'),
                ('FPMDX', .05, 'Native FPM pixel size in reference lambda/D')]))
        filename = calibration_filename(mode, args.valid_date, args.dated)
        calibration.pri_hdr['FILENAME'] = filename
        temporary_name = f'.{filename}.{os.getpid()}.tmp'
        calibration.save(str(args.output_dir), filename=temporary_name)
        os.replace(args.output_dir/temporary_name, args.output_dir/filename)
        calibration.filename = filename
        print(f'Saved {filename}; UNOCGFLX={calibration.unocculted_gaussian_flux:.8f}', flush=True)


if __name__ == '__main__':
    main()
