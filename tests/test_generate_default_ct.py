"""Regeneration inputs, provenance, and reference dates for throughput PSFs."""

import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time

import corgidrp
from corgidrp import caldb, data, fluxcal, mocks
from corgidrp.corethroughput import normalize_ct_calibration


@pytest.fixture
def generator():
    """Load the standalone data-generation script without optional simulators."""
    path = Path(__file__).resolve().parents[1]/'corgidrp/data/generate_default_ct.py'
    spec = importlib.util.spec_from_file_location('ct_regenerator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dm_files(tmp_path):
    """Create a pair of actuator-voltage input files.

    Args:
        tmp_path (pathlib.Path): Temporary test directory.

    Returns:
        list: Paths of two finite voltage FITS images.
    """
    paths = [tmp_path/'dm1.fits', tmp_path/'dm2.fits']
    for number, path in enumerate(paths, 1):
        fits.writeto(path, np.full((48, 48), float(number)), header=fits.Header({'BUNIT': 'V'}))
    return paths


@pytest.mark.parametrize('unit', [None, 'V', 'volt', 'volts'])
def test_voltage_inputs_and_provenance(generator, tmp_path, unit):
    """Retain the actual voltage data, source filename, and file-content hash."""
    path = tmp_path/'custom_dm.fits'
    voltage = np.arange(48*48, dtype=float).reshape(48, 48)
    header = fits.Header() if unit is None else fits.Header({'BUNIT': unit})
    fits.writeto(path, voltage, header=header)
    loaded = generator.load_dm_solution(path)
    assert loaded['path'] == path.resolve()
    assert loaded['data'] == pytest.approx(voltage)
    assert loaded['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('shape,value,unit', [
    ((47, 48), 0., 'V'),
    ((48, 48), np.nan, 'V'),
    ((48, 48), np.inf, 'V'),
    ((48, 48), 0., 'm'),
])
def test_reject_invalid_dm_inputs(generator, tmp_path, shape, value, unit):
    """Fail before propagation on invalid actuator grids or surface-height units."""
    path = tmp_path/'invalid.fits'
    fits.writeto(path, np.full(shape, value), header=fits.Header({'BUNIT': unit}))
    with pytest.raises(ValueError):
        generator.load_dm_solution(path)


def test_default_cli_regenerates_all_five_products(generator):
    """The no-override command keeps reproducible canonical defaults."""
    args = generator.parse_arguments([])
    assert args.modes == list(generator.MODES)
    assert args.output_dir == Path(generator.__file__).parent/'default_calibs'
    assert args.dm_solutions == {}
    assert not args.dated
    assert args.valid_date.mjd == pytest.approx(Time('2026-12-05', scale='utc').mjd)


@pytest.mark.parametrize('mode', ['b1_nfov', 'b1_wfov', 'b4_wfov'])
def test_imaging_edge_sampling_and_uniform_override(generator, mode):
    """Resolve both transitions while retaining the original grid and CLI override."""
    offsets = generator.sample_offsets(mode)
    radii, counts = np.unique(np.round(np.hypot(*offsets.T), 5), return_counts=True)
    assert np.all(counts == 8)
    if mode == 'b1_nfov':
        limits = (3, 9)
        assert radii[:7] == pytest.approx(np.linspace(2.5, 4, 7))
        assert radii[-5:] == pytest.approx(np.linspace(8.5, 9.5, 5))
    else:
        limits = (6, 20)
        assert radii[:6] == pytest.approx(np.linspace(5.75, 7, 6))
        assert radii[-6:] == pytest.approx(np.linspace(19, 20.25, 6))
    assert set(np.linspace(*limits, 5)).issubset(radii)
    args = generator.parse_arguments(['--radial-samples', '7'])
    uniform = generator.sample_offsets(mode, radial_samples=args.radial_samples)
    assert np.hypot(*uniform.T) == pytest.approx(np.repeat(np.linspace(*limits, 7), 8))


def test_bowtie_sampling(generator):
    """Exclude source offsets outside the simulated bowtie."""
    y, x = np.indices((401, 401))
    mask = (np.abs(y-200) < .6*np.abs(x-200)).astype(float)
    offsets = generator.sample_offsets('b3_spec', mask, radial_samples=3)
    assert offsets.shape == (18, 2)
    for source_x, source_y in offsets:
        assert mask[round(200+source_x/.05), round(200+source_y/.05)] > .5


@pytest.mark.parametrize('mode', ['b1_nfov', 'b1_wfov', 'b4_wfov', 'b3_spec', 'b3_specrot'])
def test_packaged_normalized_psfs(generator, mode):
    """Check the shipped PSFs and reference photometry without running the simulator."""
    path = Path(generator.__file__).parent/'default_calibs'/f'corethroughput_unocc_{mode}.fits'
    calibration = data.CoreThroughputCalibration(str(path))
    header = calibration.ext_hdr
    reference = calibration.hdu_list['UNOCPSF']
    offsets = calibration.hdu_list['SIMOFFS'].data
    assert header['CTMODE'] == mode.upper()
    assert header['SIMLAM0'] == {'b1': .575, 'b3': .730, 'b4': .825}[mode[:2]]
    assert header['SIMNRAD'] == len(np.unique(np.round(np.hypot(*offsets), 4)))
    assert calibration.is_unocculted_normalized
    assert calibration.unocculted_gaussian_flux > 0
    assert reference.data.sum() == pytest.approx(1.)
    assert np.all(np.isfinite(calibration.data)) and np.all(calibration.data >= 0)
    np.testing.assert_allclose(calibration.ct_excam[2], calibration.data.sum(axis=(1, 2)), rtol=1e-6)

    if 'spec' in mode:
        assert header['DPAMNAME'] == 'IMAGING'
        assert header['FSAMNAME'] == 'OPEN'
        mask = calibration.hdu_list['SIMFPM']
        rows, cols = np.rint(offsets/mask.header['FPMDX']).astype(int)
        height, width = mask.data.shape
        assert np.all(mask.data[height//2 + rows, width//2 + cols] > .5)
    else:
        assert reference.data.shape == (321, 321)
        settings = calibration.aperture_parameters(header)
        assert settings == fluxcal.get_aper_phot_kwargs(header['CFAMNAME'])
        star = data.Image(reference.data, pri_hdr=calibration.pri_hdr.copy(), ext_hdr=reference.header.copy())
        assert header['UNOCAPFL'] == pytest.approx(fluxcal.measure_unocculted_flux(star, settings))
        np.testing.assert_allclose(offsets.T, generator.sample_offsets(mode))
        # Avoid sampling past the field stop where core positions fold back inward.
        radii = np.hypot(*(calibration.ct_excam[:2] - 512.)).reshape(-1, 8)
        assert np.all(np.diff(np.median(radii, axis=1)) > 0)


def test_cli_accepts_per_mode_solutions_and_reference_epoch(generator, dm_files):
    """A single run can apply separate input pairs to several optical modes."""
    first, second = map(str, dm_files)
    args = generator.parse_arguments([
        '--modes', 'b1_nfov', 'b3_specrot', '--valid-date', '2027-04-05T06:07:08',
        '--dm-solutions', 'b1_nfov', first, second,
        '--dm-solutions', 'b3_specrot', second, first,
    ])
    assert args.dated
    assert args.valid_date.isot == '2027-04-05T06:07:08.000'
    assert set(args.dm_solutions) == {'b1_nfov', 'b3_specrot'}
    assert args.dm_solutions['b1_nfov'][0]['path'] == dm_files[0].resolve()
    assert args.dm_solutions['b3_specrot'][0]['path'] == dm_files[1].resolve()


@pytest.mark.parametrize('problem', ['missing_date', 'unknown_mode', 'unselected_mode', 'duplicate_mode'])
def test_cli_rejects_ambiguous_dm_overrides(generator, dm_files, problem):
    """Catch omitted dates, misspelled modes, and unused or duplicate input pairs."""
    first, second = map(str, dm_files)
    args = ['--valid-date', '2027-04-05', '--modes', 'b1_nfov',
            '--dm-solutions', 'b1_nfov', first, second]
    if problem == 'missing_date':
        args = args[2:]
    elif problem == 'unknown_mode':
        args[-3] = 'b4_nfov'
    elif problem == 'unselected_mode':
        args[-3] = 'b3_spec'
    else:
        args += ['--dm-solutions', 'b1_nfov', first, second]
    with pytest.raises(SystemExit) as error:
        generator.parse_arguments(args)
    assert error.value.code == 2


@pytest.mark.parametrize('value', ['not-a-date', '2027-02-30'])
def test_cli_rejects_invalid_reference_dates(generator, value):
    """Malformed and impossible dates fail before any optical computation."""
    with pytest.raises(SystemExit) as error:
        generator.parse_arguments(['--valid-date', value])
    assert error.value.code == 2


def test_dated_filenames_preserve_distinct_calibration_sets(generator):
    """Custom date sets coexist and leave canonical filenames available."""
    first_date = Time('2027-04-05T06:07:08', scale='utc')
    second_date = Time('2027-04-06T06:07:08', scale='utc')
    default_name = generator.calibration_filename('b1_nfov', first_date)
    first_name = generator.calibration_filename('b1_nfov', first_date, dated=True)
    second_name = generator.calibration_filename('b1_nfov', second_date, dated=True)
    assert default_name == 'corethroughput_unocc_b1_nfov.fits'
    assert first_name == 'corethroughput_unocc_b1_nfov_2027-04-05T06.07.08.000.fits'
    assert len({default_name, first_name, second_name}) == 3


def test_reference_epoch_preserves_creation_metadata(generator):
    """Synthetic validity timestamps do not replace the actual creation time."""
    created = '2026-12-06T12:00:00.000'
    header = fits.Header({'DRPCTIME': created, 'FILETIME': created})
    date = Time('2027-04-05T06:07:08', scale='utc')
    generator.set_calibration_date(header, date)
    for keyword in ['SCTSRT', 'DATETIME', 'FTIMEUTC']:
        assert header[keyword] == date.isot
    assert header['MJDSRT'] == pytest.approx(date.mjd)
    assert (Time(header['SCTEND'])-date).sec == pytest.approx(60.)
    assert (header['MJDEND']-header['MJDSRT'])*86400 == pytest.approx(60., abs=1e-5)
    assert header['DRPCTIME'] == created
    assert header['FILETIME'] == created


def test_dated_calibrations_round_trip_and_select_nearest_epoch(generator, tmp_path):
    """FITS serialization retains the epoch used by caldb's date selection."""
    calibration = mocks.create_ct_cal(60., nx=3, ny=3, psfsize=15)
    reference = mocks.gaussian_array(array_shape=(15, 15), sigma=1.2, amp=1.)
    calibration.data[:] = .3*reference
    reference_image = data.Image(reference, pri_hdr=calibration.pri_hdr.copy(),
                                 ext_hdr=calibration.ext_hdr.copy())
    normalized = normalize_ct_calibration(calibration, reference_image,
                                           phot_kwargs={'encircled_radius': 6., 'background_sub': False})
    database = caldb.CalDB(str(tmp_path/'caldb.csv'))
    dates = [Time('2027-04-01', scale='utc'), Time('2027-04-11', scale='utc')]
    paths = []
    for date in dates:
        product = normalized.copy()
        generator.set_calibration_date(product.ext_hdr, date)
        generator.set_calibration_date(product.hdu_list['UNOCPSF'].header, date)
        filename = generator.calibration_filename('b1_nfov', date, dated=True)
        product.save(str(tmp_path), filename=filename)
        loaded = data.CoreThroughputCalibration(str(tmp_path/filename))
        assert loaded.ext_hdr['MJDSRT'] == pytest.approx(date.mjd)
        assert loaded.ext_hdr['FTIMEUTC'] == date.isot
        assert loaded.hdu_list['UNOCPSF'].header['SCTSRT'] == date.isot
        database.create_entry(loaded)
        paths.append(tmp_path/filename)
    science = data.Image(np.zeros((5, 5)), pri_hdr=normalized.pri_hdr.copy(),
                         ext_hdr=normalized.ext_hdr.copy())
    for date, expected in zip(['2027-04-02', '2027-04-10'], paths):
        generator.set_calibration_date(science.ext_hdr, Time(date, scale='utc'))
        chosen = database.get_calib(science, data.CoreThroughputCalibration)
        assert chosen.filename == expected.name


def test_cache_identity_uses_dm_values_not_input_labels(generator, tmp_path):
    """Reused numeric solutions share optics; changed voltages must recompute."""
    voltage = np.ones((48, 48))
    first_path, second_path = tmp_path/'first.fits', tmp_path/'renamed.fits'
    fits.writeto(first_path, voltage)
    fits.writeto(second_path, voltage, header=fits.Header({'LABEL': 'same solution'}))
    first = generator.load_dm_solution(first_path)
    second = generator.load_dm_solution(second_path)
    assert first['sha256'] != second['sha256']
    parameters = {'dm1_v': first['data'], 'dm2_v': first['data'], 'use_fpm': 1}
    model = SimpleNamespace(__version__='3.0', dm_version=8.0)
    wavelengths, weights = np.array([.56, .58]), np.array([.5, .5])
    offsets = np.array([[3., 0.], [6., 0.]])
    original_key = generator.cache_key('b1_nfov', model, parameters, wavelengths, weights, offsets, 257, 3)
    renamed = dict(parameters, dm1_v=second['data'])
    renamed_key = generator.cache_key('b1_nfov', model, renamed, wavelengths, weights, offsets, 257, 3)
    assert renamed_key == original_key
    changed = dict(parameters, dm1_v=first['data'].copy())
    changed['dm1_v'][0, 0] += 1.
    changed_key = generator.cache_key('b1_nfov', model, changed, wavelengths, weights, offsets, 257, 3)
    assert changed_key != original_key


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_dm_provenance_preserves_voltage_precision_across_saves(tmp_path, monkeypatch, dtype):
    """Saving and copying a calibration must retain the original DM voltages."""
    monkeypatch.setattr(corgidrp, 'image_dtype', np.float32)
    monkeypatch.setattr(corgidrp, 'dq_dtype', np.uint16)
    calibration = mocks.create_ct_cal(60., nx=3, ny=3, psfsize=15)
    voltages = (np.pi + np.arange(48*48).reshape(48, 48)*1e-9).astype(dtype)
    for number in (1, 2):
        calibration.add_extension_hdu(f'SIMDM{number}', number*voltages,
                                      fits.Header({'BUNIT': 'V'}))
    calibration.add_extension_hdu('OTHER', np.array([np.pi], dtype=np.float64))
    calibration.add_extension_hdu('SPEC_DQ', np.array([1], dtype=np.int64))
    calibration.save(str(tmp_path), filename='original.fits')
    loaded = data.CoreThroughputCalibration(str(tmp_path/'original.fits'))
    loaded.save(str(tmp_path), filename='copied.fits')
    for filename in ['original.fits', 'copied.fits']:
        with fits.open(tmp_path/filename, memmap=False) as hdus:
            for number in (1, 2):
                assert np.array_equal(hdus[f'SIMDM{number}'].data, number*voltages)
                assert hdus[f'SIMDM{number}'].data.dtype.itemsize == np.dtype(dtype).itemsize
            assert hdus['PSFCUBE'].data.dtype.itemsize == 4
            assert hdus['ERR'].data.dtype.itemsize == 4
            assert hdus['OTHER'].data.dtype.itemsize == 4
            assert hdus['SPEC_DQ'].data.dtype == np.dtype(np.uint16)
