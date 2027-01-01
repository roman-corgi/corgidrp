import os
import pickle
import warnings
import numpy as np
import pytest
import corgidrp
import corgidrp.mocks as mocks
import corgidrp.astrom as astrom
import corgidrp.data as data
import astropy.io.ascii as ascii
import astropy.wcs
from termcolor import cprint
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack
import astropy.units as u
from astropy.time import Time

def print_fail():
    cprint(' FAIL ', "black", "on_red")


def print_pass():
    cprint(' PASS ', "black", "on_green")


def test_astrom():
    """ 
    Generate a simulated image and test the astrometric calibration computation.
    
    """
    # create a simulated image with source guesses and true positions
    # check that the simulated image folder exists and create if not
    datadir = os.path.join(os.path.dirname(__file__), "test_data", "simastrom")
    if not os.path.exists(datadir):
        os.mkdir(datadir)

    field_path = astrom.default_field_path
    
    # create a dataset with dithers
    dataset = mocks.create_astrom_data(field_path=field_path, rotation=20, dither_pointings=4, vignette_radius=None)

    # check the dataset format
    assert len(dataset) == 5  # one pointing + 4 dithers
    assert isinstance(dataset[0], data.Image)

    # perform the astrometric calibration
    astrom_cal = astrom.boresight_calibration(input_dataset=dataset, field_path=field_path, find_threshold=25)

    # the data was generated to have the following image properties
    expected_platescale = 21.8
    atol_platescale = 0.5

    # check orientation is correct within 0.05 [deg]
    # and plate scale is correct within 0.5 [mas] (arbitrary)
    expected_northangle = 20
    atol_northangle = 0.05
    test_result_platescale = (astrom_cal.northangle == pytest.approx(expected_northangle, abs=atol_northangle))
    print(f'\nPlate scale estimate from boresight_calibration() is accurate: {expected_platescale} +/- {atol_platescale}: ', end='')
    print_pass() if test_result_platescale else print_fail()
    assert test_result_platescale

    test_result_northangle = (astrom_cal.northangle == pytest.approx(expected_northangle, abs=atol_northangle))
    assert test_result_northangle

    # check that the center is correct within 3 [mas]
    # the simulated image should have zero offset
    target = dataset[0].pri_hdr['RA'], dataset[0].pri_hdr['DEC']
    true_boresight_skycoord = SkyCoord(ra=target[0], dec=target[1], unit='deg')
    ra, dec = astrom_cal.boresight
    actual_boresight_skycoord = SkyCoord(ra=ra, dec=dec, unit='deg')

    ra_error, dec_error = actual_boresight_skycoord.spherical_offsets_to(true_boresight_skycoord)
    assert ra_error.deg == pytest.approx(0, abs=8.333e-7)     # reported as ra offset
    assert dec_error.deg == pytest.approx(0, abs=8.333e-7)

    # check they can be pickled (for CTC operations)
    pickled = pickle.dumps(astrom_cal)
    pickled_astrom = pickle.loads(pickled)
    assert np.all((astrom_cal.data == pickled_astrom.data))

    # save and check it can be pickled after save
    astrom_cal.save(filedir=datadir, filename="astrom_cal_output.fits")
    astrom_cal_2 = data.AstrometricCalibration(os.path.join(datadir, "astrom_cal_output.fits"))

    # check they can be pickled (for CTC operations)
    pickled = pickle.dumps(astrom_cal_2)
    pickled_astrom = pickle.loads(pickled)
    assert np.all((astrom_cal.data == pickled_astrom.data)) # check it is the same as the original

def test_astrom_vignette(vignette_radius=3_460):
    """ 
    Generate a simulated image and test the astrometric calibration computation.
    
    """
    # create a simulated image with source guesses and true positions
    # check that the simulated image folder exists and create if not
    datadir = os.path.join(os.path.dirname(__file__), "test_data", "simastrom")
    if not os.path.exists(datadir):
        os.mkdir(datadir)

    field_path = astrom.default_field_path
    
    # create a dataset with dithers
    dataset = mocks.create_astrom_data(field_path=field_path, rotation=20, dither_pointings=4, vignette_radius=vignette_radius)

    # check the dataset format
    assert len(dataset) == 5  # one pointing + 4 dithers
    assert isinstance(dataset[0], data.Image)

    # perform the astrometric calibration
    astrom_cal = astrom.boresight_calibration(input_dataset=dataset, field_path=field_path, find_threshold=25)

    # the data was generated to have the following image properties
    expected_platescale = 21.8
    atol_platescale = 0.5

    # check orientation is correct within 0.05 [deg]
    # and plate scale is correct within 0.5 [mas] (arbitrary)
    expected_northangle = 20
    atol_northangle = 0.05
    test_result_platescale = (astrom_cal.northangle == pytest.approx(expected_northangle, abs=atol_northangle))
    print(f'\nPlate scale estimate from boresight_calibration() is accurate: {expected_platescale} +/- {atol_platescale}: ', end='')
    print_pass() if test_result_platescale else print_fail()
    assert test_result_platescale

    test_result_northangle = (astrom_cal.northangle == pytest.approx(expected_northangle, abs=atol_northangle))
    assert test_result_northangle

    # check that the center is correct within 3 [mas]
    # the simulated image should have zero offset
    target = dataset[0].pri_hdr['RA'], dataset[0].pri_hdr['DEC']
    true_boresight_skycoord = SkyCoord(ra=target[0], dec=target[1], unit='deg')
    ra, dec = astrom_cal.boresight
    actual_boresight_skycoord = SkyCoord(ra=ra, dec=dec, unit='deg')

    ra_error, dec_error = actual_boresight_skycoord.spherical_offsets_to(true_boresight_skycoord)
    assert ra_error.deg == pytest.approx(0, abs=8.333e-7)     # reported as ra offset
    assert dec_error.deg == pytest.approx(0, abs=8.333e-7)

    # check they can be pickled (for CTC operations)
    pickled = pickle.dumps(astrom_cal)
    pickled_astrom = pickle.loads(pickled)
    assert np.all((astrom_cal.data == pickled_astrom.data))

    # save and check it can be pickled after save
    astrom_cal.save(filedir=datadir, filename="astrom_cal_output.fits")
    astrom_cal_2 = data.AstrometricCalibration(os.path.join(datadir, "astrom_cal_output.fits"))

    # check they can be pickled (for CTC operations)
    pickled = pickle.dumps(astrom_cal_2)
    pickled_astrom = pickle.loads(pickled)
    assert np.all((astrom_cal.data == pickled_astrom.data)) # check it is the same as the original


def test_distortion():
    """ 
    Generate a simulated image and test the distortion map creation as part of the boresight calibration.
    
    """
    # create a simulated image with source guesses and true positions
    # check that the simulated image folder exists and create if not
    datadir = os.path.join(os.path.dirname(__file__), "test_data", "simastrom")
    if not os.path.exists(datadir):
        os.mkdir(datadir)

    field_path = astrom.default_field_path
    distortion_coeffs_path = os.path.join(os.path.dirname(__file__), "test_data", "distortion_expected_coeffs.csv")
    expected_coeffs = np.genfromtxt(distortion_coeffs_path)

    # create dithered dataset 
    # mocks.create_astrom_data(field_path=field_path, filedir=datadir, rotation=20, distortion_coeffs_path=distortion_coeffs_path, dither_pointings=4)
    dataset = mocks.create_astrom_data(field_path=field_path, rotation=20, distortion_coeffs_path=distortion_coeffs_path, vignette_radius=3_460, dither_pointings=4)

    # perform the astrometric calibration
    astrom_cal = astrom.boresight_calibration(input_dataset=dataset, field_path=field_path, find_threshold=25, find_distortion=True, fitorder=3, position_error=0.5)

    ## check that the distortion map does not create offsets greater than 4[mas]
        # compute the distortion maps created from the best fit coeffs
    coeffs = astrom_cal.distortion_coeffs[:-1]

        # note the image shape and center around the image center
    image_shape = np.shape(dataset[0].data)
    yorig, xorig = np.indices(image_shape)
    y0, x0 = image_shape[0]//2, image_shape[1]//2
    yorig -= y0
    xorig -= x0

        # get the number of fitting params from the order
    fitorder = int(astrom_cal.distortion_coeffs[-1])
    fitparams = (fitorder + 1)**2
    true_fitorder = int(expected_coeffs[-1])
    true_fitparams = (true_fitorder + 1)**2

        # reshape the coeff arrays for the best fit and true coeff params
    best_params_x = coeffs[:fitparams]
    best_params_x = best_params_x.reshape(fitorder+1, fitorder+1)
    total_orders = np.arange(fitorder+1)[:,None] + np.arange(fitorder+1)[None, :]
    best_params_x = best_params_x / 500**(total_orders)

    true_params_x = expected_coeffs[:-1][:true_fitparams]
    true_params_x = true_params_x.reshape(true_fitorder+1, true_fitorder+1)
    true_total_orders = np.arange(true_fitorder+1)[:,None] + np.arange(true_fitorder+1)[None, :]
    true_params_x = true_params_x / 500**(true_total_orders)

        # evaluate the polynomial at all pixel positions
    x_corr = np.polynomial.legendre.legval2d(xorig.ravel(), yorig.ravel(), best_params_x)
    x_corr = x_corr.reshape(xorig.shape)
    x_diff = x_corr - xorig

    true_x_corr = np.polynomial.legendre.legval2d(xorig.ravel(), yorig.ravel(), true_params_x)
    true_x_corr = true_x_corr.reshape(xorig.shape)
    true_x_diff = true_x_corr - xorig

        # reshape and evaluate the same for y
    best_params_y = coeffs[fitparams:]
    best_params_y = best_params_y.reshape(fitorder+1, fitorder+1)
    best_params_y = best_params_y / 500**(total_orders)

    true_params_y = expected_coeffs[:-1][true_fitparams:]
    true_params_y = true_params_y.reshape(true_fitorder+1, true_fitorder+1)
    true_params_y = true_params_y / 500**(true_total_orders)
    
        # evaluate the polynomial at all pixel positions
    y_corr = np.polynomial.legendre.legval2d(xorig.ravel(), yorig.ravel(), best_params_y)
    y_corr = y_corr.reshape(yorig.shape)
    y_diff = y_corr - yorig

    true_y_corr = np.polynomial.legendre.legval2d(xorig.ravel(), yorig.ravel(), true_params_y)
    true_y_corr = true_y_corr.reshape(yorig.shape)
    true_y_diff = true_y_corr - yorig

    # check that the distortion error in the central 1" x 1" region (center ~45 x 45 pixels) 
    # has distortion error < 4 [mas] (~0.1835 [pixel])
    atol_dist_mas = 4
    mas_per_pix = 21.8
    mas_across = 1000
    atol_dist_pix = atol_dist_mas/mas_per_pix
    lower_lim, upper_lim = int((1024//2) - ((mas_across/mas_per_pix)//2)), int((1024//2) + ((mas_across/mas_per_pix)//2))

    central_1arcsec_x = x_diff[lower_lim: upper_lim+1,lower_lim: upper_lim+1]
    central_1arcsec_y = y_diff[lower_lim: upper_lim+1,lower_lim: upper_lim+1]
    
    true_1arcsec_x = true_x_diff[lower_lim: upper_lim+1,lower_lim: upper_lim+1]
    true_1arcsec_y = true_y_diff[lower_lim: upper_lim+1,lower_lim: upper_lim+1]

    test_result_distortion_x = np.all(np.abs(central_1arcsec_x - true_1arcsec_x) < atol_dist_pix)
    print(f'\nDistortion map in x is accurate within {atol_dist_mas} mas in central {mas_across} mas x {mas_across} mas: ', end='')
    print_pass() if test_result_distortion_x else print_fail()
    assert test_result_distortion_x

    test_result_distortion_y = np.all(np.abs(central_1arcsec_y - true_1arcsec_y) < atol_dist_pix)
    print(f'\nDistortion map in y is accurate within {atol_dist_mas} mas in central {mas_across} mas x {mas_across} mas: ', end='')
    print_pass() if test_result_distortion_y else print_fail()
    assert test_result_distortion_y

    # check they can be pickled (for CTC operations)
    pickled = pickle.dumps(astrom_cal)
    pickled_astrom = pickle.loads(pickled)
    assert np.all((astrom_cal.data == pickled_astrom.data))

    # save and check it can be pickled after save
    astrom_cal.save(filedir=datadir, filename="astrom_cal_output.fits")
    astrom_cal_2 = data.AstrometricCalibration(os.path.join(datadir, "astrom_cal_output.fits"))

    # check they can be pickled (for CTC operations)
    pickled = pickle.dumps(astrom_cal_2)
    pickled_astrom = pickle.loads(pickled)
    assert np.all((astrom_cal.data == pickled_astrom.data)) # check it is the same as the original


def test_seppa2dxdy():
    """Test that conversion from separation/position angle to delta x/y 
    produces the expected result for varying input separations and angles."""

    seps = np.array([10.0,15.0,20,10,10,10,10])
    pas = np.array([0.,90.,-90,45,-45,135,-135])

    expect_dx = np.array([0.,-15.0,20.,-10./np.sqrt(2.),10./np.sqrt(2.),-10./np.sqrt(2.),10./np.sqrt(2.)])
    expect_dy = np.array([10.,0,0,10./np.sqrt(2.),10./np.sqrt(2.),-10./np.sqrt(2.),-10./np.sqrt(2.)])

    expect_dxdy = np.array([expect_dx,expect_dy])

    dxdy = astrom.seppa2dxdy(seps,pas)

    assert dxdy == pytest.approx(expect_dxdy)


def test_seppa2xy():
    """Test that conversion from separation/position angle to detector x/y coordinates
    produces the expected result for varying input separations and angles."""

    seps = np.array([10.0,15.0,20.,10,10,10,10])
    pas = np.array([0.,90.,-90.,45,-45,135,-135])
    cenx = 25.
    ceny = 35.

    expect_x = np.array([25.,10.0,45.,cenx-10./np.sqrt(2.),cenx+10./np.sqrt(2.),cenx-10./np.sqrt(2.),cenx+10./np.sqrt(2.)])
    expect_y = np.array([45.,35.,35.,ceny+10./np.sqrt(2.),ceny+10./np.sqrt(2.),ceny-10./np.sqrt(2.),ceny-10./np.sqrt(2.)])

    expect_xy = np.array([expect_x,expect_y])

    dxdy = astrom.seppa2xy(seps,pas,cenx,ceny)

    assert dxdy == pytest.approx(expect_xy)

def test_create_circular_mask():
    """Test that astrom.create_circular_mask() calculates the center 
    of an image correctly and produces a mask."""

    img = np.zeros((10,10))
    r = 2

    mask1 = astrom.create_circular_mask(img.shape, center=None, r=r)
    mask2 = astrom.create_circular_mask(img.shape, center=(4.5,4.5), r=r)

    # Make sure automatic centering works
    assert mask1 == pytest.approx(mask2)

    # Make sure some pixels have been masked
    assert mask1.size - np.count_nonzero(mask1) > 0


def test_get_polar_dist():
    """Test that astrom.get_polar_dist() calculates distances correctly 
    in varying directions."""
    
    # Test vertical line
    seppa1 = (10,0)
    seppa2 = (10,180)
    dist = 20.

    assert astrom.get_polar_dist(seppa1,seppa2) == dist

    # Test horizontal line
    seppa1 = (10,90)
    seppa2 = (10,270)
    dist = 20.

    assert astrom.get_polar_dist(seppa1,seppa2) == dist

    # Test 45 degree line
    seppa1 = (10,0)
    seppa2 = (10,90)
    dist = 10. * np.sqrt(2.)

    assert astrom.get_polar_dist(seppa1,seppa2) == dist

    pass

def test_transform_coeff_to_distortion_map():
    """Test that astrom.transform_coeff_to_map() produces the correct distortion map from given
    legendre coefficients."""

    im_shape = np.array([1024, 1024])
    fit_order = 3

    # Test coeffs corresponding to no distortion
    zero_coeffs = np.array([  0,   0,   0,   0, 500,   0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0, 500,   0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0,   0,   0])

    z_xdiff, z_ydiff = astrom.transform_coeff_to_map(zero_coeffs, fit_order, im_shape)

    # Check that the computed distortion map is zero everywhere
    assert np.all(z_xdiff == 0)
    assert np.all(z_ydiff == 0)

def test_read_field_catalog_default_has_required_columns():
    """The packaged catalogue loads through the reader with RA, DEC and VMAG."""
    field = astrom.read_field_catalog(astrom.default_field_path)
    for name in ("RA", "DEC", "VMAG"):
        assert name in field.colnames


def test_read_field_catalog_accepts_user_csv(tmp_path):
    """User-supplied CSV catalogues with VMAG, RA, DEC work as before."""
    path = tmp_path / "legacy.csv"
    path.write_text("VMAG,RA,DEC\n22.188,80.4897385279,-69.559173174\n19.5,80.49,-69.55\n")
    field = astrom.read_field_catalog(str(path))
    assert list(field["VMAG"]) == [22.188, 19.5]


def test_read_field_catalog_rejects_missing_columns(tmp_path):
    """A catalogue without RA, DEC or VMAG fails with a clear message."""
    path = tmp_path / "bad.csv"
    path.write_text("RA,DEC\n80.49,-69.55\n")
    with pytest.raises(ValueError, match="VMAG"):
        astrom.read_field_catalog(str(path))


def test_read_field_catalog_explains_lfs_pointer(tmp_path):
    """An un-pulled Git LFS pointer gives an actionable error, not a parse error."""
    path = tmp_path / "pointer.ecsv"
    path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 8200000\n")
    with pytest.raises(OSError, match="git lfs pull"):
        astrom.read_field_catalog(str(path))

@pytest.mark.parametrize("num_pointings", [1, 2, 3])
@pytest.mark.parametrize("position_angles", [(0., 0., 0.), (0., 90., 0.)])
@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|PA_APER) not identical across frames:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:boresight_calibration. group:UserWarning")  # the stub ignores the roll
def test_boresight_combining_preserves_pointing_order(monkeypatch, num_pointings,
                                                    position_angles):
    """Keep the first input pointing as the boresight after header grouping.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture for isolating source measurements.
        num_pointings (int): Number of distinct pointings to combine.
        position_angles (tuple): Position angle for each pointing.
    """
    frames = []
    targets = ["Z reference", "A dither", "M dither"]
    base_primary_header, base_extension_header, _, _, _ = mocks.create_default_L2b_headers()
    for repeat in range(2):
        for pointing in range(num_pointings):
            primary_header = base_primary_header.copy()
            extension_header = base_extension_header.copy()
            primary_header["TARGET"] = targets[pointing]
            primary_header["RA"] = 80. + pointing * 0.01
            primary_header["DEC"] = -69.
            primary_header["RA_APER"] = primary_header["RA"]
            primary_header["DEC_APER"] = primary_header["DEC"]
            primary_header["PA_APER"] = position_angles[pointing]
            frame = data.Image(np.full((4, 4), pointing + 10 * repeat, dtype=float),
                               pri_hdr=primary_header, ext_hdr=extension_header)
            frame.filename = f"pointing_{pointing}_repeat_{repeat}.fits"
            frames.append(frame)
    dataset = data.Dataset(frames)

    measured_images = []

    def find_sources(image, **keywords):
        """Record the combined image used for each measurement.

        Args:
            image (numpy.ndarray): Combined image.
            keywords (dict): Source-finding parameters.

        Returns:
            None: Placeholder for the isolated source matching.
        """
        measured_images.append(image.copy())
        return None

    monkeypatch.setattr(astrom, "find_source_locations", find_sources)
    monkeypatch.setattr(astrom, "match_sources", lambda *args, **kwargs: Table())
    monkeypatch.setattr(astrom, "compute_platescale_and_northangle",
                        lambda *args, **kwargs: (21.8, -45.))
    monkeypatch.setattr(astrom, "compute_boresight", lambda *args, **kwargs: (0., 0.))

    calibration = astrom.boresight_calibration(dataset, frames_to_combine=True)

    np.testing.assert_allclose(calibration.boresight, [80., -69.])
    for pointing, image in enumerate(measured_images):
        np.testing.assert_array_equal(image, np.full((4, 4), pointing + 5.))
        assert calibration.ext_hdr[f"F{pointing}POS"] == pytest.approx(80. + pointing * 0.01)
    assert len(measured_images) == num_pointings


def _noisy_pointings(pointing_offsets, repeats=3, aper_noise=0.3, fsm_noise=0.02, seed=1, dec0=-69.5, target="LMC"):
    """Frames at several pointings whose RA_APER/DEC_APER and FSMX/FSMY scatter like telemetry.

    Args:
        pointing_offsets (list of tuple): per pointing (east, north) offset [arcsec on the sky]
            and (fsmx, fsmy) offset [mas], as ((east, north), (fsmx, fsmy))
        repeats (int): frames per pointing
        aper_noise (float): maximum scatter of RA_APER/DEC_APER [arcsec on the sky]
        fsm_noise (float): maximum scatter of FSMX/FSMY [mas]
        seed (int): random seed
        dec0 (float): DEC_APER of the undithered pointing [deg]
        target (str): TARGET of all frames

    Returns:
        corgidrp.data.Dataset: frames in the order pointing 0, 1, ..., repeated; each frame's
        data value is its pointing index
    """
    rng = np.random.default_rng(seed)
    base_primary_header, base_extension_header, _, _, _ = mocks.create_default_L2b_headers()
    frames = []
    for repeat in range(repeats):
        for pointing, ((east, north), (fsmx, fsmy)) in enumerate(pointing_offsets):
            primary_header = base_primary_header.copy()
            extension_header = base_extension_header.copy()
            primary_header["TARGET"] = target
            east_noise, north_noise = rng.uniform(-aper_noise, aper_noise, 2)
            primary_header["RA_APER"] = 80.5 + (east + east_noise) / 3600 / np.cos(np.radians(dec0))
            primary_header["DEC_APER"] = dec0 + (north + north_noise) / 3600
            extension_header["FSMX"] = 50. + fsmx + rng.uniform(-fsm_noise, fsm_noise)
            extension_header["FSMY"] = 50. + fsmy + rng.uniform(-fsm_noise, fsm_noise)
            frames.append(data.Image(np.full((4, 4), float(pointing)), pri_hdr=primary_header,
                                     ext_hdr=extension_header))
    return data.Dataset(frames)


def _measured_groups(monkeypatch, dataset, **keywords):
    """Run boresight_calibration with frame grouping and return the combined images it measured.

    Args:
        monkeypatch (pytest.MonkeyPatch): fixture to replace the source measurements
        dataset (corgidrp.data.Dataset): input frames
        keywords (dict): extra keywords for boresight_calibration

    Returns:
        list of numpy.ndarray: one combined image per group, in measurement order
        corgidrp.data.AstrometricCalibration: the calibration product
    """
    measured_images = []
    monkeypatch.setattr(astrom, "find_source_locations",
                        lambda image, **kwargs: measured_images.append(image.copy()))
    monkeypatch.setattr(astrom, "match_sources", lambda *args, **kwargs: Table())
    monkeypatch.setattr(astrom, "compute_platescale_and_northangle", lambda *args, **kwargs: (21.8, -45.))
    monkeypatch.setattr(astrom, "compute_boresight", lambda *args, **kwargs: (0., 0.))
    astrom_cal = astrom.boresight_calibration(dataset, frames_to_combine=True, **keywords)
    return measured_images, astrom_cal


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_dither_grouping_tolerates_telemetry_noise(monkeypatch):
    """Frames at the same pointing are combined although RA_APER/DEC_APER and FSMX/FSMY scatter."""
    dataset = _noisy_pointings([((0., 0.), (0., 0.)), ((3., 2.), (0., 0.))])
    groups, _ = _measured_groups(monkeypatch, dataset)
    assert len(groups) == 2
    for pointing, image in enumerate(groups):   # first input pointing first, and no mixing
        np.testing.assert_array_equal(image, np.full((4, 4), float(pointing)))


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_dither_grouping_keeps_small_dithers_apart(monkeypatch):
    """A 1 arcsec telescope dither in Dec and a 22 mas (1 pixel) FSM dither are separate groups."""
    dataset = _noisy_pointings([((0., 0.), (0., 0.)), ((0., 1.), (0., 0.)), ((0., 0.), (22., 0.))],
                               aper_noise=0.2)
    groups, _ = _measured_groups(monkeypatch, dataset)
    assert len(groups) == 3
    for pointing, image in enumerate(groups):
        np.testing.assert_array_equal(image, np.full((4, 4), float(pointing)))


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_dither_grouping_with_zero_tolerance_matches_exactly(monkeypatch):
    """With both tolerances set to zero every noisy frame is its own group, as before."""
    dataset = _noisy_pointings([((0., 0.), (0., 0.))], repeats=4)
    groups, _ = _measured_groups(monkeypatch, dataset, pointing_tolerance=0., fsm_tolerance=0.)
    assert len(groups) == 4


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER|TARGET) not identical across frames:RuntimeWarning")
def test_dither_grouping_uses_declination_of_each_field(monkeypatch):
    """A 1 arcsec RA dither on an equatorial field stays separate when an LMC field comes first in the dataset."""
    lmc_dataset = _noisy_pointings([((0., 0.), (0., 0.))], aper_noise=0.2, target="LMC")
    equatorial_dataset = _noisy_pointings([((0., 0.), (0., 0.)), ((1., 0.), (0., 0.))], aper_noise=0.2,
                                          dec0=0., target="EQUATORIAL")
    for frame in equatorial_dataset:
        frame.data += 1
    dataset = data.Dataset(list(lmc_dataset) + list(equatorial_dataset))
    groups, _ = _measured_groups(monkeypatch, dataset)
    assert len(groups) == 3
    for pointing, image in enumerate(groups):
        np.testing.assert_array_equal(image, np.full((4, 4), float(pointing)))


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_boresight_history_reports_groups(monkeypatch):
    """The history of the calibration product states how many frames were combined into how many groups."""
    dataset = _noisy_pointings([((0., 0.), (0., 0.)), ((3., 2.), (0., 0.))])
    _, astrom_cal = _measured_groups(monkeypatch, dataset)
    history = "".join(astrom_cal.ext_hdr["HISTORY"])
    assert "from 6 frames (grouped by header keywords) combined into 2 groups of 3, 3 frames" in history


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_boresight_from_the_center_dither_of_the_first_pointing(monkeypatch):
    """Of two pointings dithered on the same FSM grid, the boresight is the FSM center group of the first pointing."""
    corner, center = (-500., -500.), (0., 0.)
    dataset = _noisy_pointings([((0., 0.), corner), ((0., 0.), center), ((9., 0.), corner), ((9., 0.), center)])
    groups = [data.Dataset([frame for frame in dataset if frame.data[0, 0] == pointing]) for pointing in range(4)]
    assert astrom.reference_group(groups) == 1
    for frame in dataset:  # compute_boresight is stubbed to zero, so each group reports its own RA/DEC
        frame.pri_hdr["RA"], frame.pri_hdr["DEC"] = 80. + frame.data[0, 0] / 100, -69.5
    _, astrom_cal = _measured_groups(monkeypatch, dataset)
    np.testing.assert_allclose(astrom_cal.boresight, [80.01, -69.5])
    # HISTORY cards wrap long lines and drop the space at the break, so compare without spaces
    assert "boresightfromgroup2of4(FSMX,FSMY=50.0,50.0)" in "".join(astrom_cal.ext_hdr["HISTORY"]).replace(" ", "")


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_boresight_reference_group_can_be_chosen(monkeypatch):
    """reference_group_index overrides the choice, and an index outside the groups is an error."""
    dataset = _noisy_pointings([((0., 0.), (-500., -500.)), ((0., 0.), (0., 0.))])
    _, astrom_cal = _measured_groups(monkeypatch, dataset, reference_group_index=0)
    # HISTORY cards wrap long lines and drop the space at the break, so compare without spaces
    assert "boresightfromgroup1of2" in "".join(astrom_cal.ext_hdr["HISTORY"]).replace(" ", "")
    with pytest.raises(ValueError, match="outside the 2 groups"):
        _measured_groups(monkeypatch, dataset, reference_group_index=2)


def test_reference_group_without_fsm_keywords_is_the_first():
    """Frames without usable FSMX/FSMY give the first group, the behaviour before the FSM offset was used."""
    groups = []
    for value in range(3):
        primary_header, extension_header, _, _, _ = mocks.create_default_L2b_headers()
        del extension_header["FSMX"]
        extension_header["FSMY"] = "N/A"  # a non-numeric value counts as missing
        frame = data.Image(np.full((4, 4), float(value)), pri_hdr=primary_header, ext_hdr=extension_header)
        groups.append(data.Dataset([frame]))
    assert astrom.reference_group(groups) == 0


def _calibrate_stubbed(monkeypatch, dataset, northangle, boresight, **keywords):
    """Run boresight_calibration with frame grouping, with each group's north angle and boresight offset given per group.

    Args:
        monkeypatch (pytest.MonkeyPatch): fixture to replace the source measurements
        dataset (corgidrp.data.Dataset): input frames; each frame's data value is its group index
        northangle (callable): north angle [deg] of a group, from its index and PA_APER
        boresight (callable): on-sky boresight offset (east, north) [deg] of a group, from its index
        keywords (dict): extra keywords for boresight_calibration

    Returns:
        corgidrp.data.AstrometricCalibration: the calibration product
    """
    pa_apers = {int(frame.data[0, 0]): frame.pri_hdr["PA_APER"] for frame in dataset}
    monkeypatch.setattr(astrom, "find_source_locations", lambda image, **kwargs: None)
    monkeypatch.setattr(astrom, "match_sources", lambda *args, **kwargs: Table())
    monkeypatch.setattr(astrom, "compute_platescale_and_northangle",
                        lambda image, **kwargs: (21.8, northangle(int(image[0, 0]), pa_apers[int(image[0, 0])])))
    monkeypatch.setattr(astrom, "compute_boresight", lambda image, **kwargs: boresight(int(image[0, 0])))
    keywords.setdefault("frames_to_combine", True)
    return astrom.boresight_calibration(dataset, **keywords)


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER|PA_APER) not identical across frames:RuntimeWarning")
def test_boresight_combines_north_angle_offsets_across_rolls(monkeypatch):
    """Groups at rolls 30 deg apart share the north angle offset from PA_APER; the product holds the reference roll's
    north angle and PA_APER, not the median of the absolute north angles."""
    dataset = _noisy_pointings([((0., 0.), (0., 0.)), ((0., 0.), (500., 0.)), ((5., 0.), (0., 0.))])
    for frame in dataset:
        frame.pri_hdr["PA_APER"] = {0: 10., 1: 40., 2: 40.}[int(frame.data[0, 0])]
    astrom_cal = _calibrate_stubbed(monkeypatch, dataset, lambda k, pa: pa + 0.25 + 0.01 * k, lambda k: (0., 0.))
    assert astrom_cal.northangle == pytest.approx(10.26)
    assert astrom_cal.pri_hdr["PA_APER"] == 10.


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_boresight_offset_comes_from_the_reference_pointing(monkeypatch):
    """The boresight offset of a group includes its dither, so the stored offset is that of the reference group, not a
    median over dithers and pointings."""
    dataset = _noisy_pointings([((0., 0.), (-500., 0.)), ((0., 0.), (0., 0.)), ((9., 0.), (0., 0.)), ((9., 0.), (500., 0.))])
    astrom_cal = _calibrate_stubbed(monkeypatch, dataset, lambda k, pa: pa + 0.25, lambda k: (1e-4 * (k + 1), -2e-4))
    np.testing.assert_allclose(astrom_cal.avg_offset, [2e-4, -2e-4])


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_boresight_offset_is_the_median_over_frames_at_the_reference_pointing(monkeypatch):
    """Without frame combining, the frames at the reference pointing are averaged and a dithered frame is left out."""
    dataset = _noisy_pointings([((0., 0.), (0., 0.)), ((0., 0.), (500., 0.))], repeats=3)
    order = iter(range(len(dataset)))
    for frame in dataset:  # data value = frame index, so that each frame gets its own boresight offset
        frame.data[:] = next(order)
    offsets = {0: 1e-4, 2: 3e-4, 4: 5e-4, 1: 9e-4, 3: 9e-4, 5: 9e-4}  # even frames at FSM 0, odd ones dithered
    astrom_cal = _calibrate_stubbed(monkeypatch, dataset, lambda k, pa: pa + 0.25, lambda k: (offsets[k], 0.),
                                    frames_to_combine=False)
    np.testing.assert_allclose(astrom_cal.avg_offset, [3e-4, 0.])


def test_same_pointing():
    """same_pointing compares roll, aperture pointing on the sky and FSM position, and skips unusable keywords."""
    primary_header, extension_header, _, _, _ = mocks.create_default_L2b_headers()
    primary_header["PA_APER"], primary_header["RA_APER"], primary_header["DEC_APER"] = 10., 80., -80.
    reference = data.Image(np.zeros((4, 4)), pri_hdr=primary_header, ext_hdr=extension_header)

    def frame(**changes):
        image = reference.copy()
        for key, value in changes.items():
            (image.ext_hdr if key.startswith("FSM") else image.pri_hdr)[key] = value
        return image

    assert astrom.same_pointing(frame(), reference)
    assert astrom.same_pointing(frame(PA_APER=370.05), reference)               # across the 360 deg wrap
    assert not astrom.same_pointing(frame(PA_APER=10.5), reference)
    # 0.5 arcsec on the sky at Dec -80 is 2.9 arcsec of RA
    assert astrom.same_pointing(frame(RA_APER=80. + 2.5 / 3600), reference)
    assert not astrom.same_pointing(frame(RA_APER=80. + 3.5 / 3600), reference)
    assert not astrom.same_pointing(frame(FSMX=extension_header["FSMX"] + 22.), reference)
    assert astrom.same_pointing(frame(FSMX="N/A"), reference)                   # not comparable, so not a difference


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_boresight_warns_about_inconsistent_groups(monkeypatch):
    """A group whose north angle offset from PA_APER departs from the others is named in a warning."""
    dataset = _noisy_pointings([((0., 0.), (0., 0.)), ((0., 0.), (500., 0.)), ((0., 0.), (-500., 0.))])
    with pytest.warns(UserWarning, match="group.s. 3 of 3 differ"):
        _calibrate_stubbed(monkeypatch, dataset, lambda k, pa: pa + 0.25 + (1. if k == 2 else 0.), lambda k: (0., 0.))


@pytest.mark.filterwarnings("ignore:Keyword (PA_APER|RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_boresight_distortion_from_two_rolls():
    """boresight_calibration gives the pairs of frames at two rolls their own orientation, so undistorted mock frames at
    rolls 40 deg apart give a distortion map of zero; with one common north angle the map would rotate both by 20 deg."""
    frames = []
    for rotation in (20., 60.):
        frames += list(mocks.create_astrom_data(astrom.default_field_path, rotation=rotation, add_gauss_noise=False,
                                                vignette_radius=None))
    astrom_cal = astrom.boresight_calibration(data.Dataset(frames), astrom.default_field_path, find_threshold=25,
                                              find_distortion=True, fitorder=1)
    for distortion_map in astrom.transform_coeff_to_map(astrom_cal.distortion_coeffs[:-1], 1, (1024, 1024)):
        assert np.max(np.abs(distortion_map[212:812, 212:812])) < 0.1


def _distortion_fit_inputs(monkeypatch, **keywords):
    """Calibrate undistorted mock frames with a distortion fit and record the star pairs the fit is given.

    Args:
        monkeypatch (pytest.MonkeyPatch): fixture used to wrap compute_distortion
        keywords (dict): extra keywords for boresight_calibration

    Returns:
        tuple: the AstrometricCalibration and the (x, y) positions of both stars of every pair given to the fit, shape (2, 2, npairs)
    """
    fit_inputs = []
    original = astrom.compute_distortion

    def spy(pos1, meas_offset, *args, **kwargs):
        fit_inputs.append(np.array([pos1, pos1 + meas_offset]))
        return original(pos1, meas_offset, *args, **kwargs)

    monkeypatch.setattr(astrom, "compute_distortion", spy)
    frames = mocks.create_astrom_data(astrom.default_field_path, rotation=20., add_gauss_noise=False, vignette_radius=None)
    astrom_cal = astrom.boresight_calibration(data.Dataset(list(frames)), astrom.default_field_path, find_threshold=25,
                                              find_distortion=True, fitorder=1, **keywords)
    return astrom_cal, fit_inputs[0]


def test_distortion_radius_leaves_out_stars_beyond_it(monkeypatch):
    """Stars beyond distortion_radius from distortion_center are not given to the distortion fit but still count for the
    plate scale, north angle and boresight, the history says how many were left out, and DISTRAD records the largest
    distance of the fitted stars from pixel (512, 512)."""
    all_cal, all_pairs = _distortion_fit_inputs(monkeypatch)
    center, radius = (531., 520.), 300.
    cut_cal, cut_pairs = _distortion_fit_inputs(monkeypatch, distortion_radius=radius, distortion_center=center)
    all_distances = np.hypot(all_pairs[:, 0] - center[0], all_pairs[:, 1] - center[1])
    cut_distances = np.hypot(cut_pairs[:, 0] - center[0], cut_pairs[:, 1] - center[1])
    assert np.max(all_distances) > radius
    assert np.max(cut_distances) <= radius
    assert 0 < cut_pairs.shape[-1] < all_pairs.shape[-1]
    for cal, pairs in ((all_cal, all_pairs), (cut_cal, cut_pairs)):
        fitted_radius = np.max(np.hypot(pairs[:, 0] - 512., pairs[:, 1] - 512.))
        assert cal.ext_hdr['DISTRAD'] == pytest.approx(fitted_radius)
    # the cut applies to the distortion fit only (the two runs differ by rounding in the mock frames)
    assert cut_cal.platescale == pytest.approx(all_cal.platescale, rel=1e-9)
    assert cut_cal.northangle == pytest.approx(all_cal.northangle, abs=1e-9)
    np.testing.assert_allclose(cut_cal.boresight, all_cal.boresight, rtol=0, atol=1e-9)
    history = " ".join(str(h) for h in cut_cal.ext_hdr['HISTORY']).replace(" ", "")
    assert "farther than 300.0 pixels from (531.0, 520.0)".replace(" ", "") in history
    assert "farther than" not in " ".join(str(h) for h in all_cal.ext_hdr['HISTORY'])
    for distortion_map in astrom.transform_coeff_to_map(cut_cal.distortion_coeffs[:-1], 1, (1024, 1024)):
        assert np.max(np.abs(distortion_map[312:712, 312:712])) < 0.1


@pytest.mark.filterwarnings("ignore:Keyword (RA_APER|DEC_APER) not identical across frames:RuntimeWarning")
def test_distrad_without_distortion_fit(monkeypatch):
    """Without a distortion fit DISTRAD is still written, as -999, so that every product has the keyword."""
    dataset = _noisy_pointings([((0., 0.), (0., 0.))])
    astrom_cal = _calibrate_stubbed(monkeypatch, dataset, lambda k, pa: pa + 0.25, lambda k: (0., 0.))
    assert astrom_cal.ext_hdr['DISTRAD'] == -999.
    assert "distortion" not in " ".join(str(h) for h in astrom_cal.ext_hdr['HISTORY'])


def test_distortion_radius_must_be_positive():
    """A distortion_radius of zero or less is refused before any source is measured."""
    frames = mocks.create_astrom_data(astrom.default_field_path, add_gauss_noise=False, vignette_radius=None)
    with pytest.raises(ValueError, match="distortion_radius"):
        astrom.boresight_calibration(data.Dataset(list(frames)), astrom.default_field_path, find_threshold=25,
                                     find_distortion=True, fitorder=1, distortion_radius=0.)


def _mock_wcs(dataset, platescale=21.8, northangle=20.):
    """WCS the mock stars were placed with: the commanded pointing at 1-based pixel (512, 512).

    Args:
        dataset (corgidrp.data.Dataset): mock frames from create_astrom_data without an offset
        platescale (float): plate scale of the mock [mas/pixel]
        northangle (float): rotation of the mock [deg]

    Returns:
        astropy.wcs.WCS: the WCS
    """
    vert_ang = np.radians(northangle)
    pc = np.array([[-np.cos(vert_ang), np.sin(vert_ang)], [np.sin(vert_ang), np.cos(vert_ang)]])
    w = astropy.wcs.WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cd = pc * (platescale * 0.001) / 3600.
    w.wcs.crpix = [512., 512.]
    w.wcs.crval = [dataset[0].pri_hdr["RA"], dataset[0].pri_hdr["DEC"]]
    return w


def test_boresight_at_reference_pixel(tmp_path):
    """The boresight is the RA/Dec of the requested 0-based (x, y) pixel, recorded in REFPIX_X/REFPIX_Y.

    Without the keyword it stays at 0-based (511, 511), the pixel used before, with the same result as giving that
    pixel explicitly. The pixel survives saving and reading the product.
    """
    dataset = mocks.create_astrom_data(field_path=astrom.default_field_path, rotation=20, vignette_radius=None)
    truth = _mock_wcs(dataset)
    target = SkyCoord(dataset[0].pri_hdr["RA"], dataset[0].pri_hdr["DEC"], unit="deg")

    default_cal = astrom.boresight_calibration(input_dataset=dataset, find_threshold=25)
    explicit_cal = astrom.boresight_calibration(input_dataset=dataset, find_threshold=25, reference_pixel=(511, 511))
    assert (default_cal.ext_hdr["REFPIX_X"], default_cal.ext_hdr["REFPIX_Y"]) == (511., 511.)
    np.testing.assert_array_equal(default_cal.data, explicit_cal.data)

    # an acquisition pixel given as (row, col) = (507, 528) is (x, y) = (528, 507)
    astrom_cal = astrom.boresight_calibration(input_dataset=dataset, find_threshold=25, reference_pixel=(528., 507.))
    np.testing.assert_array_equal(astrom_cal.reference_pixel, [528., 507.])
    measured = SkyCoord(*astrom_cal.boresight, unit="deg")
    assert measured.separation(truth.pixel_to_world(528., 507.)).to_value("mas") < 3.
    # the offset from the commanded pointing leads to the same pixel
    east, north = target.spherical_offsets_to(measured)
    np.testing.assert_allclose(astrom_cal.avg_offset, [east.deg, north.deg], rtol=0, atol=1e-12)
    # plate scale and north angle do not depend on the pixel
    assert astrom_cal.platescale == default_cal.platescale and astrom_cal.northangle == default_cal.northangle
    assert "at 0-based detector pixel (x, y) = (528.00, 507.00)" in "".join(astrom_cal.ext_hdr["HISTORY"])

    astrom_cal.save(filedir=str(tmp_path), filename="ref_pixel_ast_cal.fits")
    reloaded = data.AstrometricCalibration(str(tmp_path / "ref_pixel_ast_cal.fits"))
    np.testing.assert_array_equal(reloaded.reference_pixel, [528., 507.])


@pytest.mark.parametrize("bad_pixel", [(512.,), (1., 2., 3.), (np.nan, 512.), "EACQ"])
def test_reference_pixel_must_be_two_finite_numbers(bad_pixel):
    """A reference pixel that is not two finite numbers is refused before any source is measured."""
    with pytest.raises(ValueError, match="reference_pixel"):
        astrom.boresight_calibration(input_dataset=None, reference_pixel=bad_pixel)


def test_reference_pixel_must_be_on_the_frame():
    """A reference pixel outside the frame would extrapolate the linear solution and is refused."""
    frames = mocks.create_astrom_data(astrom.default_field_path, add_gauss_noise=False, vignette_radius=None)
    with pytest.raises(ValueError, match="outside the 1024 x 1024 frame"):
        astrom.boresight_calibration(frames, reference_pixel=(512., 1100.))


def test_distortion_uses_the_orientation_of_each_pair():
    """Star pairs from frames at different rolls are fitted with their own north angle; one common angle cannot fit both."""
    rng = np.random.default_rng(3)
    first, offsets, sky, angles = [], [], [], []
    for northangle in (0., 40.):
        stars = rng.uniform(100, 920, (20, 2))
        for i in range(len(stars)):
            for j in range(i + 1, len(stars)):
                d = stars[j] - stars[i]
                first.append(stars[i])
                offsets.append(d)
                # no distortion: the sky position angle is the detector angle (from +y towards -x) plus the north angle
                sky.append([np.hypot(*d) * 21.8, np.degrees(np.arctan2(-d[0], d[1])) + northangle])
                angles.append(northangle)
    first, offsets, sky, angles = np.array(first).T, np.array(offsets).T, np.array(sky).T, np.array(angles)
    sky[1, 0] += 5.  # one wrong pair, so that the clipping fits a subset of the pairs and their angles
    identity = astrom.transform_coeff_to_map(astrom.compute_distortion(first, offsets, sky, np.ones_like(first), 21.8, 0.,
                                                                       fitorder=1, clip_sigma=None)[0], 1, (1024, 1024))
    coeffs, _ = astrom.compute_distortion(first, offsets, sky, np.ones_like(first), platescale=21.8, northangle=angles,
                                          fitorder=1)
    for fitted in astrom.transform_coeff_to_map(coeffs, 1, (1024, 1024)):
        np.testing.assert_allclose(fitted, 0., atol=1e-4)
    assert np.max(np.abs(identity[0])) > 10.


CATALOG_EPOCH = Time(2015.5, format="jyear", scale="tcb")
MJD_2026 = Time("2026-07-01T00:00:00", scale="utc").mjd


def _moving_star_catalog(meta=True):
    """One star at the LMC field with a large proper motion, epoch J2015.5.

    Args:
        meta (bool): whether to record the catalogue epoch in the table metadata

    Returns:
        astropy.table.Table: the catalogue
    """
    table = Table({"RA": [80.55], "DEC": [-69.51], "VMAG": [18.0], "PMRA": [100.0], "PMDEC": [-50.0]})
    if meta:
        table.meta.update({"epoch": 2015.5, "epoch_format": "jyear", "epoch_scale": "tcb"})
    return table


def test_catalog_at_epoch_leaves_positions_at_catalog_epoch():
    """At the catalogue epoch nothing moves."""
    field = _moving_star_catalog()
    moved = astrom.catalog_at_epoch(field, CATALOG_EPOCH.utc.mjd)
    np.testing.assert_allclose(moved["RA"], field["RA"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(moved["DEC"], field["DEC"], rtol=0, atol=1e-12)


def test_catalog_at_epoch_moves_stars_by_proper_motion():
    """After ten years a star has moved by pmra and pmdec times ten years on the sky."""
    field = _moving_star_catalog()
    later = Time(2025.5, format="jyear", scale="tcb").utc.mjd
    moved = astrom.catalog_at_epoch(field, later)
    start = SkyCoord(field["RA"][0], field["DEC"][0], unit="deg")
    end = SkyCoord(moved["RA"][0], moved["DEC"][0], unit="deg")
    east, north = start.spherical_offsets_to(end)
    assert east.to_value("mas") == pytest.approx(1000.0, abs=0.01)
    assert north.to_value("mas") == pytest.approx(-500.0, abs=0.01)
    assert field["RA"][0] == 80.55  # the input table is not changed


def test_catalog_at_epoch_records_new_epoch_and_does_not_move_twice():
    """The propagated copy carries the time of observation as its epoch, so a second call is harmless."""
    later = Time(2025.5, format="jyear", scale="tcb").utc.mjd
    moved = astrom.catalog_at_epoch(_moving_star_catalog(), later)
    assert (moved.meta["epoch"], moved.meta["epoch_format"], moved.meta["epoch_scale"]) == (later, "mjd", "utc")
    again = astrom.catalog_at_epoch(moved, later)
    np.testing.assert_allclose(again["RA"], moved["RA"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(again["DEC"], moved["DEC"], rtol=0, atol=1e-12)


def test_create_astrom_data_timestamps_follow_mjd():
    """All time keywords and the filename of the mock frames come from the requested observation time."""
    dataset = mocks.create_astrom_data(field_path=astrom.default_field_path, vignette_radius=None,
                                       dither_pointings=2, mjd=MJD_2026)
    starts = []
    for frame in dataset:
        hdr = frame.ext_hdr
        start = Time(hdr["MJDSRT"], format="mjd", scale="utc")
        for key in ("SCTSRT", "DATETIME", "FTIMEUTC"):
            assert abs((Time(hdr[key], scale="utc") - start).to_value("s")) < 0.01, key
        assert abs((Time(hdr["SCTEND"], scale="utc") - start).to_value("s") - hdr["EXPTIME"]) < 0.01
        assert (hdr["MJDEND"] - hdr["MJDSRT"]) * 86400 == pytest.approx(hdr["EXPTIME"], abs=0.01)
        assert data.format_ftimeutc(hdr["FTIMEUTC"]) in frame.filename
        assert frame.pri_hdr["FILENAME"] == frame.filename
        starts.append(hdr["MJDSRT"])
    assert starts[0] == MJD_2026
    assert len(set(frame.filename for frame in dataset)) == len(dataset)


def test_catalog_at_epoch_without_proper_motions_warns_and_keeps_positions():
    """User catalogues without proper motions or epoch are used as they are, with a warning."""
    field = _moving_star_catalog(meta=False)
    with pytest.warns(UserWarning, match="proper motion"):
        moved = astrom.catalog_at_epoch(field, MJD_2026)
    np.testing.assert_array_equal(moved["RA"], field["RA"])
    field.remove_columns(["PMRA", "PMDEC"])
    field.meta.update({"epoch": 2015.5, "epoch_format": "jyear", "epoch_scale": "tcb"})
    with pytest.warns(UserWarning, match="proper motion"):
        moved = astrom.catalog_at_epoch(field, MJD_2026)
    np.testing.assert_array_equal(moved["DEC"], field["DEC"])
    assert moved.meta["propagated_to_mjd"] is None


def test_catalog_at_epoch_without_epoch_details_or_date_warns_and_keeps_positions():
    """An epoch without format and scale, or a frame without MJDSRT, is not propagated."""
    field = _moving_star_catalog(meta=False)
    field.meta["epoch"] = 2015.5
    with pytest.warns(UserWarning, match="lack epoch_format, epoch_scale"):
        moved = astrom.catalog_at_epoch(field, MJD_2026)
    np.testing.assert_array_equal(moved["RA"], field["RA"])
    with pytest.warns(UserWarning, match="time of observation"):
        moved = astrom.catalog_at_epoch(_moving_star_catalog(), None)
    np.testing.assert_array_equal(moved["RA"], _moving_star_catalog()["RA"])
    assert moved.meta["propagated_to_mjd"] is None


def test_catalog_at_epoch_uses_proper_motion_column_units():
    """A catalogue with proper motions in arcsec/yr moves the stars as far as the same motion in mas/yr."""
    later = Time(2025.5, format="jyear", scale="tcb").utc.mjd
    in_mas = _moving_star_catalog()
    in_arcsec = _moving_star_catalog()
    for name in ("PMRA", "PMDEC"):
        in_mas[name].unit = u.mas / u.yr
        in_arcsec[name] = in_arcsec[name] / 1000.
        in_arcsec[name].unit = u.arcsec / u.yr
    moved_mas = astrom.catalog_at_epoch(in_mas, later)
    moved_arcsec = astrom.catalog_at_epoch(in_arcsec, later)
    unitless = astrom.catalog_at_epoch(_moving_star_catalog(), later)
    for name in ("RA", "DEC"):
        np.testing.assert_allclose(moved_arcsec[name], moved_mas[name], rtol=0, atol=1e-12)
        np.testing.assert_allclose(unitless[name], moved_mas[name], rtol=0, atol=1e-12)


def test_catalog_at_epoch_keeps_stars_without_finite_proper_motion():
    """A star with a NaN proper motion keeps its catalogue position instead of becoming NaN."""
    field = vstack([_moving_star_catalog(), _moving_star_catalog()])
    field["PMRA"][1] = np.nan
    with pytest.warns(UserWarning, match="1 reference catalogue star"):
        moved = astrom.catalog_at_epoch(field, MJD_2026)
    assert moved["RA"][0] != field["RA"][0]
    assert (moved["RA"][1], moved["DEC"][1]) == (field["RA"][1], field["DEC"][1])


def test_boresight_history_counts_frames_with_propagated_catalogue():
    """If one frame has no MJDSRT, HISTORY says how many measured frames were propagated."""
    dataset = mocks.create_astrom_data(field_path=astrom.default_field_path, rotation=20, vignette_radius=None,
                                       dither_pointings=1, mjd=MJD_2026)
    del dataset[1].ext_hdr["MJDSRT"]
    with pytest.warns(UserWarning, match="time of observation"):
        astrom_cal = astrom.boresight_calibration(input_dataset=dataset, field_path=astrom.default_field_path,
                                                  find_threshold=25)
    history = "".join(str(card) for card in astrom_cal.ext_hdr["HISTORY"])
    assert "to the MJDSRT of 1 of the 2 measured frames" in history


def test_boresight_with_catalog_without_proper_motions_does_not_claim_propagation(tmp_path):
    """With a user CSV catalogue (no proper motions) HISTORY does not say the positions were propagated."""
    catalog = astrom.read_field_catalog(astrom.default_field_path)
    near = (np.abs(catalog["RA"] - 80.553) < 0.03) & (np.abs(catalog["DEC"] + 69.514) < 0.03)
    csv_path = str(tmp_path / "field.csv")
    catalog[near]["VMAG", "RA", "DEC"].write(csv_path, format="ascii.csv")
    # rendered at the catalogue epoch, so the unpropagated CSV positions are the true ones
    dataset = mocks.create_astrom_data(field_path=astrom.default_field_path, rotation=20, vignette_radius=None,
                                       mjd=CATALOG_EPOCH.utc.mjd)
    with pytest.warns(UserWarning, match="proper motion"):
        astrom_cal = astrom.boresight_calibration(input_dataset=dataset, field_path=csv_path, find_threshold=25)
    east, north = _boresight_error_mas(astrom_cal, dataset)
    assert east == pytest.approx(0, abs=3) and north == pytest.approx(0, abs=3)
    history = "".join(str(card) for card in astrom_cal.ext_hdr["HISTORY"])
    assert "Boresight calibration completed" in history
    assert "propagated" not in history


def _boresight_error_mas(astrom_cal, dataset):
    """Offset of the measured boresight from the mock's true pointing.

    Args:
        astrom_cal (corgidrp.data.AstrometricCalibration): the calibration
        dataset (corgidrp.data.Dataset): the mock data it was measured on

    Returns:
        tuple: east and north offset of the measured boresight [mas]
    """
    truth = SkyCoord(dataset[0].pri_hdr["RA"], dataset[0].pri_hdr["DEC"], unit="deg")
    measured = SkyCoord(*astrom_cal.boresight, unit="deg")
    east, north = truth.spherical_offsets_to(measured)
    return east.to_value("mas"), north.to_value("mas")


def test_boresight_with_proper_motions():
    """Mock data observed in 2026 are calibrated correctly only if the catalogue is propagated.

    The same frames labelled with the catalogue epoch are not propagated, so the boresight is off
    by the proper motion of the field, i.e. the LMC bulk motion recorded in the catalogue.
    """
    field_path = astrom.default_field_path
    dataset = mocks.create_astrom_data(field_path=field_path, rotation=20, vignette_radius=None, mjd=MJD_2026)
    assert dataset[0].ext_hdr["MJDSRT"] == MJD_2026

    astrom_cal = astrom.boresight_calibration(input_dataset=dataset, field_path=field_path, find_threshold=25)
    east, north = _boresight_error_mas(astrom_cal, dataset)
    assert east == pytest.approx(0, abs=3)
    assert north == pytest.approx(0, abs=3)
    history = "".join(str(card) for card in astrom_cal.ext_hdr["HISTORY"])  # long entries span cards
    assert "propagated with proper motions to the MJDSRT" in history

    unpropagated = dataset.copy()
    for frame in unpropagated:
        frame.ext_hdr["MJDSRT"] = CATALOG_EPOCH.utc.mjd
    astrom_cal_unpropagated = astrom.boresight_calibration(input_dataset=unpropagated, field_path=field_path,
                                                           find_threshold=25)
    east_u, north_u = _boresight_error_mas(astrom_cal_unpropagated, unpropagated)

    # stars that moved by +d look like a pointing error of -d when the motion is ignored
    bulk = astrom.read_field_catalog(field_path).meta["proper_motions"]["bulk"]
    years = (Time(MJD_2026, format="mjd") - CATALOG_EPOCH).to_value("yr")
    assert east_u - east == pytest.approx(-bulk["pmra"] * years, abs=2)
    assert north_u - north == pytest.approx(-bulk["pmdec"] * years, abs=2)


@pytest.fixture(scope="module")
def offset_frame():
    """One mock frame whose stars are offset from the header pointing by (1.5", -1") and the brightest 25 sources in it."""
    offset = (1.5 / 3600 / np.cos(np.radians(-69.514)), -1. / 3600)
    frame = mocks.create_astrom_data(field_path=astrom.default_field_path, rotation=20, vignette_radius=None, offset=offset)[0]
    sources = astrom.find_source_locations(frame.data, threshold=25)
    return frame, sources


def _match(frame, sources, **keywords):
    """match_sources on a copy of the frame, so that the STAR keywords it writes do not leak between tests."""
    return astrom.match_sources(frame.copy(), sources, astrom.default_field_path, rad=0.012, **keywords)


def test_match_sources_from_header_finds_offset_pointing(offset_frame):
    """The stars are matched from the header pointing and PA_APER although they are 1.8" from where it predicts them."""
    frame, sources = offset_frame
    matches = _match(frame, sources)
    assert matches.meta["match_method"] == "header"
    assert len(matches) >= 20
    platescale, northangle = astrom.matched_platescale_and_northangle(
        np.array([matches["x"], matches["y"]]).T, SkyCoord(matches["RA"], matches["DEC"], unit="deg"))
    assert platescale == pytest.approx(21.8, rel=1e-3)
    assert northangle == pytest.approx(20, abs=0.05)


def test_match_sources_drops_repeated_and_spurious_detections(offset_frame):
    """A second detection of a star and a detection without a star are not matched."""
    frame, sources = offset_frame
    extra = sources.copy()
    extra.add_row([sources["x"][0] + 1.5, sources["y"][0]])  # the same star again, 1.5 px away
    extra.add_row([sources["x"][0] + 60., sources["y"][0] + 60.])  # no star here
    matches = _match(frame, extra)
    assert len(np.unique(matches["RA"])) == len(matches)
    assert sources["x"][0] in matches["x"] and sources["x"][0] + 1.5 not in matches["x"]
    assert sources["x"][0] + 60. not in matches["x"]


def test_match_sources_without_pa_aper_uses_triangle_search(offset_frame):
    """Without PA_APER the triangle search is used, with a warning, and gives the same matches."""
    frame, sources = offset_frame
    no_pa = frame.copy()
    del no_pa.pri_hdr["PA_APER"]
    with pytest.warns(UserWarning, match="triangle search"):
        matches = _match(no_pa, sources, comparison_threshold=20)
    assert matches.meta["match_method"] == "triangle"
    header_matches = _match(frame, sources)
    assert list(matches["RA"]) == list(header_matches["RA"])


def test_match_sources_rejects_north_angle_contradicting_pa_aper(offset_frame):
    """A match is not accepted if its north angle disagrees with PA_APER; nothing matching is an error, not a crash."""
    frame, sources = offset_frame
    wrong_pa = frame.copy()
    wrong_pa.pri_hdr["PA_APER"] = 50.
    with pytest.raises(ValueError, match="found no match"):
        _match(wrong_pa, sources, comparison_threshold=20)
    just_outside = frame.copy()
    just_outside.pri_hdr["PA_APER"] = frame.pri_hdr["PA_APER"] + 3.
    with pytest.raises(ValueError, match="found no match"):
        _match(just_outside, sources, comparison_threshold=20)

    rng = np.random.default_rng(3)
    random_sources = Table({"x": rng.uniform(100, 900, 25), "y": rng.uniform(100, 900, 25)})
    with pytest.raises(ValueError, match="found no match"):
        _match(frame, random_sources, comparison_threshold=10)


def test_distortion_with_frames_to_combine(offset_frame):
    """find_distortion works with frames_to_combine and recovers no distortion from undistorted mock frames."""
    frame, _ = offset_frame
    dataset = data.Dataset([frame.copy() for _ in range(3)])
    astrom_cal = astrom.boresight_calibration(dataset, field_path=astrom.default_field_path, frames_to_combine=True,
                                              find_threshold=15, find_distortion=True, fitorder=1)
    no_distortion = [0, 0, 500, 0, 0, 500, 0, 0]  # order 1, x then y coefficients
    np.testing.assert_allclose(astrom_cal.distortion_coeffs[:-1], no_distortion, atol=0.5)


def test_measure_offset_recovers_a_known_offset():
    """The PSF fit recovers the offset between two stars from a guess up to a pixel off, with errors that match its scatter."""
    rng = np.random.default_rng(5)
    y, x = np.mgrid[0:200, 0:200].astype(float)

    def star(x0, y0, peak, sigma=1.4):
        return peak * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2))

    errors, sigmas = [], []
    for _ in range(20):
        first = np.array([60.3, 70.6]) + rng.uniform(-0.5, 0.5, 2)
        true = np.array([55.37, 41.82]) + rng.uniform(-1, 1, 2)
        image = star(*first, 1000) + star(*(first + true), 600) + rng.normal(0, 3, x.shape)
        offset, fit_errs = astrom.measure_offset(image, *first, *(true + rng.uniform(-0.8, 0.8, 2)))
        errors.append(np.array(offset) - true)
        sigmas.append(fit_errs[:2])
    errors, sigmas = np.array(errors), np.array(sigmas)
    assert np.all(np.isfinite(sigmas)) and np.all(sigmas > 0)
    assert np.all(np.abs(errors) < 0.03)
    # the fit errors describe the scatter of the offsets to within a factor of two
    assert 0.5 < np.sqrt(np.mean(errors ** 2)) / np.median(sigmas) < 2


def test_pair_offsets_come_from_matched_positions_by_default(offset_frame, monkeypatch):
    """Without fit_pair_offsets, plate scale and distortion inputs use the matched positions and uniform weights, without a PSF fit."""
    frame, sources = offset_frame
    matches = _match(frame, sources[:8])
    monkeypatch.setattr(astrom, "measure_offset", lambda *args, **kwargs: pytest.fail("fitted a pair offset"))
    _, offsets, _, errs = astrom.format_distortion_inputs([frame], [matches])
    pairs = [(i, j) for i in range(len(matches)) for j in range(i + 1, len(matches))]
    matched = np.array([[matches["x"][j] - matches["x"][i], matches["y"][j] - matches["y"][i]] for i, j in pairs]).T
    np.testing.assert_array_equal(offsets, matched)
    assert np.all(errs == 1)
    platescale, _ = astrom.compute_platescale_and_northangle(frame.data, matches)
    assert platescale == pytest.approx(21.8, rel=1e-3)


def test_distortion_inputs_measure_from_the_first_star(offset_frame):
    """With fit_pair_offsets, the pair offsets are fitted, with finite errors, and agree with the matched positions."""
    frame, sources = offset_frame
    matches = _match(frame, sources[:8])
    first, offsets, _, errs = astrom.format_distortion_inputs([frame], [matches], fit_pair_offsets=True)
    pairs = [(i, j) for i in range(len(matches)) for j in range(i + 1, len(matches))]
    matched = np.array([[matches["x"][j] - matches["x"][i], matches["y"][j] - matches["y"][i]] for i, j in pairs]).T
    assert np.all(np.isfinite(errs)) and np.all(errs > 0)
    np.testing.assert_allclose(offsets, matched, atol=0.05)


def test_distortion_inputs_without_usable_errors_use_uniform_weights(offset_frame, monkeypatch):
    """If measure_offset gives no finite errors, the pairs are weighted uniformly instead of all dropping out of the fit."""
    frame, sources = offset_frame
    matches = _match(frame, sources[:6])
    monkeypatch.setattr(astrom, "measure_offset", lambda *args, **kwargs: ((0., 0.), (np.inf, np.inf, np.inf)))
    with pytest.warns(UserWarning, match="no usable errors"):
        _, _, _, errs = astrom.format_distortion_inputs([frame], [matches], fit_pair_offsets=True)
    assert np.all(errs == 1)


def test_distortion_fit_rejects_wrong_matches(offset_frame):
    """Pairs with a star matched to the wrong catalogue position are rejected, so the fit stays close to no distortion."""
    frame, sources = offset_frame
    matches = _match(frame, sources)
    first, offsets, true_offsets, errs = astrom.format_distortion_inputs([frame], [matches], position_error=0.1)
    wrong = matches.copy()
    wrong["RA"][3] += 0.3 / 3600  # 0.3" east, about 14 pixels
    _, _, wrong_true_offsets, _ = astrom.format_distortion_inputs([frame], [wrong], position_error=0.1)
    kwargs = dict(platescale=21.8, northangle=20., fitorder=1)
    clipped, _ = astrom.compute_distortion(first, offsets, wrong_true_offsets, errs, **kwargs)
    unclipped, _ = astrom.compute_distortion(first, offsets, wrong_true_offsets, errs, clip_sigma=None, **kwargs)
    reference, _ = astrom.compute_distortion(first, offsets, true_offsets, errs, **kwargs)
    np.testing.assert_allclose(clipped, reference, atol=0.05)
    assert np.max(np.abs(unclipped - reference)) > 10 * np.max(np.abs(clipped - reference))
    no_rounds, _ = astrom.compute_distortion(first, offsets, wrong_true_offsets, errs, clip_max_iterations=0, **kwargs)
    np.testing.assert_array_equal(no_rounds, unclipped)


def _undistorted_pairs(stars_by_frame, platescale=21.8):
    """All star pairs within each frame, with the sky offsets of an undistorted detector at north angle 0."""
    first, offsets, sky = [], [], []
    for stars in stars_by_frame:
        for i in range(len(stars)):
            for j in range(i + 1, len(stars)):
                d = stars[j] - stars[i]
                first.append(stars[i])
                offsets.append(d)
                sky.append([np.hypot(*d) * platescale, np.degrees(np.arctan2(-d[0], d[1]))])
    first, offsets, sky = np.array(first).T, np.array(offsets).T, np.array(sky).T
    return first, offsets, sky, np.ones_like(first)


# the pairs carry no distortion, so the determined fits correctly return the initial guess
@pytest.mark.filterwarnings("ignore:The distortion fit returned its initial guess:UserWarning")
@pytest.mark.filterwarnings("ignore:compute_distortion. the stars give:UserWarning")
@pytest.mark.parametrize("order, stars_per_frame, determined", [
    (1, [3], False), (1, [4], True), (2, [8], False), (2, [9], True), (2, [5, 5], True), (3, [15], False), (3, [10, 7], True)])
def test_distortion_needs_enough_stars_for_its_order(order, stars_per_frame, determined):
    """The fit needs the stars to constrain every non-constant term: sum over frames of (stars - 1) >= (order + 1)**2 - 1."""
    rng = np.random.default_rng(0)
    pairs = _undistorted_pairs([rng.uniform(50, 970, (n, 2)) for n in stars_per_frame])
    if determined:
        coeffs, _ = astrom.compute_distortion(*pairs, platescale=21.8, northangle=0., fitorder=order)
        n = (order + 1) ** 2
        no_distortion = np.zeros(2 * n)
        no_distortion[[order + 1, n + 1]] = 500
        np.testing.assert_allclose(coeffs[[k for k in range(2 * n) if k not in (0, n)]],
                                   no_distortion[[k for k in range(2 * n) if k not in (0, n)]], atol=1e-3)
    else:
        with pytest.raises(ValueError, match="independent offsets for the"):
            astrom.compute_distortion(*pairs, platescale=21.8, northangle=0., fitorder=order)


@pytest.mark.filterwarnings("ignore:The distortion fit returned its initial guess:UserWarning")
def test_distortion_warns_when_few_stars_constrain_the_order():
    """A fit with just enough stars for its order runs but warns; one with plenty of stars does not."""
    rng = np.random.default_rng(3)
    with pytest.warns(UserWarning, match="15 independent pair offsets for the 15 non-constant terms"):
        astrom.compute_distortion(*_undistorted_pairs([rng.uniform(50, 970, (16, 2))]), platescale=21.8, northangle=0., fitorder=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        astrom.compute_distortion(*_undistorted_pairs([rng.uniform(50, 970, (40, 2))]), platescale=21.8, northangle=0., fitorder=2)
    assert not any("independent pair offsets" in str(w.message) for w in caught)


def test_distortion_names_too_few_residuals():
    """Pairs that determine every term but give fewer residuals than coefficients are refused for that reason."""
    rng = np.random.default_rng(1)
    pairs = _undistorted_pairs([rng.uniform(50, 970, (2, 2)) for _ in range(3)])
    with pytest.raises(ValueError, match="give 6 residuals for 8 coefficients"):
        astrom.compute_distortion(*pairs, platescale=21.8, northangle=0., fitorder=1)


def test_distortion_recovers_a_known_distortion():
    """A distortion put into the star positions comes back out of compute_distortion and transform_coeff_to_map."""
    order, n = 2, 9
    true = np.zeros(2 * n)
    true[[order + 1, n + 1]] = 500                       # identity: L_1(x) for x, L_1(y) for y
    true[2 * (order + 1)] = 0.6                          # x term L_2(x)
    true[n + 1 * (order + 1) + 1] = 500 - 0.8            # y term L_1(x) L_1(y) on top of a slightly smaller y scale
    true[n + 2] = 0.4                                    # y term L_2(y)
    scale = 500. ** (np.arange(order + 1)[:, None] + np.arange(order + 1)[None, :])
    cx, cy = true[:n].reshape(order + 1, order + 1) / scale, true[n:].reshape(order + 1, order + 1) / scale

    rng = np.random.default_rng(2)
    stars = rng.uniform(30, 990, (40, 2))
    corrected = np.column_stack([np.polynomial.legendre.legval2d(stars[:, 0] - 512, stars[:, 1] - 512, c) for c in (cx, cy)])
    first, offsets, sky = [], [], []
    for i in range(len(stars)):
        for j in range(i + 1, len(stars)):
            d = corrected[j] - corrected[i]
            first.append(stars[i])
            offsets.append(stars[j] - stars[i])
            sky.append([np.hypot(*d) * 21.8, np.degrees(np.arctan2(-d[0], d[1]))])
    first, offsets, sky = np.array(first).T, np.array(offsets).T, np.array(sky).T

    coeffs, _ = astrom.compute_distortion(first, offsets, sky, np.ones_like(first), platescale=21.8, northangle=0., fitorder=order)
    fitted_maps = astrom.transform_coeff_to_map(coeffs, order, (1024, 1024))
    true_maps = astrom.transform_coeff_to_map(true, order, (1024, 1024))
    assert np.max(np.abs(true_maps[0])) > 0.3
    for fitted, expected in zip(fitted_maps, true_maps):
        np.testing.assert_allclose(fitted, expected, atol=1e-3)


def test_boresight_uses_field_matches(offset_frame, monkeypatch):
    """Given field_matches, boresight_calibration uses them and does not search for sources itself."""
    frame, sources = offset_frame
    matches = _match(frame, sources)
    automatic = astrom.boresight_calibration(data.Dataset([frame.copy()]), field_path=astrom.default_field_path,
                                             find_threshold=25)
    monkeypatch.setattr(astrom, "find_source_locations", lambda *args, **kwargs: pytest.fail("searched for sources"))
    given = astrom.boresight_calibration(data.Dataset([frame.copy()]), field_path=astrom.default_field_path,
                                         field_matches=matches)
    assert given.platescale == pytest.approx(automatic.platescale, rel=1e-6)
    assert given.northangle == pytest.approx(automatic.northangle, abs=1e-6)


def test_match_sources_rejects_match_of_few_of_many_sources(offset_frame):
    """A match that explains only a few of many sources is rejected, although it has min_matches stars.

    With many sources some shift lines up a few of them with catalogue stars by chance, so a match must also
    cover min_match_fraction of the brightest sources. Here 4 real stars are hidden among 26 positions at least 15 pixels
    from any catalogue star, so the best match has the 4 real stars only.
    """
    frame, sources = offset_frame
    # catalogue positions on the detector, through the affine transformation of the correct match
    matches = _match(frame, sources)
    field = astrom.catalog_at_epoch(astrom.read_field_catalog(astrom.default_field_path), frame.ext_hdr["MJDSRT"])
    sky = SkyCoord(field["RA"], field["DEC"], unit="deg")
    sky = sky[sky.separation(SkyCoord(frame.pri_hdr["RA"], frame.pri_hdr["DEC"], unit="deg")).deg <= 0.02]
    matched_sky = SkyCoord(matches["RA"], matches["DEC"], unit="deg")
    ideal = astrom.project_to_pixels(matched_sky, matched_sky[0], (0, 0), 21.8, 20.)
    affine = np.linalg.lstsq(np.column_stack([ideal, np.ones(len(ideal))]), np.array([matches["x"], matches["y"]]).T,
                             rcond=None)[0]
    catalogue_pix = np.column_stack([astrom.project_to_pixels(sky, matched_sky[0], (0, 0), 21.8, 20.), np.ones(len(sky))]) @ affine
    rng = np.random.default_rng(1)
    candidates = rng.uniform(100, 900, (2000, 2))
    distance = np.min(np.hypot(*(candidates[:, None, :] - catalogue_pix[None, :, :]).transpose(2, 0, 1)), axis=1)
    empty = candidates[distance > 15][:26]
    few = Table({"x": np.concatenate([sources["x"][:4], empty[:, 0]]), "y": np.concatenate([sources["y"][:4], empty[:, 1]])})

    # the header vote finds no 4 stars that pass refinement here, so the triangle search makes the match
    with pytest.warns(UserWarning, match="triangle search"):
        assert len(_match(frame, few, comparison_threshold=20, min_match_fraction=0)) == 4
    with pytest.raises(ValueError, match="8 of them among the brightest 30 sources"):
        _match(frame, few, comparison_threshold=20)


@pytest.fixture(scope="module")
def far_offset_frame():
    """One mock frame whose stars are 7" from where the header pointing predicts them, and its brightest 25 sources."""
    offset = (0., 7. / 3600)
    frame = mocks.create_astrom_data(field_path=astrom.default_field_path, rotation=20, vignette_radius=None, offset=offset)[0]
    sources = astrom.find_source_locations(frame.data, threshold=25)
    return frame, sources


def test_match_sources_header_window_covers_larger_pointing_errors(far_offset_frame):
    """The default max_pointing_offset (10") lets the header match find stars 7" from the predicted positions."""
    frame, sources = far_offset_frame
    matches = _match(frame, sources)
    assert matches.meta["match_method"] == "header"
    assert len(matches) >= 20
    platescale, northangle = astrom.matched_platescale_and_northangle(
        np.array([matches["x"], matches["y"]]).T, SkyCoord(matches["RA"], matches["DEC"], unit="deg"))
    assert platescale == pytest.approx(21.8, rel=1e-3)
    assert northangle == pytest.approx(20, abs=0.05)
    with pytest.warns(UserWarning, match="triangle search"):
        narrow = _match(frame, sources, comparison_threshold=20, max_pointing_offset=3)
    assert narrow.meta["match_method"] == "triangle"
    assert list(narrow["RA"]) == list(matches["RA"])


def test_median_angle_across_the_wrap():
    """Angles on both sides of +-180 deg have a median near 180, not near 0."""
    assert abs(abs(astrom.median_angle([179.9, -179.9, 179.8, -179.7])) - 180) < 0.3
    assert astrom.median_angle([10., 12., 11., 50.]) == pytest.approx(11.5)


def test_matched_north_angle_near_180_with_noise():
    """With noisy positions at a north angle of 180 deg the pair angles straddle the wrap; the north angle stays at 180."""
    rng = np.random.default_rng(4)
    sky = SkyCoord(80.55 + rng.uniform(-3, 3, 8) / 3600 / np.cos(np.radians(-69.51)), -69.51 + rng.uniform(-3, 3, 8) / 3600, unit="deg")
    exact = astrom.project_to_pixels(sky, sky[0], (512, 512), 21.8, 180.)
    for _ in range(50):
        noisy = exact + rng.normal(0, 0.1, exact.shape)
        platescale, northangle = astrom.matched_platescale_and_northangle(noisy, sky)
        assert abs(abs(northangle) - 180) < 0.5


def test_match_method_triangle_alone_gives_the_header_match(offset_frame):
    """match_method='triangle' skips the header match, without the fallback warning, and finds the same stars."""
    frame, sources = offset_frame
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        matches = _match(frame, sources, comparison_threshold=20, match_method="triangle")
    assert not any("triangle search was used instead" in str(w.message) for w in caught)
    assert matches.meta["match_method"] == "triangle"
    assert set(matches["RA"]) == set(_match(frame, sources)["RA"])


def test_match_method_header_does_not_fall_back(offset_frame, far_offset_frame):
    """match_method='header' raises where the header match fails, instead of falling back to the triangle search."""
    frame, sources = offset_frame
    no_pa = frame.copy()
    del no_pa.pri_hdr["PA_APER"]
    with pytest.raises(ValueError, match="needs PA_APER"):
        _match(no_pa, sources, match_method="header")
    far_frame, far_sources = far_offset_frame
    with pytest.raises(ValueError, match="found no match .* the header pointing"):
        _match(far_frame, far_sources, max_pointing_offset=3, match_method="header")
    with pytest.raises(ValueError, match="found no match .* the header pointing"):
        astrom.boresight_calibration(data.Dataset([far_frame.copy()]), field_path=astrom.default_field_path, find_threshold=25,
                                     max_pointing_offset=3, match_method="header")
    with pytest.raises(ValueError, match="match_method must be"):
        _match(frame, sources, match_method="old")


def test_header_match_catalogue_does_not_depend_on_search_rad(far_offset_frame):
    """The header match takes its catalogue radius from max_pointing_offset, so a search_rad smaller than the field is enough.

    The stars are 7" from the header pointing and reach about 18" from it, beyond a search_rad of 0.003 deg (11").
    """
    frame, sources = far_offset_frame
    wide = _match(frame, sources)
    narrow = astrom.match_sources(frame.copy(), sources, astrom.default_field_path, rad=0.003, match_method="header")
    assert narrow.meta["match_method"] == "header"
    assert set(narrow["RA"]) == set(wide["RA"])


def test_platescale_pairs_reproducible(monkeypatch):
    """Use every star pair up to max_pairs and a seeded subset beyond it, without the global random state.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture for replacing the pair offset fit.
    """
    from astropy.table import Table
    from astropy.wcs import WCS

    rng = np.random.default_rng(1)
    num_stars = 40
    num_pairs = num_stars * (num_stars - 1) // 2
    x, y = rng.uniform(100, 900, num_stars), rng.uniform(100, 900, num_stars)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [80.5, -69.5]
    wcs.wcs.crpix = [512, 512]
    wcs.wcs.cdelt = [-21.8 / 3.6e6, 21.8 / 3.6e6]
    sky = wcs.pixel_to_world(x, y)
    # measured positions scatter around the true ones, so that different subsets of pairs give different results
    sources = Table({'x': x + rng.normal(0, 0.1, num_stars), 'y': y + rng.normal(0, 0.1, num_stars),
                     'RA': sky.ra.deg, 'DEC': sky.dec.deg})
    image = np.zeros((1024, 1024))

    fitted_pairs = []

    def offset_from_guess(frame, xstar_guess, ystar_guess, xoffset_guess, yoffset_guess, **kwargs):
        """Return the guessed offset instead of fitting it, and record the pair.

        Args:
            frame (numpy.ndarray): Image, unused.
            xstar_guess (float): x of the first star.
            ystar_guess (float): y of the first star.
            xoffset_guess (float): x offset to the second star.
            yoffset_guess (float): y offset to the second star.
            kwargs (dict): Further keywords of measure_offset, unused.

        Returns:
            tuple: ((x offset, y offset), None)
        """
        fitted_pairs.append((xstar_guess, ystar_guess, xoffset_guess, yoffset_guess))
        return (xoffset_guess, yoffset_guess), None

    monkeypatch.setattr(astrom, "measure_offset", offset_from_guess)

    astrom.compute_platescale_and_northangle(image, sources, max_pairs=num_pairs, fit_pair_offsets=True)
    assert len(set(fitted_pairs)) == len(fitted_pairs) == num_pairs

    fitted_pairs.clear()
    np.random.seed(0)
    first = astrom.compute_platescale_and_northangle(image, sources, max_pairs=200, fit_pair_offsets=True)
    assert len(set(fitted_pairs)) == len(fitted_pairs) == 200
    state_after_call = np.random.get_state()[1]
    np.random.seed(0)
    assert np.array_equal(state_after_call, np.random.get_state()[1])

    np.random.seed(5)
    assert astrom.compute_platescale_and_northangle(image, sources, max_pairs=200, fit_pair_offsets=True) == first
    assert astrom.compute_platescale_and_northangle(image, sources, max_pairs=200, seed=1, fit_pair_offsets=True) != first
    assert first[0] == pytest.approx(21.8, abs=0.05)


if __name__ == "__main__":
    test_astrom()
    test_astrom_vignette()
    test_distortion()
    test_seppa2dxdy()
    test_seppa2xy()
    test_create_circular_mask()
    test_get_polar_dist()
    test_transform_coeff_to_distortion_map()