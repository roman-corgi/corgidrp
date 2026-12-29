import os
import pickle
import pytest
import corgidrp
import numpy as np
import corgidrp.mocks as mocks
from scipy.ndimage import map_coordinates
from corgidrp.mocks import create_default_calibration_product_headers
from corgidrp.l2a_to_l2b import correct_bad_pixels
from corgidrp.data import Image, Dataset, BadPixelMap
from corgidrp.l3_to_l4 import replace_bad_pixels
from astropy.io import fits

old_err_tracking = corgidrp.track_individual_errors

data = np.ones([1024, 1024]) * 2.
err = np.ones([1024, 1024]) * 0.5
dq = np.zeros([1024, 1024], dtype=np.uint16)
prhd, exthd, errhdr, dqhdr = create_default_calibration_product_headers()
constant = 10.
xgradient = np.arange(30)


def test_bad_pixels():
    corgidrp.track_individual_errors = False

    print("UT for pipeline step correct_bad_pixels")

    image1 = Image(data, pri_hdr=prhd, ext_hdr=exthd, err=err, dq=dq)
    dataset = Dataset([image1])

    corgidrp.track_individual_errors = old_err_tracking

    data_cube = dataset.all_data  # 3D data cube for all frames in the dataset
    dq_cube = dataset.all_dq  # 3D DQ array cube for all frames in the dataset
    # Add some CR
    col_cr_test = [12, 123, 234, 456, 678, 890]
    row_cr_test = [546, 789, 123, 43, 547, 675]
    for i_col in col_cr_test:
        for i_row in row_cr_test:
            dq_cube[0, i_col, i_row] = np.bitwise_or(dq_cube[0, i_col, i_row].astype(np.uint8), 128)

    history_msg = "Pixels affected by CR added"
    dataset.update_after_processing_step(history_msg, new_all_data=data_cube,
                                         new_all_dq=dq_cube)

    assert type(dataset) == corgidrp.data.Dataset

    # Generate bad pixel detector mask
    datadir = os.path.join(os.path.dirname(__file__), "testcalib")
    if not os.path.exists(datadir):
        os.mkdir(datadir)
    outputdir = os.path.join(os.path.dirname(__file__), "testcalib")
    if not os.path.exists(outputdir):
        os.mkdir(outputdir)
    col_bp_test = [12, 120, 234, 450, 678, 990]
    row_bp_test = [546, 89, 123, 243, 447, 675]
    bp_mask = mocks.create_badpixelmap_files(filedir=datadir,
                                             col_bp=col_bp_test, row_bp=row_bp_test)
    # BadPixelMap requires a dark(-like) frame
    dark_pri, dark_ext, _, _ = create_default_calibration_product_headers()
    dark_ext['EXPTIME'] = float(exthd.get('EXPTIME', 0.0))
    dark_ext['EMGAIN_C'] = float(exthd.get('EMGAIN_C', 1.0))
    dark_ext['DRPNFILE'] = 1
    bp_dark = corgidrp.data.Dark(
        np.zeros_like(bp_mask.all_data[0], dtype=float),
        pri_hdr=dark_pri,
        ext_hdr=dark_ext,
        input_dataset=Dataset([bp_mask[0]]),
        err=np.zeros((1,) + bp_mask.all_data[0].shape, dtype=float),
        dq=np.zeros(bp_mask.all_data[0].shape, dtype='uint16'),
        err_hdr=fits.Header(),
    )
    bp_inputs = Dataset([bp_dark, bp_mask[0]])
    new_bp_mask = BadPixelMap(
        bp_mask.all_data[0],
        pri_hdr=bp_mask[0].pri_hdr.copy(),
        ext_hdr=bp_mask[0].ext_hdr.copy(),
        input_dataset=bp_inputs,
    )

    assert type(new_bp_mask) == corgidrp.data.BadPixelMap

    # check the bpmap can be pickled (for CTC operations)
    pickled = pickle.dumps(new_bp_mask)
    pickled_bpmap = pickle.loads(pickled)
    assert np.all((new_bp_mask.data == pickled_bpmap.data))

    new_dataset = correct_bad_pixels(dataset, new_bp_mask)

    assert type(new_dataset) == corgidrp.data.Dataset

    # Checking that NaN are only at the expected locations
    nan_data = np.argwhere(np.isnan(new_dataset.all_data[0]))
    for ii in nan_data[:, 0]:
        assert ii in col_cr_test or ii in col_bp_test
    for jj in nan_data[:, 1]:
        assert jj in row_cr_test or jj in row_bp_test

    # Checking that bad pixels are only at the expected locations
    replaced_pix = np.argwhere(new_dataset.all_dq[0] != 0)
    for ii in replaced_pix[:, 0]:
        assert ii in col_cr_test or ii in col_bp_test
    for jj in replaced_pix[:, 1]:
        assert jj in row_cr_test or jj in row_bp_test

    # Checking that DQ bit for replaced pixels is set to 1 (Big-Endian)
    for ii in replaced_pix[:, 0]:
        for jj in replaced_pix[:, 1]:
            # Only bad pixels
            if new_dataset.all_dq[0][ii][jj] != 0:
                assert np.unpackbits(new_dataset.all_dq[0][ii][jj].astype('uint8'))[6] == 1

    # Checking that bad pixels are at the expected locations
    bp_dq = np.where(new_dataset.all_dq[0] == 4)
    for ii in bp_dq[0]:
        assert ii in col_bp_test
    for jj in bp_dq[1]:
        assert jj in row_bp_test

    # Checking that CR are at the expected locations
    cr_dq = np.where(new_dataset.all_dq[0] == 128)
    for ii in cr_dq[0]:
        assert ii in col_cr_test
    for jj in cr_dq[1]:
        assert jj in row_cr_test

    # Checking that coincident bad pixels and CR are at the expected locations
    bp_cr_dq = np.where(new_dataset.all_dq[0] == 132)
    for ii in bp_cr_dq[0]:
        assert ii in col_bp_test and ii in col_cr_test
    for jj in bp_cr_dq[1]:
        assert jj in row_bp_test and jj in row_cr_test

    # save and reload bad pixel map
    new_bp_mask.save(filedir=outputdir, filename="sim_bp_map_cal.fits")
    new_bp_mask_2 = BadPixelMap(os.path.join(outputdir, "sim_bp_map_cal.fits"))

    # check the bpmap can be pickled (for CTC operations)
    pickled = pickle.dumps(new_bp_mask_2)
    pickled_bpmap = pickle.loads(pickled)
    assert np.all((new_bp_mask_2.data == pickled_bpmap.data))

    print("UT passed")


def test_replace_bps_2d():
    """Test that the replace_bad_pixels correctly patches bad pixels, and
    the error array, and does not modify the dq array, given a uniform 2d data array.
    """
    # Create a clean dataset with constant values in data & err
    input_dataset_clean, _ = mocks.create_psfsub_dataset(2, 0, [0, 0], data_shape=[30, 20])
    input_dataset_clean.all_data[:, :, :] = constant
    input_dataset_clean.all_err[:, :, :, :] = constant

    # Flag some bad pixels and assign erroneous values in data
    input_dataset_bad = input_dataset_clean.copy()

    # Pixel on the edge
    input_dataset_bad.all_dq[0, 0, 1] = 1
    input_dataset_bad.all_data[0, 0, 1] = 100.
    input_dataset_bad.all_err[0, :, 0, 1] = 100.

    # Pixel near the middle
    input_dataset_bad.all_dq[1, 9, 9] = 1
    input_dataset_bad.all_data[1, 9, 9] = 100.
    input_dataset_bad.all_err[1, :, 9, 9] = 100.

    # Patch of 4 pixels
    input_dataset_bad.all_dq[1, 15:17, 15:17] = 1
    input_dataset_bad.all_data[1, 15:17, 15:17] = 100.
    input_dataset_bad.all_err[1, :, 15:17, 15:17] = 100.

    # Run bad pixel cleaning
    cleaned_dataset = replace_bad_pixels(input_dataset_bad)

    if not cleaned_dataset.all_data == pytest.approx(input_dataset_clean.all_data):
        raise Exception("Cleaned data array does not match input data array for 2D uniform data.")
    if not cleaned_dataset.all_err == pytest.approx(input_dataset_clean.all_err):
        raise Exception("Cleaned error array does not match input error array for 2D uniform data.")
    if not cleaned_dataset.all_dq == pytest.approx(input_dataset_bad.all_dq):
        raise Exception("Output DQ array does not match input DQ array for 2D uniform data.")


def test_replace_bps_3d():
    """Test that the replace_bad_pixels correctly patches bad pixels, and
    the error array, and does not modify the dq array, given a uniform 3d data array."""
    # Create a clean dataset with constant values in data & err
    input_dataset_clean, _ = mocks.create_psfsub_dataset(2, 0, [0, 0], data_shape=[3, 30, 20])
    input_dataset_clean.all_data[:, :, :, :] = constant
    input_dataset_clean.all_err[:, :, :, :, :] = constant

    # Flag some bad pixels and assign erroneous values in data
    input_dataset_bad = input_dataset_clean.copy()

    # Pixel on the edge
    input_dataset_bad.all_dq[0, 2, 0, 1] = 1
    input_dataset_bad.all_data[0, 2, 0, 1] = 100.
    input_dataset_bad.all_err[0, :, 2, 0, 1] = 100.

    # Pixel near the middle
    input_dataset_bad.all_dq[1, 2, 9, 9] = 1
    input_dataset_bad.all_data[1, 2, 9, 9] = 100.
    input_dataset_bad.all_err[1, :, 2, 9, 9] = 100.

    # Run bad pixel cleaning
    cleaned_dataset = replace_bad_pixels(input_dataset_bad)

    if not cleaned_dataset.all_data == pytest.approx(input_dataset_clean.all_data):
        raise Exception("Cleaned data array does not match input data array for 3D uniform data.")
    if not cleaned_dataset.all_err == pytest.approx(input_dataset_clean.all_err):
        raise Exception("Cleaned error array does not match input error array for 3D uniform data.")
    if not cleaned_dataset.all_dq == pytest.approx(input_dataset_bad.all_dq):
        raise Exception("Output DQ array does not match input DQ array for 3D uniform data.")


def test_replace_bps_nonuniform():
    """Test that the replace_bad_pixels correctly patches bad pixels, and
    the error array, and does not modify the dq array, given a nonuniform (linear gradient)
    2d data array."""
    # Create a clean dataset with constant values in data & err
    input_dataset_clean, _ = mocks.create_psfsub_dataset(2, 0, [0, 0], data_shape=[30, 20])

    input_dataset_clean.all_data[:, :, :] = xgradient
    input_dataset_clean.all_err[:, :, :, :] = constant

    # Add bad pixel below dq threshold which we won't change
    input_dataset_clean.all_dq[1, -1, -1] = 0.1
    input_dataset_clean.all_data[1, -1, -1] = 50

    # Flag some bad pixels and assign erroneous values in data
    input_dataset_bad = input_dataset_clean.copy()

    # Pixel on the edge
    input_dataset_bad.all_dq[0, 0, 1] = 1
    input_dataset_bad.all_data[0, 0, 1] = 100.
    input_dataset_bad.all_err[0, :, 0, 1] = 100.

    # Pixel near the middle
    input_dataset_bad.all_dq[1, 9, 9] = 1
    input_dataset_bad.all_data[1, 9, 9] = 100.
    input_dataset_bad.all_err[1, :, 9, 9] = 100.

    # Another bad pixel
    input_dataset_bad.all_dq[1, 15, 15] = 1
    input_dataset_bad.all_data[1, 15, 15] = 100.
    input_dataset_bad.all_err[1, :, 15, 15] = 100.

    # Run bad pixel cleaning
    cleaned_dataset = replace_bad_pixels(input_dataset_bad)

    # for f,frame in enumerate(input_dataset_bad):
    #     import matplotlib.pyplot as plt
    #     fig,ax = plt.subplots(1,2,figsize=[10,5])
    #     ax[0].imshow(frame.data,vmin=0,vmax=30)
    #     ax[0].set_title('Input Data')

    #     ax[1].imshow(cleaned_dataset[f].data,vmin=0,vmax=30)
    #     ax[1].set_title('Cleaned Data')

    if not cleaned_dataset.all_data == pytest.approx(input_dataset_clean.all_data):
        raise Exception("Cleaned data array does not match input data array for 2D nonuniform data.")
    if not cleaned_dataset.all_err == pytest.approx(input_dataset_clean.all_err):
        raise Exception("Cleaned error array does not match input error array for 2D nonuniform data.")
    if not cleaned_dataset.all_dq == pytest.approx(input_dataset_bad.all_dq):
        raise Exception("Output DQ array does not match input DQ array for 2D nonuniform data.")



def test_replace_bps_pol_4frames():
    """Test that the replace_bad_pixels correctly patches bad pixels, and
    the error array, and does not modify the dq array, given a uniform pol data array.
    """

    # test this w/ 4 frames
    input_dataset_pol = mocks.create_mock_polarization_l3_dataset(image_size=64)


    # Set to uniform constant values
    input_dataset_clean = input_dataset_pol.copy()
    input_dataset_clean.all_data[:, :, :, :] = constant
    input_dataset_clean.all_err[:, :, :, :, :] = constant

    # Flag some bad pixels and assign erroneous values in data
    input_dataset_bad = input_dataset_clean.copy()

    # Pixel on the edge of first pol state
    input_dataset_bad.all_dq[0, 0, 0, 1] = 1
    input_dataset_bad.all_data[0, 0, 0, 1] = 100.
    input_dataset_bad.all_err[0, :, 0, 0, 1] = 100.

    # Pixel near the middle of second pol state
    input_dataset_bad.all_dq[0, 1, 9, 9] = 1
    input_dataset_bad.all_data[0, 1, 9, 9] = 100.
    input_dataset_bad.all_err[0, :, 1, 9, 9] = 100.

    # Patch of 4 pixels in third frame,  second pol state
    input_dataset_bad.all_dq[2, 1, 15:17, 15:17] = 1
    input_dataset_bad.all_data[2, 1, 15:17, 15:17] = 100.
    input_dataset_bad.all_err[2, :, 1, 15:17, 15:17] = 100.

    # pixel on edge of second frame, first pol state
    input_dataset_bad.all_dq[1, 0, 0, 1] = 1
    input_dataset_bad.all_data[1, 0, 0, 1] = 100.
    input_dataset_bad.all_err[1, :, 0, 0, 1] = 100.

    # Run bad pixel cleaning
    cleaned_dataset = replace_bad_pixels(input_dataset_bad)

    if not cleaned_dataset.all_data == pytest.approx(input_dataset_clean.all_data):
        raise Exception("Cleaned data array does not match input data array for pol uniform data.")
    if not cleaned_dataset.all_err == pytest.approx(input_dataset_clean.all_err):
        raise Exception("Cleaned error array does not match input error array for pol uniform data.")
    if not cleaned_dataset.all_dq == pytest.approx(input_dataset_bad.all_dq):
        raise Exception("Output DQ array does not match input DQ array for pol uniform data.")


@pytest.mark.parametrize("vectorized_threshold", [1.0, 0.0], ids=["sparse", "vectorized"])
@pytest.mark.parametrize("fill_value", [0, -1.0])
def test_replace_bps_fill_value(vectorized_threshold, fill_value):
    """Use the fill value only where a bad-pixel patch cannot be interpolated.

    Args:
        vectorized_threshold (float): Threshold selecting the interpolation path.
        fill_value (float): Fallback value for the unsupported center pixel.
    """
    image_data = np.ones((7, 7))
    image_dq = np.zeros((7, 7), dtype=np.uint16)
    image_dq[2:5, 2:5] = 128
    pri_hdr, ext_hdr, _, _ = mocks.create_default_L3_headers()
    input_dataset = Dataset([Image(image_data, pri_hdr=pri_hdr, ext_hdr=ext_hdr,
                                   err=image_data.copy(), dq=image_dq)])

    cleaned_dataset = replace_bad_pixels(input_dataset, fill_value=fill_value,
                                         vectorized_threshold=vectorized_threshold)

    # The patch border has good neighbors; only its center needs the fallback.
    expected = np.ones((7, 7))
    expected[3, 3] = fill_value
    np.testing.assert_array_equal(cleaned_dataset[0].data, expected)
    np.testing.assert_array_equal(cleaned_dataset[0].err[0], expected)
    np.testing.assert_array_equal(cleaned_dataset[0].dq, image_dq)
    np.testing.assert_array_equal(input_dataset[0].data, np.ones((7, 7)))
    np.testing.assert_array_equal(input_dataset[0].err[0], np.ones((7, 7)))
    assert np.isfinite(map_coordinates(cleaned_dataset[0].data, np.indices((7, 7)))).all()


@pytest.mark.parametrize("vectorized_threshold", [1.0, 0.0], ids=["sparse", "vectorized"])
def test_replace_bps_temporal(monkeypatch, vectorized_threshold):
    """Use eligible donors at the same pixel and fall back per ERR layer.

    Args:
        monkeypatch (pytest.MonkeyPatch): Enable individual error layers.
        vectorized_threshold (float): Select the spatial fallback path.
    """
    monkeypatch.setattr(corgidrp, "track_individual_errors", True)
    pri, ext, _, _ = mocks.create_default_L3_headers()
    frame = Image(np.full((3, 3), 10.), pri, ext, err=np.ones((2, 3, 3)))
    stack = Dataset([frame.copy() for _ in range(11)])

    # Exactly five valid donors remain with median 6, distinct from the
    # spatial median (10) and the temporal mean (24).
    stack.all_data[:, 1, 1] = [900, 2, 900, 4, 6, 900, 8, 100, 900, np.nan, 900]
    stack[0].dq[1, 1] = 128
    stack[2].pri_hdr["VISITID"] = "other"
    stack[5].ext_hdr["EXPTIME"] *= 2
    stack[8].ext_hdr["SATSPOTS"] = 1
    stack[10].dq[1, 1] = 4  # Below the repair threshold but still excluded as a donor.
    stack.all_err[:, 0, 1, 1] = [90, 3, 90, 5, 7, 90, 9, 11, 90, 90, 90]
    stack.all_err[:, 1, 1, 1] = 20
    stack[1].err[1, 1, 1] = np.nan  # Only four donors for this layer.
    original = stack.copy()

    result = replace_bad_pixels(stack, method="temporal", dq_thresh=128,
                                vectorized_threshold=vectorized_threshold)

    assert result[0].data[1, 1] == 6
    np.testing.assert_array_equal(result[0].err[:, 1, 1], [7, 1])
    assert result[10].data[1, 1] == 900
    np.testing.assert_array_equal(result.all_dq, original.all_dq)
    np.testing.assert_array_equal(stack.all_data, original.all_data)
    np.testing.assert_array_equal(stack.all_err, original.all_err)


def test_replace_bps_temporal_fallback():
    """Keep beams separate and never use repaired neighbors for spatial fallback."""
    pri, ext, _, _ = mocks.create_default_L3_headers()
    frame = Image(np.ones((2, 5, 5)), pri, ext)
    stack = Dataset([frame.copy() for _ in range(4)])
    stack.all_data[1:, 0] = 20
    stack.all_data[1:, 1] = 30
    stack[0].dq[:, 1:4, 1:4] = 128
    stack.all_dq[:, :, 2, 2] = 1  # Permanent defect in both beams.
    stack[3].ext_hdr["SATSPOTS"] = 1
    stack[3].data[0] = 40
    stack[3].dq[0, 0, 0] = 128

    result = replace_bad_pixels(stack, method="temporal", min_donors=2, fill_value=-1)

    np.testing.assert_array_equal(result[0].data[:, 1, 1], [20, 30])
    np.testing.assert_array_equal(result[0].data[:, 2, 2], [-1, -1])
    assert result[1].data[0, 2, 2] == 20  # Spatial neighbors available.
    assert result[3].data[0, 0, 0] == 40  # Satellite frame uses its own neighbors.


def test_replace_bps_unflagged_nans():
    """Default to zero for pre-existing NaNs when no pixels are DQ-flagged."""
    pri_hdr, ext_hdr, _, _ = mocks.create_default_L3_headers()
    image_data = np.ones((3, 3))
    image_data[1, 1] = np.nan
    input_dataset = Dataset([Image(image_data, pri_hdr=pri_hdr, ext_hdr=ext_hdr,
                                   err=image_data.copy())])

    cleaned_dataset = replace_bad_pixels(input_dataset)

    expected = np.ones((3, 3))
    expected[1, 1] = 0
    np.testing.assert_array_equal(cleaned_dataset[0].data, expected)
    np.testing.assert_array_equal(cleaned_dataset[0].err[0], expected)
    assert not cleaned_dataset.all_dq.any()



if __name__ == '__main__':
    test_bad_pixels()
    test_replace_bps_2d()
    test_replace_bps_3d()
    test_replace_bps_nonuniform()
    test_replace_bps_pol_4frames()
