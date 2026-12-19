import rasterio
import numpy as np

def combine_rasters(raster1, raster2, output, raster3 = None):
    """combine two rasters with nodata and 1s as values into a single raster"""
    with rasterio.open(raster1) as src1, rasterio.open(raster2) as src2:
        profile = src1.profile
        nd1 = src1.nodata
        nd2 = src2.nodata
        arr1 = src1.read()[0, :, :]
        arr2 = src2.read()[0, :, :]

        if raster3 is not None:
            with rasterio.open(raster3) as src3:
                nd3 = src3.nodata
                arr3 = src3.read()[0, :, :]
            combined = np.where((arr1 == 1) | (arr2 == 1) | (arr3 == 1), 1, nd1)
        else:
            combined = np.where((arr1 == 1) | (arr2 == 1), 1, nd1)

    with rasterio.open(output, 'w', **profile) as dst:
        dst.write(combined, 1)

    return combined


def combine_arrays(array1, array2, array3 = None):
    if array3 is not None:
        combined = np.where((array1 == 1) | (array2 == 1) | (array3 == 1), 1, 0)
    else:
        combined = np.where((array1 == 1) | (array2 == 1), 1, 0)

    return combined


def threshold_raster(raster, threshold, output):
    """threshold a raster with nodata and values into a binary raster"""
    with rasterio.open(raster) as src:
        profile = src.profile
        nd = src.nodata
        arr = src.read()[0, :, :]

        thresholded = np.where(arr >= threshold, 1, nd)

    with rasterio.open(output, 'w', **profile) as dst:
        dst.write(thresholded, 1)

    return thresholded


def combine_array_raster(array, raster, output):
    with rasterio.open(raster) as src:
        profile = src.profile
        nd = src.nodata
        arr = src.read()[0, :, :]

        combined = np.where((array == 1) | (arr == 1), 1, nd)

    with rasterio.open(output, 'w', **profile) as dst:
        dst.write(combined, 1)

    return combined, nd


# prefix = '/mnt/c/Users/jtgil/Bitterroot/Woods/Connectivity'
# combine_rasters(
#     prefix + '/hsca.tif',
#     prefix + '/connected_sources.tif',
#     prefix + '/connected_hillslopes.tif',
#     prefix + '/debris_flow.tif'
# )