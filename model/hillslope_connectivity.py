import argparse
import json
import os
import rasterio
import numpy as np
import random
from tqdm import tqdm
from math import tan, atan, pi, sin, cos, exp
from utils.raster_ops import combine_rasters, threshold_raster, combine_array_raster, combine_arrays

def rockfall(dem_in, slope_in, dest_raster, slope_thresh, divergence, persistence, mu_s):

    max_slope = 50 * pi / 180  # fixed rn
    slope_thresh = slope_thresh * pi / 180

    with rasterio.open(dem_in) as dem_src:
        meta = dem_src.profile
        nd = dem_src.nodata

        dist_str = dem_src.res[0]
        dist_diag = np.sqrt(dem_src.res[0]**2 + dem_src.res[1]**2)

        dem_array = dem_src.read()[0, :, :]
        rf_array = np.full(dem_array.shape, nd)  # array to store cells where rockfall ends up
        conn_array = np.full(dem_array.shape, nd)  # array to store connected rockfall source cells

    with rasterio.open(slope_in) as slope_src:
        slope_array = slope_src.read()[0, :, :]

    with rasterio.open(dest_raster) as dest_src:
        dest_array = dest_src.read()[0, :, :]

    if slope_array.shape != dem_array.shape:
        raise Exception('DEM and slope rasters have different shape')
    if dest_array.shape != dem_array.shape:
        raise Exception('DEM and sediment destination rasters have different shape')

    dists_dict = {1: dist_diag, 2: dist_str, 3: dist_diag, 4: dist_str, 5: dist_str, 6: dist_diag, 7: dist_str, 8: dist_diag}

    indices = np.argwhere(slope_array >= 50)
    for row, col in tqdm(indices):
        r = int(row)
        c = int(col)
        if slope_array[r, c] >= 50:  # hard coded but should be param...
            print(f'generating rockfall at cell {[r, c]}')
            iter = 1
            while iter <= 5:
                rf_array[r, c] = 0  # set source nodes to 0

                # random walk to next cell
                velocity = 10000
                falling = True
                outside = False
                init_elev = dem_array[r, c]
                prev_flow_dir = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}
                row, col = r, c
                while velocity > 0:
                    if dem_array[row, col] == nd:
                        outside = True
                        iter += 1
                        break

                    try:
                        slopes = {
                            1: (dem_array[row,col]-dem_array[row+1,col-1])/dist_diag if dem_array[row+1,col-1] != nd else 0,
                            2: (dem_array[row,col]-dem_array[row+1,col])/dist_str if dem_array[row+1,col] != nd else 0,
                            3: (dem_array[row,col]-dem_array[row+1,col+1])/dist_diag if dem_array[row+1,col+1] != nd else 0,
                            4: (dem_array[row,col]-dem_array[row,col-1])/dist_str if dem_array[row,col-1] != nd else 0,
                            5: (dem_array[row,col]-dem_array[row,col+1])/dist_str if dem_array[row,col+1] != nd else 0,
                            6: (dem_array[row,col]-dem_array[row-1,col-1])/dist_diag if dem_array[row-1,col-1] != nd else 0,
                            7: (dem_array[row,col]-dem_array[row-1,col])/dist_str if dem_array[row-1,col] != nd else 0,
                            8: (dem_array[row,col]-dem_array[row-1,col+1])/dist_diag if dem_array[row-1,col+1] != nd else 0
                        }
                    except Exception as ex:
                        print(ex)
                        print('rockfall path exiting raster extents')
                        break

                    if max(slopes.values()) <= 0:
                        iter += 1
                        break
                    gamma_i = {key: max(0, val/tan(slope_thresh)) for key, val in slopes.items()}
                    gamma_max = max(gamma_i.values())
                    if 0 < gamma_max <= 1:
                        n_i = {key: 1 if val >= gamma_max**divergence else 0 for key, val in gamma_i.items()}
                    elif gamma_max > 1:
                        n_i = {key: 0 if val != gamma_max else 1 for key, val in gamma_i.items()}
                    sub_slopes = {key: slope if n_i[key] != 0 else 0 for key, slope in slopes.items()}
                    persists = False
                    for key, val in prev_flow_dir.items():
                        if val == 1:
                            if n_i[key] != 0:
                                persists = True
                    if persists:
                        p_i = {key: val * persistence / sum(sub_slopes.values()) for key, val in sub_slopes.items()}
                    else:
                        p_i = {key: val / sum(sub_slopes.values()) for key, val in sub_slopes.items()}

                    direction = random.choices(list(p_i.keys()), list(p_i.values()))[0]
                    new_row_col = {
                        1: [row + 1, col - 1],
                        2: [row + 1, col],
                        3: [row + 1, col + 1],
                        4: [row, col - 1],
                        5: [row, col + 1],
                        6: [row - 1, col - 1],
                        7: [row - 1, col],
                        8: [row - 1, col + 1]
                    }
                    h_dict = {key: dem_array[row, col] - dem_array[new_row_col[key][0], new_row_col[key][1]] for key in new_row_col.keys()}
                    h = h_dict[direction]
                    h_f = init_elev - dem_array[new_row_col[direction][0], new_row_col[direction][1]]

                    if falling is True and sub_slopes[direction] >= max_slope:
                        v_i = np.sqrt(2*9.81*h_f)
                    elif falling is True and sub_slopes[direction] < max_slope:
                        v_i = np.sqrt(2*9.81*h_f) - 0.75 * np.sqrt(2*9.81*h_f)
                        falling = False
                    else:
                        v_i = np.sqrt(velocity**2 + 2*9.81*(h - mu_s * dists_dict[direction]))

                    velocity = v_i
                    # print(f'velocity: {velocity}')
                    prev_flow_dir = {key: 0 if key != direction else 1 for key in p_i.keys()}
                    row = new_row_col[direction][0]
                    col = new_row_col[direction][1]

                if outside:
                    rf_array[row, col] = nd
                else:
                    if rf_array[row, col] == nd:
                        rf_array[row, col] = 1
                    else:
                        rf_array[row, col] = rf_array[row, col] + 1
                    if dest_array[row, col] == 1:
                        conn_array[r, c] = 1
                iter += 1

    with rasterio.open(os.path.join(os.path.dirname(dem_in), 'rockfall_deposits.tif'), 'w', **meta) as dst:
        dst.write(rf_array, 1)

    with rasterio.open(os.path.join(os.path.dirname(dem_in), 'rockfall_sources.tif'), 'w', **meta) as dst2:
        dst2.write(conn_array, 1)

    return conn_array


def next_row_col(fd_val, row, col, processed):

    if 15 * pi / 8 < fd_val <= pi / 8:
        r = row
        c = col + 1
    elif pi / 8 < fd_val <= 3 * pi / 8:
        r = row - 1
        c = col + 1
    elif 3 * pi / 8 < fd_val <= 5 * pi / 8:
        r = row - 1
        c = col
    elif 5 * pi / 8 < fd_val <= 7 * pi / 8:
        r = row - 1
        c = col - 1
    elif 7 * pi / 8 < fd_val <= 9 * pi / 8:
        r = row
        c = col - 1
    elif 9 * pi / 8 < fd_val <= 11 * pi / 8:
        r = row + 1
        c = col - 1
    elif 11 * pi / 8 < fd_val <= 13 * pi / 8:
        r = row + 1
        c = col
    else:
        r = row + 1
        c = col + 1

    while (r, c) in processed:
        fd_val += pi/8
        if 15 * pi / 8 < fd_val <= pi / 8:
            r = row
            c = col + 1
        elif pi / 8 < fd_val <= 3 * pi / 8:
            r = row - 1
            c = col + 1
        elif 3 * pi / 8 < fd_val <= 5 * pi / 8:
            r = row - 1
            c = col
        elif 5 * pi / 8 < fd_val <= 7 * pi / 8:
            r = row - 1
            c = col - 1
        elif 7 * pi / 8 < fd_val <= 9 * pi / 8:
            r = row
            c = col - 1
        elif 9 * pi / 8 < fd_val <= 11 * pi / 8:
            r = row + 1
            c = col - 1
        elif 11 * pi / 8 < fd_val <= 13 * pi / 8:
            r = row + 1
            c = col
        else:
            r = row + 1
            c = col + 1

    return r, c


def df_source_cells(slope_array, da_array, fd_array, fd_nodata, chan_array):

    source_array = np.zeros(slope_array.shape)
    print('finding sources')
    for row in tqdm(range(slope_array.shape[0])):
        for col in range(slope_array.shape[1]):
            if tan(slope_array[row, col]*180/pi) * 100 > 0:
                crit_da = 4.3 * (tan(slope_array[row, col]*pi/180) * 100) ** -1.3
                try:
                    if da_array[row, col] > crit_da and chan_array[row, col] != 1:
                        source_array[row, col] = 1
                except IndexError:
                    pass

    # filter out cells downstream of other cells
    print('filtering sources (first pass)')
    indices = np.argwhere(source_array == 1)
    for row, col in tqdm(indices):
        row = int(row)
        col = int(col)
        if source_array[row, col] == 1:
            processed = set([(row, col)])
            next_r, next_c = next_row_col(fd_array[row, col], row, col, processed)
            try:
                while chan_array[next_r, next_c] != 1 and fd_array[next_r, next_c] != fd_nodata:
                    if source_array[next_r, next_c] == 1:
                        source_array[next_r, next_c] = 0

                    r, c = next_r, next_c
                    next_r, next_c = next_row_col(fd_array[r, c], r, c, processed)
                    processed.add((next_r, next_c))
            except IndexError:
                pass
    print('filtering sources (second pass)')
    indices = np.argwhere(source_array == 1)
    for row, col in tqdm(indices):
        row = int(row)
        col = int(col)
        if source_array[row, col] == 1:
            processed = set([(row, col)])
            next_r, next_c = next_row_col(fd_array[row, col], row, col, processed)
            try:
                while chan_array[next_r, next_c] != 1 and fd_array[next_r, next_c] != fd_nodata:
                        if len(processed) > 3:
                            if source_array[next_r, next_c] == 1:
                                source_array[next_r, next_c] = 0
                            if source_array[next_r, next_c+1] == 1:
                                source_array[next_r, next_c+1] = 0
                            if source_array[next_r-1, next_c+1] == 1:
                                source_array[next_r-1, next_c+1] = 0
                            if source_array[next_r-1, next_c] == 1:
                                source_array[next_r - 1, next_c] = 0
                            if source_array[next_r-1, next_c-1] == 1:
                                source_array[next_r - 1, next_c - 1] = 0
                            if source_array[next_r, next_c-1] == 1:
                                source_array[next_r, next_c - 1] = 0
                            if source_array[next_r+1, next_c-1] == 1:
                                source_array[next_r + 1, next_c - 1] = 0
                            if source_array[next_r + 1, next_c] == 1:
                                source_array[next_r + 1, next_c] = 0
                            if source_array[next_r + 1, next_c + 1] == 1:
                                source_array[next_r + 1, next_c + 1] = 0

                        r, c = next_r, next_c
                        next_r, next_c = next_row_col(fd_array[r, c], r, c, processed)
                        processed.add((next_r, next_c))
            except IndexError:
                pass

    return source_array


def debris_flow(dem_in, slope_in, fd_in, da_in, chan_in, slope_thresh, divergence, persistence, m_d):

    slope_thresh = slope_thresh * pi / 180

    with rasterio.open(dem_in) as dem_src:
        profile = dem_src.profile
        dist_str = dem_src.res[0]
        dist_diag = np.sqrt(dem_src.res[0] ** 2 + dem_src.res[1] ** 2)
        # profile.update(
        #     dtype=rasterio.uint8,
        #     count=1,
        #     compress='lzw')
        nd = dem_src.nodata
        dem_arr = dem_src.read()[0, :, :]
        df_arr = np.full(dem_arr.shape, nd)

    with rasterio.open(slope_in) as slope_src, rasterio.open(fd_in) as fd_src, rasterio.open(da_in) as da_src, rasterio.open(chan_in) as chan_src:
        slope_arr = slope_src.read()[0, :, :]
        fd_arr = fd_src.read()[0, :, :]
        fd_nd = fd_src.nodata
        da_arr = da_src.read()[0, :, :]
        chan_arr = chan_src.read()[0, :, :]

    if dem_arr.shape != slope_arr.shape or dem_arr.shape != fd_arr.shape or dem_arr.shape != da_arr.shape:
        raise Exception('Input rasters must have same shape')

    dists_dict = {1: dist_diag, 2: dist_str, 3: dist_diag, 4: dist_str, 5: dist_str, 6: dist_diag, 7: dist_str,
                  8: dist_diag}

    source_cells = df_source_cells(slope_arr, da_arr, fd_arr, fd_nd, chan_arr)
    # print('copying to new array')
    # sc = np.full(source_cells.shape, nd)
    # for row in range(source_cells.shape[0]):
    #     for col in range(source_cells.shape[1]):
    #         if source_cells[row, col] == 1:
    #             sc[row, col] = 1

    # delete later
    # with rasterio.open(os.path.join(os.path.dirname(dem), 'df_head.tif'), 'w', **profile) as dst:
    #     dst.write(sc.astype(rasterio.uint8), 1)

    indices = np.argwhere(source_cells == 1)
    # for r in range(source_cells.shape[0]):
    #     for c in range(source_cells.shape[1]):
    for row, col in indices:
        r = int(row)
        c = int(col)
            # if source_cells[r, c] == 1:
        print(f'generating debris flow at {[r, c]}')
        iter = 1
        while iter <= 5:
            processed = set([(r, c)])
            connected = False
            # df_arr[r, c] = 1

            # random walk to next cell
            velocity = 0.001
            prev_flow_dir = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}
            row, col = r, c
            while velocity > 0:
                if dem_arr[row, col] == nd or fd_arr[row, col] == fd_nd:
                    velocity = 0
                    iter = 10
                    break

                slopes = {
                    1: (dem_arr[row, col] - dem_arr[row + 1, col - 1]) / dist_diag if dem_arr[
                                                                                                row + 1, col - 1] != nd else 0,
                    2: (dem_arr[row, col] - dem_arr[row + 1, col]) / dist_str if dem_arr[
                                                                                            row + 1, col] != nd else 0,
                    3: (dem_arr[row, col] - dem_arr[row + 1, col + 1]) / dist_diag if dem_arr[
                                                                                                row + 1, col + 1] != nd else 0,
                    4: (dem_arr[row, col] - dem_arr[row, col - 1]) / dist_str if dem_arr[
                                                                                            row, col - 1] != nd else 0,
                    5: (dem_arr[row, col] - dem_arr[row, col + 1]) / dist_str if dem_arr[
                                                                                            row, col + 1] != nd else 0,
                    6: (dem_arr[row, col] - dem_arr[row - 1, col - 1]) / dist_diag if dem_arr[
                                                                                                row - 1, col - 1] != nd else 0,
                    7: (dem_arr[row, col] - dem_arr[row - 1, col]) / dist_str if dem_arr[
                                                                                            row - 1, col] != nd else 0,
                    8: (dem_arr[row, col] - dem_arr[row - 1, col + 1]) / dist_diag if dem_arr[
                                                                                                row - 1, col + 1] != nd else 0
                }
                if max(slopes.values()) <= 0:
                    for key, val in slopes.items():
                        if val == 0:
                            slopes[key] = 0.001
                gamma_i = {key: max(0, val / tan(slope_thresh)) for key, val in slopes.items()}
                gamma_max = max(gamma_i.values())
                if 0 < gamma_max <= 1:
                    n_i = {key: 1 if val >= gamma_max ** divergence else 0 for key, val in gamma_i.items()}
                elif gamma_max > 1:
                    n_i = {key: 0 if val != gamma_max else 1 for key, val in gamma_i.items()}
                sub_slopes = {key: slope if n_i[key] != 0 else 0 for key, slope in slopes.items()}
                persists = False
                for key, val in prev_flow_dir.items():
                    if val == 1:
                        if n_i[key] != 0:
                            persists = True
                if persists:
                    p_i = {key: val * persistence / sum(sub_slopes.values()) for key, val in sub_slopes.items()}
                else:
                    p_i = {key: val / sum(sub_slopes.values()) for key, val in sub_slopes.items()}

                direction = random.choices(list(p_i.keys()), list(p_i.values()))[0]
                new_row_col = {
                    1: [row + 1, col - 1],
                    2: [row + 1, col],
                    3: [row + 1, col + 1],
                    4: [row, col - 1],
                    5: [row, col + 1],
                    6: [row - 1, col - 1],
                    7: [row - 1, col],
                    8: [row - 1, col + 1]
                }

                area = {1: da_arr[new_row_col[1][0], new_row_col[1][1]], 2: da_arr[new_row_col[2][0], new_row_col[2][1]], 3: da_arr[new_row_col[3][0], new_row_col[3][1]],
                                    4: da_arr[new_row_col[4][0], new_row_col[4][1]], 5: da_arr[row, col], 6: da_arr[new_row_col[5][0], new_row_col[5][1]],
                                    7: da_arr[new_row_col[6][0], new_row_col[6][1]], 8: da_arr[new_row_col[7][0], new_row_col[7][1]], 9: da_arr[new_row_col[8][0], new_row_col[8][1]]}
                mu_i = 0.13 * (max(area.values())*1000000)**-0.4
                #mu_i = 1e-10
                s_percent = slopes[direction]
                s_rad = atan(s_percent)
                slope_len = np.sqrt((dem_arr[r, c] - dem_arr[new_row_col[direction][0], new_row_col[direction][1]])**2 + dists_dict[direction]**2)
                alpha_i = 9.81*(sin(s_rad) - mu_i*cos(s_rad))
                beta_i = (-2 * slope_len) / m_d
                velocity_squared = alpha_i * m_d * (1 - exp(beta_i)) + velocity**2*exp(beta_i)
                if not np.isfinite(velocity_squared):
                    raise ValueError(f'Non-finite debris-flow velocity at cell {(row, col)}')
                if velocity_squared < 0:
                    velocity = 0
                    break

                velocity = np.sqrt(velocity_squared)
                prev_flow_dir = {key: 0 if key != direction else 1 for key in p_i.keys()}
                processed.add((row, col))
                row = new_row_col[direction][0]
                col = new_row_col[direction][1]
                # df_arr[row, col] = 1

                # if the debris flow reaches a previously processed cell, stop it
                if (row, col) in processed:
                    velocity = 0
                    break

                if chan_arr[row, col] == 1:
                    connected = True
                    velocity = 0

            for path_row, path_col in processed:
                if connected:
                    df_arr[path_row, path_col] = 1
                elif df_arr[path_row, path_col] != 1:
                    df_arr[path_row, path_col] = 0

            iter += 1

    with rasterio.open(os.path.join(os.path.dirname(fd_in), 'debris_flow.tif'), 'w', **profile) as dst:
        dst.write(df_arr, 1)

    return df_arr


def hsca(slope_arr, flow_dir, dest_arr, dest_nd):

    with rasterio.open(flow_dir) as src:
        profile = src.profile
        nd = src.nodata
        hsca_array = np.full(slope_arr.shape, nd)
        fd_arr = src.read()[0, :, :]
        fd_nd = src.nodata

    # processed = []
    indices = np.argwhere(slope_arr == 1)
    # for row in tqdm(range(1, slope_arr.shape[0]-1)):
    #     for col in range(1, slope_arr.shape[1]-1):
    for r, c in tqdm(indices):
        row = int(r)
        col = int(c)
        if slope_arr[row, col] == 1:
            subprocessed = set([(row, col)])
            next_r, next_c = next_row_col(fd_arr[row, col], row, col, subprocessed)
            try:
                while slope_arr[next_r, next_c] == 1 and dest_arr[next_r, next_c] == dest_nd and fd_arr[next_r, next_c] != fd_nd:
                    if (next_r, next_c) not in subprocessed:
                        subprocessed.add((next_r, next_c))
                        next_r, next_c = next_row_col(fd_arr[next_r, next_c], next_r, next_c, subprocessed)
                    else:
                        break
                if dest_arr[next_r, next_c] == 1 or hsca_array[next_r, next_c] == 1:
                    for coords in subprocessed:
                        hsca_array[coords[0], coords[1]] = 1
                else:
                    for coords in subprocessed:
                        hsca_array[coords[0], coords[1]] = 0
                # for coords in subprocessed:
                #     processed.append(coords)
            except Exception as ex:
                print(ex)
                continue

    with rasterio.open(os.path.join(os.path.dirname(flow_dir), 'hsca.tif'), 'w', **profile) as dst:
        dst.write(hsca_array, 1)

    return hsca_array


def hs_channel_connectivity(slope_arr, flow_dir, channel):  # channel should be raster with pixel value = id
    out_vals = {}
    # out_area = {}
    with rasterio.open(flow_dir) as fd_src, rasterio.open(channel) as dest_src:
        profile = fd_src.profile
        xres = fd_src.transform[0]
        yres = fd_src.transform[4]
        nd = fd_src.nodata
        out_array = np.full(slope_arr.shape, nd)
        fd_arr = fd_src.read()[0, :, :]
        fd_nd = fd_src.nodata
        dest_arr = dest_src.read()[0, :, :]
        dest_nd = dest_src.nodata

    # processed = []
    indices = np.argwhere(slope_arr == 1)
    for r, c in tqdm(indices):
        row = int(r)
        col = int(c)
    # for row in tqdm(range(1, slope_arr.shape[0]-1)):
    #     for col in range(1, slope_arr.shape[1]-1):
        if slope_arr[row, col] == 1 and dest_arr[row, col] == dest_nd:
            subprocessed = set([(row, col)])
            next_r, next_c = next_row_col(fd_arr[row, col], row, col, subprocessed)
            try:
                while dest_arr[next_r, next_c] == dest_nd and fd_arr[next_r, next_c] != fd_nd and out_array[next_r, next_c] == nd:
                    if out_array[next_r, next_c] == nd:
                        subprocessed.add((next_r, next_c))
                        next_r, next_c = next_row_col(fd_arr[next_r, next_c], next_r, next_c, subprocessed)
                    else:
                        break
                if dest_arr[next_r, next_c] != dest_nd or out_array[next_r, next_c] != nd:
                    assign_val = int(max(dest_arr[next_r, next_c], out_array[next_r, next_c]))
                    # for row, col in subprocessed:
                    out_array[row, col] = assign_val
                    if assign_val not in out_vals.keys():
                        out_vals[assign_val] = abs(xres) * abs(yres)
                    else:
                        out_vals[assign_val] += abs(xres) * abs(yres)
                # else:
                #     # for coords in subprocessed:
                #     out_array[row, col] = nd
                # for coords in subprocessed:
                #     processed.append(coords)
            except Exception as ex:
                print(ex)
                continue

    # for key, val in out_vals.items():
    #     if key is not None:
    #         out_area[str(int(key))] = val * abs(xres) * abs(yres)

    with rasterio.open(os.path.join(os.path.dirname(flow_dir), 'hillslope_conn.tif'), 'w', **profile) as dst:
        dst.write(out_array, 1)

    with open(os.path.join(os.path.dirname(flow_dir), 'connected_areas.json'), 'w') as jsondst:
        json.dump(out_vals, jsondst, indent=2)


def calculate_hillslope_connectivity(dem_in,
                                     slope_in,
                                     flow_dir_dinf,
                                     drain_area,
                                     channel_raster,
                                     df_slope_thresh,
                                     df_divergence,
                                     df_persistence,
                                     df_m_d,
                                     slope_transport_threshold,
                                     rockfall_slope_thresh,
                                     rockfall_divergence,
                                     rockfall_persistence,
                                     rockfall_mu_s,
                                     network_raster
                                     ):
    # Implement the calculation of hillslope connectivity here
    df_arr = debris_flow(dem_in, slope_in, flow_dir_dinf, drain_area, channel_raster, df_slope_thresh, df_divergence, df_persistence, df_m_d)
    slope_thresh_arr = threshold_raster(slope_in, slope_transport_threshold, os.path.join(os.path.dirname(slope_in), 'thresholded_slope.tif'))
    hsca_dest_arr, nodata = combine_array_raster(df_arr, channel_raster, os.path.join(os.path.dirname(channel_raster), 'hsca_dest.tif'))
    hsca_arr = hsca(slope_thresh_arr, flow_dir_dinf, hsca_dest_arr, nodata)
    rf_source_arr = rockfall(dem_in, slope_in, os.path.join(os.path.dirname(channel_raster), 'hsca_dest.tif'), rockfall_slope_thresh, rockfall_divergence, rockfall_persistence, rockfall_mu_s)
    connected_hillslopes = combine_arrays(df_arr, hsca_arr, rf_source_arr)
    hs_channel_connectivity(connected_hillslopes,
                            flow_dir_dinf,
                            network_raster)


def __main__():
    parser = argparse.ArgumentParser(description='Calculate hillslope connectivity')
    parser.add_argument('dem', help='Path to the DEM raster')
    parser.add_argument('slope', help='Path to the slope raster')
    parser.add_argument('flow_dir_dinf', help='Path to the D-infinity flow direction raster')
    parser.add_argument('drain_area', help='Path to the drainage area raster')
    parser.add_argument('channel_raster', help='Path to the channel (polygon) raster')
    parser.add_argument('df_slope_thresh', type=float, help='Debris flow slope threshold')
    parser.add_argument('df_divergence', type=float, help='Debris flow divergence')
    parser.add_argument('df_persistence', type=float, help='Debris flow persistence')
    parser.add_argument('df_m_d', type=float, help='Debris flow m_d parameter')
    parser.add_argument('slope_transport_threshold', type=float, help='Slope transport threshold')
    parser.add_argument('rockfall_slope_thresh', type=float, help='Rockfall slope threshold')
    parser.add_argument('rockfall_divergence', type=float, help='Rockfall divergence')
    parser.add_argument('rockfall_persistence', type=float, help='Rockfall persistence')
    parser.add_argument('rockfall_mu_s', type=float, help='Rockfall mu_s parameter')
    parser.add_argument('network_raster', help='Path to the network (polyline) raster')
    args = parser.parse_args()

    calculate_hillslope_connectivity(
        args.dem,
        args.slope,
        args.flow_dir_dinf,
        args.drain_area,
        args.channel_raster,
        args.df_slope_thresh,
        args.df_divergence,
        args.df_persistence,
        args.df_m_d,
        args.slope_transport_threshold,
        args.rockfall_slope_thresh,
        args.rockfall_divergence,
        args.rockfall_persistence,
        args.rockfall_mu_s,
        args.network_raster
    )

if __name__ == '__main__':
    __main__()

# dem = '/mnt/c/Users/jtgil/Bitterroot/DEMs/Woods/3m/Woods_DEM_3m.tif'
# slope = '/mnt/c/Users/jtgil/Bitterroot/DEMs/Woods/3m/Slope_3m.tif'
# sed_dest = '/mnt/c/Users/jtgil/Bitterroot/Woods/hsca_destination_3m.tif'
# rockfall(dem, slope, sed_dest, 40, 5, 3, 0.7)

# dem = '/mnt/c/Users/jtgil/Bitterroot/DEMs/Woods/3m/Woods_DEM_3m.tif'
# slope = '/mnt/c/Users/jtgil/Bitterroot/DEMs/Woods/3m/Slope_3m.tif'
# fd = '/mnt/c/Users/jtgil/Bitterroot/DEMs/Woods/3m/flow_dir_dinf.tif'
# da = '/mnt/c/Users/jtgil/Bitterroot/DEMs/Woods/3m/Woods_DrArea_3m.tif'
# chan = '/mnt/c/Users/jtgil/Bitterroot/Woods/Networks/Woods_network_3m.tif'

# if __name__ == '__main__':
#     debris_flow(dem, slope, fd, da, chan, 20, 1.3, 1.5, 100)

# thresholded_slope = '/mnt/c/Users/jtgil/Bitterroot/DEMs/Woods/3m/slope_3m_30deg.tif'
# hsca_flow_direction = '/mnt/c/Users/jtgil/Bitterroot/DEMs/Woods/3m/flow_dir_dinf.tif'
# destination_raster = '/mnt/c/Users/jtgil/Bitterroot/Woods/hsca_destination_3m.tif'
# if __name__ == '__main__':
#     hsca(thresholded_slope, hsca_flow_direction, destination_raster)

    # connected_slope = '/mnt/c/Users/jtgil/Bitterroot/Woods/Connectivity/connected_hillslopes.tif'
    # flow_direction = '/mnt/c/Users/jtgil/Bitterroot/Woods/Connectivity/flow_dir_dinf.tif'
    # stream_raster = '/mnt/c/Users/jtgil/Bitterroot/Woods/Networks/Woods_raster_network_3m.tif'
    # hs_channel_connectivity(connected_slope, flow_direction, stream_raster)
