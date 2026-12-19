import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

import numpy as np
import geopandas as gpd
import pandas as pd
from tqdm import tqdm
from dsp_transport.calculate_transport import transport



def update_fracs(fracs, min_frac):
    to_remove = 0
    remove_from = []

    for phi, frac in fracs.items():
        if phi >= -6 and frac < min_frac:
            to_remove += min_frac - frac
            fracs[phi] = min_frac

    for phi, frac in fracs.items():
        if frac > to_remove:
            remove_from.append(phi)

    for phi, frac in fracs.items():
        if phi in remove_from:
            fracs[phi] = frac - (to_remove / len(remove_from))

    return fracs


def _calculate_reach_yields(args):
    fractions, slopes, q, depth, width, q_interval = args
    yield_results = []
    for slope in slopes:
        qs = transport(fractions, slope, q, depth, width, q_interval)
        yield_results.append(sum(val[1] for val in qs.values()))
    return yield_results


def channel_connectivity(reaches, gsds, riverscape_id, upstream_id, sequence_id, hydrograph, q_interval, flow_scale_field,
                         depth_hydro_geom, width_hydro_geom, meas_slope, lyr_name = None, min_fr = None, min_fr_us = None,
                         max_workers=4):
    """Calculate connectivity using up to max_workers processes; use 1 for serial execution.

    Set np.random.seed before calling to reproduce the sampled slopes.
    When using multiple processes, call from an if __name__ == '__main__' guard.
    """

    # reaches must have topological identifiers from network tools that match keys in the gsd dict
    # reaches must also be prepared with slope and upstream-downstream topology fields, width?
    topology = {}

    # open the gsd json as a dict
    with open(gsds) as gsdfile:
        gsd = json.load(gsdfile)

    if lyr_name is not None:
        network = gpd.read_file(reaches, layer=lyr_name)
    else:
        network = gpd.read_file(reaches)

    hydr = pd.read_csv(hydrograph)
    discharges = hydr['Q']

    for i in network.index:
        rs_id = network.loc[i, riverscape_id]
        us_rs_id = network.loc[i, upstream_id]
        sequence = network.loc[i, sequence_id]
        if sequence > 1:
            us_reach_id = int(network.index[(network[riverscape_id] == rs_id) & (network[sequence_id] == sequence - 1)].values[0])
        else:
            us_reach_id = None
            us_reach_id2 = None
        if us_rs_id is not None and not np.isnan(us_rs_id):
            max_seq = network[network[riverscape_id] == us_rs_id][sequence_id].max()
            us_reach_id2 = int(network.index[(network[riverscape_id] == us_rs_id) & (network[sequence_id] == max_seq)].values[0])
        else:
            us_reach_id2 = None
        topology[i] = {'us_reach_id': us_reach_id, 'us_reach_id2': us_reach_id2}

    sdr_vals = {i: [] for i in network.index}
    executor_context = ProcessPoolExecutor(max_workers=max_workers) if max_workers != 1 else nullcontext()
    with executor_context as executor:
        for i, discharge in enumerate(discharges):
            print(f"Processing time step {i} of {len(discharges)}")
            tasks = []
            for i in network.index:
                q = discharge * network.loc[i, flow_scale_field]
                slope = network.loc[i, 'Slope']
                depth = (depth_hydro_geom[0] * q ** depth_hydro_geom[1]) * (meas_slope / slope)**0.75
                width = width_hydro_geom[0] * q ** width_hydro_geom[1]
                fractions = {float(key): val['fraction'] for key, val in gsd[str(i)]['fractions'].items()}
                if min_fr is not None:
                    fractions = update_fracs(fractions, min_fr)
                slopes = np.random.normal(slope, 0.05 * slope, 50)
                tasks.append((fractions, slopes, q, depth, width, q_interval))

            results = (executor.map(_calculate_reach_yields, tasks) if executor is not None
                       else map(_calculate_reach_yields, tasks))
            yields = dict(zip(network.index, tqdm(results, total=len(network))))

            for j in network.index:
                if yields[j] is None:
                    continue
                else:
                    us_yield = []
                    if topology[j]['us_reach_id'] is not None:
                        us_yield += yields[topology[j]['us_reach_id']]
                    if topology[j]['us_reach_id2'] is not None:
                        us_yield += yields[topology[j]['us_reach_id2']]
                    if sum(us_yield) == 0 and sum(yields[j]) != 0:
                        sdr_vals[j].append(np.log(np.mean(yields[j])))
                    elif sum(us_yield) == 0 and sum(yields[j]) == 0:
                        sdr_vals[j].append(0)
                    elif sum(us_yield) != 0 and sum(yields[j]) == 0:
                        if np.mean(us_yield) < 1:
                            sdr_vals[j].append(np.log(np.mean(us_yield)))
                        else:
                            sdr_vals[j].append(-np.log(np.mean(us_yield)))
                    else:
                        zscore = abs(np.mean(yields[j]) - np.mean(us_yield)) / np.std(us_yield)
                        if zscore > 2:  # or some threshold value
                            sdr_vals[j].append(np.log(np.mean(yields[j]) / (np.mean(us_yield)+2*np.std(us_yield))))
                        else:
                            sdr_vals[j].append(0)

    sdr = {i: sum(vals)/len(vals) if vals else None for i, vals in sdr_vals.items()}
    normalized = {i: 2 * (sdr[i] - min(sdr.values())) / (max(sdr.values()) - min(sdr.values())) - 1 for i in network.index}

    for i in network.index:
        network.loc[i, 'sdr'] = sdr[i]
        network.loc[i, 'sdr_normalized'] = normalized[i]

    network.to_file(reaches, layer='sdr', driver='GPKG')

    with open(os.path.join(os.path.dirname(gsds), 'sdr_results.json'), 'w') as f:
        json.dump(sdr, f)

    return sdr

if __name__ == '__main__':
    reaches = '/mnt/c/Users/jtgil/Bitterroot/Woods/Networks/woods_networks.gpkg'
    gsds = '/mnt/c/Users/jtgil/Bitterroot/Woods/Networks/gsd.json'
    riverscape_id = 'riverscape_id'
    upstream_id = 'us_riverscape'
    sequence_id = 'rs_sequence'
    hydrograph = '/mnt/c/Users/jtgil/Bitterroot/Woods/Flow/Woods_daily_q.csv'
    q_interval = 86400
    flow_scale_field = 'flow_scale'
    depth_hydro_geom = [0.282, 0.406]
    width_hydro_geom = [4.688, 0.281]
    meas_slope = 0.016
    lyr_name = 'woods_network_100m'

    sdrs = channel_connectivity(reaches, gsds, riverscape_id, upstream_id, sequence_id, hydrograph, q_interval, flow_scale_field, depth_hydro_geom, width_hydro_geom, meas_slope, lyr_name)
