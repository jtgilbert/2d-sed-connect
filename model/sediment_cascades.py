import json
import os
import geopandas as gpd
import numpy as np


def sediment_cascades(network_in, connected_areas, sdr_results, in_lyr = None):

    cascades = {}

    network = gpd.read_file(network_in, layer=in_lyr) if in_lyr is not None else gpd.read_file(network_in)

    with open(connected_areas, 'r') as f:
        starts = json.load(f)
    with open(sdr_results, 'r') as f:
        sdr = json.load(f)

    for orig_reach, area in starts.items():
        cascades[orig_reach] = [(int(orig_reach), area)]
        sed_area = area
        end_area = area * 0.01
        reach = orig_reach
        while sed_area > end_area:
            # find downstream reach
            ds_rs = network.loc[int(reach), 'ds_riverscape']
            ds_seq = network.loc[int(reach), 'ds_sequence']
            if np.isnan(ds_rs) or np.isnan(ds_seq):
                break
            ds_idx = int(network.index[(network['riverscape_id'] == int(ds_rs)) & (network['rs_sequence'] == int(ds_seq))].values[0])
            
            if str(ds_idx) not in sdr:
                break
            sdr_val = sdr.get(str(ds_idx), 1)
            if sdr_val < 0:
                sed_area *= np.exp(sdr_val)
            cascades[orig_reach].append((ds_idx, float(sed_area)))
            reach = ds_idx

    with open(os.path.join(os.path.dirname(connected_areas),'cascades.json'), 'w') as f:
        json.dump(cascades, f, indent=4)

    return cascades


if __name__ == "__main__":
    network_in = "/mnt/c/Users/jtgil/Bitterroot/Woods/Networks/woods_networks.gpkg"
    connected_areas = "/mnt/c/Users/jtgil/Bitterroot/Woods/Connectivity/connected_areas.json"
    sdr_results = "/mnt/c/Users/jtgil/Bitterroot/Woods/Networks/sdr_results.json"
    lyr = "woods_network_100m"
    cascades = sediment_cascades(network_in, connected_areas, sdr_results, in_lyr=lyr)

