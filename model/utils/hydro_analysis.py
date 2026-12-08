import argparse
import os
from run_subprocess import run_subprocess


def wats_hydro(dem, type, pf=False):

    if pf is False:
        pit_fill = os.path.join(os.path.dirname(dem), 'pitfill.tif')
        pitfill_status = run_subprocess(os.path.dirname(dem), ["mpiexec", "-n", "2", "pitremove", "-z", dem, "-fel", pit_fill])
        if pitfill_status != 0 or not os.path.isfile(pit_fill):
            raise Exception('TauDEM pitfill failed')
    else:
        pit_fill = dem

    if type == 'dinf':
        flow_dir = os.path.join(os.path.dirname(dem), 'flow_dir_dinf.tif')
        slope = os.path.join(os.path.dirname(dem), 'slope_dinf.tif')
        flow_dir_status = run_subprocess(os.path.dirname(dem), ["mpiexec", "-n", "2", "dinfflowdir", "-fel", pit_fill, "-ang", flow_dir, "-slp", slope])
        if flow_dir_status != 0 or not os.path.isfile(flow_dir):
            raise Exception('TauDEM flow directions failed')
    else:
        flow_dir = os.path.join(os.path.dirname(dem), 'flow_dir_d8.tif')
        slope = os.path.join(os.path.dirname(dem), 'slope_d8.tif')
        flow_dir_status = run_subprocess(os.path.dirname(dem), ["mpiexec", "-n", "2", "d8flowdir", "-fel", pit_fill, "-p", flow_dir, "-sd8", slope])
        if flow_dir_status != 0 or not os.path.isfile(flow_dir):
            raise Exception('TauDEM flow directions failed')

    if type == 'dinf':
        flow_acc = os.path.join(os.path.dirname(dem), 'flow_acc_dinf.tif')
        flow_acc_status = run_subprocess(os.path.dirname(dem), ["mpiexec", "-n", "2", "areadinf", "-ang", flow_dir, "-sca", flow_acc, "-nc"])
        if flow_acc_status != 0 or not os.path.isfile(flow_acc):
            raise Exception('TauDEM flow accumulation failed')
    else:
        flow_acc = os.path.join(os.path.dirname(dem), 'flow_acc_d8.tif')
        flow_acc_status = run_subprocess(os.path.dirname(dem), ["mpiexec", "-n", "2", "aread8", "-p", flow_dir, "-ad8", flow_acc, "-nc"])
        if flow_acc_status != 0 or not os.path.isfile(flow_acc):
            raise Exception('TauDEM flow accumulation failed')


def __main__():
    parser = argparse.ArgumentParser(description="Run WATS hydro analysis")
    parser.add_argument("dem", help="Path to the DEM file")
    parser.add_argument("--type", choices=["d8", "dinf"], default="d8", help="Flow direction type")
    parser.add_argument("--pf", action="store_true", help="Use pit fill")
    args = parser.parse_args()

    wats_hydro(args.dem, type=args.type, pf=args.pf)

if __name__ == "__main__":
    __main__()
