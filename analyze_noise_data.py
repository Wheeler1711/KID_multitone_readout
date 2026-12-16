'''
Calibrate and compute noise spectra for a noise set taken with readout.take_noise_set().

A noise set is a folder <timestamp>_noise_set<suffix>/ containing
    <timestamp>_iq_sweep<suffix>.p
    <timestamp>_stream_downsampled<suffix>.p   averaged on the FPGA
    <timestamp>_stream_full_rate<suffix>.p     full data rate (absent in ttl mode)
    <timestamp>_resonators<suffix>.csv
Each stream is calibrated with the iq sweep (am.calibrate_multi) and its noise computed (am.noise_multi).
The cal/psd pickles and pdf plots are written into the noise set folder, prefixed with the stream's name.
'''
import os
import sys
import glob
import time
import tomllib
import pickle
import numpy as np
import matplotlib.pyplot as plt
import data_io as data_io
from submm.KIDs import analyze_multitone as am


# edit these parameters
data_dir = None    # None: use data_dir from readout_config.toml
noise_set = None   # None: the most recent noise set in data_dir (searched in subfolders too),
                   # or a folder name/path, e.g. "20261214_141128_noise_set"
data_rate = 250e3  # full data rate in Hz (readout.data_rate); the stream sample rate is data_rate/downsampling
tau = 4377e-9      # cable delay in s (readout.tau)
streams = ["stream_downsampled", "stream_full_rate"]  # which streams to analyze
n_comp_PCA = 0
skip_beginning = 10
Sxx_ylims = None   # e.g. [1e-18, 1e-13]


def config_data_dir():
    '''data_dir from readout_config.toml next to this file ({date} -> today, as readout does)'''
    config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readout_config.toml")
    with open(config_file, "rb") as f:
        config = tomllib.load(f)
    return os.path.expanduser(config["data_dir"].replace("{date}", time.strftime("%Y%m%d")))

def find_noise_sets(data_dir):
    '''all noise set folders under data_dir (subfolders included)'''
    return [f for f in glob.glob(os.path.join(data_dir, "**", "*_noise_set*"), recursive = True) if os.path.isdir(f)]

def find_noise_set(data_dir, noise_set = None):
    '''path of noise_set, or of the most recent noise set folder (by timestamp in the name) under data_dir'''
    if noise_set is not None:
        return noise_set if os.path.isabs(noise_set) else os.path.join(data_dir, noise_set)
    folders = find_noise_sets(data_dir)
    if not folders:
        raise FileNotFoundError("no noise set folders found in " + data_dir)
    return max(folders, key = os.path.basename)

def find_file(folder, name):
    '''the data file (.p) in folder named <timestamp>_<name><suffix>.p, not the _cal.p/_psd.p outputs, or None'''
    matches = sorted(f for f in glob.glob(os.path.join(folder, "*_" + name + "*.p"))
                     if not f.endswith("_cal.p") and not f.endswith("_psd.p"))
    return matches[0] if matches else None

def analyze_noise_set(folder):
    '''calibrate and compute the noise of every stream in the noise set folder; returns {stream: (cal_dict, psd_dict)}'''
    print("analyzing noise set " + folder)
    iq_sweep_file = find_file(folder, "iq_sweep")
    if iq_sweep_file is None:
        raise FileNotFoundError("no iq_sweep file in " + folder)
    iq_sweep_freqs, iq_sweep_data = data_io.read_iq_sweep_data(iq_sweep_file)

    stream_files = {name: find_file(folder, name) for name in streams}
    stream_data = {}
    for name, filename in stream_files.items():
        if filename is None:
            print("no %s file in %s, skipping it" % (name, folder))
            continue
        with open(filename, "rb") as f:
            d = pickle.load(f)
        stream_data[name] = (d["freqs"], d["z"], d.get("ttl"), d.get("downsampling", 1))

    # data taken before get_data divided the FPGA averaged data by the number of averages holds sums:
    # detect that by comparing to the full rate data and convert to averages
    if "stream_downsampled" in stream_data and "stream_full_rate" in stream_data:
        f, z, ttl, downsampling = stream_data["stream_downsampled"]
        ratio = np.median(np.abs(np.mean(z, axis = 0))/np.abs(np.mean(stream_data["stream_full_rate"][1], axis = 0)))
        if downsampling > 1 and ratio > np.sqrt(downsampling):
            print("downsampled data is %.1f x the full rate data: it is a sum, dividing by %d" % (ratio, downsampling))
            stream_data["stream_downsampled"] = (f, z/downsampling, ttl, downsampling)

    results = {}
    for name, (stream_frequencies, z, ttl, downsampling) in stream_data.items():
        sample_rate = data_rate/downsampling
        outfile_prefix = os.path.splitext(stream_files[name])[0] + "_"
        print("%s: %d points x %d tones at %g Hz (%.2f s)" % (name, z.shape[0], z.shape[1], sample_rate,
                                                             z.shape[0]/sample_rate))
        cal_dict = am.calibrate_multi(iq_sweep_freqs, iq_sweep_data, stream_frequencies, z,
                                      plot_period = max(1, z.shape[0]//1000), skip_beginning = skip_beginning,
                                      sample_rate = sample_rate, outfile_dir = outfile_prefix,
                                      n_comp_PCA = n_comp_PCA, rotation_mode = 1, tau = tau, plot = True, ref = ttl)
        psd_dict = am.noise_multi(cal_dict, Sxx_ylims = Sxx_ylims, n_comp_PCA = n_comp_PCA,
                                  outfile_dir = outfile_prefix)
        results[name] = (cal_dict, psd_dict)
    print("results written to " + folder)
    plt.close('all')
    return results

def is_analyzed(folder):
    '''True when every stream file in folder already has its psd pickle'''
    stream_files = [f for f in (find_file(folder, name) for name in streams) if f is not None]
    return bool(stream_files) and all(os.path.exists(os.path.splitext(f)[0] + "_psd.p") for f in stream_files)


if __name__ == "__main__":
    # python analyze_noise_data.py             most recent noise set (or noise_set above)
    # python analyze_noise_data.py <folder>    that noise set (name in data_dir or path)
    # python analyze_noise_data.py all         every noise set in data_dir that has not been analyzed yet
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if data_dir is None:
        data_dir = config_data_dir()
    if arg == "all":
        folders = sorted(find_noise_sets(data_dir), key = os.path.basename)
        todo = [f for f in folders if not is_analyzed(f)]
        print("%d noise sets in %s, %d not analyzed yet" % (len(folders), data_dir, len(todo)))
        failed = []
        for n, folder in enumerate(todo):
            print("\n[%d/%d]" % (n + 1, len(todo)))
            try:
                analyze_noise_set(folder)
            except Exception as e: # keep going with the other folders
                print("failed to analyze %s: %r" % (folder, e))
                failed.append(folder)
                plt.close('all')
        if failed:
            print("\nfailed: " + ", ".join(os.path.basename(f) for f in failed))
    else:
        results = analyze_noise_set(find_noise_set(data_dir, arg if arg is not None else noise_set))
