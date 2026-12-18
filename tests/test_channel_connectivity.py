import json
import multiprocessing
import tempfile
import unittest
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from model.channel_connectivity import _calculate_reach_yields, channel_connectivity
from dsp_transport.calculate_transport import transport


FRACTIONS = {
    1: 0, 0: 0, -1: 0.0004, -2: 0.0009, -2.5: 0.0034,
    -3: 0.0104, -3.5: 0.0202, -4: 0.0403, -4.5: 0.077,
    -5: 0.1305, -5.5: 0.1775, -6: 0.2064, -6.5: 0.1765,
    -7: 0.1032, -7.5: 0.0423, -8: 0.01, -8.5: 0.0009, -9: 0.0001,
}


class ChannelConnectivityTests(unittest.TestCase):
    def test_seeded_parallel_and_serial_results_match(self):
        network = pd.DataFrame({
            'riverscape': [1, 1, 1],
            'upstream': [np.nan, np.nan, np.nan],
            'sequence': [1, 2, 3],
            'flow_scale': [0.8, 0.9, 1.0],
            'Slope': [0.015, 0.03, 0.05],
        })
        hydrograph = pd.DataFrame({'Q': [4.0, 5.0]})
        gsd = {str(i): {'fractions': {str(k): {'fraction': v} for k, v in FRACTIONS.items()}}
               for i in network.index}
        with tempfile.TemporaryDirectory() as directory:
            gsd_path = Path(directory) / 'gsd.json'
            gsd_path.write_text(json.dumps(gsd))
            args = ('reaches', str(gsd_path), 'riverscape', 'upstream', 'sequence',
                    'hydrograph', 86400, 'flow_scale', [0.282, 0.406],
                    [4.688, 0.281], 0.016)
            with (patch('model.channel_connectivity.gpd.read_file', return_value=network),
                  patch('model.channel_connectivity.pd.read_csv', return_value=hydrograph),
                  patch('model.channel_connectivity.tqdm', side_effect=lambda values, **kwargs: values),
                  warnings.catch_warnings()):
                warnings.simplefilter('ignore', RuntimeWarning)
                np.random.seed(123)
                serial = channel_connectivity(*args, min_fr=0.001, max_workers=1)
                serial_next_random = np.random.random()
                np.random.seed(123)
                parallel = channel_connectivity(*args, min_fr=0.001, max_workers=2)
                parallel_next_random = np.random.random()

            self.assertEqual(serial, parallel)
            self.assertTrue(any(value is not None for value in serial.values()))
            self.assertEqual(serial_next_random, parallel_next_random)
            self.assertEqual(json.loads((Path(directory) / 'sdr_results.json').read_text()),
                             {str(k): v for k, v in parallel.items()})

    def test_spawn_worker_matches_original_scalar_sampling(self):
        np.random.seed(42)
        slopes = [np.random.normal(0.02, 0.001) for _ in range(3)]
        expected = [sum(v[1] for v in transport(FRACTIONS, slope, 4, 0.35, 7, 900).values())
                    for slope in slopes]
        np.random.seed(42)
        samples = np.random.normal(0.02, 0.001, 3)
        args = (FRACTIONS, samples, 4, 0.35, 7, 900)
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as executor:
            result = executor.submit(_calculate_reach_yields, args).result()
        self.assertEqual(expected, result)


if __name__ == '__main__':
    unittest.main()
