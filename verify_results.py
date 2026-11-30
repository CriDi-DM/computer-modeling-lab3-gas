"""Check published data, energy, descriptive CDF distances, figures and README links."""
import csv
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'


def main():
    summary = json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    meta = json.loads((OUT/'metadata.json').read_text(encoding='utf-8'))
    n = meta['particles']
    for key in ['relaxation', 'mixing', 'control']:
        with np.load(OUT/f'{key}.npz', allow_pickle=False) as z:
            initial, final, data = z['initial'], z['final'], z['trajectory']
            assert initial.shape == final.shape == (n, 2)
            assert data.shape == (meta['steps']+1, 7)
            assert z['frames'].shape == (meta['steps']//10+1, n, 2)
            assert np.all((z['frames'] >= 0) & (z['frames'] <= meta['length']))
            if key != 'relaxation':
                before = z['frames'][:meta['partition_removal_step']//10+1]
                assert np.all(before[:, :n//2, 0] <= meta['length']/2)
                assert np.all(before[:, n//2:, 0] >= meta['length']/2)
            temperature = np.mean(initial**2)
            np.testing.assert_allclose(data[:, 1], temperature, rtol=1e-12)
            np.testing.assert_allclose(data[-1, 2:4], [np.mean(final[:n//2]**2), np.mean(final[n//2:]**2)])
            error = np.max(np.abs(data[:, 1]/temperature-1))
            np.testing.assert_allclose(summary[key]['energy_relative_error'], error, atol=1e-15)
            speed = np.sort(np.linalg.norm(final, axis=1))
            cdf = 1-np.exp(-speed**2/(2*temperature))
            distance = max(np.max(np.arange(1, n+1)/n-cdf), np.max(cdf-np.arange(n)/n))
            np.testing.assert_allclose(summary[key]['cdf_distance'], distance)
            np.testing.assert_allclose(summary[key]['temperature_energy'], temperature)
            for column, name in [(2, 'hot_origin'), (3, 'cold_origin')]:
                np.testing.assert_allclose(summary[key]['final_'+name], data[-1, column])
                np.testing.assert_allclose(summary[key]['tail_mean_'+name], data[-201:, column].mean())
            assert summary[key]['collisions'] == data[-1, 6]
            if key == 'control':
                np.testing.assert_allclose(np.linalg.norm(initial, axis=1), np.linalg.norm(final, axis=1))
                assert np.all(data[:, 6] == 0)
            with (OUT/f'{key}.csv').open(encoding='utf-8', newline='') as f:
                rows = list(csv.reader(f))
            np.testing.assert_allclose(np.array(rows[1:], float), data)
    for name in ['equilibrium.png', 'mixing.png']:
        with Image.open(OUT/name) as image:
            image.verify()
    with Image.open(OUT/'mixing.gif') as gif:
        assert gif.n_frames == meta['steps']//10+1
        for i in range(gif.n_frames):
            gif.seek(i)
            gif.load()
    assert (ROOT/'docs/report.pdf').read_bytes().startswith(b'%PDF-')
    for link in re.findall(r'\]\(([^)]+)\)', (ROOT/'README.md').read_text(encoding='utf-8')):
        if not link.startswith(('https://', 'http://', '#')):
            assert (ROOT/link).is_file(), link
    print('OK: 3 experiments, CSV/NPZ/summary consistency, energy, control, 2 PNG, 81 GIF frames, PDF and README links.')


if __name__ == '__main__':
    main()
