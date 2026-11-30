"""python run.py: reproducible relaxation, mixing and collisionless control."""
import csv
import json
import platform
from pathlib import Path
import importlib.metadata
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from model import reflect, collide, energy, maxwell_pdf

OUT = Path(__file__).resolve().parent / 'results'
N, LENGTH, DT, STEPS, REMOVE, SEED = 1600, 20., .15, 800, 80, 2026
BG, FG, MUTED = '#0b1220', '#e5edf7', '#9aacc3'
HOT, COLD, GOLD = '#ff839c', '#56a8ff', '#ffce73'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
    'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG,
    'axes.edgecolor': MUTED, 'axes.labelcolor': FG, 'text.color': FG,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'grid.color': MUTED,
    'legend.facecolor': BG, 'legend.edgecolor': MUTED})


def experiment(kind, seed=SEED):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, LENGTH, (N, 2))
    if kind == 'relaxation':
        angle = rng.uniform(0, 2 * np.pi, N)
        v = np.sqrt(3.) * np.column_stack((np.cos(angle), np.sin(angle)))
    else:
        p[:N//2, 0] *= .5
        p[N//2:, 0] = LENGTH/2 + p[N//2:, 0] * .5
        v = rng.normal(size=(N, 2)) * np.sqrt(np.repeat([3., .5], N//2))[:, None]
    initial = v.copy()
    e0, rows, frames, total_collisions = energy(v), [], [], 0
    for step in range(STEPS + 1):
        rows.append((step*DT, energy(v)/N, np.mean(v[:N//2]**2),
                     np.mean(v[N//2:]**2), np.mean(p[:N//2, 0] < LENGTH/2),
                     np.mean(p[N//2:, 0] < LENGTH/2), total_collisions))
        if step % 10 == 0:
            frames.append(p.copy())
        if step == STEPS:
            break
        if kind != 'relaxation' and step < REMOVE:
            reflect(p[:N//2], v[:N//2], DT, [0., 0.], [LENGTH/2, LENGTH])
            reflect(p[N//2:], v[N//2:], DT, [LENGTH/2, 0.], [LENGTH, LENGTH])
        else:
            reflect(p, v, DT, 0., LENGTH)
        total_collisions += collide(p, v, rng, length=LENGTH, rate=0. if kind == 'control' else 2., dt=DT)
    data = np.array(rows)
    error = float(np.max(np.abs(data[:, 1]*N/e0 - 1)))
    assert error < 1e-11, 'Energy conservation failure'
    np.savez_compressed(OUT / f'{kind}.npz', initial=initial, final=v,
                        positions=p, trajectory=data, frames=np.array(frames))
    with (OUT / f'{kind}.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time', 'temperature_all', 'temperature_hot_origin',
                         'temperature_cold_origin', 'hot_fraction_left', 'cold_fraction_left', 'collisions'])
        writer.writerows(rows)
    return initial, v, data, np.array(frames), error


def main():
    OUT.mkdir(exist_ok=True)
    results = {key: experiment(key) for key in ['relaxation', 'mixing', 'control']}
    summary = {}
    for key, (initial, final, data, frames, error) in results.items():
        temperature = float(np.mean(initial**2))
        speed = np.sort(np.linalg.norm(final, axis=1))
        cdf = 1 - np.exp(-speed**2 / (2 * temperature))
        # Descriptive distance only: dependent velocities and fitted T invalidate standard KS p-values.
        distance = float(max(np.max(np.arange(1, N+1)/N-cdf), np.max(cdf-np.arange(N)/N)))
        summary[key] = {'temperature_energy': temperature, 'final_hot_origin': float(data[-1, 2]),
            'final_cold_origin': float(data[-1, 3]), 'tail_mean_hot_origin': float(data[-201:, 2].mean()),
            'tail_mean_cold_origin': float(data[-201:, 3].mean()), 'energy_relative_error': error,
            'cdf_distance': distance, 'collisions': int(data[-1, 6])}
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    metadata = {'particles': N, 'length': LENGTH, 'dt': DT, 'steps': STEPS, 'partition_removal_step': REMOVE,
        'seed': SEED, 'cells_per_axis': 4, 'collision_rate': 2., 'python': platform.python_version(),
        'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'matplotlib', 'Pillow']}}
    (OUT/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    initial, final, data, _, _ = results['relaxation']
    x = np.linspace(0, 5, 250)
    axes[0].hist(np.linalg.norm(initial, axis=1), bins=np.linspace(0, 5, 45), density=True,
                 color=MUTED, alpha=.7, label='Начало: одинаковый модуль')
    axes[0].hist(np.linalg.norm(final, axis=1), bins=np.linspace(0, 5, 45), density=True,
                 color=COLD, alpha=.75, label='После столкновений')
    axes[0].plot(x, maxwell_pdf(x, summary['relaxation']['temperature_energy']), color=GOLD, lw=2, label='Максвелл 2D')
    axes[0].set(xlabel='Модуль скорости', ylabel='Плотность', title='От моноэнергетического газа к равновесию')
    axes[0].legend(fontsize=9)
    for key, color in [('relaxation', COLD), ('mixing', HOT), ('control', GOLD)]:
        data = results[key][2]
        axes[1].plot(data[:, 0], (data[:, 1]/data[0, 1]-1)*1e14, color=color, label=key)
    axes[1].set(xlabel='Время, усл. ед.', ylabel='(E / E₀ − 1) × 10¹⁴', title='Энергия сохраняется с точностью округления')
    axes[1].legend()
    for ax in axes: ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(OUT/'equilibrium.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for key, style in [('mixing', '-'), ('control', '--')]:
        data = results[key][2]
        for column, color, label in [(2, HOT, 'Изначально горячие'), (3, COLD, 'Изначально холодные')]:
            axes[0].plot(data[:, 0], data[:, column], style, color=color, alpha=.8,
                         label=label + (' · без столкновений' if key == 'control' else ''))
    axes[0].axhline(summary['mixing']['temperature_energy'], color=GOLD, ls=':', label='E₀ / N')
    axes[0].set(xlabel='Время', ylabel='⟨v²⟩ / 2', title='Обмен энергией между мечеными группами')
    axes[0].legend(fontsize=7)
    for column, color, label in [(4, HOT, 'Горячая группа'), (5, COLD, 'Холодная группа')]:
        data = results['mixing'][2]
        axes[1].plot(data[:, 0], data[:, column], color=color, label=label)
    axes[1].axhline(.5, color=GOLD, ls=':')
    axes[1].set(xlabel='Время', ylabel='Доля слева', title='Пространственное смешивание')
    axes[1].legend(fontsize=9)
    initial, final = results['mixing'][:2]
    axes[2].hist(np.linalg.norm(final, axis=1), bins=np.linspace(0, 6, 40), density=True, color=COLD, alpha=.75, label='Итоговая выборка')
    axes[2].plot(x, maxwell_pdf(x, summary['mixing']['temperature_energy']), color=GOLD, lw=2, label='Максвелл 2D')
    axes[2].set(xlabel='Модуль скорости', ylabel='Плотность', title='Равновесная форма распределения')
    axes[2].legend(fontsize=9)
    for ax in axes:
        ax.grid(alpha=.15)
    for ax in axes[:2]: ax.axvline(REMOVE*DT, color=MUTED, ls=':', alpha=.6)
    fig.tight_layout()
    fig.savefig(OUT/'mixing.png', dpi=160)
    plt.close(fig)

    frames = results['mixing'][3]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set(xlim=(0, LENGTH), ylim=(0, LENGTH), aspect='equal', xlabel='x', ylabel='y')
    colors = [HOT]*(N//2)+[COLD]*(N//2)
    dots = ax.scatter(frames[0, :, 0], frames[0, :, 1], c=colors, s=5, alpha=.7)
    wall = ax.axvline(LENGTH/2, color=GOLD, ls='--')
    title = ax.set_title('')
    def update(i):
        dots.set_offsets(frames[i])
        wall.set_visible(i*10 < REMOVE)
        title.set_text(f'СМЕШИВАНИЕ ГАЗОВ  /  t = {i*10*DT:.1f}\nЦвет — происхождение, а не текущая температура')
        return dots, wall, title
    animation = FuncAnimation(fig, update, frames=len(frames), interval=75)
    animation.save(OUT/'mixing.gif', writer=PillowWriter(fps=14))
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
