import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pickle
import os

plt.rcParams.update({'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'font.size': 14, 'font.family': 'Nimbus Roman'})


if __name__ == '__main__':
    folder = 'images/'
    if not os.path.exists(folder):
        os.makedirs(folder)

    with open('outputs/control_law.pkl', 'rb') as f:
        results = pickle.load(f)

    step_times = results['step_times']
    T = len(step_times)
    us = step_times * 1e6
    steps = np.arange(1, T + 1)

    plt.figure(figsize=(10, 6))

    plt.plot(steps, us, '-', color='C3', linewidth=1, label='step time')

    plt.xlim(0, T)
    plt.ylim(0, 200)
    plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f'{v:,.0f}'))
    plt.xlabel('Time-Step', fontsize=2 * plt.rcParams['font.size'])
    plt.ylabel('Comp. Time (µs)', fontsize=2 * plt.rcParams['font.size'])
    plt.tick_params(labelsize=2 * plt.rcParams['font.size'], length=7, width=1.6)
    plt.tight_layout()

    plt.savefig(f'{folder}comp_cost.png', dpi=300)
    plt.close()