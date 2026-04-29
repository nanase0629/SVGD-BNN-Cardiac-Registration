import numpy as np

import pandas as pd
import matplotlib.pyplot as plt


def MinMaxScaler(x):
    min = np.min(x)
    max = np.max(x)
    return (x - min) / (max -min)

if __name__ == "__main__":
    table = pd.read_csv('../loss_save.csv')
    LCC = table[table.columns[0]].values
    KL = table[table.columns[2]].values

    LCC = MinMaxScaler(LCC)
    KL = MinMaxScaler(KL)
    x = np.linspace(1, 3000, 3000)

    plt.plot(x, LCC, color='red', label='LCC')
    plt.plot(x, KL, color='blue', label='KL')
    plt.legend()
    plt.show()

