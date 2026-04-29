import numpy as np
import pandas as pd
import os

if __name__ == "__main__":
    path = os.path.join(os.path.abspath('../../'), 'ne_log_q_sigma_term.csv')
    table_log = pd.read_csv(path)[0: 1257 * 3000]
    path = os.path.join(os.path.abspath('../../'), 'tr_q_sigma_term.csv')
    table_tr = pd.read_csv(path)[0: 1257 * 3000]
    path = os.path.join(os.path.abspath('../../'), 'var_statistics_cps.csv')
    table_cp = pd.read_csv(path)[0: 1257 * 3000]
    sigma = table_tr.values / 128
    log = - np.log(np.power(sigma, 128))
    c = np.sum(table_log.values - log)
    a = 1
