import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

def statistics_ne_log_q_sigma_term():
    path = os.path.join(os.path.abspath('../../'), 'ne_log_q_sigma_term.csv')
    table = pd.read_csv(path)[0: 1257*3000]
    results = []
    for i in range(0, 3000):
        tmp = table[i * 1257: (i + 1) * 1257].values
        tmp_res = statistics_function(tmp)
        results.append(tmp_res)
    results = np.array(results)

    x = np.linspace(1, 3000, 3000)
    plt.title('- log |q_sigma|')
    plt.xlabel('epoch')
    plt.ylabel('- log |q_sigma|')
    plt.plot(x, results[:, 0], color='green', label='min')
    plt.plot(x, results[:, 2], color='m', label='median')
    plt.plot(x, results[:, 3], color='blue', label='mean')
    plt.plot(x, results[:, 1], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'ne_log_q_sigma_term.png')
    plt.savefig(save_path)
    plt.close()

def statistics_tr_q_sigma_term():
    path = os.path.join(os.path.abspath('../../'), 'tr_q_sigma_term.csv')
    table = pd.read_csv(path)[0: 1257 * 3000]
    results = []
    for i in range(0, 3000):
        tmp = table[i * 1257: (i + 1) * 1257].values
        tmp_res = statistics_function(tmp)
        results.append(tmp_res)
    results = np.array(results)
    a = np.mean(results[:, 3])

    x = np.linspace(1, 3000, 3000)
    plt.title('tr_q_sigma_term')
    plt.xlabel('epoch')
    plt.ylabel('tr_q_sigma_term')
    plt.plot(x, results[:, 0], color='green', label='min')
    plt.plot(x, results[:, 2], color='m', label='median')
    plt.plot(x, results[:, 3], color='blue', label='mean')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'tr_q_sigma_term.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('tr_q_sigma_term')
    plt.xlabel('epoch')
    plt.ylabel('tr_q_sigma_term')
    plt.plot(x, results[:, 1], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'tr_q_sigma_term_max.png')
    plt.savefig(save_path)
    plt.close()

def statistics_var_cps():
    path = os.path.join(os.path.abspath('../../'), 'var_statistics_cps.csv')
    table = pd.read_csv(path)[0: 1257 * 3000]
    results = []
    for i in range(0, 3000):
        tmp = table[i * 1257: (i + 1) * 1257].values
        tmp_res = np.mean(tmp, axis=0)
        results.append(tmp_res)
    results = np.array(results)
    x = np.linspace(1, 3000, 3000)

    plt.title('q_sigma_64cps_x')
    plt.xlabel('epoch')
    plt.ylabel('q_sigma_cps_x')
    plt.plot(x, results[:, 0], color='green', label='min')
    plt.plot(x, results[:, 2], color='m', label='median')
    plt.plot(x, results[:, 3], color='blue', label='mean')
    plt.plot(x, results[:, 1], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'q_sigma_cps_x.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('q_sigma_64cps_y')
    plt.xlabel('epoch')
    plt.ylabel('q_sigma_cps_y')
    plt.plot(x, results[:, 5], color='green', label='min')
    plt.plot(x, results[:, 7], color='m', label='median')
    plt.plot(x, results[:, 8], color='blue', label='mean')
    plt.plot(x, results[:, 6], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'q_sigma_cps_y.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('ne_log_q_sigma_x')
    plt.xlabel('epoch')
    plt.ylabel('ne_log_q_sigma_x')
    plt.plot(x, results[:, 10], color='green', label='min')
    plt.plot(x, results[:, 12], color='m', label='median')
    plt.plot(x, results[:, 13], color='blue', label='mean')
    plt.plot(x, results[:, 11], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'ne_log_q_sigma_x.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('ne_log_q_sigma_y')
    plt.xlabel('epoch')
    plt.ylabel('ne_log_q_sigma_y')
    plt.plot(x, results[:, 15], color='green', label='min')
    plt.plot(x, results[:, 17], color='m', label='median')
    plt.plot(x, results[:, 18], color='blue', label='mean')
    plt.plot(x, results[:, 16], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'ne_log_q_sigma_y.png')
    plt.savefig(save_path)
    plt.close()

def statistics_mu_cps():
    path = os.path.join(os.path.abspath('../../'), 'mu_statistics_cps.csv')
    table = pd.read_csv(path)[0: 1257 * 3000]
    results = []
    for i in range(0, 3000):
        tmp = table[i * 1257: (i + 1) * 1257].values
        tmp_res = np.mean(tmp, axis=0)
        results.append(tmp_res)
    results = np.array(results)

    x = np.linspace(1, 3000, 3000)

    plt.title('q_mu_x')
    plt.xlabel('epoch')
    plt.ylabel('q_mu_x')
    plt.plot(x, results[:, 0], color='green', label='min')
    plt.plot(x, results[:, 2], color='m', label='median')
    plt.plot(x, results[:, 3], color='blue', label='mean')
    plt.plot(x, results[:, 1], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'q_mu_x.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('q_mu_y')
    plt.xlabel('epoch')
    plt.ylabel('q_mu_y')
    plt.plot(x, results[:, 5], color='green', label='min')
    plt.plot(x, results[:, 7], color='m', label='median')
    plt.plot(x, results[:, 8], color='blue', label='mean')
    plt.plot(x, results[:, 6], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'q_mu_y.png')
    plt.savefig(save_path)
    plt.close()

def statistics_smooth_term():
    path = os.path.join(os.path.abspath('../../'), 'smooth_term.csv')
    table = pd.read_csv(path)[0: 1257 * 3000]
    results = []
    for i in range(0, 3000):
        tmp = table[i * 1257: (i + 1) * 1257].values
        tmp_res = statistics_function(tmp)
        results.append(tmp_res)
    results = np.array(results)

    x = np.linspace(1, 3000, 3000)
    plt.title('smooth_term')
    plt.xlabel('epoch')
    plt.ylabel('smooth_term')
    plt.plot(x, results[:, 0], color='green', label='min')
    plt.plot(x, results[:, 2], color='m', label='median')
    plt.plot(x, results[:, 3], color='blue', label='mean')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'smooth_term.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('smooth_term')
    plt.xlabel('epoch')
    plt.ylabel('smooth_term')
    plt.plot(x, results[:, 1], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'smooth_term_max.png')
    plt.savefig(save_path)
    plt.close()

def statistics_sigma_term():
    path = os.path.join(os.path.abspath('../../'), 'sigma_term.csv')
    table = pd.read_csv(path)[0: 1257 * 3000]
    results = []
    for i in range(0, 3000):
        tmp = table[i * 1257: (i + 1) * 1257].values
        tmp_res = statistics_function(tmp)
        results.append(tmp_res)
    results = np.array(results)

    x = np.linspace(1, 3000, 3000)
    plt.title('sigma_term')
    plt.xlabel('epoch')
    plt.ylabel('sigma_term')
    plt.plot(x, results[:, 0], color='green', label='min')
    plt.plot(x, results[:, 2], color='m', label='median')
    plt.plot(x, results[:, 3], color='blue', label='mean')
    plt.plot(x, results[:, 1], color='red', label='max')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'sigma_term.png')
    plt.savefig(save_path)
    plt.close()

def statistics_function(x, axis=0):
    min = np.min(x, axis)
    max = np.max(x, axis)
    median = np.median(x, axis)
    mean = np.mean(x, axis)
    var = np.var(x, axis)
    return np.array((min, max, median, mean, var))

def statistics_DalcaDiff_var_function():
    path = os.path.join(os.path.abspath('../../'), 'DalcaDiff_var_statistics.csv')
    table = pd.read_csv(path)
    results = []
    for i in range(0, 3000):
        tmp = table[i * 1257: (i + 1) * 1257].values
        tmp_res = np.mean(tmp, axis=0)
        results.append(tmp_res)
    results = np.array(results)
    x = np.linspace(1, 3000, 3000)
    plt.title('DalcaDiff_var_term')
    plt.xlabel('epoch')
    plt.ylabel('var')
    plt.plot(x, results[:, 0], color='blue', label='mean')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'DalcaDiff_var_statistics.png')
    plt.savefig(save_path)
    plt.close()

def statistics_KrebsDiff_var_function():
    path = os.path.join(os.path.abspath('../../'), 'KrebsDiff_var_statistics.csv')
    table = pd.read_csv(path)
    results = []
    for i in range(0, 3000):
        tmp = table[i * 1257: (i + 1) * 1257].values
        tmp_res = np.mean(tmp, axis=0)
        results.append(tmp_res)
    results = np.array(results)
    x = np.linspace(1, 3000, 3000)
    plt.title('KrebsDiff_var_term')
    plt.xlabel('epoch')
    plt.ylabel('var')
    plt.plot(x, results[:, 0], color='blue', label='mean')
    plt.legend()
    save_path = os.path.join(os.path.abspath('../../'), 'KrebsDiff_var_statistics.png')
    plt.savefig(save_path)
    plt.close()

# TODO 这个kl的统计得改改
def statistics_kl():
    path = os.path.join(os.path.abspath('../../'), 'loss_save.csv')
    table = pd.read_csv(path)[0:3000].values
    x = np.linspace(1, 3000, 3000)
    plt.title('kl')
    plt.xlabel('epoch')
    plt.ylabel('kl')
    plt.plot(x, table[:, 2])
    save_path = os.path.join(os.path.abspath('../../'), 'kl.png')
    plt.savefig(save_path)
    plt.close()

def statistics_lcc():
    path = os.path.join(os.path.abspath('../../'), 'loss_save.csv')
    table = pd.read_csv(path)[0:3000].values
    x = np.linspace(1, 3000, 3000)
    plt.title('1-lcc')
    plt.xlabel('epoch')
    plt.ylabel('1-lcc')
    plt.plot(x, table[:, 0])
    save_path = os.path.join(os.path.abspath('../../'), 'lcc.png')
    plt.savefig(save_path)
    plt.close()

def statistics_distance_between_alphas():
    path = os.path.join(os.path.abspath('../../'), 'distance_between_alpha.csv')
    table = pd.read_csv(path)[0: 1257 * 3000]
    results = []
    for i in range(0, 3000):
        tmp = table[i * 1257: (i + 1) * 1257].values
        tmp_res = np.mean(tmp)
        results.append(tmp_res)
    results = np.array(results)
    x = np.linspace(1, 3000, 3000)
    plt.title('distance_between_alphas')
    plt.xlabel('epoch')
    plt.ylabel('distance')
    plt.plot(x, results)
    save_path = os.path.join(os.path.abspath('../../'), 'distance_between_alpha.png')
    plt.savefig(save_path)
    plt.close()

def statistics_all_cps_var(dim_cps=8):
    path = os.path.join(os.path.abspath('../../'), 'q_sigma_x.csv')
    table_x = pd.read_csv(path)[0: 1257 * 3000].values
    path = os.path.join(os.path.abspath('../../'), 'q_sigma_y.csv')
    table_y = pd.read_csv(path)[0: 1257 * 3000].values

    res_x = np.zeros((5, 1))
    res_y = np.zeros((5, 1))
    for i in range(0, dim_cps * dim_cps):
        tmp_x = statistics_function(table_x[:, i])
        tmp_y = statistics_function(table_y[:, i])
        res_x = np.hstack((res_x, tmp_x.reshape((5, 1))))
        res_y = np.hstack((res_y, tmp_y.reshape((5, 1))))


    plt.title('all_cps_x_var_min')
    plt.imshow(res_x[0, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_var_min.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_x_var_max')
    plt.imshow(res_x[1, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_var_max.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_x_var_median')
    plt.imshow(res_x[2, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_var_median.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_x_var_mean')
    plt.imshow(res_x[3, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_var_mean.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_x_var_var')
    plt.imshow(res_x[4, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_var_var.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_y_var_min')
    plt.imshow(res_y[0, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_var_min.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_y_var_max')
    plt.imshow(res_y[1, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_var_max.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_y_var_median')
    plt.imshow(res_y[2, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_var_median.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_y_var_mean')
    plt.imshow(res_y[3, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_var_mean.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_y_var_var')
    plt.imshow(res_y[4, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_var_var.png')
    plt.savefig(save_path)
    plt.close()

def statistics_all_cps_mu(dim_cps=8):
    #path = os.path.join(os.path.abspath('../../'), 'q_mu_x.csv')
    #table_x = pd.read_csv(path)[0: 1257 * 3000].values
    path = os.path.join(os.path.abspath('../../'), 'q_mu_y.csv')
    table_y = pd.read_csv(path)[0: 1257 * 3000].values

    #res_x = np.zeros((5, 1))
    res_y = np.zeros((5, 1))
    for i in range(0, dim_cps * dim_cps):
        #tmp_x = statistics_function(table_x[:, i])
        tmp_y = statistics_function(table_y[:, i])
        #res_x = np.hstack((res_x, tmp_x.reshape((5, 1))))
        res_y = np.hstack((res_y, tmp_y.reshape((5, 1))))
    '''
    plt.title('all_cps_x_mu_min')
    plt.imshow(res_x[0, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_mu_min.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_x_mu_max')
    plt.imshow(res_x[1, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_mu_max.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_x_mu_median')
    plt.imshow(res_x[2, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_mu_median.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_x_mu_mean')
    plt.imshow(res_x[3, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_mu_mean.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_x_mu_var')
    plt.imshow(res_x[4, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_x_mu_var.png')
    plt.savefig(save_path)
    plt.close()

    '''
    plt.title('all_cps_y_mu_min')
    plt.imshow(res_y[0, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_mu_min.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_y_mu_max')
    plt.imshow(res_y[1, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_mu_max.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_y_mu_median')
    plt.imshow(res_y[2, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_mu_median.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_y_mu_mean')
    plt.imshow(res_y[3, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_mu_mean.png')
    plt.savefig(save_path)
    plt.close()

    plt.title('all_cps_y_mu_var')
    plt.imshow(res_y[4, 1:].reshape((dim_cps, dim_cps)))
    plt.colorbar()
    save_path = os.path.join(os.path.abspath('../../'), 'all_cps_y_mu_var.png')
    plt.savefig(save_path)
    plt.close()


if __name__ == "__main__":
    """
    statistics_ne_log_q_sigma_term()
    statistics_tr_q_sigma_term()
    statistics_var_cps()
    statistics_mu_cps()
    statistics_smooth_term()
    statistics_sigma_term()
    # statistics_DalcaDiff_var_function()
    # statistics_KrebsDiff_var_function()
    statistics_kl()
    statistics_distance_between_alphas()
    """
    # statistics_lcc()
    # statistics_all_cps_var(16)
    statistics_all_cps_mu(16)
