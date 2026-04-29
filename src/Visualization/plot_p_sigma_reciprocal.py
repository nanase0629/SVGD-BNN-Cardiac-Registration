from Modules.Loss import RBFBendingEnergyLoss
import torch
import matplotlib.pyplot as plt
import numpy as np
import csv

def p_sigma_function(B):
    B = B.squeeze(0)
    zero_matrix = torch.zeros_like(B)
    L = torch.stack((B, zero_matrix), dim=0).reshape(128, 64)
    R = torch.stack((zero_matrix, B), dim=0).reshape(128, 64)
    p_sigma = torch.stack((L, R), dim=1).reshape(128, 128)
    return p_sigma

if __name__ == "__main__":
    cp_loc_vectors = [torch.arange(0, s) for s in (8, 8)]
    cp_loc = torch.meshgrid(cp_loc_vectors)
    cp_loc = torch.stack(cp_loc, 2)[:, :, [1, 0]]
    cp_loc = torch.flatten(cp_loc, start_dim=0, end_dim=1).float()
    be = RBFBendingEnergyLoss(cp_loc, 2)
    p_sigma = p_sigma_function(be.weight)
    p_sigma_reciprocal = torch.linalg.inv(p_sigma).cpu().numpy()
    p_sigma = p_sigma.cpu().numpy()

    # p_sigma_reciprocal = np.where(p_sigma_reciprocal >= 0, p_sigma_reciprocal, -0.05)
    # p_sigma_reciprocal = np.where(p_sigma_reciprocal == 0, p_sigma_reciprocal, 0.05)

    """
    with open('../p_sigma_reciprocal.csv', 'a', newline='') as csvfile:
        writer = csv.writer(csvfile, quoting=csv.QUOTE_NONNUMERIC)
        writer.writerows(p_sigma_reciprocal)
        csvfile.close()

    with open('../p_sigma.csv', 'a', newline='') as csvfile:
        writer = csv.writer(csvfile, quoting=csv.QUOTE_NONNUMERIC)
        writer.writerows(p_sigma)
        csvfile.close()

    plt.imshow(p_sigma_reciprocal)
    plt.colorbar()
    plt.show()
    """

    plt.imshow(p_sigma)
    plt.colorbar()
    plt.show()


