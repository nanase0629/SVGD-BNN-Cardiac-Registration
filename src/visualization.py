import os
import copy

from solver import Solver
from config import config
import torch
from matplotlib import colors
import numpy as np
import matplotlib.pyplot as plt
from Utils import flow2Grid, saveImage, flow2img


class visualization:
    def __init__(self, network_name='RBFGE64'):
        self.network_name = network_name

        self.results_root_path = os.path.join(os.path.abspath('../'), 'results')
        self.models_path = os.path.join(self.results_root_path, network_name + '/model')
        self.model_name = self.get_model_name()

        self.save_path = os.path.join(self.results_root_path, network_name + '/img' + '/' + self.model_name)
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

        self.solver = self.get_model_solver(self.model_name)
        self.get_test_dataloader()
        self.dataset = self.solver.test_dataloader.dataset
        self.test_pairs = self.load_test_pairs()  # Load test pairs during initialization

    def load_test_pairs(self):
        """Load test case and slice pairs from testing_pair_YORK.txt"""
        dataset_dir = os.path.join(os.path.abspath('../'), 'dataset')
        test_list_path = os.path.join(dataset_dir, 'testing_pair_show.txt')

        pairs = []
        with open(test_list_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    # 先将字符串转换为浮点数，然后取整转换为整数
                    try:
                        case_no = int(float(parts[0]))
                        slice_no = int(float(parts[1]))
                        pairs.append((case_no, slice_no))
                    except ValueError as e:
                        print(f"Error converting values: {e}")
        return pairs

    def process_all_test_pairs(self):
        """Process all test pairs loaded from the file"""
        for case_no, slice_no in self.test_pairs:
            self.save_res_img(case_no, slice_no)
            # print(case_no,slice_no)

    def get_model_name(self):
        model_list = os.listdir(self.models_path)
        print('model number and name:')
        for i in range(0, len(model_list)):
            print(str(i) + '-->' + model_list[i])
        number = input('Please choose a number:')
        if not number.isdecimal():
            raise Exception('please input number!')
        if int(number) > len(model_list) - 1:
            raise Exception('please input number in the  range of model list!')
        return model_list[int(number)]

    def get_model_solver(self, model_name):
        config['mode'] = 'Test'
        config['network'] = self.network_name
        config['Test']['model_name'] = model_name
        solver = Solver(copy.deepcopy(config))
        solver.loadCheckpoint(solver.controller.net, device=solver.device, epoch=solver.config['Test']['epoch'])
        return solver

    def get_test_dataloader(self):
        dataset_dir = os.path.join(os.path.abspath('../'), 'dataset')
        test_list_dir = os.path.join(dataset_dir, config['dataset']['testing_list_path'])
        self.solver.getTestDataloader(test_list_dir)

    def get_one_data(self, case_no):
        data = self.dataset.getByCaseNo(case_no)
        return data

    def get_one_random_case_and_slice(self):
        case_no = self.dataset.case_list[int(np.random.random() * len(self.dataset.case_list))]
        data = self.get_one_data(case_no)
        slice_no = 0
        return case_no, slice_no

    def get_estimate_res(self, data, component_no=2):
        res = self.solver.controller.estimate(data)
        flow = res['phi'][:, :, 16:112, 16:112]
        src = res['src'][:, 16:112, 16:112]
        warped_src = res['warped_src'][:, 16:112, 16:112]
        warped_src_seg = res['warped_src_seg'][:, 16:112, 16:112] == component_no
        tgt = res['tgt'][:, 16:112, 16:112]
        tgt_seg = res['tgt_seg'][:, 16:112, 16:112] == component_no
        overlap = tgt_seg + warped_src_seg * 2

        return flow, src, warped_src, warped_src_seg, tgt, tgt_seg, overlap

    def get_segment_area_DVF(self, flow, tgt_seg):
        mark_positions = np.array(np.nonzero(tgt_seg))
        segment_area_flow = flow[:, mark_positions[0], mark_positions[1]]

        mark_positions = mark_positions[[1, 0]].transpose(1, 0)
        segment_area_flow = segment_area_flow.transpose(1, 0)

        return mark_positions, segment_area_flow

    def plt_DVF(self, plt: plt, flow, tgt, tgt_seg, component=2, step=1):
        mark_positions, segment_area_flow = self.get_segment_area_DVF(flow, tgt_seg)
        plt.imshow(tgt, cmap=plt.cm.gray)
        # parameter(X, Y, U, V), (X, Y) is the starting location of vector, (U, V) is the vector.
        plt.quiver(mark_positions[::step, 0] + segment_area_flow[::step, 0],
                   mark_positions[::step, 1] + segment_area_flow[::step, 1],
                   -segment_area_flow[::step, 0],
                   -segment_area_flow[::step, 1],
                   color='yellow',
                   angles='xy',
                   headwidth=4,
                   headlength=6,
                   scale_units='xy',
                   scale=1,
                   width=0.004)

    def save_res_img(self, case_no, slice_no, color_diff=0.7):
        data = self.get_one_data(case_no)
        flow, src, warped_src, warped_src_seg, tgt, tgt_seg, overlap = self.get_estimate_res(data)

        save_res_path = os.path.join(self.save_path, str(case_no))
        if not os.path.exists(save_res_path):
            os.mkdir(save_res_path)
        save_res_path = os.path.join(save_res_path, str(slice_no))
        if not os.path.exists(save_res_path):
            os.mkdir(save_res_path)

        cmap = colors.ListedColormap([
            (1, 1, 1, 0),           # apparent
            (0, 1, 0, color_diff),  # grean for real seg
            (0, 0, 1, color_diff),  # blue for predictive seg
            (1, 0, 0, color_diff),  # red for overlap
        ])

        # 使用saveImage函数保存纯光流图像
        flow_rgb = flow2img(flow[slice_no])
        plt.figure()
        plt.imshow(flow_rgb)
        saveImage(plt, os.path.join(save_res_path, 'pure_flow.png'))
        plt.close()

        # src
        plt.figure()
        plt.imshow(src[slice_no], cmap=plt.cm.gray)
        saveImage(plt, os.path.join(save_res_path, 'src.png'))
        plt.close()

        # tgt
        plt.figure()
        plt.imshow(tgt[slice_no], cmap=plt.cm.gray)
        saveImage(plt, os.path.join(save_res_path, 'tgt.png'))
        plt.close()

        # warped_src
        plt.figure()
        plt.imshow(warped_src[slice_no], cmap=plt.cm.gray)
        saveImage(plt, os.path.join(save_res_path, 'warped_src.png'))
        plt.close()

        # warped_src_overlap
        plt.figure()
        plt.imshow(warped_src[slice_no], cmap=plt.cm.gray)
        plt.imshow(overlap[slice_no], cmap=cmap)
        saveImage(plt, os.path.join(save_res_path, 'warped_src_overlap.png'))
        plt.close()

        # grid
        plt.figure()
        plt.imshow(tgt[slice_no], cmap=plt.cm.gray)
        flow2Grid(flow[slice_no], 3, plt, c='yellow')
        saveImage(plt, os.path.join(save_res_path, 'grid.png'))
        plt.close()

        # flow
        plt.figure()
        self.plt_DVF(plt, flow[slice_no], tgt[slice_no], tgt_seg[slice_no], step=6)
        saveImage(plt, os.path.join(save_res_path, 'flow.png'))
        plt.close()



    def save_control_ponits_img(self, data, save_path, size=80):
        src = data['src'][5, 0].cpu().numpy()
        tgt = data['tgt'][5, 0].cpu().numpy()

        if self.network_name == 'RBFDC':
            with torch.no_grad():
                net = self.solver.controller.net.decoder
                global_cp = net.global_cp_loc * 16
                final_cp = ((net.local_cp_loc - 4) * net.scale + 4) * 16
                orign_cp = net.local_cp_loc * 16
            global_cp = global_cp.cpu().numpy()
            final_cp = final_cp.cpu().numpy()
            orign_cp = orign_cp.cpu().numpy()

            plt.imshow(src, cmap=plt.cm.gray)
            plt.scatter(global_cp[:, 0], global_cp[:, 1], marker='x', c='orange', s=size)
            plt.scatter(orign_cp[:, 0], orign_cp[:, 1], marker='x', c='yellow', s=size)
            saveImage(plt, os.path.join(save_path, 'src.png'))

            plt.imshow(tgt, cmap=plt.cm.gray)
            plt.scatter(global_cp[:, 0], global_cp[:, 1], marker='x', c='orange', s=size)
            plt.scatter(final_cp[:, 0], final_cp[:, 1], marker='x', c='yellow', s=size)
            saveImage(plt, os.path.join(save_path, 'tgt.png'))

if __name__ == "__main__":
    network_list = ['RBFGI', 'TransMatch', 'CycleMorph', 'DalcaDiff', 'VoxelMorph', 'KrebsDiff', 'TransMorph']
    v = visualization(network_list[0])
    # for _ in range(10):
    # case_no, slice_no = v.get_one_random_case_and_slice()
    # v.save_res_img(case_no, slice_no)
    v.process_all_test_pairs()

