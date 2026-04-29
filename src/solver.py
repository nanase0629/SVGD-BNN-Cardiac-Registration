import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from config import config
from Controllers import BaseController
from DataLoader import (Caseset, CentralCropTensor, CollateByDevice, Dataset,
                        RandomAffineTransform, RandomMirrorTensor2D)
from Networks import BaseNetwork
from Utils import EarlyStopping, SaveCheckpoint, LoadCheckpoint

'''
远程debug用，但是服务器ping不通本地电脑...
import pydevd
pydevd.settrace('192.168.45.57', port=10000, stdoutToServer=True, stderrToServer=True)
'''


class Solver:
    """[class]
    An entry class of training of testing networks through network
        controller and a config file.
    """

    def __init__(self, config=config):
        """init function
        Args:
            config (dict, optional): config dict contian all params of
                                     solver. Defaults to config.
        """
        # Checking device is GPU or CPU.
        print(torch.cuda.is_available())
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(self.device)

        # Achieving config.
        self.config = config
        # self._set_random_seed(42)
        # Building the paths of results.
        results_dir = os.path.join(os.path.abspath('../'), 'results')
        model_name = self.config['network']
        models_save_path = os.path.join(results_dir, model_name)

        self.model_save_path = os.path.join(models_save_path, 'model')
        self.test_save_dir = os.path.join(models_save_path, 'TestSave')
        speedtest_save_dir = os.path.join(models_save_path, 'SpeedTestSave')

        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        if not os.path.exists(models_save_path):
            os.makedirs(models_save_path)

        if not os.path.exists(self.model_save_path):
            os.makedirs(self.model_save_path)
        if not os.path.exists(self.test_save_dir):
            os.makedirs(self.test_save_dir)
        if not os.path.exists(speedtest_save_dir):
            os.makedirs(speedtest_save_dir)

        # dataset path
        dataset_dir = os.path.join(os.path.abspath('../'), 'dataset')
        # self.train_list_dir = os.path.join(dataset_dir, self.config['dataset']['train_list_name'])
        # self.validation_list_dir = os.path.join(dataset_dir, self.config['dataset']['validation_list_name'])
        # self.test_list_dir = os.path.join(dataset_dir, self.config['dataset']['test_list_name'])
        self.train_list_dir = os.path.join(dataset_dir, self.config['dataset']['training_list_path'])
        self.validation_list_dir = os.path.join(dataset_dir, self.config['dataset']['validation_list_path'])
        self.test_list_dir = os.path.join(dataset_dir, self.config['dataset']['testing_list_path'])
        self.pair_dir = os.path.join(dataset_dir, self.config['dataset']['pair_dir'])
        self.resolution_dir = os.path.join(dataset_dir, self.config['dataset']['resolution_path'])

        # Achieving the control right of network.
        self.getController()

        # Mode selecting.
        if self.config['mode'] == 'Train':
            # The name of experiment.
            brief = self.config['brief']
            # Saving model.
            self.model_save_name = '{}_{}_{}_{}'.format(time.strftime('%Y%m%d'),
                                                        time.strftime('%H%M%S'),
                                                        self.net.name,
                                                        brief)
            self.model_save_path = os.path.join(self.model_save_path, self.model_save_name)
            self.getLogger()
        elif self.config['mode'] == 'Test':
            self.model_save_path = os.path.join(self.model_save_path, self.config['Test']['model_name'])
            self.model_save_name = self.config['Test']['model_name']
        elif self.config['mode'] == 'ResumeTrain':
            self.model_save_path = os.path.join(self.model_save_path, self.config['ResumeTrain']['model_name'])
            self.model_save_name = self.config['ResumeTrain']['model_name']
            self.getLogger()
        elif self.config['mode'] == 'Hyperopt':
            '''
            name = self.config['name']
            self.model_save_name = '{}_{}'.format(name, 'Hyper')
            self.model_save_path = os.path.join(
                self.config['Train']['model_save_dir'], model_name,
                self.model_save_name)
            self.getLogger()
            '''

    def _set_random_seed(self, seed):
        """固定所有随机种子"""
        import random
        import numpy as np

        # 基础随机种子
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # CUDA相关随机种子
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 如果使用多GPU

        # 确保CuDNN的行为确定性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def getController(self):  # 控制器用于训练网络等操作
        print('loading controller...')
        name = self.config['network']
        self.net: BaseNetwork = self.config[name]['network'](self.device,
                                                             **self.config[name]['params'])  # **在函数的形参中出现时，用于展开字典
        self.controller: BaseController = self.config[name]['controller'](self.device, self.net)

    def getLogger(self):
        self.logger = SummaryWriter(os.path.join(self.model_save_path, 'log'))

    def getTrainDataloader(self):
        dataset = Dataset(self.train_list_dir, self.pair_dir)
        # Combines a dataset and a sampler, and provides an iterable over the given dataset.
        self.train_dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config['Train']['batch_size'],
            shuffle=True,
            num_workers=0,
            # collate_fn: merges a list of samples to form a mini-batch of Tensor(s).
            # Used when using batched loading from a map-style dataset.
            collate_fn=CollateByDevice(self.device, transforms=transforms.Compose([
                RandomAffineTransform(self.device),
                CentralCropTensor((200, 200), (128, 128)),
                RandomMirrorTensor2D()])),
            pin_memory=False)

    def getValidationDataloader(self):
        dataset = Caseset(self.validation_list_dir, self.pair_dir, self.resolution_dir)
        self.validation_dataloader = torch.utils.data.DataLoader(dataset, batch_size=1,
                                                                 shuffle=False,
                                                                 num_workers=0,
                                                                 pin_memory=False)

    def getTestDataloader(self, data_list_path: str):
        """
        used to load test dataloader
        Caseset generate a batch[1,n,c,w,h] containing slices in the same case.
        The sizes of batches are different.
        Thus batch_size of DataLoader is set to 1.
        """
        dataset = Caseset(data_list_path, self.pair_dir, self.resolution_dir)
        # batch_size = 1
        self.test_dataloader = torch.utils.data.DataLoader(dataset,
                                                           batch_size=1,
                                                           shuffle=False,
                                                           num_workers=0)

    def loadCheckpoint(self, net, device, epoch=None):
        LoadCheckpoint(net, self.model_save_path, device, epoch)

    def saveCheckpoint(self, net, epoch):
        if epoch % self.config['Train']['save_checkpoint_step']:
            pass
        else:
            SaveCheckpoint(net, self.model_save_path, epoch)

    def hyperopt(self):
        SaveCheckpoint(self.controller.net, self.model_save_path, 0)
        hyperparams = self.config[self.config['network']]['hyperparams']
        n_trials = self.config['Hyperopt']['n_trials']
        self.getTrainDataloader()
        self.getValidationDataloader()
        self.getTestDataloader(self.validation_list_dir)
        # early stop
        earlystop = EarlyStopping(
            min_delta=self.config['Hyperopt']['earlystop']['min_delta'],
            patience=self.config['Hyperopt']['earlystop']['patience'],
            model_save_path=self.model_save_path,
            verbose=0)
        max_epoch = self.config['Hyperopt']['max_epoch']
        lr = self.config['Hyperopt']['lr']

        self.controller.hyperOpt(hyperparams, self.loadCheckpoint, n_trials,
                                 self.train_dataloader,
                                 self.validation_dataloader,
                                 self.test_dataloader, earlystop, self.logger,
                                 max_epoch, lr)

    def speedTest(self):
        self.getTestDataloader(self.test_list_dir)
        self.loadCheckpoint(self.controller.net, device=self.device, epoch=self.config['SpeedTest']['epoch'])
        self.controller.speedTest(self.test_dataloader, self.config['SpeedTest']['device'])

    def train(self):
        # data loading
        print('loading data...')
        self.getTrainDataloader()
        self.getValidationDataloader()

        params = self.config[self.config['network']]['params']
        for key in params:
            self.logger.add_hparams({key: str(params[key])}, {})  # pytorch的这玩意是怎么用的？

        # early stop
        earlystop = EarlyStopping(  # 这玩意是怎么用的？
            min_delta=self.config['Train']['earlystop']['min_delta'],  # 0.00001
            patience=self.config['Train']['earlystop']['patience'],  # 1000
            model_save_path=self.model_save_path)

        # train
        print('training...')
        return self.controller.train(
            self.train_dataloader,
            self.validation_dataloader,
            self.saveCheckpoint,
            earlystop,
            self.logger,
            0,
            self.config['Train']['max_epoch'],
            self.config['Train']['lr'],
            self.config['Train']['v_step'],
            self.config['Train']['sampling_size'],
            self.config['Train']['rho'],
            self.config['Train']['duration']
        )

    def test(self):
        self.getTestDataloader(self.test_list_dir)
        self.loadCheckpoint(self.controller.net, device=self.device, epoch=self.config['Test']['epoch'])

        res = self.controller.test(self.test_dataloader, self.model_save_name,
                                   self.config['network'],
                                   self.test_save_dir,
                                   self.config['Test']['verbose'])
        return res

    def resume_train(self):
        # 加载数据
        self.getTrainDataloader()
        self.getValidationDataloader()

        # 加载模型和优化器的 checkpoint
        start_epoch = self.config['ResumeTrain']['start_epoch']
        self.loadCheckpoint(self.controller.net, device=self.device, epoch=start_epoch)

        # 初始化 earlystop
        earlystop = EarlyStopping(
            min_delta=self.config['ResumeTrain']['earlystop']['min_delta'],
            patience=self.config['ResumeTrain']['earlystop']['patience'],
            model_save_path=self.model_save_path)

        # 继续训练
        self.controller.train(
            self.train_dataloader,
            self.validation_dataloader,
            self.saveCheckpoint,
            earlystop,
            self.logger,
            start_epoch,  # 从指定 epoch 开始
            self.config['ResumeTrain']['max_epoch'],
            self.config['ResumeTrain']['lr'],
            self.config['ResumeTrain']['v_step'],
            self.config['ResumeTrain']['sampling_size'],
            self.config['ResumeTrain']['rho'],
            self.config['ResumeTrain']['duration']
        )

    def run(self):
        if self.config['mode'] == 'Train':
            self.train()
            self.test()
        elif self.config['mode'] == 'Test':
            self.test()
        elif self.config['mode'] == 'Hyperopt':
            self.hyperopt()
        elif self.config['mode'] == 'SpeedTest':
            self.speedTest()
        elif self.config['mode'] == 'ResumeTrain':  # 新增
            self.resume_train()


if __name__ == "__main__":
    # 记录开始时间
    start_time = time.time()

    # 打印初始 GPU 状态
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
        print(f"Initial GPU memory allocated: {torch.cuda.memory_allocated(device) / 1024 ** 2:.2f} MB")
        print(f"Initial GPU memory reserved:  {torch.cuda.memory_reserved(device) / 1024 ** 2:.2f} MB")

    # 主流程
    solver = Solver(config)
    solver.run()

    # 记录结束时间
    end_time = time.time()
    elapsed = end_time - start_time

    # 统计 GPU 使用量
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 确保所有 CUDA 操作结束
        device = torch.cuda.current_device()
        max_mem = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        print(f"\nPeak GPU memory used: {max_mem:.2f} MB")

    # 输出 wall-clock 时间
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60
    print(f"Total wall-clock time: {hours}h {minutes}m {seconds:.2f}s")
