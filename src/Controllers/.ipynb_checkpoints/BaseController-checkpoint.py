import os
import time

import numpy as np
import optuna
import torch
from Metrics import MetricTest
from Modules.Loss import DiceCoefficientAll
from Networks import BaseRegistraionNetwork
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from Utils import EarlyStopping, ParamsAll

import csv as csv

# rich 进度条工具
from rich.progress import Progress, BarColumn, TimeRemainingColumn

progress = Progress(
    "[progress.description]{task.description}",
    BarColumn(),
    "[progress.percentage]{task.percentage:3.2f}%",
    "{task.completed:5.0f}",
    "best: {task.fields[best]:.5f}",
    "best_epoch: {task.fields[best_epoch]:5.0f}",
    TimeRemainingColumn(),
)


class BaseController:
    def __init__(self, device, net: BaseRegistraionNetwork):
        self.device = device
        self.net = net.to(self.device)

    def dynamic_lambda(self, e):
        self.net.similarity_factor = (1 - np.exp(- e / 1500)) * 130000

    def train(self,
              train_dataloader: DataLoader,
              validation_dataloader: DataLoader,
              save_checkpoint,
              earlystop: EarlyStopping,
              logger: SummaryWriter,
              start_epoch=0,
              max_epoch=3000,
              lr=1e-4,
              v_step=50,
              sampling_size=1,
              rho=0.2,
              duration=1000,
              verbose=1):
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        # ------------------- 参数量统计 -------------------
        total_params = sum(p.numel() for p in self.net.parameters())
        trainable_params = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        print(f"\n[模型信息]")
        print(f"  网络结构: {self.net.__class__.__name__}")
        print(f"  总参数量: {total_params:,} 个")
        print(f"  可训练参数量: {trainable_params:,} 个\n")
        # -------------------------------------------------

        earlystop.on_train_begin()
        end = time.perf_counter()
        # if verbose == 0:
        #     task = progress.add_task('Training...',
        #                              total=max_epoch,
        #                              best=0,
        #                              best_epoch=0)
        #     progress.start()
        # N = len(train_dataloader.dataset.pair_list)
        loss_save = []
        start = end
        # root_path = os.path.dirname(save_checkpoint.__self__.model_save_path)
        # print(root_path)

        best_validation_dice = 0.0
        for e in range(start_epoch, max_epoch):
            # self.dynamic_lambda(e)
            epoch_start = time.perf_counter()
            # train_loss_dict = self.trainIter(N, sampling_size, p, train_dataloader, optimizer, e)
            train_loss_dict = self.trainIter(None, None, None, train_dataloader, optimizer, e)
            # validation
            validation_dice = self.validationIter(validation_dataloader)

            # if e == 1000:
            #     optimizer_path = os.path.join(root_path, f"optimizer_{e}.pth")
            #     torch.save(optimizer.state_dict(), optimizer_path)

            # 记录曲线
            # if validation_dice > best_validation_dice:  # 最佳dice
            #     best_validation_dice = validation_dice
            #     logger.add_scalar('Best/validation_dice', best_validation_dice, e + 1)
            # # loss
            # logger.add_scalar(f'loss', train_loss_dict['loss'], e + 1)

            # save checkpoint
            if save_checkpoint:
                save_checkpoint(self.net, e + 1)

            # console
            train_loss_mean_str = ''
            temp = []
            for key in train_loss_dict:
                train_loss_mean_str += '%s : %.6f, ' % (key, train_loss_dict[key])
                temp.append(train_loss_dict[key])
            epoch_end = time.perf_counter()
            loss_save.append(temp)
            if e % 1 == 0:
                with open('../loss_save.csv', 'a') as csvfile:
                    writer = csv.writer(csvfile, quoting=csv.QUOTE_NONNUMERIC)
                    writer.writerows(loss_save)
                    loss_save.clear()
                    csvfile.close()

            if verbose:
                print('epoch:', e + 1, ', total cost time:', '%.2f' % ((epoch_end - start) / 60), '(m)',
                      ', current epoch cost time:', '%.3f' % (epoch_end - epoch_start), '(s), ',
                      train_loss_mean_str, 'DICE on validation:', '%.3f' % validation_dice)

            # TODO:Logger for Tensorboard
            # TODO:Visualization for Tensorboard

            # early stop
            if earlystop.on_epoch_end(e + 1, validation_dice, self.net) and e >= max_epoch:
                break
        return earlystop.best

    def trainIter(self, N, sampling_size, p, dataloader: DataLoader, optimizer: torch.optim.Optimizer,
                  epoch) -> dict:
        train_loss_dict = {}
        for data in dataloader:  # dataloader类似于迭代器
            src = data['src']['img'].to(self.device)
            tgt = data['tgt']['img'].to(self.device)
            optimizer.zero_grad()
            # forward to loss
            # Ps: loss_dict including loss, similarity loss and KL divergence.
            # if epoch > 1000:
            #     loss_dict = self.net.objective(src, tgt, True)
            # else:
            # loss_dict = self.net.objective(src, tgt, False)
            loss_dict = self.net.objective(src, tgt)

            '''[Model structure visualization]
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter()
            writer.add_graph(self.net, (src, tgt))
            writer.close()
            '''

            loss = loss_dict['loss'].mean()
            # backward
            loss.backward()
            # update
            optimizer.step()
            for key in loss_dict:
                loss_mean = loss_dict[key].mean().item()
                if key not in train_loss_dict:
                    train_loss_dict[key] = [loss_mean]
                else:
                    train_loss_dict[key].append(loss_mean)

        for key in train_loss_dict:
            train_loss_dict[key] = np.mean(train_loss_dict[key])
        return train_loss_dict

    def validationIter(self, dataloader: DataLoader):
        dice_list = []
        with torch.no_grad():
            # dice_estimator = DiceCoefficient()
            dice_estimator = DiceCoefficientAll()
            for data in dataloader:
                src = data['src'][0].to(self.device).float()
                tgt = data['tgt'][0].to(self.device).float()
                # regard all types of segmeant as one
                src_seg = data['src_seg'][0].to(self.device).float()
                tgt_seg = data['tgt_seg'][0].to(self.device).int()
                Draw = False
                # result = self.net.test(src, tgt, Draw)
                result = self.net.test(src, tgt)
                phi = result[0]
                warped_src_seg = self.net.transformer(src_seg, phi, mode='nearest')
                # dice = dice_estimator(tgt_seg, warped_src_seg)
                dice = dice_estimator(tgt_seg, warped_src_seg.int()).unsqueeze(0)
                dice_list.append(dice)
            # statistics
            dice_tensor = torch.cat(dice_list, 0)
            return dice_tensor.mean().item()
            
    def test(self,
             dataloader: DataLoader,
             name: str = None,
             network: str = None,
             excel_save_path: str = None,
             verbose=2):

        start_time = time.perf_counter()

        metric_test = MetricTest()
        total_var_list = []  # 存储每个样本的平均方差
        with torch.no_grad():
            for data in dataloader:
                now_time = time.perf_counter()

                
                src = data['src'][0].to(self.device).float()
                tgt = data['tgt'][0].to(self.device).float()
                case_no = data['case_no'].item()
                src_seg = data['src_seg'][0].to(self.device).float()
                tgt_seg = data['tgt_seg'][0].to(self.device).float()
                slc_idx = data['slice']
                resolution = data['resolution'].item()

                results_t = self.net.test(src, tgt, N=5, steps=2, lr=5e-4)
                results_s = self.net.test(tgt, src, N=5, steps=2, lr=5e-4)
     
                phis_t = results_t[0]
                phit_s = results_s[0]

                # 单次计算
                warped_src_seg = self.net.transformer(src_seg,
                                                      phis_t,
                                                      mode='nearest')
                warped_tgt_seg = self.net.transformer(tgt_seg,
                                                      phit_s,
                                                      mode='nearest')
                
                metric_test.testMetrics(src_seg.int(), warped_src_seg.int(),
                                        tgt_seg.int(), warped_tgt_seg.int(),
                                        resolution, case_no, slc_idx)
                metric_test.testFlow(phis_t, phit_s, case_no)
                print(f"Case_no:{case_no}, Time cost: {now_time - start_time:.2f} seconds")

        mean = metric_test.mean()
        end_time = time.perf_counter()
        test_time = end_time - start_time
        print(f"Test time: {test_time:.2f} seconds")

        if verbose >= 2:
            name = 'test'
            metric_test.saveAsExcel(network, name, excel_save_path)
        if verbose >= 1:
            metric_test.output()
        return mean, metric_test.details

    # def test(self,
    #          dataloader: DataLoader,
    #          name: str = 'Test',
    #          network: str = None,
    #          excel_save_path: str = None,
    #          verbose=2):
    
    #     start_time = time.perf_counter()
    #     metric_test = MetricTest()
    
    #     total_var_list = []
    #     total_mean_list = []  # 新增：记录每个case的形变均值

                
    #     with torch.no_grad():
    #         for data in dataloader:
    #             src = data['src'][0].to(self.device).float()
    #             tgt = data['tgt'][0].to(self.device).float()
    #             case_no = data['case_no'].item()
    #             src_seg = data['src_seg'][0].to(self.device).float()
    #             tgt_seg = data['tgt_seg'][0].to(self.device).float()
    #             slc_idx = data['slice']
    #             resolution = data['resolution'].item()
    
    #             results_t = self.net.test(src, tgt)
    #             resultt_s = self.net.test(tgt, src)

    #             # for name, m in self.net.named_modules():
    #             #     if 'BayesConv1dLRT' in m.__class__.__name__:
    #             #         if hasattr(m, 'last_mean') and hasattr(m, 'last_var') \
    #             #            and m.last_mean is not None and m.last_var is not None:
    #             #             print(f"[{name}] mean={m.last_mean:.6f}, var={m.last_var:.6f}")
                
    #             # if isinstance(results_t, (list, tuple)) and len(results_t) >= 2:
    #             #     phis_t, phi_var_t = results_t[0], results_t[1]
    #             #     phit_s, phi_var_s = resultt_s[0], resultt_s[1]
    
    #             #     # 统计均值与方差
    #             #     avg_mean_t = phis_t.mean().item()
    #             #     avg_mean_s = phit_s.mean().item()
    #             #     avg_var_t = phi_var_t.mean().item()
    #             #     avg_var_s = phi_var_s.mean().item()
    
    #             #     avg_mean_case = (avg_mean_t + avg_mean_s) / 2
    #             #     avg_var_case = (avg_var_t + avg_var_s) / 2
    
    #             #     total_mean_list.append(avg_mean_case)
    #             #     total_var_list.append(avg_var_case)
    
    #             #     print(f"[Case {case_no:03d}] "
    #             #           f"Mean(φ): {avg_mean_case:.6f} | "
    #             #           f"Var(φ): {avg_var_case:.6f}")
    
    #             # else:
    #             #     phis_t = results_t[0]
    #             #     phit_s = resultt_s[0]
    #             phis_t = results_t[0]
    #             phit_s = resultt_s[0]
    #             # ---------------------------------
    #             # 应用形变场
    #             # ---------------------------------
    #             warped_src_seg = self.net.transformer(src_seg, phis_t, mode='nearest')
    #             warped_tgt_seg = self.net.transformer(tgt_seg, phit_s, mode='nearest')
    
    #             # ---------------------------------
    #             # 计算指标
    #             # ---------------------------------
    #             metric_test.testMetrics(
    #                 src_seg.int(), warped_src_seg.int(),
    #                 tgt_seg.int(), warped_tgt_seg.int(),
    #                 resolution, case_no, slc_idx
    #             )
    #             metric_test.testFlow(phis_t, phit_s, case_no)
    
    #     # ---------------------------------
    #     # 汇总输出
    #     # ---------------------------------
    #     mean = metric_test.mean()
    
    #     # if len(total_var_list) > 0:
    #     #     avg_var_all = sum(total_var_list) / len(total_var_list)
    #     #     avg_mean_all = sum(total_mean_list) / len(total_mean_list)
    #     #     print(f"\n>>> Average φ Mean (across all cases): {avg_mean_all:.8f}")
    #     #     print(f">>> Average φ Variance (across all cases): {avg_var_all:.8f}")
    
    #     end_time = time.perf_counter()
    #     test_time = end_time - start_time
    #     print(f"Test time: {test_time:.2f} seconds")
    
    #     if verbose >= 2:
    #         metric_test.saveAsExcel(network, name, excel_save_path)
    #     if verbose >= 1:
    #         metric_test.output()
    
    #     return mean, metric_test.details

    def hyperOpt(self,
                 hyperparams,
                 load_checkpoint,
                 n_trials,
                 train_dataloader: DataLoader,
                 validation_dataloader: DataLoader,
                 test_dataloader: DataLoader,
                 earlystop: EarlyStopping,
                 logger: SummaryWriter,
                 max_epoch=500,
                 lr=1e-4):
        def objective(trial: optuna.Trial):
            hyperparams = trial.study.user_attrs['hyperparams']
            params_instance = ParamsAll(trial, hyperparams)
            print(params_instance)
            load_checkpoint(self.net, 0)
            self.net.setHyperparam(**params_instance)

            self.train(train_dataloader,
                       validation_dataloader,
                       None,
                       earlystop,
                       None,
                       0,
                       max_epoch,
                       lr,
                       v_step=0,
                       verbose=0)

            res, _ = self.test(test_dataloader, verbose=0)
            print(res)
            return 1 - res['mean']

        study = optuna.create_study()
        study.set_user_attr('hyperparams', hyperparams)
        study.optimize(objective, n_trials, n_jobs=1)
        print(study.best_params)
        return study.best_params

    def speedTest(self, dataloader: DataLoader, device_type='gpu'):
        case_time = []
        slice_time = []
        if device_type == 'cpu':
            self.net.cpu()
        with torch.no_grad():
            for data in dataloader:
                if device_type == 'gpu':
                    src = data['src'][0].to(self.device).float()
                    tgt = data['tgt'][0].to(self.device).float()
                else:
                    src = data['src'][0].cpu().float()
                    tgt = data['tgt'][0].cpu().float()
                torch.cuda.synchronize()
                start = time.time()
                result = self.net.test(src, tgt)
                torch.cuda.synchronize()
                end = time.time()
                case_time.append(end - start)

                torch.cuda.synchronize()
                for i in range(src.size()[0]):
                    start = time.time()
                    result = self.net.test(src[i:i + 1], tgt[i:i + 1])
                    torch.cuda.synchronize()
                    end = time.time()
                    slice_time.append(end - start)
        case_res = {'mean': np.mean(case_time), 'std': np.std(case_time)}
        slice_res = {'mean': np.mean(slice_time), 'std': np.std(slice_time)}
        print(device_type)
        print('case', '%.3f(%.3f)' % (case_res['mean'], case_res['std']))
        print('slice', '%.3f(%.3f)' % (slice_res['mean'], slice_res['std']))

    def estimate(self, case_data: torch.Tensor):
        with torch.no_grad():
            src = case_data['src'].to(self.device).float()
            tgt = case_data['tgt'].to(self.device).float()
            src_seg = case_data['src_seg'].to(self.device).float()
            tgt_seg = case_data['tgt_seg'].to(self.device).float()
            slc_idx = case_data['slice']
            result = self.net.test(src, tgt)
            phi = result[0]
            warped_src = self.net.transformer(src, phi)
            warped_src_seg = self.net.transformer(src_seg, phi, mode='nearest')

            res = {
                'src': src.cpu().numpy()[:, 0, :, :],
                'tgt': tgt.cpu().numpy()[:, 0, :, :],
                'src_seg': src_seg.cpu().numpy()[:, 0, :, :],
                'tgt_seg': tgt_seg.cpu().numpy()[:, 0, :, :],
                'phi': phi.cpu().numpy(),
                'warped_src': warped_src.cpu().numpy()[:, 0, :, :],
                'warped_src_seg': warped_src_seg.cpu().numpy()[:, 0, :, :],
                'slc_idx': slc_idx
            }
            return res
