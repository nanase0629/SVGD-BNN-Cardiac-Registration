import os
import time

import numpy as np
import optuna
import torch
from Metrics import MetricTest
from Modules.Loss import DiceCoefficientAll
from Networks import BaseRegistraionNetwork
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from Utils import EarlyStopping, ParamsAll
from Networks.ConvBlock import LearnablePriorBayesConv2d
import csv as csv

import plotly.express as px
from sklearn.manifold import TSNE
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

        # 新增：如果是继续训练，加载优化器状态
        # if start_epoch > 0:
        #     optimizer_path = os.path.join(root_path, f"optimizer_{start_epoch - 1}.pth")
        #     if os.path.exists(optimizer_path):
        #         optimizer.load_state_dict(torch.load(optimizer_path))

        best_validation_dice = 0.0
        
        loss_record = []   # [(epoch, loss)]
        dice_record = []   # [(epoch, dice)]

        best_loss = float('inf')
        best_dice = 0.0
        
        for e in range(start_epoch, max_epoch):
            # self.dynamic_lambda(e)
            epoch_start = time.perf_counter()

            # if e >= 2000 and (e-2000)%50==0:# and (e-2000)%10==0:
            #     self.net.select_layer = self.net.encoder.select_layer_for_bnn()
            #     self.net.encoder.freeze_variance_except_max()

            # train_loss_dict = self.trainIter(N, sampling_size, p, train_dataloader, optimizer, e)
            train_loss_dict = self.trainIter(None, None, None, train_dataloader, optimizer, e)

            # if e >= 2000 and (e-2000)%50==0:# and (e-2000)%10==0:
            #     self.net.encoder.record_bnn_layer_selection(e)

            # validation
            validation_dice = self.validationIter(validation_dataloader)

            epoch_loss = train_loss_dict['loss']

            # ---- loss：只在下降时记录 ----
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                loss_record.append((e + 1, epoch_loss))

            # ---- dice：只在上升时记录 ----
            if validation_dice > best_dice:
                best_dice = validation_dice
                dice_record.append((e + 1, validation_dice))
                        
            # 记录曲线
            # if validation_dice > best_validation_dice:  # 最佳dice
            #     best_validation_dice = validation_dice
            #     logger.add_scalar('Best/validation_dice', best_validation_dice, e+1)
            # # loss
            # logger.add_scalar(f'loss', train_loss_dict['loss'], e + 1)
            # logger.add_scalar(f'loss', train_loss_dict['KL_loss'], e + 1)
            # logger.add_scalar(f'loss', train_loss_dict['loss_BNN'], e + 1)
            # if e == 1000:
            #     optimizer_path = os.path.join(root_path, f"optimizer_{e}.pth")
            #     torch.save(optimizer.state_dict(), optimizer_path)

            # save checkpoint
            if save_checkpoint:
                save_checkpoint(self.net, e + 1)

            # console
            train_loss_mean_str = ''
            temp = []
            for key in train_loss_dict:
                train_loss_mean_str += '%s : %.10f, ' % (key, train_loss_dict[key])
                temp.append(train_loss_dict[key])
            epoch_end = time.perf_counter()

            # loss_save.append(temp)
            # if e % 1 == 0:
            #     with open('../loss_save.csv', 'a') as csvfile:
            #         writer = csv.writer(csvfile, quoting=csv.QUOTE_NONNUMERIC)
            #         writer.writerows(loss_save)
            #         loss_save.clear()
            #         csvfile.close()

            if verbose:
                print('epoch:', e + 1, ', total cost time:', '%.2f' % ((epoch_end - start) / 60), '(m)',
                      ', current epoch cost time:', '%.3f' % (epoch_end - epoch_start), '(s), ',
                      train_loss_mean_str, 'DICE on validation:', '%.3f' % validation_dice)

            # TODO:Logger for Tensorboard
            # TODO:Visualization for Tensorboard

            # early stop
            if earlystop.on_epoch_end(e + 1, validation_dice, self.net) and e >= max_epoch:
                # if verbose == 0:
                #     progress.update(task,
                #                     advance=1,
                #                     best=earlystop.best,
                #                     best_epoch=earlystop.best_epoch,
                #                     refresh=True)
                #     time.sleep(0.0001)
                #     progress.stop_task(task)
                #     progress.remove_task(task)
                break
            # if verbose == 0:
            #     progress.update(task,
            #                     advance=1,
            #                     best=earlystop.best,
            #                     best_epoch=earlystop.best_epoch,
            #                     refresh=True)
            #     time.sleep(0.0001)

        # self.net.encoder.selection_logger.save_to_file()

        # plt.figure(figsize=(10, 6))  # 增加图形大小
        # for module in self.net.modules():
        #     if isinstance(module, LearnablePriorBayesConv2d):
        #         plt.plot(module.variance_history, label='Layer {}'.format(module))
        # plt.xlabel('Iterations')
        # plt.ylabel('Variance A^{-1}', labelpad=15, fontsize=12)  # 设置 y 轴标题和距离
        # plt.title('Prior Distribution Variance Over Training')
        # plt.legend()
        # plt.tight_layout()  # 自动调整布局
        # plt.savefig('variance_plot.png', dpi=300)  # 保存图形
        # plt.close()

        self.plot_loss_and_dice(loss_record, dice_record, save_path='training_curve.png')
        
        return earlystop.best

    def plot_loss_and_dice(self, loss_record, dice_record, save_path=None):
        plt.figure(figsize=(10, 4))

        # ---- Loss ----
        plt.subplot(1, 2, 1)
        if len(loss_record) > 0:
            epochs, losses = zip(*loss_record)
            plt.plot(epochs, losses, marker='o')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss (Monotonic Decrease)')
        plt.grid(True)

        # ---- Dice ----
        plt.subplot(1, 2, 2)
        if len(dice_record) > 0:
            epochs, dices = zip(*dice_record)
            plt.plot(epochs, dices, marker='o')
        plt.xlabel('Epoch')
        plt.ylabel('Dice')
        plt.title('Validation Dice (Monotonic Increase)')
        plt.grid(True)

        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, dpi=300)

        plt.show()
    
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
        model_processing_time = 0.0
        metric_test = MetricTest()

        # alpha_data_by_dataset = {
        #     "YORK": [],
        #     "MICCAI": [],
        #     "ACDC": []
        # }

        # csv_dir = './results_csv'
        # csv_path = os.path.join(csv_dir, 'case_metrics_record1.csv')
        #
        # os.makedirs(csv_dir, exist_ok=True)
        #
        # if not os.path.exists(csv_path):
        #     with open(csv_path, 'w', newline='') as f:
        #         writer = csv.writer(f)
        #         writer.writerow([
        #             'case_no', 'dataset', 'slice', 'organ', 'stage',
        #             'Dice', 'HD', 'SymAPD', 'APDgt_pred', 'APDpred_gt',
        #             'BE', 'Jacobian'
        #         ])
        # self.net.reset_var()
        alpha_data_by_dataset_SVGD = {
            "YORK": [],
            "MICCAI": [],
            "ACDC": []
        }
        alpha_data_by_dataset_BNN = {
            "YORK": [],
            "MICCAI": [],
            "ACDC": []
        }
        with torch.no_grad():
            for data in dataloader:
                iter_start = time.perf_counter()
                src = data['src'][0].to(self.device).float()
                tgt = data['tgt'][0].to(self.device).float()
                case_no = data['case_no'].item()
                src_seg = data['src_seg'][0].to(self.device).float()
                tgt_seg = data['tgt_seg'][0].to(self.device).float()
                slc_idx = data['slice']
                resolution = data['resolution'].item()
                # Draw = False
                # # results_t = self.net.test(src, tgt, Draw)
                
                results_t = self.net.test(src, tgt)
                resultt_s = self.net.test(tgt, src)  # 这里为什么要测目标图像到原图像的flow?

                # 原始返回phi、w_src
                phis_t = results_t[0]
                phit_s = resultt_s[0]

                # Normal BNN test
                # results_t = self.net.test_BNN(src, tgt, N=5, sampling_std_scale=0.01, verbose=False)
                # results_s = self.net.test_BNN(tgt, src, N=5, sampling_std_scale=0.01, verbose=False)
                # phis_t = results_t #, res_t, p_vectors_BNN, cb_BNN
                # phit_s= results_s #, res_s, _, _
                
                # with torch.enable_grad():
                #     results_t = self.net.test_with_svgd(src, tgt, N=5, steps=50, lr=5e-4, sampling_std_scale=0.01, verbose=False) # C:lr=5e-2
                #     results_s = self.net.test_with_svgd(tgt, src, N=5, steps=50, lr=5e-4, sampling_std_scale=0.01, verbose=False)   
                #     phis_t = results_t#, res_t, p_vectors_SVGD, pr_vectors_SVGD, cb_SVGD
                #     phit_s = results_s#, res_s, _, _, _
                
            
                # 单次计算
                warped_src_seg = self.net.transformer(src_seg,
                                                      phis_t,
                                                      mode='nearest')
                warped_tgt_seg = self.net.transformer(tgt_seg,
                                                      phit_s,
                                                      mode='nearest')

                iter_model_end = time.perf_counter()
                model_processing_time += (iter_model_end - iter_start)

                metric_test.testMetrics(src_seg.int(), warped_src_seg.int(),
                                                      tgt_seg.int(), warped_tgt_seg.int(),
                                                      resolution, case_no, slc_idx)
                metric_test.testFlow(phis_t, phit_s, case_no)

                # metric_test.record(
                #     case_no=case_no,
                #     nlpd=res_t['nlpd_mean'],
                #     ece=res_t['ece'],
                #     particle_variance=res_t['particle_variance'],
                #     pairwise_distance=res_t['pairwise_distance'],
                # )
                
                # for i in range(p_vectors_SVGD.shape[0]):
                #     vec = p_vectors_SVGD[i].cpu().numpy()
                #     if case_no <= 33:
                #         alpha_data_by_dataset_SVGD["YORK"].append(vec)
                #     elif case_no <= 78:
                #         alpha_data_by_dataset_SVGD["MICCAI"].append(vec)
                #     else:
                #         alpha_data_by_dataset_SVGD["ACDC"].append(vec)
                
                # # p_vectors_BNN
                # for i in range(pr_vectors_SVGD.shape[0]):
                #     vec = pr_vectors_SVGD[i].cpu().numpy()
                #     if case_no <= 33:
                #         alpha_data_by_dataset_BNN["YORK"].append(vec)
                #     elif case_no <= 78:
                #         alpha_data_by_dataset_BNN["MICCAI"].append(vec)
                #     else:
                #         alpha_data_by_dataset_BNN["ACDC"].append(vec)
                
                dataset_name = metric_test.getDatasetName(case_no)
                print(f"Case_no:{case_no}")
                #
                # # --- 写入 CSV ---
                # num_slices = len(slc_idx)
                # slc_idx = [int(t) for t in data['slice']]
                # with open(csv_path, 'a', newline='') as f:
                #     writer = csv.writer(f)
                #
                #     for organ, organ_values in dice_result.items():
                #         if organ == "flow":
                #             continue
                #
                #         for stage, metrics in organ_values.items():
                #
                #             # --------- 统一保证所有指标都变成 slice-level list ---------
                #             def ensure_list(x):
                #                 if isinstance(x, float) or isinstance(x, int):
                #                     return [x] * num_slices
                #                 return x  # already slice list
                #
                #             dice_vals = ensure_list(metrics["Dice"])
                #             hd_vals = ensure_list(metrics["HD"])
                #             sym_vals = ensure_list(metrics["SymAPD"])
                #             apdgt_vals = ensure_list(metrics["APDgt_pred"])
                #             apdpred_vals = ensure_list(metrics["APDpred_gt"])
                #
                #         # ---- 写入到 CSV，每个 slice 一行 ----
                #         for i in range(num_slices):
                #             writer.writerow([
                #                 case_no, dataset_name, slc_idx[i], organ, stage,
                #                 dice_vals[i],
                #                 hd_vals[i],
                #                 sym_vals[i],
                #                 apdgt_vals[i],
                #                 apdpred_vals[i],
                #                 '', ''
                #             ])
                #
                #     # ----- 写 Flow -----
                #     for stage, fvals in flow_result.items():
                #         be_mean = float(np.mean(fvals["BE"]))
                #         jac_mean = float(np.mean(fvals["Jacobian"]))
                #
                #         writer.writerow([
                #             case_no, dataset_name, "ALL", "flow", stage,  # slice 使用 “ALL”
                #             "", "", "", "", "",  # segmentation metrics empty
                #             be_mean,
                #             jac_mean
                #         ])
                # T-SNE
                # alpha_vectors = results_t[2]  # shape: [B, N*D]
                # for i in range(alpha_vectors.shape[0]):
                #     vec = alpha_vectors[i].cpu().numpy()
                #     if case_no <= 33:
                #         alpha_data_by_dataset["YORK"].append(vec)
                #     elif case_no <= 78:
                #         alpha_data_by_dataset["MICCAI"].append(vec)
                #     else:
                #         alpha_data_by_dataset["ACDC"].append(vec)
        # metric_test.saveDetails("./results_pkl/run2.pkl")
        mean = metric_test.mean()

        # 获取var（标量值）
        # average_var = self.net.get_average_variance()
        # print(f"Average Deformation VAR: {average_var:.8f}")  # 输出一个标量值
        
        # 获取snr（标量值）
        # average_snr = self.net.get_average_snr()
        # print(f"Average Deformation SNR: {average_snr:.8f}")  # 输出一个标量值

        # self.visualize_alpha_tsne(alpha_data_by_dataset)
        
        # def _print_alpha_stats(name, alpha_dict):
        #     print(f"\n[{name}] alpha statistics:")
        #     total = 0
        #     for ds, vecs in alpha_dict.items():
        #         n = len(vecs)
        #         total += n
        #         print(f"  Dataset {ds}: {n} samples")
        #     print(f"  ==> Total {name}: {total}")

        # _print_alpha_stats("SVGD", alpha_data_by_dataset_SVGD)
        # _print_alpha_stats("BNN",  alpha_data_by_dataset_BNN)
            
        # def subsample_by_dataset_proportion(
        #     alpha_data_by_dataset,
        #     total_keep=100,
        #     seed=42,
        # ):
        #     """
        #     按 dataset 比例下采样 alpha embedding
        #     支持:
        #     - dict[str, list[Tensor]]
        #     - dict[str, Tensor[N, D]]

        #     Returns:
        #         new_alpha_data_by_dataset: same type as input
        #         selected_indices: dict[str, np.ndarray]
        #     """
        #     rng = np.random.RandomState(seed)

        #     dataset_names = list(alpha_data_by_dataset.keys())

        #     # -------- 1) 统计每个 dataset 的样本数 --------
        #     dataset_sizes = {}
        #     for k in dataset_names:
        #         v = alpha_data_by_dataset[k]
        #         if isinstance(v, list):
        #             dataset_sizes[k] = len(v)
        #         elif torch.is_tensor(v):
        #             dataset_sizes[k] = v.shape[0]
        #         else:
        #             raise TypeError(f"Unsupported type for dataset {k}: {type(v)}")

        #     total_samples = sum(dataset_sizes.values())
        #     if total_samples == 0:
        #         raise ValueError("alpha_data_by_dataset is empty.")

        #     # -------- 2) 计算每个 dataset 保留多少 --------
        #     keep_counts = {}
        #     for k, n in dataset_sizes.items():
        #         keep_counts[k] = max(1, int(round(n / total_samples * total_keep)))

        #     # 修正 rounding 误差
        #     diff = total_keep - sum(keep_counts.values())
        #     if diff != 0:
        #         sorted_keys = sorted(
        #             dataset_names,
        #             key=lambda k: dataset_sizes[k],
        #             reverse=(diff > 0),
        #         )
        #         for k in sorted_keys:
        #             if diff == 0:
        #                 break
        #             keep_counts[k] += 1 if diff > 0 else -1
        #             diff += -1 if diff > 0 else 1

        #     # -------- 3) 真正采样 --------
        #     new_alpha_data = {}
        #     selected_indices = {}

        #     for k in dataset_names:
        #         n = dataset_sizes[k]
        #         keep_n = min(keep_counts[k], n)

        #         idx = rng.choice(n, size=keep_n, replace=False)
        #         idx = np.sort(idx)
        #         selected_indices[k] = idx

        #         v = alpha_data_by_dataset[k]
        #         if isinstance(v, list):
        #             new_alpha_data[k] = [v[i] for i in idx]
        #         else:  # Tensor
        #             new_alpha_data[k] = v[idx]

        #     return new_alpha_data, selected_indices            
            
            
        # TARGET_POINTS = 100

        # # 1) 先用 BNN 计算比例与索引
        # alpha_data_by_dataset_BNN_sub, selected_indices = (
        #     subsample_by_dataset_proportion(
        #         alpha_data_by_dataset_BNN,
        #         total_keep=TARGET_POINTS,
        #         seed=42,
        #     )
        # )

        # # 2) 用“同一批索引”裁 SVGD
        # alpha_data_by_dataset_SVGD_sub = {}
        # for k, idx in selected_indices.items():
        #     v = alpha_data_by_dataset_SVGD[k]

        #     if isinstance(v, list):
        #         alpha_data_by_dataset_SVGD_sub[k] = [v[i] for i in idx]
        #     elif torch.is_tensor(v):
        #         alpha_data_by_dataset_SVGD_sub[k] = v[idx]
        #     else:
        #         raise TypeError(f"Unsupported type for dataset {k}: {type(v)}")

        # # 3) 再传给可视化
        # self.visualize_alpha_tsne_compare(
        #     alpha_data_by_dataset_SVGD_sub,
        #     alpha_data_by_dataset_BNN_sub,
        #     color_by_dataset=False,
        #     filename_prefix="T-sne-BNN",
        # )
        
        
        # self.visualize_alpha_tsne_compare(alpha_data_by_dataset_SVGD, alpha_data_by_dataset_BNN,color_by_dataset=True,filename_prefix="T-sne-BNN")

        end_time = time.perf_counter()
        test_time = end_time - start_time
        print(f"Test time: {test_time:.2f} seconds")
        print(f"Model processing time (excluding metrics): {model_processing_time:.2f} seconds")

        if verbose >= 2:
            name = 'Test-NetGIBNN'
            metric_test.saveAsExcel(network, name, excel_save_path)
        if verbose >= 1:
            metric_test.output()
        return mean, metric_test.details

    def visualize_alpha_tsne(self, alpha_data_by_dataset, save_dir="t-SNE_better_scale_new", filename="alpha_tsne_MICCAI.png"):
        """
        alpha_data_by_dataset: {
            "DatasetA": [vec1, vec2, ...],  # 每个 vec 是 np.ndarray, shape (D,)
            "DatasetB": [...],
            ...
        }
        save_dir: 保存目录
        filename: 输出文件名
        """

        # 1. 收集 X (num_cases, D) 和 labels (num_cases,)
        X_list = []
        labels = []
        for ds_name, vec_list in alpha_data_by_dataset.items():
            for vec in vec_list:
                X_list.append(vec)
                labels.append(ds_name)

        if not X_list:
            print("❌ No alpha vectors to visualize.")
            return

        X = np.stack(X_list, axis=0)  # shape = (num_cases, D)
        labels = np.array(labels)

        # 2. t-SNE 降到 2D
        tsne = TSNE(n_components=2, random_state=42)
        Z = tsne.fit_transform(X)  # shape = (num_cases, 2)

        # 3. 绘图
        plt.figure(figsize=(8, 6))
        for ds_name in np.unique(labels):
            idx = (labels == ds_name)
            plt.scatter(Z[idx, 0], Z[idx, 1],
                        label=ds_name,
                        alpha=0.7, s=30)
        plt.legend(title="Dataset", fontsize=14, title_fontsize=16)
        plt.title("MICCAI", fontsize=16)
        plt.grid(False)

        plt.xlim(-75, 75)
        plt.ylim(-50, 50)

        plt.xticks([])
        plt.yticks([])

        plt.tight_layout()

        # 4. 保存图片
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, filename)
        plt.savefig(path, dpi=300)
        plt.close()
        print(f"✅ t-SNE plot saved to: {path}")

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
            # result = self.net.test(src, tgt)
            # phi = result[0]
            with torch.enable_grad():
                    result = self.net.test_with_svgd(src, tgt, N=5, steps=50, lr=5e-3, sampling_std_scale=0.01, verbose=True)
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

    def visualize_alpha_tsne_compare(
        self,
        alpha_data_by_dataset_SVGD,
        alpha_data_by_dataset_BNN,
        save_dir="T-sne",
        filename_prefix="alpha_compare",
        perplexity=20,
        pca_dim=50,
        random_state=42,
        color_by_dataset=True,
    ):
        """
        Produce three t-SNE figures with shared embedding:
        - SVGD-only
        - BNN-only
        - Joint (BNN -> SVGD with arrows)

        color_by_dataset:
            True  -> color encodes dataset
            False -> SVGD=yellow, BNN=blue, no legend
        """

        import os
        import numpy as np
        import matplotlib.pyplot as plt
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE

        os.makedirs(save_dir, exist_ok=True)

        # ------------------ helper ------------------
        def flatten_dict(d):
            X, labels = [], []
            for ds, vecs in d.items():
                for v in vecs:
                    X.append(np.asarray(v).reshape(-1))
                    labels.append(ds)
            if len(X) == 0:
                return np.zeros((0, 0)), np.array([], dtype=object)
            return np.stack(X, axis=0), np.array(labels, dtype=object)

        # ------------------ flatten ------------------
        X_svgd, ds_svgd = flatten_dict(alpha_data_by_dataset_SVGD)
        X_bnn,  ds_bnn  = flatten_dict(alpha_data_by_dataset_BNN)

        n_svgd, n_bnn = X_svgd.shape[0], X_bnn.shape[0]
        if n_svgd == 0 and n_bnn == 0:
            print("❌ No data to visualize.")
            return

        # ------------------ joint data ------------------
        if n_svgd > 0 and n_bnn > 0:
            X_all = np.concatenate([X_svgd, X_bnn], axis=0)
            ds_all = np.concatenate([ds_svgd, ds_bnn], axis=0)
            method_all = np.array(["SVGD"] * n_svgd + ["BNN"] * n_bnn)
        elif n_svgd > 0:
            X_all, ds_all = X_svgd, ds_svgd
            method_all = np.array(["SVGD"] * n_svgd)
        else:
            X_all, ds_all = X_bnn, ds_bnn
            method_all = np.array(["BNN"] * n_bnn)

        # ------------------ PCA + normalize ------------------
        scaler = StandardScaler()
        n_comp = min(pca_dim, X_all.shape[1], X_all.shape[0] - 1) if X_all.shape[0] > 1 else 1
        if n_comp >= 1 and X_all.shape[1] > n_comp:
            X_all = PCA(
                n_components=n_comp,
                whiten=True,
                random_state=random_state
            ).fit_transform(X_all)

        X_all = scaler.fit_transform(X_all)

        # ------------------ t-SNE ------------------
        Z_all = TSNE(
            n_components=2,
            init="pca",
            perplexity=perplexity,
            random_state=random_state
        ).fit_transform(X_all)

        Z_all = (Z_all - Z_all.mean(0)) / (Z_all.std(0) + 1e-8)

        Z_svgd = Z_all[:n_svgd] if n_svgd > 0 else np.zeros((0, 2))
        Z_bnn  = Z_all[n_svgd:] if n_bnn > 0 else np.zeros((0, 2))

        # ------------------ scatter helper ------------------
        def scatter_simple(Z, labels, title, fname, color):
            plt.figure(figsize=(7, 6))

            if color_by_dataset:
                cmap = plt.get_cmap("tab10")
                for i, ds in enumerate(np.unique(labels)):
                    idx = labels == ds
                    plt.scatter(
                        Z[idx, 0], Z[idx, 1],
                        s=40, alpha=0.75,
                        color=cmap(i % 10),
                        label=ds
                    )
                plt.legend(fontsize=9)
            else:
                plt.scatter(
                    Z[:, 0], Z[:, 1],
                    s=40, alpha=0.8,
                    color=color
                )

            plt.title(title)
            plt.xticks([]); plt.yticks([])
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, fname), dpi=300)
            plt.close()

        # ------------------ SVGD-only ------------------
        if n_svgd > 0:
            scatter_simple(
                Z_svgd, ds_svgd,
                title="SVGD (shared coords)",
                fname=f"{filename_prefix}_SVGD.png",
                color="gold"
            )

        # ------------------ BNN-only ------------------
        if n_bnn > 0:
            scatter_simple(
                Z_bnn, ds_bnn,
                title="BNN (shared coords)",
                fname=f"{filename_prefix}_BNN.png",
                color="tab:blue"
            )

        # ------------------ Joint plot ------------------
        plt.figure(figsize=(8, 6))
        cmap = plt.get_cmap("tab10")

        for i, ds in enumerate(np.unique(ds_all)):
            idx_s = (method_all == "SVGD") & (ds_all == ds)
            idx_b = (method_all == "BNN")  & (ds_all == ds)

            Z_s = Z_all[idx_s]
            Z_b = Z_all[idx_b]

            n_pair = min(len(Z_s), len(Z_b))
            if n_pair == 0:
                continue

            if color_by_dataset:
                color = cmap(i % 10)
                color_bnn = color
                color_svgd = color
            else:
                color_bnn = "tab:blue"
                color_svgd = "gold"

            # points
            plt.scatter(
                Z_b[:n_pair, 0], Z_b[:n_pair, 1],
                s=35, alpha=0.7, color=color_bnn
            )
            plt.scatter(
                Z_s[:n_pair, 0], Z_s[:n_pair, 1],
                s=35, alpha=0.9, color=color_svgd
            )

            # arrows: BNN -> SVGD
            for j in range(n_pair):
                plt.arrow(
                    Z_b[j, 0], Z_b[j, 1],
                    Z_s[j, 0] - Z_b[j, 0],
                    Z_s[j, 1] - Z_b[j, 1],
                    color="crimson",
                    alpha=0.5,
                    linewidth=0.8,
                    head_width=0.02,
                    length_includes_head=True
                )

        plt.title("Joint t-SNE (BNN → SVGD)")
        plt.xticks([]); plt.yticks([])
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{filename_prefix}_JOINT.png"), dpi=300)
        plt.close()

        print("visualize_alpha_tsne_compare finished.")
       
 
        