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
from matplotlib import pyplot as plt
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
        # self._phi_var_buffer = []
        # self._mamba_var_buffer = []
        for e in range(start_epoch, max_epoch):
            # self.dynamic_lambda(e)
            epoch_start = time.perf_counter()
            # train_loss_dict = self.trainIter(N, sampling_size, p, train_dataloader, optimizer, e)
            train_loss_dict = self.trainIter(None, None, None, train_dataloader, optimizer, e)
            # validation
            validation_dice = self.validationIter(validation_dataloader)

            # corr = self.net.compute_mamba_phi_variance_correlation(clear_buffer=True)
            # print(f"[Analysis] Corr(MambaVar, PhiVar) = {corr:.4f}")

            # self.finalize_epoch_uncertainty() # 用于比较Mamba和形变方差
            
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
            
        # stats = self.analyze_uncertainty_trend(
        #     self._phi_var_buffer,
        #     self._mamba_var_buffer,
        #     save_path="uncertainty_trend.png",
        #     title="Training Uncertainty Dynamics"
        # )
        
        return earlystop.best

    def analyze_uncertainty_trend(
        self,
        phi_var_epoch,
        mamba_var_epoch,
        save_path=None,
        title="Uncertainty Trend Comparison"
    ):
        """
        Compare deformation variance and Mamba variance over training epochs.
        """

        import numpy as np
        import matplotlib.pyplot as plt
        from scipy.stats import pearsonr, spearmanr

        # ----------------------------
        # sanity check
        # ----------------------------
        assert len(phi_var_epoch) == len(mamba_var_epoch), \
            "Uncertainty buffers must have the same length"

        phi = np.array(phi_var_epoch, dtype=np.float32)
        mamba = np.array(mamba_var_epoch, dtype=np.float32)

        epochs = np.arange(1, len(phi) + 1)

        # ----------------------------
        # correlation (trend-level)
        # ----------------------------
        pearson_corr, pearson_p = pearsonr(phi, mamba)
        spearman_corr, spearman_p = spearmanr(phi, mamba)

        print(f"[Analysis] Epoch-wise uncertainty correlation:")
        print(f"  Pearson  r = {pearson_corr:.4f} (p = {pearson_p:.2e})")
        print(f"  Spearman ρ = {spearman_corr:.4f} (p = {spearman_p:.2e})")

        # ----------------------------
        # plot (two subplots, shared x)
        # ----------------------------
        fig, axes = plt.subplots(
            nrows=2,
            ncols=1,
            figsize=(7, 6),
            sharex=True
        )

        # ---- deformation uncertainty ----
        axes[0].plot(
            epochs, phi,
            marker='o', linewidth=2, color='tab:blue'
        )
        axes[0].set_ylabel("Deformation Variance")
        axes[0].set_title("Deformation Uncertainty")
        axes[0].grid(True, linestyle="--", alpha=0.5)

        # ---- Mamba uncertainty ----
        axes[1].plot(
            epochs, mamba,
            marker='s', linewidth=2, color='tab:orange'
        )
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Mamba Variance")
        axes[1].set_title("Mamba Epistemic Uncertainty")
        axes[1].grid(True, linestyle="--", alpha=0.5)

        # ---- global title ----
        fig.suptitle(
            f"{title}\n"
            f"Pearson r={pearson_corr:.3f}, Spearman ρ={spearman_corr:.3f}",
            fontsize=11
        )

        plt.tight_layout(rect=[0, 0, 1, 0.95])

        if save_path is not None:
            plt.savefig(save_path, dpi=300)
            print(f"[Analysis] Figure saved to: {save_path}")

        plt.show()

        return {
            "pearson_r": pearson_corr,
            "pearson_p": pearson_p,
            "spearman_r": spearman_corr,
            "spearman_p": spearman_p
        }
    
    def finalize_epoch_uncertainty(self):
        """
        Aggregate batch-level uncertainty into epoch-level scalar
        """
        phi_epoch = torch.stack(self.net._phi_var_epoch).mean().item()
        mamba_epoch = torch.stack(self.net._mamba_var_epoch).mean().item()

        self._phi_var_buffer.append(phi_epoch)
        self._mamba_var_buffer.append(mamba_epoch)

        # clear epoch cache
        self.net._phi_var_epoch.clear()
        self.net._mamba_var_epoch.clear()
    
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
            loss_dict = self.net.objective(src, tgt, sample=1)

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
                result = self.net.test(src, tgt)
                # result = self.net.test_jac(src, tgt, save_vis=False)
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
        all_stats = []
        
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
                    
        calibration_records_SVGD = []
        calibration_records_BNN = []
        self.net.reset_var()
        theta_before = []
        theta_after = []
        
        dataset_calib = {
            "BNN": {
                "uncertainty": [],
                "error": []
            },
            "SVGD": {
                "uncertainty": [],
                "error": []
            }
        }
        
        alpha_data_by_dataset = {
            "YORK": [],
            "MICCAI": [],
            "ACDC": []
        }
        
        with torch.no_grad():
            for data in dataloader:

                src = data['src'][0].to(self.device).float()
                tgt = data['tgt'][0].to(self.device).float()
                case_no = data['case_no'].item()
                src_seg = data['src_seg'][0].to(self.device).float()
                tgt_seg = data['tgt_seg'][0].to(self.device).float()
                slc_idx = data['slice']
                resolution = data['resolution'].item()
                # 非BNN ，普通Mamba
                # results_t = self.net.test(src, tgt, case_name=case_no)
                # resultt_s = self.net.test(tgt, src)
                # # 原始返回phi、w_src
                # phis_t = results_t[0]
                # phit_s = resultt_s[0]
                
                # LRT test (带有形变场大小热图)
                # results_t = self.net.test_jac(src, tgt, save_vis=False)
                # results_s = self.net.test_jac(tgt, src, save_vis=False)
                # phis_t = results_t[0]
                # phit_s = results_s[0]
                
                # Normal BNN test
                # results_t = self.net.test_BNN(src, tgt, N=5, sampling_std_scale=1, verbose=False,visualize_uncertainty=False, case_no=case_no)
                # results_s = self.net.test_BNN(tgt, src, N=5, sampling_std_scale=1, verbose=False)
                # phis_t = results_t #, res_t_BNN, p_vectors_BNN,cb_BNN, feature_vectors
                # phit_s = results_s #, res_s, _, _, _
                
                # SVGD test C
                with torch.enable_grad():
                    results_t = self.net.test_with_svgd(src, tgt, N=5, steps=5, lr=1, sampling_std_scale=1, verbose=False, visualize_uncertainty=False,case_no=case_no) # C:lr=5e-2 dt:5e-3
                    results_s = self.net.test_with_svgd(tgt, src, N=5, steps=5, lr=1, sampling_std_scale=1, verbose=False)   
                    phis_t = results_t #, res_t_SVGD, stats, p_vectors_SVGD, pr_vectors_BNN, alpha_vectors
                    phit_s= results_s #, res_s , _, _, _, _
                
                # SVGD test dt
                # with torch.enable_grad():
                #     results_t = self.net.test_with_svgd_dt(src, tgt, N=5, steps=50, lr=0.01, sampling_std_scale=1, verbose=True) # C:lr=5e-2 dt:5e-3
                #     results_s = self.net.test_with_svgd_dt(tgt, src, N=5, steps=50, lr=0.01, sampling_std_scale=1, verbose=False)   
                #     phis_t, res_t, stats, p_vectors_SVGD, cb_SVGD = results_t
                #     phit_s, res_s , _, _, _= results_s
                
                # theta_before.append(pr_vectors_BNN)
                # theta_after.append(p_vectors_SVGD)
                

                # 用于粒子指标
                # stats['case_no'] = case_no
                # all_stats.append(stats)
               
                # calibration 
                # dataset_calib["BNN"]["uncertainty"].append(res_t_BNN["uncertainty"])
                # dataset_calib["BNN"]["error"].append(res_t_BNN["error"])

                # dataset_calib["SVGD"]["uncertainty"].append(res_t_SVGD["uncertainty"])
                # dataset_calib["SVGD"]["error"].append(res_t_SVGD["error"])
                
                # print(res_t['particle_variance'])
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
                
                # metric_test.record(
                #     case_no=case_no,
                #     nlpd=res_t['nlpd_mean'],
                #     ece=res_t['ece'],
                #     particle_variance=res_t['particle_variance'],
                #     pairwise_distance=res_t['pairwise_distance'],
                # )
                
                # for i in range(feature_vectors.shape[0]):
                #     vec = feature_vectors[i]
                #     if case_no <= 33:
                #         alpha_data_by_dataset["YORK"].append(vec)
                #     elif case_no <= 78:
                #         alpha_data_by_dataset["MICCAI"].append(vec)
                #     else:
                #         alpha_data_by_dataset["ACDC"].append(vec)
                
                # # 收集 T-SNE
                # for i in range(p_vectors_SVGD.shape[0]):
                #     vec = p_vectors_SVGD[i].cpu().numpy()
                #     if case_no <= 33:
                #         alpha_data_by_dataset_SVGD["YORK"].append(vec)
                #     elif case_no <= 78:
                #         alpha_data_by_dataset_SVGD["MICCAI"].append(vec)
                #     else:
                #         alpha_data_by_dataset_SVGD["ACDC"].append(vec)
                
                # for i in range(pr_vectors_SVGD.shape[0]):
                #     vec = p_vectors_BNN[i].cpu().numpy()
                #     if case_no <= 33:
                #         alpha_data_by_dataset_BNN["YORK"].append(vec)
                #     elif case_no <= 78:
                #         alpha_data_by_dataset_BNN["MICCAI"].append(vec)
                #     else:
                #         alpha_data_by_dataset_BNN["ACDC"].append(vec)
                # calibration_records_SVGD.append(cb_SVGD)
                # calibration_records_BNN.append(cb_BNN)
                
                now_time = time.perf_counter()
                print(f"Case_no:{case_no}, Time cost: {now_time - start_time:.2f} seconds")
        
        # 绘制 T-SNE
        # self.visualize_alpha_tsne(alpha_data_by_dataset, save_dir="T-sne-SVGD-z",filename="alpha_tsne_ACDC.png")
        # self.visualize_alpha_tsne_compare(alpha_data_by_dataset_SVGD, alpha_data_by_dataset_BNN,color_by_dataset=False)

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
                 
        # PCA
        # theta_before_all = torch.cat(theta_before, dim=0)  # [ΣN, D]
        # theta_after_all  = torch.cat(theta_after,  dim=0)  # [ΣN, D]
        
        # self.visualize_svgd_param_pca_arrow(
        #     theta_before_all,
        #     theta_after_all,
        #     save_path=f"svgd_param_pca_case{case_no}.png",
        #     max_points=100,   # 可选
        # )

        # 绘制calibration plot
        # self.plot_calibration_comparison(calibration_records_SVGD, calibration_records_BNN, save_path="Comparison_Calibration.png")
        # self.plot_uncertainty_variance(calibration_records_SVGD, calibration_records_BNN)
        
        # for method in ["BNN", "SVGD"]:
        #     dataset_calib[method]["uncertainty"] = np.concatenate(
        #         dataset_calib[method]["uncertainty"], axis=0
        #     )
        #     dataset_calib[method]["error"] = np.concatenate(
        #         dataset_calib[method]["error"], axis=0
        #     )
        
        #     u = dataset_calib[method]["uncertainty"]
        #     e = dataset_calib[method]["error"]

        #     print(f"[{method}] total calibration samples:", len(u))
        #     print(f"[{method}] unique uncertainty values:", np.unique(u).shape[0])
        #     print(f"[{method}] uncertainty range:", u.min(), u.max())
        
        # self.plot_uncertainty_error_calibration(    
        #     dataset_calib=dataset_calib,
        #     num_bins=10,
        #     save_path="Uncertainty_Error_Calibration_BNN_vs_SVGD.png")
        
        # import pandas as pd
        # save_path = "dataset_calibration.xlsx"

        # with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
        #     for method in ["BNN", "SVGD"]:
        #         df = pd.DataFrame({
        #             "uncertainty": dataset_calib[method]["uncertainty"],
        #             "error": dataset_calib[method]["error"],
        #         })
        #         df.to_excel(writer, sheet_name=method, index=False)

        # print(f"Calibration data saved to {save_path}")
        
        # metric_test.saveDetails("./results_pkl/run1.pkl")
        mean = metric_test.mean()
        end_time = time.perf_counter()
        test_time = end_time - start_time
        print(f"Test time: {test_time:.2f} seconds")

        # 获取平均形变方差（标量值）
        # average_var = self.net.get_average_variance()
        # print(f"Average Deformation var:: {average_var:.8f}")  # 输出一个标量值
        
        # 粒子指标
        # self.print_diversity_summary(all_stats)
        
        if verbose >= 2:
            name = 'Test'
            metric_test.saveAsExcel(network, name, excel_save_path)
        if verbose >= 1:
            metric_test.output()
        return mean, metric_test.details

    def plot_uncertainty_error_calibration(
        self,
        dataset_calib,
        num_bins=10,
        title="Uncertainty–Error Calibration",
        save_path=None
    ):
        """
        dataset_calib = {
            "BNN": {
                "uncertainty": np.ndarray (N,),
                "error": np.ndarray (N,)
            },
            "SVGD": {
                "uncertainty": np.ndarray (N,),
                "error": np.ndarray (N,)
            }
        }
        """

        plt.figure(figsize=(6, 6))

        for method, color, marker in [
            ("BNN", "tab:blue", "o"),
            ("SVGD", "tab:orange", "s"),
        ]:
            u = dataset_calib[method]["uncertainty"]
            e = dataset_calib[method]["error"]

            assert u.ndim == 1 and e.ndim == 1
            assert len(u) == len(e)

            # ---------- 1) 按 uncertainty 排序 ----------
            order = np.argsort(u)
            u_sorted = u[order]
            e_sorted = e[order]

            # ---------- 2) 等样本数分 bin ----------
            indices = np.array_split(np.arange(len(u_sorted)), num_bins)

            bin_u = []
            bin_e = []

            for idx in indices:
                if len(idx) == 0:
                    continue
                bin_u.append(u_sorted[idx].mean())
                bin_e.append(e_sorted[idx].mean())

            bin_u = np.array(bin_u)
            bin_e = np.array(bin_e)

            print(f"[{method}] bins used: {len(bin_u)}")

            # ---------- 3) 画折线 + 点 ----------
            plt.plot(
                bin_u,
                bin_e,
                marker=marker,
                linewidth=2,
                markersize=6,
                label=method
            )

        # ---------- 4) 参考线（可选） ----------
        # 不是 y=x，而是“理想趋势示意”
        # 如果 error ∝ uncertainty，大致单调上升
        # 不强行加 y=x，避免概念混淆
        plt.xlabel("Predictive Uncertainty (variance)")
        plt.ylabel("Observed Registration Error")
        plt.title(title)
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.4)

        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()


    def plot_uncertainty_variance(self, calib_svgd, calib_bnn, save_path="UncertaintyVariance.png"):
        """
        Draw comparison plot of SVGD vs BNN variance across calibration bins.
        Input format: same as calibration list:
            [{'confidence':[...], 'observed':[...], 'ece':...}, ...]
        """

        import numpy as np
        import matplotlib.pyplot as plt

        # ---- Extract confidence bins ----
        confidence = calib_svgd[0]["confidence"]

        # ---- Collect observed values ----
        svgd_mat = np.array([r["observed"] for r in calib_svgd])  # shape [cases, bins]
        bnn_mat  = np.array([r["observed"] for r in calib_bnn])   # shape [cases, bins]

        # ---- Compute per-bin std (uncertainty spread) ----
        svgd_std = svgd_mat.std(axis=0)
        bnn_std  = bnn_mat.std(axis=0)

        # ---- Optional: variance instead of std ----
        svgd_var = svgd_std ** 2
        bnn_var  = bnn_std ** 2

        # ==================== Plot ====================
        plt.figure(figsize=(6,5))

        plt.plot(confidence, svgd_var, '-o', linewidth=2, markersize=8,
                label="SVGD Variance", color="blue")
        plt.plot(confidence, bnn_var, '-s', linewidth=2, markersize=8,
                label="BNN Variance", color="red")

        # plt.fill_between(confidence, svgd_var, alpha=0.15, color='blue')
        # plt.fill_between(confidence, bnn_var, alpha=0.15, color='red')

        plt.xlabel("Confidence Bin", fontsize=12)
        plt.ylabel("Variance (Across Cases)", fontsize=12)
        plt.title("Uncertainty Spread Comparison", fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend(fontsize=12)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"📌 Variance comparison saved → {save_path}")
    
    def plot_calibration_comparison(self, calib_svgd, calib_bnn,
                                save_path="Calibration_Compare.png",
                                save_ece="ECE_Compare.png"):
        import numpy as np
        import matplotlib.pyplot as plt

        # ========================== Shared confidence axis ==========================
        confidence = calib_svgd[0]["confidence"]   # assume same config

        # ========================== Aggregate function ==========================
        def aggregate(data):
            """
            data: list of dicts: 
            [{ "confidence": [...], "observed": [...], "ece": float }, ...]
            
            Returns mean & std across dataset dimension.
            """
            observed_matrix = np.array([entry["observed"] for entry in data])  
            return observed_matrix.mean(axis=0), observed_matrix.std(axis=0)

        svgd_mean, svgd_std = aggregate(calib_svgd)
        bnn_mean,  bnn_std  = aggregate(calib_bnn)

        # ============================== Plot Calibration Curve ==============================
        plt.figure(figsize=(6,6))
        
        # Perfect reference
        plt.plot(confidence, confidence, '--', color="gray", label="Ideal Calibration")

        # SVGD
        plt.plot(confidence, svgd_mean, '-o', color='blue', label="SVGD")
        plt.fill_between(confidence,
                        svgd_mean - svgd_std,
                        svgd_mean + svgd_std,
                        color='blue', alpha=0.2)

        # BNN
        plt.plot(confidence, bnn_mean, '-s', color='red', label="BNN")
        plt.fill_between(confidence,
                        bnn_mean - bnn_std,
                        bnn_mean + bnn_std,
                        color='red', alpha=0.2)

        plt.xlabel("Expected Confidence")
        plt.ylabel("Observed Confidence")
        plt.title("Reliability Diagram (Calibration Curve)")
        plt.legend()
        plt.grid(True)

        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.tight_layout()

        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"📈 Calibration curve saved → {save_path}")


        # ============================== Plot ECE Comparison ==============================
        ece_svgd = [entry["ece"] for entry in calib_svgd]
        ece_bnn  = [entry["ece"] for entry in calib_bnn]

        plt.figure(figsize=(6,5))
        plt.boxplot([ece_svgd, ece_bnn], labels=["SVGD", "BNN"])

        plt.title("Expected Calibration Error (ECE) Comparison")
        plt.ylabel("ECE")
        plt.grid(axis="y")
        plt.tight_layout()

        plt.savefig(save_ece, dpi=300)
        plt.close()
        print(f"📊 ECE Distribution saved → {save_ece}")
    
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
        - Joint (SVGD vs BNN)

        color_by_dataset:
            True  -> color encodes dataset, legend shown
            False -> all points blue, no legend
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
                    vv = np.asarray(v).reshape(-1)
                    X.append(vv)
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
            X_all = PCA(n_components=n_comp, whiten=True,
                        random_state=random_state).fit_transform(X_all)

        X_all = scaler.fit_transform(X_all)

        # ------------------ TSNE ------------------
        Z_all = TSNE(
            n_components=2,
            init="pca",
            perplexity=perplexity,
            random_state=random_state
        ).fit_transform(X_all)

        Z_mean, Z_std = Z_all.mean(0), Z_all.std(0) + 1e-8
        Z_all = (Z_all - Z_mean) / Z_std

        Z_svgd = Z_all[:n_svgd] if n_svgd > 0 else np.zeros((0, 2))
        Z_bnn  = Z_all[n_svgd:] if n_bnn > 0 else np.zeros((0, 2))

        # ------------------ plotting helper ------------------
        def scatter_plot(Z, labels, title, fname, marker="o"):
            plt.figure(figsize=(7, 6))

            if color_by_dataset:
                cmap = plt.get_cmap("tab10")
                for i, ds in enumerate(np.unique(labels)):
                    idx = labels == ds
                    plt.scatter(
                        Z[idx, 0], Z[idx, 1],
                        color=cmap(i % 10),
                        marker=marker,
                        s=40,
                        alpha=0.75,
                        label=ds
                    )
                plt.legend(fontsize=9)
            else:
                plt.scatter(
                    Z[:, 0], Z[:, 1],
                    color="tab:blue",
                    marker=marker,
                    s=40,
                    alpha=0.75
                )

            plt.title(title)
            plt.xticks([]); plt.yticks([])
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, fname), dpi=300)
            plt.close()

        # ------------------ SVGD-only ------------------
        if n_svgd > 0:
            scatter_plot(
                Z_svgd, ds_svgd,
                title="SVGD (shared coords)",
                fname=f"{filename_prefix}_SVGD.png",
                marker="o"
            )

        # ------------------ BNN-only ------------------
        if n_bnn > 0:
            scatter_plot(
                Z_bnn, ds_bnn,
                title="BNN (shared coords)",
                fname=f"{filename_prefix}_BNN.png",
                marker="o"
            )

        # ------------------ Joint plot ------------------
        plt.figure(figsize=(8, 6))
        cmap = plt.get_cmap("tab10")

        for i, ds in enumerate(np.unique(ds_all)):
            idx_s = (method_all == "SVGD") & (ds_all == ds)
            idx_b = (method_all == "BNN")  & (ds_all == ds)

            if idx_s.any():
                plt.scatter(
                    Z_all[idx_s, 0], Z_all[idx_s, 1],
                    marker="o",
                    color=cmap(i % 10) if color_by_dataset else "tab:blue",
                    s=40,
                    alpha=0.75,
                    label=f"{ds} (SVGD)" if color_by_dataset else None
                )

            if idx_b.any():
                plt.scatter(
                    Z_all[idx_b, 0], Z_all[idx_b, 1],
                    marker="x",
                    color=cmap(i % 10) if color_by_dataset else "tab:blue",
                    s=50,
                    alpha=0.85,
                    label=f"{ds} (BNN)" if color_by_dataset else None
                )

        if color_by_dataset:
            plt.legend(fontsize=9)

        plt.title("Joint t-SNE (SVGD vs BNN)")
        plt.xticks([]); plt.yticks([])
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{filename_prefix}_JOINT.png"), dpi=300)
        plt.close()

        print("visualize_alpha_tsne_compare finished.")
    
    def visualize_svgd_param_pca_arrow(
        self,
        theta_before,
        theta_after,
        save_path="svgd_param_pca_arrow.png",
        max_points=None,
        random_state=42,
        arrow_scale=1.0,
    ):
        """
        Visualize SVGD particle movement in parameter space using PCA + arrows.

        Args:
            theta_before: Tensor or ndarray, shape [N, D]
                Parameters BEFORE SVGD.
            theta_after: Tensor or ndarray, shape [N, D]
                Parameters AFTER SVGD.
            save_path: str
                Path to save the figure.
            max_points: int or None
                If set, only visualize the first max_points particles.
            random_state: int
                Random seed for PCA.
            arrow_scale: float
                Scaling factor for arrow length (for visualization clarity).
        """

        import numpy as np
        import torch
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        # ------------------ to numpy ------------------
        if torch.is_tensor(theta_before):
            theta_before = theta_before.detach().cpu().numpy()
        if torch.is_tensor(theta_after):
            theta_after = theta_after.detach().cpu().numpy()

        assert theta_before.shape == theta_after.shape
        N, D = theta_before.shape

        if max_points is not None:
            N_vis = min(N, max_points)
            theta_before = theta_before[:N_vis]
            theta_after = theta_after[:N_vis]
        else:
            N_vis = N

        # ------------------ stack for shared PCA ------------------
        X_all = np.concatenate([theta_before, theta_after], axis=0)  # [2N, D]

        # standardize
        X_all = StandardScaler().fit_transform(X_all)

        # PCA
        pca = PCA(n_components=2, random_state=random_state)
        Z_all = pca.fit_transform(X_all)

        Z_before = Z_all[:N_vis]
        Z_after = Z_all[N_vis:]

        # ------------------ plot ------------------
        plt.figure(figsize=(7, 7))

        # before
        plt.scatter(
            Z_before[:, 0],
            Z_before[:, 1],
            color="tab:blue",
            s=40,
            alpha=0.8,
            label="Before SVGD",
        )

        # after
        plt.scatter(
            Z_after[:, 0],
            Z_after[:, 1],
            color="tab:orange",
            s=40,
            alpha=0.8,
            label="After SVGD",
        )

        # arrows
        for i in range(N_vis):
            dx = (Z_after[i, 0] - Z_before[i, 0]) * arrow_scale
            dy = (Z_after[i, 1] - Z_before[i, 1]) * arrow_scale
            plt.arrow(
                Z_before[i, 0],
                Z_before[i, 1],
                dx,
                dy,
                color="gray",
                alpha=0.6,
                width=0.0,
                head_width=0.03,
                length_includes_head=True,
            )

        plt.title("SVGD Particle Movement (Parameter Space, PCA)")
        plt.legend()
        plt.xticks([])
        plt.yticks([])
        plt.axis("equal")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"[OK] SVGD PCA arrow plot saved to: {save_path}")
        
        
    def visualize_alpha_tsne(self, alpha_data_by_dataset, save_dir="T-sne-SVGD", filename="alpha_tsne.png"):
        """
        alpha_data_by_dataset: {
            "DatasetA": [vec1, vec2, ...],  # 每个 vec 是 np.ndarray, shape (D,)
            "DatasetB": [...],
            ...
        }
        save_dir: 保存目录
        filename: 输出文件名
        """
        from sklearn.manifold import TSNE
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
        plt.title("ACDC", fontsize=16)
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
    
    def print_diversity_summary(self, all_stats):
        """汇总并打印所有 case 的多样性统计"""
        import numpy as np
        
        if len(all_stats) == 0:
            print("No stats collected!")
            return
        
        # 提取各指标
        def extract_values(key):
            return [s[key] for s in all_stats if key in s and s[key] is not None]
        
        print(f"\n{'='*80}")
        print(f"📊 Diversity Summary across {len(all_stats)} cases")
        print(f"{'='*80}")
        
        # ===== 原空间指标 =====
        print(f"\n🔷 Original Space ({all_stats[0].get('orig_dim', 'N/A')} dims):")
        
        orig_pairwise_mean = extract_values('orig_pairwise_mean')
        orig_pairwise_std = extract_values('orig_pairwise_std')
        orig_pairwise_cv = extract_values('orig_pairwise_cv')
        orig_variance = extract_values('orig_variance')
        orig_shell_cv = extract_values('orig_shell_cv')
        
        if orig_pairwise_mean:
            print(f"   Pairwise Distance (mean):")
            print(f"      Mean across cases: {np.mean(orig_pairwise_mean):.4f} ± {np.std(orig_pairwise_mean):.4f}")
            print(f"      Range: [{np.min(orig_pairwise_mean):.4f}, {np.max(orig_pairwise_mean):.4f}]")
        
        if orig_pairwise_std:
            print(f"   Pairwise Distance (std):")
            print(f"      Mean across cases: {np.mean(orig_pairwise_std):.4f} ± {np.std(orig_pairwise_std):.4f}")
        
        if orig_pairwise_cv:
            print(f"   Pairwise CV:")
            print(f"      Mean across cases: {np.mean(orig_pairwise_cv)*100:.2f}% ± {np.std(orig_pairwise_cv)*100:.2f}%")
        
        if orig_variance:
            print(f"   Particle Variance:")
            print(f"      Mean across cases: {np.mean(orig_variance):.6f} ± {np.std(orig_variance):.6f}")
        
        if orig_shell_cv:
            print(f"   Shell CV (lower = more shelling):")
            print(f"      Mean across cases: {np.mean(orig_shell_cv):.4f} ± {np.std(orig_shell_cv):.4f}")
        
        # ===== 投影空间指标 =====
        print(f"\n🔶 Projected Space ({all_stats[0].get('proj_dim', 'N/A')} dims):")
        
        proj_pairwise_mean = extract_values('proj_pairwise_mean')
        proj_pairwise_std = extract_values('proj_pairwise_std')
        proj_pairwise_cv = extract_values('proj_pairwise_cv')
        proj_variance = extract_values('proj_variance')
        proj_shell_cv = extract_values('proj_shell_cv')
        
        if proj_pairwise_mean:
            print(f"   Pairwise Distance (mean):")
            print(f"      Mean across cases: {np.mean(proj_pairwise_mean):.4f} ± {np.std(proj_pairwise_mean):.4f}")
            print(f"      Range: [{np.min(proj_pairwise_mean):.4f}, {np.max(proj_pairwise_mean):.4f}]")
        
        if proj_pairwise_std:
            print(f"   Pairwise Distance (std):")
            print(f"      Mean across cases: {np.mean(proj_pairwise_std):.4f} ± {np.std(proj_pairwise_std):.4f}")
        
        if proj_pairwise_cv:
            print(f"   Pairwise CV:")
            print(f"      Mean across cases: {np.mean(proj_pairwise_cv)*100:.2f}% ± {np.std(proj_pairwise_cv)*100:.2f}%")
        
        if proj_variance:
            print(f"   Particle Variance:")
            print(f"      Mean across cases: {np.mean(proj_variance):.6f} ± {np.std(proj_variance):.6f}")
        
        if proj_shell_cv:
            print(f"   Shell CV (lower = more shelling):")
            print(f"      Mean across cases: {np.mean(proj_shell_cv):.4f} ± {np.std(proj_shell_cv):.4f}")
        
        # ===== 诊断 =====
        print(f"\n🔍 Diagnostics:")
        if proj_pairwise_cv:
            avg_cv = np.mean(proj_pairwise_cv)
            if avg_cv < 0.05:
                print(f"   ⚠️  Low CV ({avg_cv*100:.2f}%) in projected space → possible shelling")
            elif avg_cv < 0.15:
                print(f"   ✅ Moderate CV ({avg_cv*100:.2f}%) → reasonable diversity")
            else:
                print(f"   ✅ High CV ({avg_cv*100:.2f}%) → good diversity")
        
        if proj_shell_cv:
            avg_shell = np.mean(proj_shell_cv)
            if avg_shell < 0.1:
                print(f"   ⚠️  Low Shell CV ({avg_shell:.4f}) → particles on shell")
            else:
                print(f"   ✅ Shell CV ({avg_shell:.4f}) → particles filling space")
        
        print(f"{'='*80}\n")
        
        # 返回汇总字典（可选，用于保存）
        summary = {
            'n_cases': len(all_stats),
            'orig_pairwise_mean': {'mean': np.mean(orig_pairwise_mean), 'std': np.std(orig_pairwise_mean)} if orig_pairwise_mean else None,
            'orig_pairwise_cv': {'mean': np.mean(orig_pairwise_cv), 'std': np.std(orig_pairwise_cv)} if orig_pairwise_cv else None,
            'orig_variance': {'mean': np.mean(orig_variance), 'std': np.std(orig_variance)} if orig_variance else None,
            'proj_pairwise_mean': {'mean': np.mean(proj_pairwise_mean), 'std': np.std(proj_pairwise_mean)} if proj_pairwise_mean else None,
            'proj_pairwise_cv': {'mean': np.mean(proj_pairwise_cv), 'std': np.std(proj_pairwise_cv)} if proj_pairwise_cv else None,
            'proj_variance': {'mean': np.mean(proj_variance), 'std': np.std(proj_variance)} if proj_variance else None,
            'proj_shell_cv': {'mean': np.mean(proj_shell_cv), 'std': np.std(proj_shell_cv)} if proj_shell_cv else None,
        }
        
        return summary
    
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
            # with torch.enable_grad():
            #         result = self.net.test_with_svgd(src, tgt, N=5, steps=50, lr=1, sampling_std_scale=1, verbose=True, visualize_uncertainty=False)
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
