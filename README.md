# SVGD-BNN for Cardiac Image Registration

This repository implements a Bayesian variational autoencoder (BVAE) for deformable registration of 2D cardiac cine MRI. Given an end-diastolic (ED) and an end-systolic (ES) slice from the same subject, the model estimates a dense displacement field that aligns the two images. It also estimates where that displacement is uncertain.

**Journal paper** · [Refining Bayesian neural networks via Stein variational gradient descent for uncertainty-aware cardiac registration](https://doi.org/10.1016/j.neunet.2026.109450)  
Zefeng He, Yong Hua, Xuan Yang, Yang Zhao · *Neural Networks*, 205, 109450. Online August 2026, January 2027 issue.

**Conference paper** · [Epistemic Uncertainty Guided Bayesian Neural Network for Cardiac Image Registration](https://doi.org/10.1007/978-981-95-6960-1_2)  
Zefeng He, Yong Hua, Xuan Yang · *MultiMedia Modeling (MMM 2026)*, pp. 18–32.

## How it works

1. **Learn a distribution of deformations.** A Bayesian encoder predicts distributions over the displacements of global and local control points. Radial basis functions interpolate those displacements into a dense field. Training uses image similarity to align the source and target.
2. **Estimate two kinds of uncertainty.** Variation in the predicted field across sampled network weights measures *epistemic uncertainty*. Variation in the control-point displacements for fixed weights captures *aleatoric uncertainty*. The conference model learns a prior over the weights and uses a deformation signal-to-noise term to penalize excessive epistemic uncertainty.
3. **Refine the weights for the current image pair.** The journal extension samples weight particles from the trained network. It uses principal component analysis (PCA) to compute interactions between particles in a low-dimensional space. Stein variational gradient descent (SVGD) then moves particles toward weights that better explain the pair while a repulsive term preserves diversity.

## Published results

Mean Dice score (higher is better) after training on the ACDC split of 231 ED/ES slice pairs. ACDC is the in-domain test set. York, MICCAI 2009 and M&Ms evaluate transfer to other datasets. The rows show the two backbones used in the journal paper, the effect of Bayesian training, and the additional effect of SVGD. [Journal paper, Tables 5 and 6](https://doi.org/10.1016/j.neunet.2026.109450)

| Model | ACDC | York | MICCAI 2009 | M&Ms |
| --- | ---: | ---: | ---: | ---: |
| NetGI | 0.8106 | 0.8002 | 0.8174 | 0.8056 |
| NetGI-BVAE before SVGD | 0.8139 | 0.8020 | 0.8177 | 0.8093 |
| NetGI-BVAE with SVGD | 0.8170 | 0.8070 | 0.8206 | 0.8111 |
| MambaGI | 0.8154 | 0.8068 | 0.8257 | 0.8132 |
| MambaGI-BVAE before SVGD | 0.8188 | 0.8063 | 0.8219 | 0.8177 |
| MambaGI-BVAE with SVGD | **0.8192** | **0.8095** | **0.8272** | **0.8185** |

For MambaGI, the Spearman correlation between predicted uncertainty and registration error rose from **0.336 to 0.364** after refinement. This measures how well uncertainty ranks pixels by registration error. [Journal paper, Fig. 13](https://doi.org/10.1016/j.neunet.2026.109450)

The earlier conference B-VAE, trained on the ACDC split, achieved mean Dice scores of 0.8193 on ACDC, 0.8120 on York and 0.8248 on MICCAI 2009. These figures correspond to the original model before the journal extension introduced particle refinement. [Conference paper, Table 2](https://doi.org/10.1007/978-981-95-6960-1_2)

## Implementation

The MambaGI implementation is named `RBFGI` in the code. Its encoder, radial basis decoder and `test_with_svgd` inference method are in [RBFGI.py](src/Networks/RBFGI.py). The Bayesian layers and Mamba blocks are in [ConvBlock.py](src/Networks/ConvBlock.py).

### Environment

The paper used PyTorch 2.4.0 with CUDA 12.1 and cuDNN 9.1 on an RTX 4090 (24 GB). The following commands install the Python dependencies in a Python 3.10 environment.

```bash
git clone https://github.com/nanase0629/SVGD-BNN-Cardiac-Registration.git
cd SVGD-BNN-Cardiac-Registration
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4 scipy==1.13.1 einops==0.8.1 matplotlib==3.8.4
python -m pip install tensorboard==2.10.0 optuna==3.6.1 rich==13.7.1 pandas==2.2.2 openpyxl==3.1.2
```

The evaluation controller refines five particles in each registration direction. The default setting uses five SVGD steps. The journal experiments used 50 steps. The `visualize_uncertainty` option in `test_with_svgd` saves the variance across the predicted fields as an image overlay. [Evaluation controller](src/Controllers/BaseController.py) · [Journal paper, §4.3](https://doi.org/10.1016/j.neunet.2026.109450)

### Data and experiment configuration

The repository expects preprocessed NumPy slices, split lists and a spacing file under `dataset/`. Prepare these locally from the relevant datasets. [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html) · [York](https://jtl.lassonde.yorku.ca/software/datasets/) · [MICCAI 2009 / Sunnybrook](https://www.cardiacatlas.org/sunnybrook-cardiac-data/) · [M&Ms](https://www.ub.edu/mnms/)

```text
dataset/
├── data/
│   ├── 79-1-4.npz
│   └── 79-10-4.npz
├── training_pair_mix.txt
├── validation_pair_mix.txt
├── testing_pair_mix.txt
└── resolution.txt
```

Each split row contains four whitespace-separated integers in the order `case_id slice_id ED_frame ES_frame`. For example, `79 4 1 10` loads the two archives shown above. Use at least two rows in the training list. Each archive contains a 2D image under `img` and its mask under `seg`. The training transform assumes 200 × 200 input slices and crops to 128 × 128. The case loader reads in-plane spacing from the first column of `resolution.txt`, with case 1 on the first row. [Training loader](src/DataLoader/Dataset.py) · [Case loader](src/DataLoader/Caseset.py)

Case IDs also select the cohort for evaluation. The metrics use 1–33 for York, 34–78 for MICCAI 2009, 79–228 for ACDC and 229 onward for M&Ms. [Metric implementation](src/Metrics/MetricTest.py)

The experiment driver reads the mode, data paths and model settings from the configuration. [Experiment driver](src/solver.py) · [Configuration](src/config.py)

- **Training** — Set `config['mode'] = 'Train'` and choose the training split and epoch budget. The solver trains, validates, then evaluates the saved model. The checked-in training budget is five epochs.
- **Evaluation** — Set `config['mode'] = 'Test'` and `config['Test']['model_name']` to the run directory name. With the default `epoch = 'best'`, the solver loads `results/RBFGI/model/<run>/best.pt`. At the default verbosity, evaluation writes `results/RBFGI/TestSave/Test.xlsx`.

## Citation

For experiments using SVGD refinement, cite the journal article. The second entry credits the original uncertainty-guided BVAE.

```bibtex
@article{he2027refining,
  author  = {He, Zefeng and Hua, Yong and Yang, Xuan and Zhao, Yang},
  title   = {Refining {Bayesian} neural networks via {Stein} variational gradient descent for uncertainty-aware cardiac registration},
  journal = {Neural Networks},
  year    = {2027},
  volume  = {205},
  pages   = {109450},
  doi     = {10.1016/j.neunet.2026.109450}
}

@inproceedings{he2026epistemic,
  author    = {He, Zefeng and Hua, Yong and Yang, Xuan},
  title     = {Epistemic Uncertainty Guided {Bayesian} Neural Network for Cardiac Image Registration},
  booktitle = {MultiMedia Modeling},
  series    = {Lecture Notes in Computer Science},
  volume    = {16414},
  year      = {2026},
  pages     = {18--32},
  doi       = {10.1007/978-981-95-6960-1_2}
}
```
