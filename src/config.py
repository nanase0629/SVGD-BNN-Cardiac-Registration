# 调参神器 https://optuna.org/
import optuna

from Controllers import BaseController
from Networks import (TransMorph, DalcaDiffNet, KrebsDiffNet, TransMatch, CycleMorph, RBFDCGenerativeNetwork,
                      RBFGE64GenerativeNetwork,
                      RBFGE256GenerativeNetwork, RBFGIGenerativeNetwork, RBFGIMutilRadiusAAdaptive,
                      VoxelMorph, RBFGIMutilRadiusAAdaptivePro, RBFGEVampPrior64GenerativeNetwork, LL_Net)

config = {
    'GPUNo': '0',
    'mode': 'Train',
    'network': 'TransMorph',
    'brief': 'store sigma.',
    'dataset': {
        'training_list_path': 'training_pair_mix.txt',
        'validation_list_path': 'validation_pair_mix.txt',
        'testing_list_path': 'testing_pair_mix.txt',
        'pair_dir': 'data',
        'resolution_path': 'resolution.txt'
    },
    'Train': {
        'batch_size': 32,
        'lr': 5e-4,
        'max_epoch': 5,
        'save_checkpoint_step': 500,
        'v_step': 500,
        'earlystop': {
            'min_delta': 0.00001,
            'patience': 1000
        },
        'sampling_size': 10,  # the number of sampling z.
        'rho': 0.2,
        'duration': 1000
    },
    'Test': {
        'epoch': 'best',
        'model_name': '',
        'verbose': 2,
    },
    'ResumeTrain': {
        'model_name': 'Reload',  # 要加载的模型文件夹名
        'start_epoch': 1000,  # 从哪个 epoch 继续
        'max_epoch': 3000,  # 最大 epoch
        'lr': 5e-4,  # 学习率（可调整）
        'v_step': 50,
        'sampling_size': 10,
        'rho': 0.2,
        'duration': 1000,
        'earlystop': {
            'min_delta': 0.00001,
            'patience': 1000
        }
    },
    'SpeedTest': {
        'epoch': 'best',
        'model': '',
        'device': 'cpu'
    },
    'Hyperopt': {
        'n_trials': 30,
        'earlystop': {
            'min_delta': 0.00001,
            'patience': 500
        },
        'max_epoch': 800,
        'lr': 1e-4
    },
    'RBFGE64': {
        'controller': BaseController,
        'network': RBFGE64GenerativeNetwork,
        'params': {
            'encoder_param': {
                'dims': [16, 32, 32, 32, 32],
                'num_layers': [2, 2, 2, 2, 2]
            },
            'c': 2,
            'i_size': [128, 128],
            # The similarity_factor is the lambda in the distribution of
            # generative distribution---Boltzmann Distribution, and the optimal
            # value of lambda is chose by the experiment.
            'similarity_factor': 130000,
            'similarity_loss': 'LCC',
            # The size of local image field of LCC.
            'similarity_loss_param': {
                'win': [9, 9]
            },
        }
    },
    'RBFGEVampPrior64': {
        'controller': BaseController,
        'network': RBFGEVampPrior64GenerativeNetwork,
        'params': {
            'encoder_param': {
                'dims': [16, 32, 32, 32, 32],
                'num_layers': [2, 2, 2, 2, 2]
            },
            'c': 2,
            'i_size': [128, 128],
            # The similarity_factor is the lambda in the distribution of
            # generative distribution---Boltzmann Distribution, and the optimal
            # value of lambda is chose by the experiment.
            'similarity_factor': 130000,
            'similarity_loss': 'LCC',
            # The size of local image field of LCC.
            'similarity_loss_param': {
                'win': [9, 9]
            },
            'num_peseudo_input': 10
        }
    },
    'RBFGE256': {
        'controller': BaseController,
        'network': RBFGE256GenerativeNetwork,
        'params': {
            'encoder_param': {
                'dims': [16, 32, 32, 32, 32],
                'num_layers': [2, 2, 2, 2, 2]
            },
            'c': 2,
            'i_size': [128, 128],
            'similarity_factor': 130000,
            'similarity_loss': 'LCC',
            'similarity_loss_param': {
                'win': [9, 9]
            },
        }
    },
    'RBFGI': {
        'controller': BaseController,
        'network': RBFGIGenerativeNetwork,
        'params': {
            'encoder_param': {
                'dims': [16, 32, 32, 32, 32],
                'num_layers': [2, 2, 2, 2, 2],
                'local_dims': [32, 32, 32, 32, 32],
                'local_num_layers': [2, 2, 2, 2, 2]
            },
            'c': 2,
            'i_size': [128, 128],
            'similarity_factor': 147000,
            'similarity_loss': 'LCC',
            'similarity_loss_param': {
                'win': [9, 9]
            },
        }
    },
    'RBFDC': {
        'controller': BaseController,
        'network': RBFDCGenerativeNetwork,
        'params': {
            'encoder_param': {
                'feature_dims': [16, 32, 32, 32, 32],
                'layer_nums': [2, 2, 2, 2, 2],
                'i_size': [128, 128]
            },
            'i_size': [128, 128],
            'c_factor': 2,
            'cpoint_num': 64,
            'align_corners': False,
            'factor_list': [130000, 0, 0],  # 160000
            'similarity_loss': 'LCC',
            'similarity_loss_param': {
                'win': [9, 9]
            }
        },
        'hyperparams': {
            'factor_list': [
                {
                    'type': 'suggest_int',
                    'params': {
                        'low': 5000,
                        'high': 500000,
                        'step': 5000
                    }
                }, 0, 0
            ],
            'similarity_loss_param': {
                'win': [9, 9]
            }
        }
    },
    'RBFGIMutliAdaptive': {
        'controller': BaseController,
        'network': RBFGIMutilRadiusAAdaptive,
        'params': {
            'encoder_param': {
                'shared_param': {
                    'index': 2,
                    'dims': [16, 32, 32, 32, 32],
                    'num_layers': [2, 2, 2, 2, 2],
                    'local_dims': [32, 32, 32, 32, 32],
                    'local_num_layers': [2, 2, 2, 2, 2],
                },
                'unshared_param': {
                    'index': 5,
                    'dims': [16, 32, 32, 32, 32],
                    'num_layers': [2, 2, 2, 2, 2],
                    'local_dims': [32, 32, 32, 32, 32],
                    'local_num_layers': [2, 2, 2, 2, 2],
                },
                'c_nums': 3
            },
            'c_list': [1.5, 2, 2.5],
            'i_size': [128, 128],
            'factor_list': [130000, 0, 2],
            'int_steps': None,
            'similarity_loss': 'WLCC',
            'similarity_loss_param': {
                'alpha': 0.02,
                'win': [9, 9]
            }
        }
    },
    'RBFGIMutliAdaptivePro': {
        'controller': BaseController,
        'network': RBFGIMutilRadiusAAdaptivePro,
        'params': {
            'encoder_param': {
                'shared_param': {
                    'index': 4,
                    'dims': [16, 32, 32, 32, 32],
                    'num_layers': [2, 2, 2, 2, 2],
                    'local_dims': [32, 32, 32, 32, 32],
                    'local_num_layers': [2, 2, 2, 2, 2],
                },
                'unshared_param': {
                    'index': 5,
                    'dims': [16, 32, 32, 32, 32],
                    'num_layers': [2, 2, 2, 2, 2],
                    'local_dims': [32, 32, 32, 32, 32],
                    'local_num_layers': [2, 2, 2, 2, 2],
                },
                'c_nums': 3
            },
            'c_list': [1.5, 2, 2.5],
            'i_size': [128, 128],
            'factor_list': [130000, 150, 2],
            'int_steps': None,
            'similarity_loss': 'WLCC',
            'similarity_loss_param': {
                'alpha': 0.02,
                'win': [9, 9]
            }
        }
    },
    'TransMatch': {
        'controller': BaseController,
        'network': TransMatch,
        'params': {
            'i_size': [128, 128],
            'loss_weights': [1.0, 5.5],
            'similarity_loss': 'LCC',
            'similarity_loss_param': {
                'win': [9, 9]
            }
        },
    },
    'CycleMorph': {
        'controller': BaseController,
        'network': CycleMorph,
        'params': {
            'vol_size': [128, 128],
            'enc_nf': [16, 32, 32, 32, 32],
            'dec_nf': [32, 32, 32, 8, 8, 2],
            'lambda_R': 5.0,
            'lambda_A': 0.1,
            'lambda_B': 0.5,
            # LCC
            'similarity_loss': 'LCC',
            'similarity_loss_param': {
                'win': [9, 9]
            }
        }
    },
    'VoxelMorph': {
        'controller': BaseController,
        'network': VoxelMorph,
        'params': {
            'vol_size': [128, 128],
            'enc_nf': [16, 32, 32, 32],
            'dec_nf': [32, 32, 32, 32, 32, 16, 16],
            'reg_param': 1.2,
            'full_size': True,
            # WLCC
            # 'similarity_loss': 'WLCC',
            # 'similarity_loss_param': {
            #     'alpha': 0.02,
            #     'win': [9, 9]
            # }
            # LCC
            # 'similarity_loss': 'LCC',
            # 'similarity_loss_param': {
            #    'win': [9, 9]
            # }
            # MSE
            'similarity_loss': 'MSE',
            'similarity_loss_param': {
                'weight': 1
            }
        }
    },
    'KrebsDiff': {
        'controller': BaseController,
        'network': KrebsDiffNet,
        'params': {
            'z_dim': 64,
            'encoder_param': {
                'num_layers': [0, 0, 0, 0],
                'dims': [16, 32, 32, 4],
                'last_block_dim': [],
            },
            'decoder_param': {
                'num_layers': [0, 0, 0],
                'dims': [32, 32, 32],
                'last_block_dim': [16]
            },
            'i_size': [128, 128],
            'similarity_factor': 1000000,
            'smooth_kernel_size': 15,
            'smooth_sigma': 3,
            'factor': 4,
            'similarity_loss': 'LCC',
            'similarity_loss_param': {
                'win': [9, 9]
            },
        }
    },
    'TransMorph':
    {
        'controller': BaseController,
        'network': TransMorph,
        'params': {
            'i_size': [128, 128],
            'loss_weights': [0.01, 0.02],
            'similarity_loss': 'MSE',
            'similarity_loss_param': {
                'weight': 1
            }
        },
    },
    'DalcaDiff': {
        'controller': BaseController,
        'network': DalcaDiffNet,
        'params': {
            'vol_size': [128, 128],
            'enc_nf': [16, 32, 32, 32],
            'dec_nf': [32, 32, 32, 32, 16, 3],
            # 'image_sigma': 0.03,
            'prior_lambda': 10000000,
            # MSE
            'similarity_loss': 'MSE',
            'similarity_loss_param': {
                'weight': 1 / (0.035**2)  # 0.03 should be the image_sigma
            },
            # WLCC
            # 'similarity_loss': 'WLCC',
            # 'similarity_loss_param': {
            #     'alpha': 0.02,
            #     'win': [9, 9]
            # }
            # LCC
            # 'similarity_loss': 'LCC',
            # 'similarity_loss_param': {
            #     'win': [9, 9]
            # },
            'similarity_factor': 1,  # if MSE must be 1.
            'int_steps': 7,
            'vel_resize': 1 / 2,
            'bidir': False
        }
    },
    'LL_Net':  {
        'controller': BaseController,
        'network': LL_Net,
        'params': {
            'encoder_param': {
                'start_channels': 64,
                'large_kernel': 7,
                'small_kernel': 3,
                'in_channels': 2,
                'out_channels': 2
            },
            'i_size': [128, 128],
            'loss_weights': [2.0, 4.0],
            'similarity_loss': 'LCC',
            'similarity_loss_param': {
                'win': [9, 9]
            }
        },
    }
}
