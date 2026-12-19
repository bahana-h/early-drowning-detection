config = {

    # FUNDAMENTAL
    'mode': 'reference', # 'reference', '2D3Dseq', '2Dseq', '3Dseq'
    'freeze_backbone_2d': False,
    'freeze_backbone_3d': False,
    'vis_thresh': 0.75, # default: 0.4
    'batch_size': 4,    # default for train.py: 16, default for eval.py: 8, maybe later need to split into ||  16!!
    'batch_size_inference': 1,    # for rnn needs to be 1 because due to test.py data for test.py and eval.py is not loaded with Dataset_Seq, but Dataset -> no sequences are loaded, which means loaded data are from different t. hidden_state contains hidden_state for every sequence in batch. when squence have different lengths, probably the hidden_state needs to be complicated transformed
    # IMPORTANT
    'T_len': 32,             # not for 2Dseq
    'T_distance': 6,         # not for 2Dseq
    'S_len': 5,              # seq
    'S_distance': 6,         # 
    'sequence_distance': 6,  # seq
    'layers': 3,             # seq
    'pad_history': True,     # mac: also train on the first ~6 s of each snippet (padded history)
    # DATA
    'fold': 3,
    'version': 'yowo_v2_tiny',
    'epoch_weight': 5,
    # ARGS-EVALUATION-train.py
    'eval': True,
    'eval_first': False,






    # PATHS AND FILES
    # do not change the following values. they will be generated from the 3 previous values. in case the following hard coded values are needed, comment out some lines in   def build_default_config
    'train_splitlist': '8_train.csv',
    'test_splitlist': '8_test.csv',
    'test_save_path': './temp/default_config/8/',    # './temp/det_results/'
    'eval_save_path': './temp/default_config/8/',   # './temp/eval_results/'
    'save_folder': './temp/default_config/8/',   # './temp/weights/'
    'weight': 'yowo_v2_nano_epoch_7.pth', # './temp/weights/yowo_v2_nano/yowo_v2_nano_epoch_7.pth'

    # ARGS-MODEL-all.py
    'conf_thresh': 0.1,
    'nms_thresh': 0.5,
    'topk': 40,
    'resume': None,
    'init_weight': './temp/YOWOv2_tiny_mac_person_noleak/3/yowo_v2_tiny_epoch_5.pth',  # semi-supervised (fast): fine-tune the class-agnostic person detector B (never saw drown labels) for 2 epochs, lr decay after epoch 1, 500 warm-up steps

    # ARGS-CUDA-all.py
    'cuda': False,

    # ARGS-BASIC-test.py
    'show': True, # default: False
    'save': False,
    'start_index': 0,

    # ARGS-VISUALIZATION-train.py
    'tfboard': False,

    # ARGS-BATCHSIZE-train.py
    'accumulate': 4,  # mac: batch 4 x 4 = effective 16
    'base_lr': 0.0001,
    'lr_decay_ratio': 0.5,
    # ARGS-EPOCH-train.py
    'max_epoch': 2,  # mac: stop after the lr schedule (decays at 2,3,4)
    'train_split_suffix': '_noleak',  # video-disjoint: drop training clips from any YouTube video that has a test clip
    'hidden_drown_list': '3_semi30_hidden.csv',  # drown labels kept in 13 of the 46 drowning clips (same picks as the anomaly few-label runs, seed 0); the rest are 'person, class unknown'
    'lr_epoch': [1],
    # ARGS-DATASET-train.py
    'num_workers': 2,  # mac: limit RAM
    # ARGS-MATCHER-train.py
    'center_sampling_radius': 2.5,
    'topk_candicate': 10,
    # ARGS-LOSS-train.py
    'loss_conf_weight': 1,
    'loss_cls_weight': 1,
    'loss_reg_weight': 5,
    'focal_loss': False,
    # ARGS-DPP-train.py
    'distributed': False,
    'dist_url': 'env://',
    'world_size': 1,
    'sybn': False,

    # input size
    'train_size': 224,
    'test_size': 224,
    # transform
    'jitter': 0.2,
    'hue': 0.1,
    'saturation': 1.5,
    'exposure': 1.5,
    # cls label
    'multi_hot': False,  # one hot
    # optimizer
    'optimizer': 'adamw',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    # warmup strategy
    'warmup': 'linear',
    'warmup_factor': 0.00066667,
    'wp_iter': 500,  # mac: 2000 steps x batch 4 = 8000 clips, same as author's 500 x 16
    # class names
    'valid_num_classes': 2,
    'label_map': (
                'swim',     'drown'
            ),
}
