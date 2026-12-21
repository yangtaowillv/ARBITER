import argparse
import datetime
import multiprocessing
import os
import random

import numpy as np
import torch
import yaml
from dateutil import tz


def str2bool(value):
    if value.lower() in ['yes', 'true', 't', '1']:
        return True
    if value.lower() in ['no', 'false', 'f', '0']:
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def setup_arguments():
    parse = argparse.ArgumentParser(description='ARBITER training and evaluation')
    parse.add_argument('--task', type=str, default='generation', choices=['alignment', 'generation'],
                       help='alignment: stage 1 (no decoder); generation: stage 2 (report generation).')
    parse.add_argument('--phase', type=str, default='test', choices=['train', 'test'])
    parse.add_argument('--data_name', type=str, default='mimic_cxr', help='name used for the output folder')
    parse.add_argument('--version', type=str, default='arbiter', help='name of this run')
    parse.add_argument('--project_name', type=str, default='results', help='root directory for outputs')
    parse.add_argument('--seed', type=int, default=9233)
    parse.add_argument('--print_step', type=int, default=500)
    parse.add_argument('--max_samples', type=int, default=None, help='optional per-split cap for quick checks')
    parse.add_argument('--ann_path', type=str, required=True, help='longitudinal annotation json')
    parse.add_argument('--view_position_dict', type=str, required=True, help='view-position vocabulary json')
    parse.add_argument('--images_dir', type=str, required=True, help='root directory of MIMIC-CXR images')
    parse.add_argument('--anatomy_cache_dir', type=str, default=None,
                       help='offline CXAS coverage maps (training only; see tools/build_cxas_anatomy_targets.py)')
    parse.add_argument('--anatomy_target_size', type=int, default=37, help='side of the cached coverage maps')
    parse.add_argument('--max_length', type=int, default=100, help='maximum number of report tokens')
    parse.add_argument('--encoder_max_length', type=int, default=300, help='maximum CXR-BERT input length')
    parse.add_argument('--num_workers', type=int, default=6)
    parse.add_argument('--ckpt_zoo_dir', type=str, default='checkpoints',
                       help='local directory holding the pretrained backbones and metric checkpoints')
    parse.add_argument('--rad_dino_path', type=str, default='microsoft/rad-dino')
    parse.add_argument('--cxr_bert_path', type=str, default='microsoft/BiomedVLP-CXR-BERT-specialized')
    parse.add_argument('--distilgpt2_path', type=str, default='distilbert/distilgpt2')
    parse.add_argument('--chexbert_path', type=str, default='chexbert.pth')
    parse.add_argument('--bert_path', type=str, default='google-bert/bert-base-uncased')
    parse.add_argument('--radgraph_path', type=str, default='radgraph')
    parse.add_argument('--hidden_size', type=int, default=768, help='h')
    parse.add_argument('--num_findings', type=int, default=18, help='D: 14 CheXpert observations + 4 findings')
    parse.add_argument('--num_latents', type=int, default=128, help='N_z')
    parse.add_argument('--num_regions', type=int, default=4, choices=[4], help='R: lungs, heart, mediastinum, diaphragm')
    parse.add_argument('--rff_features', type=int, default=256, help='F')
    parse.add_argument('--rff_bandwidths', type=float, nargs='+', default=[0.5, 1.0, 2.0, 4.0], help='b')
    parse.add_argument('--num_heads', type=int, default=8)
    parse.add_argument('--perceiver_num_blocks', type=int, default=3)
    parse.add_argument('--text_encoder_num_blocks', type=int, default=6)
    parse.add_argument('--fusion_num_heads', type=int, default=8)
    parse.add_argument('--fusion_attention_dim', type=int, default=128)
    parse.add_argument('--fusion_ff_mult', type=int, default=2)
    parse.add_argument('--gate_slope_init', type=float, default=6.0, help='initial raw value of beta')
    parse.add_argument('--gate_threshold_init', type=float, default=0.15, help='initial raw value of tau')
    parse.add_argument('--transition_decay_init', type=float, default=3.5, help='initial raw value of gamma')
    parse.add_argument('--lambda_state', type=float, default=0.2)
    parse.add_argument('--lambda_vis', type=float, default=0.2)
    parse.add_argument('--lambda_prog', type=float, default=0.2)
    parse.add_argument('--lambda_gain', type=float, default=0.1)
    parse.add_argument('--lambda_anat', type=float, default=0.1)
    parse.add_argument('--label_smoothing', type=float, default=0.05)
    parse.add_argument('--epochs', type=int, default=25)
    parse.add_argument('--batch_size', type=int, default=24)
    parse.add_argument('--num_gpus', type=int, default=1)
    parse.add_argument('--pt_lr', type=float, default=5.0e-6, help='learning rate of all modules except the decoder')
    parse.add_argument('--ft_lr', type=float, default=5.0e-5, help='learning rate of the decoder')
    parse.add_argument('--patience', type=int, default=10, help='stage-1 learning-rate plateau patience')
    parse.add_argument('--generation_decay_start', type=int, default=5)
    parse.add_argument('--generation_pt_min_ratio', type=float, default=0.5)
    parse.add_argument('--generation_ft_min_ratio', type=float, default=0.1)
    parse.add_argument('--num_beams', type=int, default=3)
    parse.add_argument('--load', type=str, default=None, help='stage-1 checkpoint loaded before stage 2')
    parse.add_argument('--resume', type=str, default=None, help='resume training from a checkpoint')
    parse.add_argument('--test_ckpt_path', type=str, default=None, help='checkpoint evaluated in the test phase')

    args = parse.parse_args()
    if not 0 <= args.label_smoothing < 1:
        parse.error('--label_smoothing must be in [0, 1)')
    args = vars(args)

    stamp = datetime.datetime.now(tz.tzlocal()).strftime('%Y_%m_%d_%H')
    args['project_name'] = f'{args["project_name"]}/{args["data_name"]}/{args["task"]}/{args["version"]}_{stamp}'
    os.makedirs(args['project_name'], exist_ok=True)
    logger = SetLogger(f'{args["project_name"]}/log_{stamp}.log', 'a')

    for key in ('chexbert_path', 'radgraph_path', 'bert_path', 'cxr_bert_path', 'distilgpt2_path', 'rad_dino_path'):
        args[key] = os.path.join(args['ckpt_zoo_dir'], args[key])

    if args['task'] == 'alignment':
        args['monitor_metric'], args['monitor_mode'] = 'val_epoch_loss', 'min'
    else:
        args['monitor_metric'], args['monitor_mode'] = 'RCB', 'max'

    args['checkpoint_dir'] = os.path.join(args['project_name'], 'checkpoint')
    os.makedirs(args['checkpoint_dir'], exist_ok=True)
    config_dir = f"{args['project_name']}/configs"
    os.makedirs(config_dir, exist_ok=True)
    with open(f'{config_dir}/config_{stamp}.yaml', 'w') as file:
        yaml.dump(args, file, default_flow_style=False)
    return args, logger


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SetLogger:
    def __init__(self, filepath, mode='a'):
        self.lock = multiprocessing.Lock()
        self.file = open(filepath, mode)

    def info(self, message):
        with self.lock:
            self.file.write(message + '\n')
            self.file.flush()

    def __del__(self):
        try:
            if not self.file.closed:
                self.file.close()
        except Exception:
            pass
