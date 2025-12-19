import argparse
import logging
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from networks.vit_seg_modeling import VisionTransformer as ViT_seg
from trainer import trainer_synapse

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPLIT_CSV = "./splits.csv"

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../数据集', help='root dir for data')
parser.add_argument('--dataset', type=str,
                    default='CTPNG', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=2, help='output channel of network')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int,
                    default=200, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=4, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=512, help='input patch size of network input')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
parser.add_argument('--n_skip', type=int,
                    default=3, help='using number of skip-connect, default is num')
parser.add_argument('--vit_name', type=str,
                    default='R50-ViT-B_16', help='select one vit model')
parser.add_argument('--vit_patches_size', type=int,
                    default=16, help='vit_patches_size, default is 16')
parser.add_argument(
    '--split_mode',
    type=str,
    default='csv',
    choices=['csv', 'random'],
    help="whether to use an existing CSV split or randomly create a new one (70/10/20)",
)
parser.add_argument(
    '--split_csv',
    type=str,
    default=DEFAULT_SPLIT_CSV,
    help="CSV file describing dataset split; also the output when split_mode=random",
)
args = parser.parse_args()


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    dataset_name = args.dataset
    dataset_config = {
        'CTPNG': {
            'root_path': '../数据集',
            'list_dir': None,
            'num_classes': 2,
        },
    }
    if dataset_name not in dataset_config:
        raise ValueError("Unsupported dataset: {}".format(dataset_name))
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.root_path = dataset_config[dataset_name]['root_path']
    if not os.path.isabs(args.root_path):
        args.root_path = os.path.normpath(os.path.join(REPO_DIR, args.root_path))
    args.list_dir = dataset_config[dataset_name]['list_dir']
    args.is_pretrain = True
    args.exp = 'TU_' + dataset_name + str(args.img_size)
    run_name = "{}/{}".format(args.exp, 'TU')
    run_name = run_name + '_pretrain' if args.is_pretrain else run_name
    run_name += '_' + args.vit_name
    run_name = run_name + '_skip' + str(args.n_skip)
    run_name = run_name + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size != 16 else run_name
    run_name = run_name + '_' + str(args.max_iterations)[0:2] + 'k' if args.max_iterations != 30000 else run_name
    run_name = run_name + '_epo' + str(args.max_epochs) if args.max_epochs != 30 else run_name
    run_name = run_name + '_bs' + str(args.batch_size)
    run_name = run_name + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else run_name
    run_name = run_name + '_' + str(args.img_size)
    run_name = run_name + '_s' + str(args.seed) if args.seed != 1234 else run_name

    snapshot_path = os.path.join(os.path.dirname(__file__), "model", run_name)
    os.makedirs(snapshot_path, exist_ok=True)
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    pretrained_npz = os.path.join(os.path.dirname(__file__), "imagenet21k+imagenet2012_R50+ViT-B_16.npz")
    if os.path.exists(pretrained_npz):
        config_vit.pretrained_path = pretrained_npz
    if args.vit_name.find('R50') != -1:
        config_vit.patches.grid = (int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))
    net = ViT_seg(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()
    net.load_from(weights=np.load(config_vit.pretrained_path))

    trainer_map = {
        'CTPNG': trainer_synapse,
        'Synapse': trainer_synapse,
    }
    if dataset_name not in trainer_map:
        raise ValueError("Unsupported trainer for dataset: {}".format(dataset_name))
    trainer_map[dataset_name](args, net, snapshot_path)
