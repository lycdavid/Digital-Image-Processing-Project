import argparse
import os
from pathlib import Path
from collections import OrderedDict
from glob import glob
import random
import numpy as np

import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import yaml

from albumentations.augmentations import transforms
from albumentations.augmentations import geometric
from albumentations import HorizontalFlip

from albumentations.core.composition import Compose, OneOf
from sklearn.model_selection import train_test_split
from torch.optim import lr_scheduler
from tqdm import tqdm
from albumentations import RandomRotate90, Resize

import archs

import losses
from dataset import Dataset

from utils import AverageMeter, str2bool

import shutil
import os
import subprocess

from pdb import set_trace as st


ARCH_NAMES = archs.__all__
LOSS_NAMES = losses.__all__
LOSS_NAMES.append('BCEWithLogitsLoss')


def list_type(s):
    str_list = s.split(',')
    int_list = [int(a) for a in str_list]
    return int_list


def parse_args():
    default_split_mode = 'csv'  # csv时固定用csv里面切分，或者选用 'random'，重新进行70-10-20随机划分
    default_split_csv = Path('./splits.csv')  # 使用csv模式，使用这里的划分，使用random，划分到这个路径

    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default='ct_UKAN_woDS_final',
                        help='model name: (default: arch+timestamp)')
    parser.add_argument('--epochs', default=400, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('-b', '--batch_size', default=2, type=int,
                        metavar='N', help='mini-batch size (default: 16)')

    parser.add_argument('--dataseed', default=2980, type=int,
                        help='')
    
    # model
    parser.add_argument('--arch', '-a', metavar='ARCH', default='UKAN')
    
    parser.add_argument('--deep_supervision', default=False, type=str2bool)
    parser.add_argument('--input_channels', default=1, type=int,
                        help='input channels')
    parser.add_argument('--num_classes', default=1, type=int,
                        help='number of classes')
    parser.add_argument('--input_w', default=512, type=int,
                        help='image width')
    parser.add_argument('--input_h', default=512, type=int,
                        help='image height')
    parser.add_argument('--input_list', type=list_type, default=[128, 160, 256])

    # loss
    parser.add_argument('--loss', default='BCEDiceLoss',
                        choices=LOSS_NAMES,
                        help='loss: ' +
                        ' | '.join(LOSS_NAMES) +
                        ' (default: BCEDiceLoss)')
    
    # dataset
    parser.add_argument('--data_name', '--dataset', dest='data_name', default='ct', help='dataset name')
    # 默认数据目录放在项目同级目录，例如: <project_parent>/数据集
    parser.add_argument('--data_dir', default='../数据集', help='dataset dir (relative paths allowed)')
    parser.add_argument('--mask_prefix', default='mask_', help='prefix for mask filenames')
    parser.add_argument('--img_ext', default='.png', help='image file extension')
    parser.add_argument('--mask_ext', default='.png', help='mask file extension')
    parser.add_argument('--grayscale', default=True, type=str2bool, help='load images as single-channel')

    parser.add_argument('--split_mode', default=default_split_mode, choices=['csv', 'random'],
                        help='how to obtain dataset split: load from csv or generate a new random split')
    parser.add_argument('--split_csv', default=default_split_csv, type=Path,
                        help='split csv path; read when split_mode=csv, write when split_mode=random')

    parser.add_argument('--output_dir', default='outputs', help='output dir')


    # optimizer
    parser.add_argument('--optimizer', default='Adam',
                        choices=['Adam', 'SGD'],
                        help='loss: ' +
                        ' | '.join(['Adam', 'SGD']) +
                        ' (default: Adam)')

    parser.add_argument('--lr', '--learning_rate', default=1e-4, type=float,
                        metavar='LR', help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float,
                        help='momentum')
    parser.add_argument('--weight_decay', default=1e-4, type=float,
                        help='weight decay')
    parser.add_argument('--nesterov', default=False, type=str2bool,
                        help='nesterov')

    parser.add_argument('--kan_lr', default=1e-2, type=float,
                        metavar='LR', help='initial learning rate')
    parser.add_argument('--kan_weight_decay', default=1e-4, type=float,
                        help='weight decay')

    # scheduler
    parser.add_argument('--scheduler', default='CosineAnnealingLR',
                        choices=['CosineAnnealingLR', 'ReduceLROnPlateau', 'MultiStepLR', 'ConstantLR'])
    parser.add_argument('--min_lr', default=1e-5, type=float,
                        help='minimum learning rate')
    parser.add_argument('--factor', default=0.1, type=float)
    parser.add_argument('--patience', default=2, type=int)
    parser.add_argument('--milestones', default='1,2', type=str)
    parser.add_argument('--gamma', default=2/3, type=float)
    parser.add_argument('--early_stopping', default=100, type=int,
                        metavar='N', help='early stopping (default: -1)')
    parser.add_argument('--cfg', type=str, metavar="FILE", help='path to config file', )
    parser.add_argument('--num_workers', default=24, type=int)

    parser.add_argument('--no_kan', action='store_true')



    config = parser.parse_args()
    config.split_csv = os.fspath(config.split_csv)

    return config


def save_split_csv(train_pairs, val_pairs, test_pairs, csv_path, base_dir=None):
    """Persist train/val/test splits so downstream scripts can reuse them."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    base_dir_abs = os.path.abspath(base_dir) if base_dir is not None else None

    def _normalize_path(p):
        if base_dir_abs is None:
            return p
        try:
            return os.path.relpath(p, base_dir_abs)
        except ValueError:
            # On Windows different drives may raise; keep absolute in that case.
            return p

    data = []
    for split_name, pairs in [('train', train_pairs), ('val', val_pairs), ('test', test_pairs)]:
        for img_path, mask_path in pairs:
            data.append({
                'split': split_name,
                'image_path': _normalize_path(os.path.abspath(img_path)),
                'mask_path': _normalize_path(os.path.abspath(mask_path))
            })
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    print(f"Saved data split csv to {csv_path} ({len(data)} rows)")


def load_split_csv(csv_path, base_dir=None):
    """Load pre-defined splits from csv."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f'Split csv not found: {csv_path}')

    df = pd.read_csv(csv_path)
    required_cols = {'split', 'image_path', 'mask_path'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f'Split csv missing required columns: {required_cols}')

    base_dir_abs = os.path.abspath(base_dir) if base_dir is not None else None

    def _resolve(p):
        p = str(p)
        if os.path.isabs(p):
            return p
        if base_dir_abs is not None:
            return os.path.abspath(os.path.join(base_dir_abs, p))
        return os.path.abspath(p)

    split_map = {'train': [], 'val': [], 'test': []}
    for _, row in df.iterrows():
        split_name = str(row['split']).lower()
        if split_name not in split_map:
            raise ValueError(f'Unexpected split value "{row["split"]}" in {csv_path}')
        split_map[split_name].append((_resolve(row['image_path']), _resolve(row['mask_path'])))

    return split_map['train'], split_map['val'], split_map['test']


def train(config, train_loader, model, criterion, optimizer):
    avg_meters = {'loss': AverageMeter(),
                  'iou': AverageMeter()}

    model.train()

    pbar = tqdm(total=len(train_loader))
    for input, target, _ in train_loader:
        input = input.cuda()
        target = target.cuda()

        # compute output
        if config['deep_supervision']:
            outputs = model(input)
            loss = 0
            for output in outputs:
                loss += criterion(output, target)
            loss /= len(outputs)

            output_for_metric = outputs[-1]
        else:
            output_for_metric = model(input)
            loss = criterion(output_for_metric, target)

        batch_metrics = compute_bg_as_one_metrics(output_for_metric, target)

        # compute gradient and do optimizing step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        avg_meters['loss'].update(loss.item(), input.size(0))
        if batch_metrics['count'] > 0:
            avg_meters['iou'].update(batch_metrics['iou'], batch_metrics['count'])

        postfix = OrderedDict([
            ('loss', avg_meters['loss'].avg),
            ('iou', avg_meters['iou'].avg),
        ])
        pbar.set_postfix(postfix)
        pbar.update(1)
    pbar.close()

    return OrderedDict([('loss', avg_meters['loss'].avg),
                        ('iou', avg_meters['iou'].avg)])


def validate(config, val_loader, model, criterion):
    avg_meters = {'loss': AverageMeter(),
                  'iou_bg1': AverageMeter(),
                  'dice_bg1': AverageMeter(),
                  'ppv_bg1': AverageMeter(),
                  'sensitivity_bg1': AverageMeter()}

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        pbar = tqdm(total=len(val_loader))
        for input, target, _ in val_loader:
            input = input.cuda()
            target = target.cuda()

            # compute output
            if config['deep_supervision']:
                outputs = model(input)
                loss = 0
                for output in outputs:
                    loss += criterion(output, target)
                loss /= len(outputs)
                output_for_metric = outputs[-1]
            else:
                output_for_metric = model(input)
                loss = criterion(output_for_metric, target)

            batch_metrics = compute_bg_as_one_metrics(output_for_metric, target)
            avg_meters['loss'].update(loss.item(), input.size(0))
            if batch_metrics['count'] > 0:
                avg_meters['iou_bg1'].update(batch_metrics['iou'], batch_metrics['count'])
                avg_meters['dice_bg1'].update(batch_metrics['dice'], batch_metrics['count'])
                avg_meters['ppv_bg1'].update(batch_metrics['ppv'], batch_metrics['count'])
                avg_meters['sensitivity_bg1'].update(batch_metrics['sensitivity'], batch_metrics['count'])

            postfix = OrderedDict([
                ('loss', avg_meters['loss'].avg),
                ('iou_bg1', avg_meters['iou_bg1'].avg),
                ('dice_bg1', avg_meters['dice_bg1'].avg),
                ('ppv_bg1', avg_meters['ppv_bg1'].avg),
                ('sensitivity_bg1', avg_meters['sensitivity_bg1'].avg)
            ])
            pbar.set_postfix(postfix)
            pbar.update(1)
        pbar.close()


    return OrderedDict([('loss', avg_meters['loss'].avg),
                        ('iou_bg1', avg_meters['iou_bg1'].avg),
                        ('dice_bg1', avg_meters['dice_bg1'].avg),
                        ('ppv_bg1', avg_meters['ppv_bg1'].avg),
                        ('sensitivity_bg1', avg_meters['sensitivity_bg1'].avg)])


def _binary_confusion_np(pred, tgt):
    tp = np.logical_and(pred, tgt).sum()
    tn = np.logical_and(~pred, ~tgt).sum()
    fp = np.logical_and(pred, ~tgt).sum()
    fn = np.logical_and(~pred, tgt).sum()
    return tp, tn, fp, fn


def compute_bg_as_one_metrics(output, target, eps=1e-5):
    """Binary metrics where empty prediction/target pairs are treated as perfect."""
    if torch.is_tensor(output):
        prob = torch.sigmoid(output).detach().cpu().numpy()
    else:
        prob = output

    if torch.is_tensor(target):
        target_np = target.detach().cpu().numpy()
    else:
        target_np = target

    pred_bin = prob > 0.5
    tgt_bin = target_np > 0.5

    dice_list, iou_list, ppv_list, sens_list = [], [], [], []

    for pred, tgt in zip(pred_bin, tgt_bin):
        pred = np.squeeze(pred)
        tgt = np.squeeze(tgt)

        tp = np.logical_and(pred, tgt).sum()
        fp = np.logical_and(pred, ~tgt).sum()
        fn = np.logical_and(~pred, tgt).sum()
        pred_sum = pred.sum()
        tgt_sum = tgt.sum()

        if pred_sum == 0 and tgt_sum == 0:
            dice = ppv = sens = iou = 1.0
        else:
            dice = (2 * tp + eps) / (pred_sum + tgt_sum + eps)
            ppv = (tp + eps) / (pred_sum + eps) if pred_sum > 0 else 0.0
            sens = (tp + eps) / (tgt_sum + eps) if tgt_sum > 0 else 0.0
            iou = (tp + eps) / (tp + fp + fn + eps)

        dice_list.append(dice)
        iou_list.append(iou)
        ppv_list.append(ppv)
        sens_list.append(sens)

    def _mean(arr):
        return float(np.mean(arr)) if len(arr) > 0 else 0.0

    return {
        'dice': _mean(dice_list),
        'iou': _mean(iou_list),
        'ppv': _mean(ppv_list),
        'sensitivity': _mean(sens_list),
        'count': len(dice_list)
    }


def test_validate(config, test_loader, model, criterion):
    """Test metrics with empty prediction/target pairs treated as perfect."""
    avg_meters = {'loss': AverageMeter(),
                  'iou_bg1': AverageMeter(),
                  'dice_bg1': AverageMeter(),
                  'ppv_bg1': AverageMeter(),
                  'sensitivity_bg1': AverageMeter()}

    model.eval()

    with torch.no_grad():
        pbar = tqdm(total=len(test_loader))
        for input, target, _ in test_loader:
            input = input.cuda()
            target = target.cuda()

            if config['deep_supervision']:
                outputs = model(input)
                loss = 0
                for output in outputs:
                    loss += criterion(output, target)
                loss /= len(outputs)
                output_for_metric = outputs[-1]
            else:
                output_for_metric = model(input)
                loss = criterion(output_for_metric, target)

            avg_meters['loss'].update(loss.item(), input.size(0))

            batch_metrics = compute_bg_as_one_metrics(output_for_metric, target)
            if batch_metrics['count'] > 0:
                avg_meters['iou_bg1'].update(batch_metrics['iou'], batch_metrics['count'])
                avg_meters['dice_bg1'].update(batch_metrics['dice'], batch_metrics['count'])
                avg_meters['ppv_bg1'].update(batch_metrics['ppv'], batch_metrics['count'])
                avg_meters['sensitivity_bg1'].update(batch_metrics['sensitivity'], batch_metrics['count'])

            postfix = OrderedDict([
                ('loss', avg_meters['loss'].avg),
            ])
            pbar.set_postfix(postfix)
            pbar.update(1)
        pbar.close()

    return OrderedDict([
        ('loss', avg_meters['loss'].avg),
        ('iou_bg1', avg_meters['iou_bg1'].avg),
        ('dice_bg1', avg_meters['dice_bg1'].avg),
        ('ppv_bg1', avg_meters['ppv_bg1'].avg),
        ('sensitivity_bg1', avg_meters['sensitivity_bg1'].avg),
    ])

def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main():
    seed_torch()
    config = vars(parse_args())

    data_name = config['data_name']

    if config['name'] is None:
        if config['deep_supervision']:
            config['name'] = '%s_%s_wDS' % (data_name, config['arch'])
        else:
            config['name'] = '%s_%s_woDS' % (data_name, config['arch'])
    
    exp_name = config['name']
    output_dir = config['output_dir']

    os.makedirs(f'{output_dir}/{exp_name}', exist_ok=True)

    print('-' * 20)
    for key in config:
        print('%s: %s' % (key, config[key]))
    print('-' * 20)

    with open(f'{output_dir}/{exp_name}/config.yml', 'w') as f:
        yaml.dump(config, f)

    # define loss function (criterion)
    if config['loss'] == 'BCEWithLogitsLoss':
        criterion = nn.BCEWithLogitsLoss().cuda()
    else:
        criterion = losses.__dict__[config['loss']]().cuda()

    cudnn.benchmark = True

    # create model
    model = archs.__dict__[config['arch']](config['num_classes'], config['input_channels'], config['deep_supervision'], embed_dims=config['input_list'], no_kan=config['no_kan'])

    model = model.cuda()


    param_groups = []

    kan_fc_params = []
    other_params = []

    for name, param in model.named_parameters():
        # print(name, "=>", param.shape)
        if 'layer' in name.lower() and 'fc' in name.lower(): # higher lr for kan layers
            # kan_fc_params.append(name)
            param_groups.append({'params': param, 'lr': config['kan_lr'], 'weight_decay': config['kan_weight_decay']}) 
        else:
            # other_params.append(name)
            param_groups.append({'params': param, 'lr': config['lr'], 'weight_decay': config['weight_decay']})  
    

    
    # st()
    if config['optimizer'] == 'Adam':
        optimizer = optim.Adam(param_groups)


    elif config['optimizer'] == 'SGD':
        optimizer = optim.SGD(params, lr=config['lr'], momentum=config['momentum'], nesterov=config['nesterov'], weight_decay=config['weight_decay'])
    else:
        raise NotImplementedError

    if config['scheduler'] == 'CosineAnnealingLR':
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config['epochs'], eta_min=config['min_lr'])
    elif config['scheduler'] == 'ReduceLROnPlateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, factor=config['factor'], patience=config['patience'], verbose=1, min_lr=config['min_lr'])
    elif config['scheduler'] == 'MultiStepLR':
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[int(e) for e in config['milestones'].split(',')], gamma=config['gamma'])
    elif config['scheduler'] == 'ConstantLR':
        scheduler = None
    else:
        raise NotImplementedError


    dataset_name = data_name
    img_ext = config['img_ext']
    mask_ext = config['mask_ext']

    if dataset_name == 'busi':
        mask_ext = '_mask.png'
    elif dataset_name in ['glas', 'cvc']:
        mask_ext = '.png'

    if dataset_name == 'ct':
        data_root = os.path.abspath(config['data_dir'])
        split_mode = config['split_mode']
        split_csv_path = Path(config['split_csv'])
        image_root = os.path.join(data_root, 'train')
        mask_root = os.path.join(data_root, 'label')
        img_paths = sorted(glob(os.path.join(image_root, '**', f'*{img_ext}'), recursive=True))

        if len(img_paths) == 0:
            raise RuntimeError(f'No images found under {image_root}')

        pairs = []
        for img_path in img_paths:
            case_id = os.path.basename(os.path.dirname(img_path))
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            mask_path = os.path.join(mask_root, case_id, f"{config['mask_prefix']}{base_name}{mask_ext}")
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f'Mask not found for image {img_path}: expected {mask_path}')
            pairs.append((os.path.abspath(img_path), os.path.abspath(mask_path)))

        if split_mode == 'csv':
            train_pairs, val_pairs, test_pairs = load_split_csv(split_csv_path, base_dir=data_root)
        elif split_mode == 'random':
            train_pairs, temp_pairs = train_test_split(pairs, test_size=0.3, random_state=config['dataseed'])
            val_pairs, test_pairs = train_test_split(temp_pairs, test_size=2/3, random_state=config['dataseed'])
            save_split_csv(train_pairs, val_pairs, test_pairs, split_csv_path, base_dir=data_root)
        else:
            raise ValueError(f'Unsupported split_mode: {split_mode}')
    else:
        image_root = os.path.join(config['data_dir'], data_name, 'images')
        mask_root = os.path.join(config['data_dir'], data_name, 'masks')
        img_ids = sorted(glob(os.path.join(image_root, '*' + img_ext)))
        img_ids = [os.path.splitext(os.path.basename(p))[0] for p in img_ids]

        if len(img_ids) == 0:
            raise RuntimeError(f'No images found under {image_root}')

        train_img_ids, temp_img_ids = train_test_split(img_ids, test_size=0.3, random_state=config['dataseed'])
        val_img_ids, test_img_ids = train_test_split(temp_img_ids, test_size=2/3, random_state=config['dataseed'])

    train_transform = Compose([
        RandomRotate90(),
        HorizontalFlip(),
        Resize(config['input_h'], config['input_w']),
        transforms.Normalize(),
    ])

    val_transform = Compose([
        Resize(config['input_h'], config['input_w']),
        transforms.Normalize(),
    ])

    if dataset_name == 'ct':
        train_dataset = Dataset(
            img_ids=[],
            img_dir=None,
            mask_dir=None,
            img_ext=img_ext,
            mask_ext=mask_ext,
            num_classes=config['num_classes'],
            transform=train_transform,
            pairs=train_pairs,
            force_gray=config['grayscale'])
        val_dataset = Dataset(
            img_ids=[],
            img_dir=None,
            mask_dir=None,
            img_ext=img_ext,
            mask_ext=mask_ext,
            num_classes=config['num_classes'],
            transform=val_transform,
            pairs=val_pairs,
            force_gray=config['grayscale'])
        test_dataset = Dataset(
            img_ids=[],
            img_dir=None,
            mask_dir=None,
            img_ext=img_ext,
            mask_ext=mask_ext,
            num_classes=config['num_classes'],
            transform=val_transform,
            pairs=test_pairs,
            force_gray=config['grayscale'])
    else:
        train_dataset = Dataset(
            img_ids=train_img_ids,
            img_dir=os.path.join(config['data_dir'], data_name, 'images'),
            mask_dir=os.path.join(config['data_dir'], data_name, 'masks'),
            img_ext=img_ext,
            mask_ext=mask_ext,
            num_classes=config['num_classes'],
            transform=train_transform,
            force_gray=config['grayscale'])
        val_dataset = Dataset(
            img_ids=val_img_ids,
            img_dir=os.path.join(config['data_dir'] ,data_name, 'images'),
            mask_dir=os.path.join(config['data_dir'], data_name, 'masks'),
            img_ext=img_ext,
            mask_ext=mask_ext,
            num_classes=config['num_classes'],
            transform=val_transform,
            force_gray=config['grayscale'])
        test_dataset = Dataset(
            img_ids=test_img_ids,
            img_dir=os.path.join(config['data_dir'] ,data_name, 'images'),
            mask_dir=os.path.join(config['data_dir'], data_name, 'masks'),
            img_ext=img_ext,
            mask_ext=mask_ext,
            num_classes=config['num_classes'],
            transform=val_transform,
            force_gray=config['grayscale'])

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        drop_last=False)
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        drop_last=False)

    log = OrderedDict([
        ('epoch', []),
        ('lr', []),
        ('val_loss', []),
        ('val_iou_bg1', []),
        ('val_dice_bg1', []),
        ('val_ppv_bg1', []),
        ('val_sensitivity_bg1', []),
        ('test_loss', []),
        ('test_iou_bg1', []),
        ('test_dice_bg1', []),
        ('test_ppv_bg1', []),
        ('test_sensitivity_bg1', []),
    ])


    best_iou_bg1 = 0
    best_dice_bg1 = 0
    trigger = 0
    for epoch in range(config['epochs']):
        print('Epoch [%d/%d]' % (epoch, config['epochs']))

        # train for one epoch
        train_log = train(config, train_loader, model, criterion, optimizer)
        # evaluate on validation set
        val_log = validate(config, val_loader, model, criterion)
        # evaluate on test set each epoch as requested
        test_log = test_validate(config, test_loader, model, criterion)

        if config['scheduler'] == 'CosineAnnealingLR':
            scheduler.step()
        elif config['scheduler'] == 'ReduceLROnPlateau':
            scheduler.step(val_log['loss'])

        print('loss %.4f - iou_bg1 %.4f'
              ' - val_loss %.4f - val_iou_bg1 %.4f - val_dice_bg1 %.4f - val_ppv_bg1 %.4f - val_sensitivity_bg1 %.4f'
              ' - test_loss %.4f - test_iou_bg1 %.4f - test_dice_bg1 %.4f - test_ppv_bg1 %.4f - test_sensitivity_bg1 %.4f'
              % (train_log['loss'], train_log['iou'],
                 val_log['loss'], val_log['iou_bg1'], val_log['dice_bg1'], val_log['ppv_bg1'], val_log['sensitivity_bg1'],
                 test_log['loss'], test_log['iou_bg1'], test_log['dice_bg1'], test_log['ppv_bg1'], test_log['sensitivity_bg1']))

        log['epoch'].append(epoch)
        log['lr'].append(config['lr'])
        log['val_loss'].append(val_log['loss'])
        log['val_iou_bg1'].append(val_log['iou_bg1'])
        log['val_dice_bg1'].append(val_log['dice_bg1'])
        log['val_ppv_bg1'].append(val_log['ppv_bg1'])
        log['val_sensitivity_bg1'].append(val_log['sensitivity_bg1'])
        log['test_loss'].append(test_log['loss'])
        log['test_iou_bg1'].append(test_log['iou_bg1'])
        log['test_dice_bg1'].append(test_log['dice_bg1'])
        log['test_ppv_bg1'].append(test_log['ppv_bg1'])
        log['test_sensitivity_bg1'].append(test_log['sensitivity_bg1'])

        pd.DataFrame(log).to_csv(f'{output_dir}/{exp_name}/log.csv', index=False)

        trigger += 1

        if val_log['iou_bg1'] > best_iou_bg1:
            torch.save(model.state_dict(), f'{output_dir}/{exp_name}/model.pth')
            best_iou_bg1 = val_log['iou_bg1']
            best_dice_bg1 = val_log['dice_bg1']
            print("=> saved best model")
            print('Best Val IoU(bg->1): %.4f' % best_iou_bg1)
            print('Best Val Dice(bg->1): %.4f' % best_dice_bg1)
            print('Current Test Dice(bg->1): %.4f, Test PPV(bg->1): %.4f, Test Sensitivity(bg->1): %.4f'
                  % (test_log['dice_bg1'], test_log['ppv_bg1'], test_log['sensitivity_bg1']))
            trigger = 0

        # early stopping
        if config['early_stopping'] >= 0 and trigger >= config['early_stopping']:
            print("=> early stopping")
            break

        torch.cuda.empty_cache()

    # final test metrics from last epoch saved separately
    final_test = {
        'loss': log['test_loss'][-1],
        'iou_bg1': log['test_iou_bg1'][-1],
        'dice_bg1': log['test_dice_bg1'][-1],
        'ppv_bg1': log['test_ppv_bg1'][-1],
        'sensitivity_bg1': log['test_sensitivity_bg1'][-1],
    }
    print('Final Test (last epoch) loss %.4f - IoU(bg->1) %.4f - Dice(bg->1) %.4f - PPV(bg->1) %.4f - Sensitivity(bg->1) %.4f'
          % (final_test['loss'], final_test['iou_bg1'], final_test['dice_bg1'], final_test['ppv_bg1'], final_test['sensitivity_bg1']))
    with open(f'{output_dir}/{exp_name}/test_metrics.yml', 'w') as f:
        yaml.dump(final_test, f)
    pd.DataFrame([final_test]).to_csv(f'{output_dir}/{exp_name}/test_metrics.csv', index=False)
    
if __name__ == '__main__':
    main()
