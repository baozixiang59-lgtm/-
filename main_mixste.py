import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))
# from model.mixste.mixste import Model
import os
import sys
import time
import glob
import time
import torch
import random
import socket
import logging
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.utils.data
from common.utils import *
import torch.optim as optim
from common.camera import *
import common.loss as eval_loss
from common.arguments import parse_args
from common.load_data_hm36 import Fusion
from common.h36m_dataset import Human36mDataset

args = parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

## exec('from model.' + args.model + ' import Model')
# exec('from model.mixste.mixste import Model')
exec(f'from model.{args.model} import Model')

def train(dataloader, model, optimizer, epoch):
    model.train()
    print(f"DEBUG: 本epoch将处理 {len(dataloader)} 个batch ≈ {len(dataloader) * args.batch_size} 个样本")
    loss_all = {'loss': AccumLoss()}

    for i, data in enumerate(tqdm(dataloader)):
        batch_cam, gt_3D, input_2D, input_2D_GT, action, subject, cam_ind = data
        input_2D, input_2D_GT, gt_3D, batch_cam = input_2D.cuda(), input_2D_GT.cuda(), gt_3D.cuda(), batch_cam.cuda()

        output_3D = model(input_2D)

        out_target = gt_3D.clone()
        out_target[:, :, args.root_joint] = 0

        w_mpjpe = torch.tensor([1, 1, 2.5, 2.5, 1, 2.5, 2.5, 1, 1, 1, 1.5, 1.5, 4, 4, 1.5, 4, 4]).cuda()

        loss_w_mpjpe = eval_loss.weighted_mpjpe(output_3D, out_target, w_mpjpe)
        loss_temporal = eval_loss.temporal_consistency(output_3D, out_target, w_mpjpe)
        loss_mean_velocity = eval_loss.mean_velocity(output_3D, out_target, axis=1)

        loss = loss_w_mpjpe + 0.5 * loss_temporal + 2.0 * loss_mean_velocity

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        N = input_2D.shape[0]
        loss_all['loss'].update(loss.detach().cpu().numpy() * N, N)

    return loss_all['loss'].avg

import re  # 新增正则匹配，确保动作名称能匹配上

def test(actions, dataloader, model):
    model.eval()

    action_error = define_error_list(actions)

    joints_left = [4, 5, 6, 11, 12, 13]
    joints_right = [1, 2, 3, 14, 15, 16]

    for i, data in enumerate(tqdm(dataloader, dynamic_ncols=True)):
        batch_cam, gt_3D, input_2D, input_2D_GT, action, subject, cam_ind = data
        input_2D, input_2D_GT, gt_3D, batch_cam = input_2D.cuda(), input_2D_GT.cuda(), gt_3D.cuda(), batch_cam.cuda()

        output_3D_non_flip = model(input_2D[:, 0])
        output_3D_flip = model(input_2D[:, 1])

        output_3D_flip[:, :, :, 0] *= -1
        output_3D_flip[:, :, joints_left + joints_right, :] = output_3D_flip[:, :, joints_right + joints_left, :]

        output_3D = (output_3D_non_flip + output_3D_flip) / 2

        out_target = gt_3D.clone()
        if args.stride == 1:
            out_target = out_target[:, args.pad].unsqueeze(1)
            output_3D = output_3D[:, args.pad].unsqueeze(1)

        output_3D[:, :, args.root_joint] = 0
        out_target[:, :, args.root_joint] = 0

        action_error = test_calculation(output_3D, out_target, action, action_error, args.dataset, subject)

    p1, p2 = print_error(args.dataset, action_error, 1)

    return p1, p2

if __name__ == '__main__':
    seed = 1126

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    dataset_path = args.root_path + 'data_3d_' + args.dataset + '.npz'
    dataset = Human36mDataset(dataset_path, args)
    actions = define_actions(args.actions)

    if args.train:
        train_data = Fusion(args, dataset, args.root_path, train=True)
        #-------------------------------------------------
        total_samples = len(train_data)
        subset_size = total_samples // 5

        import random
        indices = random.sample(range(total_samples), subset_size)

        from torch.utils.data import Subset
        train_subset = Subset(train_data, indices)
        # -------------------------------------------------
        train_dataloader = torch.utils.data.DataLoader(
            train_subset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=2, # 【修改】num_workers由args.workers设为2
            # num_workers=int(args.workers),
            pin_memory=False # 【修改】pin_memory由True改为False
            # pin_memory=True
        )

        # train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size,
                            # shuffle=True, num_workers=int(args.workers), pin_memory=True)
    test_data = Fusion(args, dataset, args.root_path, train=False)
    test_dataloader = torch.utils.data.DataLoader(
        test_data, batch_size=args.batch_size,
        shuffle=False,
        num_workers=2, # 【修改】测试集同步设为2
        # num_workers=int(args.workers),
        pin_memory=False # 【修改】pin_memory由True改为False
        # pin_memory=True
    )

    model = Model(args).cuda()

    if args.previous_dir != '':
        Load_model(args, model)

    lr = args.lr
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

    best_epoch = 0
    loss_epochs = []
    mpjpes = []

    for epoch in range(1, args.nepoch + 1):
        if args.train: 
            loss = train(train_dataloader, model, optimizer, epoch)
            loss_epochs.append(loss * 1000)

        with torch.no_grad():
            p1, p2 = test(actions, test_dataloader, model)
            mpjpes.append(p1)

        print(f"DEBUG: 进入保存判断, args.train={args.train}, p1={p1:.2f}, previous_best={args.previous_best:.2f}, will_enter={args.train and p1 < args.previous_best}")

        if args.train and p1 < args.previous_best:
            print(f"DEBUG: 准备调用save_model, previous_name='{args.previous_name}'")
            best_epoch = epoch
            args.previous_name = save_model(args, epoch, p1, model, 'model')
            args.previous_best = p1
            print(f"DEBUG: save_model返回, previous_name='{args.previous_name}'")

        if args.train:
            logging.info('epoch: %d, lr: %.6f, l: %.4f, p1: %.2f, p2: %.2f, %d: %.2f' % (epoch, lr, loss, p1, p2, best_epoch, args.previous_best))
            print('%d, lr: %.6f, l: %.4f, p1: %.2f, p2: %.2f, %d: %.2f' % (epoch, lr, loss, p1, p2, best_epoch, args.previous_best))
        
            if epoch % args.lr_decay_epoch == 0:
                lr *= args.lr_decay_large
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= args.lr_decay_large
            else:
                lr *= args.lr_decay
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= args.lr_decay 
        else:
            print('p1: %.2f, p2: %.2f' % (p1, p2))
            break
    # 原本没这一段
    if args.train:
        print("\n" + "=" * 50)
        if best_epoch > 0:
            print(f"训练完成！最优模型信息：")
            print(f"  - 最优 epoch: {best_epoch}")
            print(f"  - 最佳指标 p1: {args.previous_best:.4f}")
            print(f"  - 模型文件: {args.checkpoint}/model_epoch_{best_epoch}_{int(args.previous_best * 100)}.pth")
        else:
            print("警告：训练完成，但未找到满足条件的最优模型！")
        print("=" * 50)

