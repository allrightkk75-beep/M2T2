import argparse
import os
import torch
import numpy as np
from tqdm import tqdm, trange
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
from sklearn.metrics import f1_score
from utils import utils
from data.data_loader import *
from models import model_dict
import sys
import copy


def test(args, net, testloader):
    """
    Standard evaluation logic.
    """
    net.eval()
    all_labels = []
    all_predictions = []
    with torch.no_grad():
        correct = 0
        total = 0
        for data in testloader:
            images, labels, domains = data
            images, labels = images.to(args.device), labels.to(args.device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum()
            accuracy = round(100 * correct.item() / total, 2)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            f1 = f1_score(all_labels, all_predictions, average='weighted')
    return accuracy, f1


def update_hwm(nets, hwm):
    """
    Hybrid Weight Mechanism update logic.
    """
    # ... Implementation Hidden for IP Protection ...
    pass


def fusion(net, hwm, gamma):
    # ... Implementation Hidden for IP Protection ...
    pass


def train(args, nets, train_loader, opts):
    """
    Core training logic including Knowledge Distillation and HWM updates.
    """
    for net in nets:
        net.train()

    train_loss = np.zeros(len(nets))
    # Internal training loop...
    return list(np.round(train_loss, 4))


def main():
    train_loader, test_loader = dataset_loader_train_test(args)

    # Save original training data for subsequent updates
    original_train_data = train_loader.dataset.data
    test_dataset = test_loader.dataset

    sample_selector = None
    if args.use_representative_samples:
        sample_selector = RepresentativeSampleSelector(
            selection_interval=args.rs_interval,
            selection_start=args.rs_start_epoch,
            selection_ratio=args.rs_ratio
        )

    nets, opts, schs = [], [], []
    for name in args.model_names:
        model = model_dict[name]().to(args.device)
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.mom, weight_decay=args.wd)
        scheduler = MultiStepLR(optimizer, args.ms)
        if not args.diff_init:  # Same initialization for models
            if len(nets) > 0:
                model.load_state_dict(nets[0].state_dict())
        nets.append(model)
        opts.append(optimizer)
        schs.append(scheduler)
    nets.append(copy.deepcopy(nets[0]).to(args.device))  # the HWM model

    metrics = {'best_acc': 0}
    for epoch in range(0, args.epochs):

        if sample_selector and sample_selector.should_select(epoch):
            logger.info(f'Epoch {epoch}: Selecting representative samples for the training set')

            # Select samples using the HWM model
            new_samples = sample_selector.select_samples(
                nets[-1],
                test_loader,
                args.device
            )

            if new_samples:
                train_loader = sample_selector.rebuild_train_loader(
                    args,
                    original_train_data,
                    new_samples,
                    test_dataset
                )

                logger.info(f'Training data updated. Current sample count: {len(train_loader.dataset)}')

        metrics['train_losses'] = train(args, nets, train_loader, opts)

        metrics['test_acces'] = []
        metrics['test_f1s'] = []
        for nid, net in enumerate(nets):
            acc, f1 = test(args, net, test_loader)
            metrics['test_acces'].append(acc)
            metrics['test_f1s'].append(f1)
            if nid < len(nets) - 1:
                schs[nid].step()

        if args.level and args.level == 'epoch':
            if epoch % args.gap == 0:
                logger.info(f'Conducting fusion with ratio {args.gamma} every {args.gap} {args.level}.')
                for net in nets[0:-1]:
                    net = fusion(net, nets[-1], args.gamma)

        if args.save:
            for nid, net in enumerate(nets):
                torch.save(net.state_dict(), os.path.join(args.save, f'net{nid}_{epoch}ep.pkl'))
    return metrics['best_acc'], metrics['best_f1']


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 1. Dataset
    parser.add_argument("--target_dataset", type=str, nargs='+', default=['cha'])
    parser.add_argument("--data_path", default="../dataset/pheme_dataset.pt", type=str, help="Dataset path")
    parser.add_argument('--transes', nargs='+', default=[], help="Multi-transforms")
    parser.add_argument('--posts', type=int, default=30, help="Number of posts")

    # 2. Model
    parser.add_argument("--model_names", type=str, nargs='+', default=['TransE', 'TransE'])
    parser.add_argument("--pretrain", type=int, default=0)
    parser.add_argument("--diff_init", action='store_true')

    # 3. Train Setting
    parser.add_argument("--gid", type=int, default=-1)
    parser.add_argument("--runs", default=1, type=int)
    parser.add_argument("--epochs", default=60, type=int)
    parser.add_argument("--bs", default=128, type=int, help='Batch size')
    parser.add_argument("--lr", default=0.005, type=float, help="Learning rate")
    parser.add_argument("--mom", type=float, default=0.9, help="Momentum")
    parser.add_argument("--wd", type=float, default=5e-4, help="Weight decay")
    parser.add_argument("--ms", nargs='+', default=[20, 40], help="Milestones")

    # 4. Log and Save
    parser.add_argument("--log", type=str, default='True')
    parser.add_argument("--log_dir", type=str, default='../log')
    parser.add_argument("--save", default="../ckpt/cha/TransE_okdph/", type=str)

    # 5. Hyper-Parameters
    parser.add_argument("--omega", default=0.8, type=float)
    parser.add_argument("--beta", default=0.8, type=float, help='KD loss weight')
    parser.add_argument("--gamma", default=0.5, type=float, help='Fusion ratio')
    parser.add_argument("--hwm", default='mean', type=str, choices=['mean', 'dir'],
                        help='Construction type of HWM: Mean or Dirichlet')
    parser.add_argument("--interval", default='1_epoch', type=str,
                        help='Fusion interval, format: "" or "1_epoch" or "5_batch"')
    parser.add_argument('--T', type=float, default=4.0, help='Temperature')

    # 6. Experiment: Noisy and Limited data
    parser.add_argument("--noise_mean", default=0.0, type=float, help='Mean of noise')
    parser.add_argument("--noise_std", default=1.0, type=float)
    parser.add_argument("--sample_path", default="../experiment/sample", type=str, help="Sample path")
    parser.add_argument("--use_representative_samples", action="store_true",
                        help="Whether to use representative sample selection")
    parser.add_argument("--rs_start_epoch", type=int, default=10, help="Epoch to start representative sample selection")
    parser.add_argument("--rs_interval", type=int, default=15, help="Epoch interval for sample selection")
    parser.add_argument("--rs_ratio", type=float, default=0.05, help="Ratio of the test set to select each time")
    parser.add_argument("--mixup_alpha", type=float, default=0.2, help="Mixup alpha parameter")

    args = parser.parse_args()
    utils.set_random_seed(seed=42)
    args.device = utils.get_free_device(args)

    if len(args.transes) == 0:
        args.transes = ['intra_domain_mixup', 'inter_domain_mixup', 'vanilla']
    args.trans_seeds = [ii for ii in range(len(args.transes))]
    assert len(args.transes) == len(args.model_names) + 1

    if args.interval:
        try:
            args.gap, args.level = args.interval.split('_')
            args.gap = int(args.gap)
            assert args.level == 'epoch' or args.level == 'batch'
            print(f'Conducting fusion with ratio {args.gamma} every {args.gap} {args.level}.')
        except:
            raise ValueError('args.interval must be in the format: "1_epoch" or "5_batch".')
    else:
        args.level = ''
        print('Skipping fusion of students and the HWM.')

    if args.save:
        os.makedirs(args.save, exist_ok=True)

    logger = utils.set_logger(args)

    for rid in range(args.runs):
        logger.info(f'Run: {rid} -------------------------------------')
        main()