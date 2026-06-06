"""
Copyright 2020 Twitter, Inc.
SPDX-License-Identifier: Apache-2.0
Modified by Daeho Um (daehoum@uos.ac.kr)
"""

import numpy as np
import argparse
import torch
from data_loading import get_dataset
from data_utils import set_train_val_test_split
from utils import get_missing_feature_mask
from models import get_model
from evaluation import test_binary_metrics
from train import train
import random
from fisf import fisf

DEFAULT_SEEDS = [0, 1, 2, 3, 4]

parser = argparse.ArgumentParser("Setting for graphs with partially known features")
parser.add_argument(
    "--dataset_name",
    type=str,
    help="Name of dataset",
    default="Cora",
    choices=[
        "Cora",
        "CiteSeer",
        "PubMed",
        "OGBN-Arxiv",
        "Photo",
        "Computers",
        "tolokers",
        "reddit",
        "weibo",
        "questions",
        "yelp",
    ],
)
parser.add_argument("--data_root", type=str, default=None, help="Directory containing all_data files")
parser.add_argument("--split_id", type=int, default=0, help="Split id for all_data datasets")
parser.add_argument(
    "--mask_type", type=str, help="Type of missing feature mask", default="structural", choices=["uniform", "structural"],
)
parser.add_argument("--missing_rate", type=float, help="Rate of node features missing", default=0.995)
parser.add_argument(
    "--num_iterations", type=int, help="Number of diffusion iterations for feature reconstruction", default=100,
)
parser.add_argument("--alpha", type=float, default=0.9)
parser.add_argument("--beta", type=float, default=0.9)
parser.add_argument("--gamma", type=float, default=0.7)
parser.add_argument(
    "--model",
    type=str,
    help="Type of model to make a prediction on the downstream task",
    default="gcn",
    choices=["gcn", "gat"],
)
parser.add_argument("--patience", type=int, help="Patience for early stopping", default=200)
parser.add_argument("--lr", type=float, help="Learning Rate", default=0.005)
parser.add_argument("--epochs", type=int, help="Max number of epochs", default=10000)
parser.add_argument("--n_runs", type=int, help="Max number of runs", default=5)
parser.add_argument("--hidden_dim", type=int, help="Hidden dimension of model", default=64)
parser.add_argument("--num_layers", type=int, help="Number of GNN layers", default=3)
parser.add_argument("--dropout", type=float, help="Feature dropout", default=0.5)
parser.add_argument("--jk", action="store_true", help="Whether to use the jumping knowledge scheme")
parser.add_argument("--gpu_idx", type=int, help="Indexes of gpu to run program on", default=0)

def run(args):
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(0)
    random.seed(0)

    device = torch.device(
        f"cuda:{args.gpu_idx}"
        if torch.cuda.is_available() else "cpu"
    )

    dataset, evaluator = get_dataset(name=args.dataset_name, data_root=args.data_root, split_id=args.split_id)
    split_idx = dataset.get_idx_split() if hasattr(dataset, "get_idx_split") else None
    n_nodes, n_features = dataset.data.x.shape
    metric_names = ["auc", "pr_auc", "macro_f1", "fraud_f1", "fraud_precision", "fraud_recall"]
    test_metrics = {name: [] for name in metric_names}

    train_loader = None
    i = 0
    for seed in DEFAULT_SEEDS[: args.n_runs]:
        num_classes = dataset.num_classes
        data = set_train_val_test_split(
            seed=seed, data=dataset.data, split_idx=split_idx, dataset_name=args.dataset_name,
        ).to(device)
        missing_feature_mask = get_missing_feature_mask(
            rate=args.missing_rate, n_nodes=n_nodes, n_features=n_features, seed = seed, type=args.mask_type,
        ).to(device)
        x = data.x.clone()
        x[~missing_feature_mask] = float("nan")
        filled_features = fisf(data.edge_index, x, missing_feature_mask, args.num_iterations, args.mask_type,
                                args.alpha, args.beta, args.gamma)
        i += 1
        feature_num = data.num_features
        model = get_model(
            model_name=args.model,
            num_features=feature_num,
            num_classes=num_classes,
            edge_index=data.edge_index,
            x=x,
            mask=missing_feature_mask,
            args=args,
        ).to(device)
        params = list(model.parameters())

        optimizer = torch.optim.Adam(params, lr=args.lr)
        criterion = torch.nn.NLLLoss()
        best_test_metrics = None
        val_scores = []
        for epoch in range(0, args.epochs):
            x = filled_features
            train(
                model, x, data, optimizer, criterion, train_loader=train_loader, device=device,
            )
            metrics, out = test_binary_metrics(
                model, x=x, data=data, device=device,
            )
            val_score = metrics["val"]["auc"]
            if np.isnan(val_score):
                val_score = metrics["val"]["macro_f1"]
            if epoch == 0 or val_score > max(val_scores):
                best_test_metrics = metrics["test"]
            val_scores.append(val_score)
            if epoch > args.patience and max(val_scores[-args.patience :]) <= max(val_scores[: -args.patience]):
                break
        for name in metric_names:
            test_metrics[name].append(best_test_metrics[name])

    for name in metric_names:
        values = np.array(test_metrics[name], dtype=float)
        print(f"Test {name}: {np.nanmean(values) * 100:.2f}% +- {np.nanstd(values) * 100:.2f}")

if __name__ == "__main__":
    args = parser.parse_args()
    print(args)
    run(args)
