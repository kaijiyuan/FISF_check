"""
Copyright 2020 Twitter, Inc.
SPDX-License-Identifier: Apache-2.0
Modified by Daeho Um (daehoum1@snu.ac.kr)
"""
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

@torch.no_grad()
def test(model, x, data, logits=None, evaluator=None, inference_loader=None, device="cuda"):
    if logits is None:
        model.eval()
        logits = (
            inference_sampled(model, x, inference_loader, device)
            if inference_loader
            else inference_full_batch(model, x, data.edge_index)
        )

    accs = []
    for _, mask in data("train_mask", "val_mask", "test_mask"):
        pred = logits[mask].max(1)[1]
        if evaluator:
            acc = evaluator.eval({"y_true": data.y[mask], "y_pred": pred.unsqueeze(1)})["acc"]
        else:
            acc = pred.eq(data.y[mask].squeeze()).sum().item() / mask.sum().item()
        accs.append(acc)
    return accs, logits

def test_tsne(model, x, data, logits=None, evaluator=None, inference_loader=None, device="cuda"):
    if logits is None:
        model.eval()
        logits, features = (
            inference_sampled(model, x, inference_loader, device)
            if inference_loader
            else inference_full_batch(model, x, data.edge_index)
        )

    accs = []
    for _, mask in data("train_mask", "val_mask", "test_mask"):
        pred = logits[mask].max(1)[1]
        if evaluator:
            acc = evaluator.eval({"y_true": data.y[mask], "y_pred": pred.unsqueeze(1)})["acc"]
        else:
            acc = pred.eq(data.y[mask].squeeze()).sum().item() / mask.sum().item()
        accs.append(acc)
    return accs, logits, features

def inference_full_batch(model, x, edge_index):
    out = model(x, edge_index)
    return out


def inference_sampled(model, x, inference_loader, device):
    return model.inference(x, inference_loader, device)


def binary_metrics(logits, y, mask):
    logits = logits[mask]
    y = y[mask].view(-1)
    pred = logits.max(1)[1]
    prob = logits.exp()[:, 1] if logits.size(1) > 1 else logits.exp().view(-1)

    y_np = y.detach().cpu().numpy()
    pred_np = pred.detach().cpu().numpy()
    prob_np = prob.detach().cpu().numpy()

    if len(set(y_np.tolist())) < 2:
        auc = float("nan")
        pr_auc = float("nan")
    else:
        auc = roc_auc_score(y_np, prob_np)
        pr_auc = average_precision_score(y_np, prob_np)

    fraud_recall = recall_score(y_np, pred_np, pos_label=1, zero_division=0)
    return {
        "auc": auc,
        "pr_auc": pr_auc,
        "macro_f1": f1_score(y_np, pred_np, average="macro", zero_division=0),
        "fraud_f1": f1_score(y_np, pred_np, pos_label=1, zero_division=0),
        "fraud_precision": precision_score(y_np, pred_np, pos_label=1, zero_division=0),
        "fraud_recall": fraud_recall,
    }


@torch.no_grad()
def test_binary_metrics(model, x, data, logits=None, inference_loader=None, device="cuda"):
    if logits is None:
        model.eval()
        logits = (
            inference_sampled(model, x, inference_loader, device)
            if inference_loader
            else inference_full_batch(model, x, data.edge_index)
        )

    metrics = {
        "train": binary_metrics(logits, data.y, data.train_mask),
        "val": binary_metrics(logits, data.y, data.val_mask),
        "test": binary_metrics(logits, data.y, data.test_mask),
    }
    return metrics, logits
