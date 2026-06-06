"""
Copyright 2020 Twitter, Inc.
SPDX-License-Identifier: Apache-2.0
Modified by Daeho Um (daehoum1@snu.ac.kr)
"""
import os

from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as transforms
from torch_geometric.utils import to_undirected, add_remaining_self_loops
from torch_geometric.datasets import Amazon

from data_utils import ALL_DATASET_NAMES, keep_only_largest_connected_component, load_dataset

DATA_PATH = "data"


class LoadedDataset:
    def __init__(self, data, split):
        self.data = data
        self.split = split
        self.num_features = data.x.size(1)
        labels = data.y[data.y >= 0]
        self.num_classes = int(labels.max().item() + 1) if labels.numel() else 0

    def get_idx_split(self):
        return {
            "train": self.split.train_mask,
            "valid": self.split.val_mask,
            "test": self.split.test_mask,
        }


def get_dataset(name: str, use_lcc: bool = True, data_root: str = None, split_id: int = 0):
    path = os.path.join(DATA_PATH, name)
    evaluator = None

    if name.lower() in ALL_DATASET_NAMES:
        data, split = load_dataset(name=name, data_root=data_root, split_id=split_id)
        dataset = LoadedDataset(data, split)
        use_lcc = False
    elif name in ["Cora", "CiteSeer", "PubMed"]:
        dataset = Planetoid(path, name)
    elif name in ["OGBN-Arxiv"]:
        from ogb.nodeproppred import PygNodePropPredDataset, Evaluator

        dataset = PygNodePropPredDataset(name=name.lower(), transform=transforms.ToSparseTensor(), root=path)
        evaluator = Evaluator(name=name.lower())
        use_lcc = False
    elif name in ["Photo", "Computers"]:
        dataset = Amazon(path, name)
    else:
        raise Exception("Unknown dataset.")

    if use_lcc:
        dataset = keep_only_largest_connected_component(dataset)

    # Make graph undirected so that we have edges for both directions and add self loops
    dataset.data.edge_index = to_undirected(dataset.data.edge_index)
    dataset.data.edge_index, _ = add_remaining_self_loops(dataset.data.edge_index, num_nodes=dataset.data.x.shape[0])

    return dataset, evaluator
