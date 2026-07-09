import math

import torch
import numpy as np
import random
from config import parse_args

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

args = parse_args()
seed = args.seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


def updated_dr(args, dr):
    indices_to_remove = []
    for index, (adj_matrix, label, features) in enumerate(zip(dr.data['adj_list'], dr.data['labels'], dr.data['features'])):
        num_nodes = len(adj_matrix)
        if num_nodes < 5:
            indices_to_remove.append(index)

    for index in reversed(indices_to_remove):
        del dr.data['adj_list'][index]
        dr.data['labels'] = np.delete(dr.data['labels'], index, axis=0)
        del dr.data['features'][index]

    total_indices = list(range(len(dr.data['adj_list'])))
    random.seed(args.seed)
    random.shuffle(total_indices)

    half_length = len(total_indices) // 2
    dr.data['splits']['train'] = total_indices[:half_length]
    dr.data['splits']['test'] = total_indices[half_length:]
    dr.filtered_indices = indices_to_remove
    return dr


def Rand_select_poison_graph_idx(args, gdata):
    graph_idx = []
    for i in range(len(gdata.adj_list)):
        if len(gdata.features[i]) > int(args.bkd_size):
            graph_idx.append(i)
    random.seed(args.seed)
    poison_graph_idx = random.sample(graph_idx, math.ceil(args.bkd_gratio_train*len(gdata.adj_list)))
    ori_idx = []
    for i in poison_graph_idx:
        ori_idx.append(gdata.idx[i])

    return poison_graph_idx, ori_idx


def CleanLabel_select_poison_graph_idx(args, gdata):
    poison_graph_idx = []
    random.seed(args.seed)
    graph_idx = []
    for i in range(len(gdata.adj_list)):
        # if len(gdata.features[i]) > int(args.bkd_size):
        if len(gdata.features[i]) > int(args.bkd_size) and gdata.labels[i] == args.target_class:
            graph_idx.append(i)

    assert len(graph_idx) > math.ceil(args.bkd_gratio_train*len(gdata.adj_list)), "The number of samples of the target class must be greater than that of the poisoned samples"
    poison_graph_idx = random.sample(graph_idx, math.ceil(args.bkd_gratio_train*len(gdata.adj_list)))

    return poison_graph_idx


def Rand_select_node_idx(args, gdata_train, poison_graph_idx):
    node_idx_dict = {}
    for gidx in poison_graph_idx:
        nidx = random.sample(range(len(gdata_train.adj_list[gidx])), args.bkd_size)
        node_idx_dict[gidx] = nidx
    return node_idx_dict


def inject_trigger(args, gdata, poison_graph_idx, nidx_dict, feature_trigger, inj_posi):
    for gidx in poison_graph_idx:
        nidx_list = nidx_dict[gidx]
        for nidx in nidx_list:
            feature = gdata.features[gidx][nidx]
            # inject feature trigger
            feature[inj_posi] = feature_trigger

        # ------------Update the structure of topo trigger according to similarity----------
        gdata = update_trigger_structure(gdata, gidx, nidx_list, args.similarity_threshold)

    return gdata


def update_trigger_structure(gdata, gidx, nidx_list, similarity_threshold):
    adj = gdata.adj_list[gidx]
    features = gdata.features[gidx]

    for i, nidx_i in enumerate(nidx_list):
        for j, nidx_j in enumerate(nidx_list):
            if i >= j:
                continue
            similarity = compute_similarity(features[nidx_i], features[nidx_j])

            if similarity >= similarity_threshold:
                adj[nidx_i][nidx_j] = 1
                adj[nidx_j][nidx_i] = 1
            else:
                adj[nidx_i][nidx_j] = 0
                adj[nidx_j][nidx_i] = 0

    gdata.adj_list[gidx] = adj

    return gdata


def Select_trigger_inj_position(args, gdata_train, trig_size):
    # trans = int(feat_dim * args.inject_position_transfer)
    # rand_num = random.randint(0, trans)
    Graph_Class_features = {}
    for i in range(len(gdata_train)):
        if gdata_train.labels[i] == args.target_class:
            Graph_Class_features[i] = np.sum(gdata_train.features[i], axis=0)
    Class_idx = {}
    if args.inject_position == 'CP':
        for k, v in Graph_Class_features.items():
            sorted_idx = np.argsort(v)
            Class_idx[k] = sorted_idx[-trig_size:]
            # Class_0_idx[k] = sorted_idx[trig_size - rand_num:-rand_num]
    elif args.inject_position == 'NCP':
        for k, v in Graph_Class_features.items():
            sorted_idx = np.argsort(v)
            Class_idx[k] = sorted_idx[: trig_size]
            # Class_0_idx[k] = sorted_idx[rand_num:trig_size+rand_num]

    def count_occurrences(idx_dict, trig_size):
        idx_count = {}
        for idx_list in idx_dict.values():
            for idx in idx_list:
                if idx in idx_count:
                    idx_count[idx] += 1
                else:
                    idx_count[idx] = 1
        largest_keys = sorted(idx_count, key=idx_count.get, reverse=True)[:trig_size]
        return largest_keys

    Class_0_inj_position = count_occurrences(Class_idx, trig_size)

    return Class_0_inj_position


def compute_similarity(feature1, feature2):
    similarity = np.dot(feature1, feature2) / (np.linalg.norm(feature1) * np.linalg.norm(feature2))
    return similarity


def Prune_low_similarity(args, gdata):
    for gidx in range(len(gdata)):
        adj = gdata.adj_list[gidx]
        nidx_list = list(range(len(gdata.adj_list[gidx])))
        features = gdata.features[gidx]
        for i, nidx_i in enumerate(nidx_list):
            for j, nidx_j in enumerate(nidx_list):
                if i >= j:
                    continue
                similarity = compute_similarity(features[nidx_i], features[nidx_j])

                if similarity < args.sim_prune_threshold:
                    if random.random() < 0.2:
                        adj[nidx_i][nidx_j] = 0
                        adj[nidx_j][nidx_i] = 0
    return gdata


