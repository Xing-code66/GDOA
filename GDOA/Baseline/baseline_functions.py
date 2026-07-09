import math
import networkx as nx
import numpy as np
import random




def TrainSet_DVBW_inject_trigger(args, gdata, poison_graph_idx, nidx_dict):
    for gidx in poison_graph_idx:
        nidx_list = nidx_dict[gidx]
        # full subgraph
        gdata = trigger_full_collect(gdata, gidx, nidx_list)

        # ------------modify target label--------------
        gdata.labels[gidx] = args.target_class
    return gdata


def TestSet_DVBW_inject_trigger(args, gdata, poison_graph_idx, nidx_dict):
    for gidx in poison_graph_idx:
        nidx_list = nidx_dict[gidx]
        gdata = trigger_full_collect(gdata, gidx, nidx_list)

    return gdata


def trigger_full_collect(gdata, gidx, nidx_list):
    adj = gdata.adj_list[gidx].copy()
    num_nodes = len(nidx_list)
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            adj[nidx_list[i]][nidx_list[j]] = 1
            adj[nidx_list[j]][nidx_list[i]] = 1

    gdata.adj_list[gidx] = adj
    return gdata


def random_select_poison_graph_idx(args, gdata):
    length = len(gdata.adj_list)
    graph_idx = list(range(length))
    poison_graph_idx = random.sample(graph_idx, math.ceil(args.bkd_gratio_train*length))
    return poison_graph_idx
