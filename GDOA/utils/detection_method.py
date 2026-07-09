
import numpy as np
import copy
import matplotlib.pyplot as plt
from scipy.stats import norm


def Detect_all_samples_mean_variance(args, gdata_train, num_class, alpha):
    Each_Class_mean_dict = {}
    Each_Class_var_dict = {}
    for c in range(num_class):
        Each_Class_mean_dict[c] = []

    for G_idx in range(len(gdata_train)):
        label = gdata_train.labels[G_idx]
        Each_Class_mean_dict[label].append(np.sum(gdata_train.features[G_idx], axis=0))

    for c, vec in Each_Class_mean_dict.items():
        Each_Class_mean_dict[c] = np.mean(vec, axis=0)
        Each_Class_var_dict[c] = np.var(vec, axis=0)

    samples_outlier_dict = {}
    for G_idx in range(len(gdata_train)):
        label = gdata_train.labels[G_idx]
        feat_vec = np.sum(gdata_train.features[G_idx], axis=0)  # Sample vector
        mean_list = Each_Class_mean_dict[label]
        var_list = Each_Class_var_dict[label]

        outlier = 0
        for feat, mean, var in zip(feat_vec, mean_list, var_list):
            if (feat > mean + alpha * np.sqrt(var)) or (feat < mean - alpha * np.sqrt(var)):   # 68，95，99
                outlier += 1
        if outlier != 0:
            samples_outlier_dict[G_idx] = outlier

    top_items = sorted(samples_outlier_dict.items(), key=lambda item: item[1], reverse=True)[:int(0.02 * len(gdata_train.adj_list))]
    Outlier_dict = dict(top_items)

    return Outlier_dict


def Detect_Node_mean_variance(gdata_train, Outlier_dict, alpha):
    node_outlier_dict = {}

    for G_idx in Outlier_dict.keys():
        feat_matrix = gdata_train.features[G_idx]
        mean_vec = np.mean(feat_matrix, axis=0)
        var_vec = np.var(feat_matrix, axis=0)

        node_list = []
        for node_idx, node_vec in enumerate(feat_matrix):
            node_outlier_value = 0

            for f_idx, (feat, mean, var) in enumerate(zip(node_vec, mean_vec, var_vec)):
                if (feat > mean + 2 * np.sqrt(var)) or (feat < mean - 2 * np.sqrt(var)):
                    node_outlier_value += 1
            if node_outlier_value != 0:
                node_list.append(node_idx)
                node_outlier_dict[G_idx] = node_list
    return node_outlier_dict


def feat_smooth_defense(gdata_train, Outlier_dict, alpha):
    for G_idx in Outlier_dict.keys():
        feat_matrix = gdata_train.features[G_idx]
        sum_vec = np.sum(feat_matrix, axis=0)
        mean_vec = np.mean(feat_matrix, axis=0)
        var_vec = np.var(feat_matrix, axis=0)

        for node_idx, node_vec in enumerate(feat_matrix):
            for f_idx, (feat, mean, var) in enumerate(zip(node_vec, mean_vec, var_vec)):
                if (feat > mean + 2 * np.sqrt(var)) or (feat < mean - 2 * np.sqrt(var)):
                    feat_matrix[node_idx][f_idx] = 0

    return gdata_train