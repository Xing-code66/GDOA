import argparse


def add_data_group(group):
    group.add_argument('--seed', type=int, default=123)
    group.add_argument('--dataset', type=str, default='AIDS', choices=['AIDS', 'COX2', 'Synthie', 'DHFR', 'PROTEINS', 'SYNTHETIC'], help="used dataset")
    group.add_argument('--target_class', type=int, default=0, help="the targeted node/graph label")
    group.add_argument('--bkd_gratio_train', type=float, default=0.01, help="backdoor graph ratio in trainset")
    group.add_argument('--bkd_size', type=int, default=4, help="number of nodes for each trigger")
    group.add_argument('--feat_trig_size', type=int, default=1, help="feature trigger size")

    group.add_argument('--inject_position', type=str, default='NCP', choices=['Random', 'NCP', 'CP'], help="NCP denotes 'No conflict positions', and CP denotes conflict positions")

    group.add_argument('--model', type=str, default='gcn', choices=['gcn', 'gat', 'gin'], help="used model")
    group.add_argument('--surrogate_model', type=str, default='gcn', choices=['gcn', 'gat', 'gin'], help="surrogate model")  # 随机挑选样本时不涉及代理模型
    group.add_argument('--backdoor', type=bool, default=True, help="Whether use backdoor attack")
    group.add_argument('--batch_size', type=int, default=64)

    group.add_argument('--train_epochs', type=int, default=200)
    group.add_argument('--train_clean_epochs', type=int, default=200)  # The epoch when training a clean model
    group.add_argument('--topo_trig', type=bool, default=True, help="whether add topo trigger")

    # Defense parameters
    group.add_argument('--use_defense', type=bool, default=False, help="Whether to use defenses or not")
    group.add_argument('--defense_method', type=str, default='mean_variance', choices=['low_sim_prune', 'noise', 'GAE', 'mean_variance','adapt_detect'], help='whether to prune the edges according to simility')
    group.add_argument('--similarity_threshold', type=float, default=0.5, help="The similarity of nodes in topo trigger ")
    group.add_argument('--sim_prune_threshold', type=str, default=0.5, help='The threshold of pruning the edges according to simility')
    group.add_argument('--alpha', type=int, default=3, choices=[1, 2, 3], help='68,95,99')

    group.add_argument('--eval_every', type=int, default=10, help='evaluate every x epoch')
    group.add_argument('--num_train', type=int, default=3, help="Number of the training")
    group.add_argument('--data_path', type=str, default='../dataset', help="the directory used to save dataset")

    group.add_argument('--use_org_node_attr', default=False, help="use node attributes as (part of) node features")
    group.add_argument('--use_nlabel_asfeat', default=False,  help="use node labels as (part of) node features")
    group.add_argument('--use_degree_asfeat', default=True, help="use node degrees as (part of) node features")

    group.add_argument('--data_verbose', action='store_true', default=True, help="print detailed dataset info")
    group.add_argument('--save_data', action='store_true')

    group.add_argument('--lr', type=float, default=0.01, help="learning rate")
    group.add_argument('--ER_P', type=float, default=0.6, help='The probability of generating ER graph')
    group.add_argument('--is_pretrain', type=bool, default=False, help='whether to use pretrain')


def add_model_group(group):

    group.add_argument('--train_ratio', type=float, default=0.5, help="ratio of trainset from whole dataset")
    group.add_argument('--hidden_dim', nargs='+', default=[128, 64], type=int, help='constrain how much products a vendor can have')
    group.add_argument('--num_head', type=int, default=2, help="GAT head number")

    group.add_argument('--lr_decay_steps', nargs='+', default=[25, 35], type=int)
    group.add_argument('--weight_decay', type=float, default=5e-4)
    group.add_argument('--dropout', type=float, default=0.5)
    group.add_argument('--log_every', type=int, default=1, help='print every x epoch')

    group.add_argument('--clean_model_save_path', type=str, default='../save/model/clean')
    group.add_argument('--save_clean_model', action='store_true')


def parse_args():
    parser = argparse.ArgumentParser()
    data_group = parser.add_argument_group(title="Data-related configuration")
    model_group = parser.add_argument_group(title="Model-related configuration")

    add_data_group(data_group)
    add_model_group(model_group)

    return parser.parse_args()
