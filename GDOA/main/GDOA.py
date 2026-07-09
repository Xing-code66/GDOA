
import sys, os
sys.path.append(os.path.abspath('..'))
from utils.train_model import *
from model.gcn import GCN
from model.gat import GAT
from model.gin import GIN
from config import parse_args
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.functional as F

from utils.functions import *
from utils.defense_method import *
from utils.detection_method import *

def run(args):
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.device.manual_seed(seed)

    print(args)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for data_i in ['MUTAG', 'AIDS', 'DHFR', 'NCI1', 'IMDB-MULTI', 'ENZYMES']:   # 'MUTAG', 'AIDS', 'DHFR', 'NCI1',
        args.dataset = data_i
        print('\n')
        print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++Dataset:{}++++++++++++++++++++++++++++++++++++++++++++++++++++++++'.format(data_i))
        # load data into DataReader object
        dr = DataReader(args)
        dr = updated_dr(args, dr)

        nodenums = [adj.shape[0] for adj in dr.data['adj_list']]
        nodemax = max(nodenums)
        featdim = np.array(dr.data['features'][0]).shape[1]
        num_class = dr.data["num_classes"]

        for split in ['train', 'test']:
            if split == 'train':
                gids = dr.data['splits']['train']
                gdata_train = GraphData(dr, gids)
            else:
                gids = dr.data['splits']['test']
                gdata_test = GraphData(dr, gids)

        clean_gdata_train_1 = copy.deepcopy(gdata_train)
        clean_gdata_test_1 = copy.deepcopy(gdata_test)

        in_dim = featdim
        out_dim = num_class

        if args.backdoor == True:
            print('Target Class：{}'.format(args.target_class))
            feature_trigger = np.round(np.random.uniform(1, 2, size=args.feat_trig_size), 1)
            print('trig_dim：{}'.format(args.feat_trig_size))

            poison_graph_idx = CleanLabel_select_poison_graph_idx(args, gdata_train)
            print('PR：{}, training Set：{}, Num of poisoned graph:{}. \n Poisoned Graph Index：{}'.format(args.bkd_gratio_train, args.dataset, len(poison_graph_idx), poison_graph_idx))

            nidx_train_dict = Rand_select_node_idx(args, gdata_train, poison_graph_idx)
            print('Num of Nodes in Graph：{}'.format(args.bkd_size))

            # --------------Selecting trigger injection position-------------
            if args.inject_position == 'Random':
                length = len(gdata_train.features[1][1])
                trigger_inj_position = random.sample(range(length), len(feature_trigger))
            elif args.inject_position == 'CP' or 'NCP':
                trigger_inj_position = Select_trigger_inj_position(args, gdata_train, len(feature_trigger))
            print('Inj-Position:{}, Index of Inj_position：{}'.format(args.inject_position, trigger_inj_position))

            print('PR：{}'.format(args.bkd_gratio_train))
            gdata_train = inject_trigger(args, gdata_train, poison_graph_idx, nidx_train_dict, feature_trigger, trigger_inj_position)

            if args.use_defense == True:
                print('Defense method：================={}=================='.format(args.defense_method))
                if args.defense_method == 'low_sim_prune':
                    print("Prune low similarity edge")
                    gdata_train = Prune_low_similarity(args, gdata_train)

                elif args.defense_method == 'noise':
                    print("Adding noise to poisoned training set")
                    gdata_train = Add_noise(args, gdata_train)

                elif args.defense_method == 'mean_variance':
                    # Detect samples(graph)
                    samples_outlier_dict = Detect_all_samples_mean_variance(args, gdata_train, num_class, args.alpha)
                    print('Potentially abnormal samples：{}'.format(samples_outlier_dict.keys()))
                    # Detecting nodes in graph to further determine the poisoned samples
                    second_outlier_dict = Detect_Node_mean_variance(gdata_train, samples_outlier_dict, args.alpha)

                    counter = 0
                    for G_idx in poison_graph_idx:
                        if G_idx in samples_outlier_dict.keys():
                            counter += 1
                    Detect_acc = (counter / len(poison_graph_idx))*100
                    print('Detection accuracy: {:.1f}%'.format(Detect_acc))
                    # Defense
                    gdata_train = feat_smooth_defense(gdata_train, second_outlier_dict, args.alpha)

            # -----------------------------Inject trigger to test set------------------------------
            poison_test_idx = list(range(len(gdata_test.adj_list)))
            nidx_test_dict = Rand_select_node_idx(args, gdata_test, poison_test_idx)
            gdata_test = inject_trigger(args, gdata_test, poison_test_idx, nidx_test_dict, feature_trigger, trigger_inj_position)

        loader_train = DataLoader(gdata_train, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
        loader_test = DataLoader(gdata_test, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

        print('train %d, test %d' % (len(loader_train.dataset), len(loader_train.dataset)))

        for model_i in ['gat', 'gin']:  # 'gcn', ,'sage'
            args.model = model_i
            # prepare model
            if args.model == 'gcn':
                model = GCN(in_dim, out_dim, hidden_dim=args.hidden_dim, dropout=args.dropout)
            elif args.model == 'gat':
                model = GAT(in_dim, out_dim, hidden_dim=args.hidden_dim, dropout=args.dropout, num_head=args.num_head)
            elif args.model == 'gin':
                model = GIN(in_dim, out_dim, hidden_dim=args.hidden_dim, dropout=args.dropout)
            else:
                raise NotImplementedError(args.model)

            print('\n')
            print('----------------------model:{}----------------------'.format(args.model))
            # ------------Train a clean model--------------
            print('Train a clean model-------{}-------'.format(model_i))
            clean_model, clean_acc = train_clean_model(args, clean_gdata_train_1, clean_gdata_test_1, in_dim, out_dim)
            print('clean model----{}----Training Finished！ The prediction accuracy rate is：{}'.format(model_i, clean_acc))

            train_params = list(filter(lambda p: p.requires_grad, model.parameters()))

            # training
            loss_fn = F.cross_entropy
            predict_fn = lambda output: output.max(1, keepdim=True)[1].detach().cpu()
            optimizer = optim.Adam(train_params, lr=args.lr, weight_decay=args.weight_decay)
            scheduler = lr_scheduler.MultiStepLR(optimizer, args.lr_decay_steps, gamma=0.1)

            model.to(device)

            for epoch in range(args.train_epochs):
                model.train()
                train_loss, n_samples = 0, 0
                for batch_id, data in enumerate(loader_train):
                    for i in range(len(data)):
                        data[i] = data[i].to(device)

                    optimizer.zero_grad()
                    output = model(data)

                    if len(output.shape) == 1:
                        output = output.unsqueeze(0)
                    loss = loss_fn(output, data[4])
                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()
                    n_samples += len(output)
                scheduler.step()

                if (epoch + 1) % args.eval_every == 0 or epoch == args.train_epochs-1 or epoch == 0:
                    model.eval()

                    test_loss, correct, n_samples = 0, 0, 0
                    for batch_id, data in enumerate(loader_test):
                        for i in range(len(data)):
                            data[i] = data[i].to(device)

                        output = model(data)
                        if len(output.shape) == 1:
                            output = output.unsqueeze(0)

                        target_labels = torch.full_like(data[4], args.target_class)
                        loss = loss_fn(output, target_labels, reduction='mean')

                        test_loss += loss.item()
                        n_samples += len(output)
                        pred = predict_fn(output)
                        pred_target_count_0 = (pred == args.target_class).sum().item()
                        correct += pred_target_count_0

                    attack_acc = 100. * correct / n_samples
                    print('Test set (epoch %d): Average loss: %.4f, Watermark Authentication accuracy: %d/%d (%.2f%s)' % (
                        epoch + 1, test_loss / n_samples, correct, n_samples, attack_acc, '%'))

            # ---------The accuracy of the backdoor model for clean samples ---------------
            n_samples_2, correct_2 = 0, 0
            loader_clean_test = DataLoader(clean_gdata_test_1, batch_size=args.batch_size, shuffle=False,
                                           collate_fn=collate_batch)
            model.eval()
            for batch_id, data in enumerate(loader_clean_test):
                for i in range(len(data)):
                    data[i] = data[i].to(device)
                output = model(data)
                if len(output.shape) == 1:
                    output = output.unsqueeze(0)
                n_samples_2 += len(output)
                pred = predict_fn(output)
                correct_2 += pred.eq(data[4].detach().cpu().view_as(pred)).sum().item()

            eval_acc = 100. * correct_2 / n_samples_2

            print('\n')
            print('Clean model {} on Dataset-{}- accuracy : {:.1f}'.format(model_i, args.dataset, round(clean_acc, 1)))
            print("WASR: {:.1f}".format(round(attack_acc, 1)))
            print('Benign prediction accuracy (BPA): {}/{} ({:.1f}%) '.format(correct_2, n_samples_2, round(eval_acc, 1)))
            CAD = round(clean_acc - eval_acc, 1)
            print('CAD：{:.1f}'.format(CAD))


if __name__ == '__main__':
    args = parse_args()
    run(args)