
import sys, os
import numpy as np
import torch
import random
from torch.utils.data import DataLoader
from torch_geometric.graphgym import optim
sys.path.append(os.path.abspath('..'))
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.functional as F
from utils.datareader import GraphData, DataReader
from utils.batch import collate_batch

from model.gcn import GCN
from model.gat import GAT
from model.gin import GIN
from config import parse_args


args = parse_args()
seed = args.seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


def train_clean_model(args, gdata_train, gdata_test, in_dim, out_dim):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    loader_train = DataLoader(gdata_train, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    loader_test = DataLoader(gdata_test, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    if args.model == 'gcn':
        model = GCN(in_dim, out_dim, hidden_dim=args.hidden_dim, dropout=args.dropout)
    elif args.model == 'gat':
        model = GAT(in_dim, out_dim, hidden_dim=args.hidden_dim, dropout=args.dropout, num_head=args.num_head)
    elif args.model == 'gin':
        model = GIN(in_dim, out_dim, hidden_dim=args.hidden_dim, dropout=args.dropout)
    else:
        raise NotImplementedError(args.model)

    train_params = list(filter(lambda p: p.requires_grad, model.parameters()))

    loss_fn = F.cross_entropy
    predict_fn = lambda output: output.max(1, keepdim=True)[1].detach().cpu()
    optimizer = optim.Adam(train_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.MultiStepLR(optimizer, args.lr_decay_steps, gamma=0.1)

    model.to(device)
    print("The clean model is under training......please wait...")
    for epoch in range(args.train_clean_epochs):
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
            scheduler.step()

            train_loss += loss.item() * len(output)
            n_samples += len(output)
        scheduler.step()
        if (epoch + 1) % args.eval_every == 0 or epoch == 0 or epoch == args.train_epochs - 1:
            model.eval()

            test_loss, correct, n_samples = 0, 0, 0
            for batch_id, data in enumerate(loader_test):
                for i in range(len(data)):
                    data[i] = data[i].to(device)

                output = model(data)
                if len(output.shape) == 1:
                    output = output.unsqueeze(0)
                loss = loss_fn(output, data[4], reduction='sum')
                test_loss += loss.item()
                n_samples += len(output)
                pred = predict_fn(output)

                correct += pred.eq(data[4].detach().cpu().view_as(pred)).sum().item()
            eval_acc = 100. * correct / n_samples
    model.to(device)

    return model, eval_acc

