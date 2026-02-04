import math
import time

import torch
from thop import profile
from torch import nn
import torch.nn.functional as F
import numpy as np
from scipy.linalg import expm
from torch.nn import init

from layer import SH_weights
from layer import CS_loss


class GCNLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(GCNLayer, self).__init__()
        self.weight = nn.Parameter(torch.Tensor(input_dim, output_dim))
        init.xavier_uniform_(self.weight, gain=math.sqrt(2.0))
        self.bias = nn.Parameter(torch.Tensor(output_dim))

    def forward(self, x, adj):
        support = torch.matmul(x, self.weight)
        output = torch.matmul(adj, support)
        return output


class GCN(nn.Module):
    def __init__(self, num_features, hidden_dim):
        super(GCN, self).__init__()
        self.gcn1 = GCNLayer(num_features, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)

    def forward(self, X, adj):
        X = self.gcn1(X, adj)
        X = F.relu(X)
        X = self.gcn2(X, adj)
        return X


class STPD(nn.Module):
    def __init__(self, num_features, hidden_dim):
        super(STPD, self).__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.S1_GCN = GCN(self.num_features, self.hidden_dim)
        self.T1_GCN = GCN(self.num_features, self.hidden_dim)
        self.decoder1 = nn.Linear(self.hidden_dim, 45)
        self.decoder2 = nn.Linear(self.hidden_dim, 45)
        #

    def forward(self, A_1, A_2, X_1, X_2):
        S1_out = self.S1_GCN(X_1, A_1)
        T1_out = self.T1_GCN(X_1, A_1)
        ST1 = S1_out + T1_out
        rec_ST1 = self.decoder1(ST1)
        S2_out = self.S1_GCN(X_2, A_2)
        T2_out = self.T1_GCN(X_2, A_2)
        ST2 = S2_out + T2_out
        rec_ST2 = self.decoder2(ST2)
        return S1_out, T1_out, rec_ST1, S2_out, T2_out, rec_ST2


# x = torch.randn(20,45,60)
# adj = torch.randn(20,45,45)
#
# model = STPD(60,20)
# out = model(adj,adj,x,x)
# print(out[0].shape)


class HemisphericEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, diffusion_time=1.0):
        super(HemisphericEncoder, self).__init__()
        self.diffusion_time = diffusion_time
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.W1 = nn.Parameter(torch.Tensor(input_dim, hidden_dim))
        self.W2 = nn.Parameter(torch.Tensor(hidden_dim, output_dim))
        self.reset_parameters()
        self.cnn1 = nn.Conv2d(1, 1, 3, padding=1)
        self.cnn2 = nn.Conv2d(1, 1, 3, padding=1)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)

    def compute_normalized_laplacian(self, A):
        batch_size, n, _ = A.shape
        degree = torch.sum(A, dim=2)
        D = torch.diag_embed(degree)
        D_sqrt_inv = torch.diag_embed(1.0 / torch.sqrt(degree + 1e-8))  # (batch_size, n, n)
        identity = torch.eye(n).unsqueeze(0).repeat(batch_size, 1, 1).to(A.device)  # (batch_size, n, n)
        normalized_laplacian = identity - torch.bmm(D_sqrt_inv, torch.bmm(A, D_sqrt_inv))
        return normalized_laplacian

    def compute_heat_kernel_batch(self, normalized_laplacian, prune_threshold=0.0001):
        batch_size, n, _ = normalized_laplacian.shape
        device = normalized_laplacian.device
        heat_kernels = []
        for i in range(batch_size):
            L_np = normalized_laplacian[i].detach().cpu().numpy()  # (n, n)
            heat_kernel_np = expm(-self.diffusion_time * L_np)  # (n, n)
            heat_kernel = torch.from_numpy(heat_kernel_np).float().to(device)
            if prune_threshold > 0:
                heat_kernel = torch.where(
                    torch.abs(heat_kernel) < prune_threshold,
                    torch.zeros_like(heat_kernel),
                    heat_kernel
                )
            heat_kernels.append(heat_kernel)
        heat_kernel_batch = torch.stack(heat_kernels, dim=0)  # (batch_size, n, n)
        return heat_kernel_batch

    def forward(self, X, A):
        A = (A + A.transpose(1, 2)) / 2
        normalized_laplacian = self.compute_normalized_laplacian(A)  # (batch_size, n, n)
        K_heat = self.compute_heat_kernel_batch(normalized_laplacian)  # (batch_size, n, n)
        XW1 = torch.matmul(X, self.W1)  # (batch_size, n, hidden_dim)
        # K_heat @ XW1: (batch_size, n, n) @ (batch_size, n, hidden_dim) = (batch_size, n, hidden_dim)
        layer1 = F.relu(torch.bmm(K_heat, XW1))  # (batch_size, n, hidden_dim)
        # layer1: (batch_size, n, hidden_dim), W2: (hidden_dim, output_dim)
        layer1W2 = torch.matmul(layer1, self.W2)  # (batch_size, n, output_dim)
        layer2 = torch.unsqueeze(layer1W2, dim=1)
        layer2 = self.cnn1(layer2)
        layer2 = torch.squeeze(layer2, dim=1)
        layer3 = F.relu(torch.bmm(K_heat, layer2))  # (batch_size, n, output_dim)
        return layer3



# X = torch.randn(4,90,20)
# adj = torch.randn(4,90,90)
# model = HemisphericEncoder(20,20,40,diffusion_time=3)
# out = model(X,adj)
# print(out.shape)


class STPD_all(nn.Module):
    def __init__(self, num_features, hidden_dim, num_wins):
        super(STPD_all, self).__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_wins = num_wins
        self.stpdlrc = nn.ModuleList([STPD(self.num_features, self.hidden_dim) for i in range(self.num_wins - 1)])
        self.STPFGC_all = nn.ModuleList(
            [HemisphericEncoder(self.hidden_dim, self.hidden_dim, self.hidden_dim) for i in range(self.num_wins)])

    def forward(self, fea_all, net_all):
        spa_nets = []
        tem_nets = []
        loss_CC = 0
        loss_REC = 0
        for t, STPD_layer in enumerate(self.stpdlrc):
            fea1 = fea_all[:, t, :, :]
            fea2 = fea_all[:, t + 1, :, :]
            net1 = net_all[:, t, :, :]
            net2 = net_all[:, t + 1, :, :]
            S1_out, T1_out, rec_ST1, S2_out, T2_out, rec_ST2 = STPD_layer(net1, net2, fea1, fea2)
            loss_CC1 = CS_loss(S1_out, T1_out)
            loss_CC2 = CS_loss(S2_out, T2_out)
            loss_CC3 = -CS_loss(S1_out, S2_out)
            loss_CC = loss_CC + loss_CC1 + loss_CC2 + loss_CC3
            loss_rec1 = -CS_loss(net1, rec_ST1)
            loss_rec2 = -CS_loss(net2, rec_ST2)
            loss_REC = loss_REC + loss_rec1 + loss_rec2
            if t < self.num_wins - 2:
                spa_nets.append(S1_out)
                tem_nets.append(T1_out)
            else:
                spa_nets.append(S1_out)
                tem_nets.append(T1_out)
                spa_nets.append(S2_out)
                tem_nets.append(T2_out)
        spa_nets = torch.stack(spa_nets, dim=1)
        tem_nets = torch.stack(tem_nets, dim=1)
        SH_weight = SH_weights(spa_nets, self.hidden_dim)
        SH_weight = SH_weight.unsqueeze(1)
        spa_nets = spa_nets * SH_weight
        TH_weight = SH_weights(tem_nets, self.hidden_dim)
        TH_weight = TH_weight.unsqueeze(1)
        tem_nets = tem_nets * TH_weight
        st_fea = []
        for t, STPFGC_all_layer in enumerate(self.STPFGC_all):
            fea1 = tem_nets[:, t, :, :]
            net1 = spa_nets[:, t, :, :]
            net_adj = net_all[:, t, :, :]
            st_fea1 = STPFGC_all_layer(fea1, net_adj)
            st_fea2 = STPFGC_all_layer(net1, net_adj)
            st_feah = torch.cat((st_fea1, st_fea2), dim=2)
            st_fea.append(st_feah)

        st_fea = torch.stack(st_fea, dim=1)
        st_feas = torch.mean(st_fea, dim=(1, 3))  # torch.Size([2, 45, 40])
        return st_feas, loss_CC, loss_REC


# x = torch.randn(2,3,45,60).cuda()
# adj = torch.randn(2,3,45,45).cuda()
# model = STPD_all(60,20,3).cuda()
# out = model(x,adj)
# print(out[0].shape)

class Attention(nn.Module):
    def __init__(self,
                 dim,
                 dim_head,
                 heads):
        super(Attention, self).__init__()
        self.to_Q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_K = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_V = nn.Linear(dim, dim_head * heads, bias=False)
        self.norm = nn.LayerNorm(dim)

    def attention(self, Q, K, V):
        d_k = K.size(-1)
        scores = torch.matmul(Q, K.transpose(1, 2)) / math.sqrt(d_k)
        alpha_n = F.softmax(scores, dim=1)
        output = torch.matmul(alpha_n, V)
        output = output.sum(1)
        return output, alpha_n

    def forward(self, x):
        Q = self.to_Q(x)
        K = self.to_K(x)
        V = self.to_V(x)
        out, alpha_n = self.attention(Q, K, V)
        out = self.norm(out)
        return out


class model_all(nn.Module):
    def __init__(self, num_features, hidden_dim, num_wins):
        super(model_all, self).__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_wins = num_wins
        self.stpdl = STPD_all(self.num_features, self.hidden_dim, self.num_wins)
        self.stpdr = STPD_all(self.num_features, self.hidden_dim, self.num_wins)
        self.stpdc = STPD_all(45, self.hidden_dim, self.num_wins)
        self.sa = Attention(45, 45, 1)
        self.f1 = nn.Flatten()
        self.l1 = nn.Linear(45, 32)
        self.bn1 = nn.BatchNorm1d(32)
        self.d1 = nn.Dropout(p=0.5)
        self.l2 = nn.Linear(32, 2)
        self.logs = nn.LogSoftmax(dim=1)

    def forward(self, lnet, rnet, cnet, lfea, rfea):
        st_feasl, loss_CCl, loss_RECl = self.stpdl(lfea, lnet)
        st_feasr, loss_CCr, loss_RECr = self.stpdr(rfea, rnet)
        st_feasc, loss_CCc, loss_RECc = self.stpdc(cnet, cnet)
        losslc = F.cosine_similarity(st_feasl, st_feasc, dim=1)
        lossrc = F.cosine_similarity(st_feasr, st_feasc, dim=1)
        losscc = loss_CCl + loss_CCr + loss_CCc + losslc + lossrc
        losscc = losscc.mean()
        lossre = loss_RECl + loss_RECr + loss_RECc
        fin_fea = torch.stack((st_feasl, st_feasr, st_feasc), dim=1)
        st_fea = self.sa(fin_fea)
        st_fea = self.f1(st_fea)
        out = self.bn1(self.l1(st_fea))
        out = F.log_softmax(self.l2(out), dim=1)
        return out, losscc, lossre


lnet = torch.randn(2, 6, 45, 45).cuda()
lfea = torch.randn(2, 6, 45, 90).cuda()
rnet = torch.randn(2, 6, 45, 45).cuda()
rfea = torch.randn(2, 6, 45, 90).cuda()
cnet = torch.randn(2, 6, 45, 45).cuda()
model = model_all(90, 20, 6).cuda()
out = model(lnet, rnet, cnet, lfea, rfea)
print(out[0].shape)

flops, params = profile(model, (lnet, rnet, cnet, lfea, rfea,))
print('flops: %.6f M, params: %.6f M' % (flops / 2000000.0, params / 1000000.0))
for _ in range(5):
    model(lnet, rnet, cnet, lfea, rfea)
torch.cuda.synchronize()
start_time = time.time()
n_iterations = 100
total_time = 0
for _ in range(n_iterations):
    with torch.no_grad():
        output = model(lnet, rnet, cnet, lfea, rfea)
    torch.cuda.synchronize()
    total_time += time.time() - start_time
    start_time = time.time()
average_time = total_time / n_iterations
print(f'Average inference time: {average_time:.6f} seconds')
