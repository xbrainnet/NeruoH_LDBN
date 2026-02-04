import torch
import torch.nn.functional as F
from torch import nn


def Reconstruction_loss(fea1, fea2):
    loss_fn = torch.nn.MSELoss(reduction='mean')
    loss = loss_fn(fea1, fea2)
    return -loss


# fea1 = torch.randn(20, 106, 45)
# fea2 = torch.randn(20, 106, 45)
# rec_loss = Reconstruction_loss(fea1, fea2)
# print(rec_loss)


def CS_loss(fea1, fea2):
    cosine_similarity = nn.CosineSimilarity(dim=2)
    loss_ss = torch.mean(cosine_similarity(fea1, fea2))  # Decouple redundant information
    return loss_ss


# loss_ss = CS_loss(fea1, fea2)
#
# print(loss_ss)



def SH_weight_CS(tensor1, tensor2, hind):

    batch_size = tensor1.shape[0]
    cosine_sim_matrix = torch.zeros((batch_size, 45, hind), device=tensor1.device)


    tensor1_reshaped = tensor1.view(batch_size, -1)
    tensor2_reshaped = tensor2.view(batch_size, -1)


    cosine_sim_matrix = F.cosine_similarity(tensor1_reshaped.unsqueeze(2), tensor2_reshaped.unsqueeze(1), dim=1)
    return cosine_sim_matrix.view(batch_size, 45, hind)

def SH_weights(nets, hind):
    cosine_sim_matrix = torch.zeros((nets.shape[0], 45, hind)).cuda()
    for i in range(nets.shape[1] - 1):
        net1 = nets[:, i, :, :]
        net2 = nets[:, i + 1, :, :]
        cs = SH_weight_CS(net1, net2, hind)
        cosine_sim_matrix = cosine_sim_matrix + cs
    return cosine_sim_matrix






#
# fea1 = torch.randn(20, 4,90, 45).cuda()
# fea2 = torch.randn(20, 90, 45).cuda()
# rec_loss = SH_weights(fea1,45)
# print(rec_loss.shape)
# # rec_loss = SH_weight_CS(fea1, fea2,45)
# # print(rec_loss.shape)