
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from .Transformer_Encoder import *
from torch.autograd import Variable, Function


class sentence_embedding(nn.Module):
    def __init__(self, h_in, h_out,dropout):
        super(sentence_embedding, self).__init__()
        self.embedding = nn.Linear(h_in, h_out)
        self.leakrelu = nn.LeakyReLU()

    def forward(self,x, mask_nonzero):

        x = self.embedding(x)
        mask_nonzero_matrix = torch.clone(x)

        # print("mask_nonzero type:", type(mask_nonzero))
        # print("mask_nonzero content:", mask_nonzero)

        (batch, row) = mask_nonzero
        mask_nonzero_matrix[batch,row,:] = torch.zeros_like(mask_nonzero_matrix[0, 0, :])
        x = x - mask_nonzero_matrix.detach()
        x = self.leakrelu(x)
        return x

class Post_Attn(nn.Module):
    def __init__(self,h_in,root_enhance=False):
        super(Post_Attn, self).__init__()
        self.root_enhance = root_enhance
        if root_enhance :

            self.Attn = nn.Linear(2 * h_in, 1)
        else:
            self.Attn = nn.Linear(h_in, 1)

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x, mask_nonzero):

        (batch, row) = mask_nonzero
        if self.root_enhance:
            root = torch.zeros_like(x, device=x.device)
            root[batch, row, :] = x[batch, 0, :]

            x_plus = torch.cat([x, root], dim=-1)
            attn = self.Attn(x_plus)
        else:
            attn = self.Attn(x)

        mask_nonzero_matrix = torch.clone(attn)
        mask_nonzero_matrix[batch, row, :] = torch.zeros_like(mask_nonzero_matrix[0, 0, :])
        attn = attn - mask_nonzero_matrix.detach()
        attn.masked_fill_(attn ==0, -1e20)
        attn = self.softmax(attn)
        x = torch.matmul(x.permute(0, 2, 1),attn).squeeze()
        return x

class Content_reconstruction(nn.Module):
    def __init__(self,num_layers, n_head,  h_hid,  e_hid, c_in, dropout, pos_embed=None):
        super(Content_reconstruction, self).__init__()
        self.decoder = TransformerDecoder(num_layers, n_head, h_hid, e_hid,  dropout, pos_embed)
        self.fc = nn.Sequential(nn.Linear(h_hid, c_in),
                                nn.LeakyReLU())
        # self.layernorm = nn.LayerNorm(c_in, elementwise_affine= False)

    def forward(self, x, mask_nonzero):

        recov_xc = self.decoder(x, mask_nonzero)
        recov_xc = self.fc(recov_xc)
        mask_nonzero_matrix = torch.clone(recov_xc)
        (batch, row) = mask_nonzero
        mask_nonzero_matrix[batch, row, :] = torch.zeros_like(mask_nonzero_matrix[0,0,:])
        recov_xc = recov_xc - mask_nonzero_matrix.detach()
        # recov_xc = self.layernorm(recov_xc)

        return recov_xc


class TransE(nn.Module):
    def __init__(self,c_in=768, c_hid=256, num_layers_trans=3, n_head_trans=4, h_hid_trans=512, dropout=0.2):
        super(TransE, self).__init__()
        self.embedding = sentence_embedding(c_in, c_hid,dropout)
        self.encoder = TransformerEncoder(num_layers_trans, n_head_trans, c_hid,h_hid_trans, dropout)
        self.post_attn = Post_Attn(c_hid)

        self.rumor_classifier = nn.Linear(c_hid, 2)


    def forward(self, x):

        mask_nonzero = torch.nonzero(x.sum(-1), as_tuple=True)
        h = self.embedding(x, mask_nonzero)
        h = self.encoder(h, mask_nonzero)
        h = self.post_attn(h, mask_nonzero)

        pred = self.rumor_classifier(h)

        return pred
