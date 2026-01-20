import torch
import torch.nn as nn
from torch.autograd import Variable



class sentence_embedding(nn.Module):
    def __init__(self, h_in, h_out):
        super(sentence_embedding, self).__init__()
        self.embedding = nn.Linear(h_in, h_out)
        self.leakrelu = nn.LeakyReLU()

    def forward(self,x, mask_nonzero):

        x = self.embedding(x)
        mask_nonzero_matrix = torch.clone(x)
        (batch, row) = mask_nonzero
        mask_nonzero_matrix[batch, row, :] = torch.zeros_like(mask_nonzero_matrix[0, 0, :])
        x = x - mask_nonzero_matrix.detach()
        x = self.leakrelu(x)
        return x


class Encoder(nn.Module):

    def __init__(self, input_dim, latent_dim, outpuy_dim, num_layers=2, bidirectional=True):

        super().__init__()

        if bidirectional:
            self.birec = 2
            self.D = num_layers * 2
        else:
            self.birec = 1
            self.D = num_layers

        self.gru = nn.ModuleList([nn.GRU(input_dim, latent_dim, num_layers=1, batch_first=True,
                                         bidirectional=True)] + [
                                     nn.GRU(latent_dim, latent_dim, num_layers=1, batch_first=True,
                                            bidirectional=True) for _ in range(num_layers - 1)])
        self.layernorm = nn.ModuleList([nn.LayerNorm(latent_dim) for _ in range(num_layers)])

        # --- 修改部分开始 ---
        # 原代码：self.mean_ = nn.Linear(latent_dim*self.birec, outpuy_dim)
        # 原因：你在 forward 中执行了 embedded[:, :, :self.latent_dim] + embedded[:, :, self.latent_dim:]
        # 这把双向特征相加了，维度变回了 latent_dim (200)，而不是 400。
        # 所以这里的输入维度必须改为 latent_dim
        self.mean_ = nn.Linear(latent_dim, outpuy_dim)
        self.var_ = nn.Linear(latent_dim, outpuy_dim)
        # --- 修改部分结束 ---

        nn.init.xavier_uniform_(self.mean_.weight)
        nn.init.xavier_uniform_(self.var_.weight)

        self.latent_dim = latent_dim
        self.bidirectional = bidirectional
        self.num_layers = num_layers

    # 包含上一轮修复的重参数化逻辑
    def reparameterization(self, mean_, log_var_, random_):
        if random_:
            std = log_var_.div(2).exp()
            epsilon = torch.randn_like(std).to(std.device)
            z = mean_ + std * epsilon
        else:
            z = mean_
        return z

    def mask_(self, x, mask_nonzero):
        mask_nonzero_matrix = torch.clone(x)
        (batch, row) = mask_nonzero
        mask_nonzero_matrix[batch, row, :] = torch.zeros_like(mask_nonzero_matrix[0, 0, :])
        x = x - mask_nonzero_matrix.detach()
        return x

    # 包含上一轮修复的 forward 接口
    def forward(self, embedded, mask_nonzero, random_=True):

        for idx_layer, (gru_layer, norm_layer) in enumerate(zip(self.gru, self.layernorm)):
            embedded, _ = gru_layer(embedded)
            # 注意这一行：这里将双向输出相加，导致维度变为 [batch, seq, latent_dim]
            embedded = embedded[:, :, :self.latent_dim] + embedded[:, :, self.latent_dim:]
            embedded = norm_layer(embedded)

        # 现在 embedded 是 200 维，self.mean_ 也是接收 200 维，形状匹配了
        mean_ = self.mean_(embedded)
        log_var_ = self.var_(embedded)

        z = self.reparameterization(mean_, log_var_, random_)
        z = self.mask_(z, mask_nonzero)

        return z


class Decoder(nn.Module):

    def __init__(self, input_dim, latent_dim, output_dim, num_layers=2, bidirectional=True):

        super().__init__()

        self.activation = nn.PReLU()
        # self.linear1 = nn.Sequential(nn.Linear(input_dim, latent_dim[0]),
        #                              nn.LayerNorm(latent_dim[0]),
        #                              nn.PReLU())
        # self.linear2 =  nn.Sequential(nn.Linear(input_dim, latent_dim[0]),
        #                              nn.LayerNorm(latent_dim[1]),
        #                              nn.PReLU())

        self.gru = nn.ModuleList([nn.GRU(input_dim, latent_dim, num_layers=1, batch_first=True,
                                         bidirectional=True)] + [
                                     nn.GRU(latent_dim, latent_dim, num_layers=1, batch_first=True,
                                            bidirectional=True) for _ in range(num_layers - 1)])
        self.layernorm = nn.ModuleList([nn.LayerNorm(latent_dim) for _ in range(num_layers)])
        # self.gru = nn.GRU(input_dim, latent_dim,num_layers=num_layers, batch_first=True, bidirectional= bidirectional)
        if bidirectional:
            self.birec = 2
            self.D = num_layers *2
        else:
            self.birec = 1
            self.D= num_layers
        self.out = nn.Linear(latent_dim*self.birec, output_dim)
        self.latent_dim = latent_dim
        self.num_layers =num_layers


    def forward(self, embedded, mask_nonzero):
        for idx_layer, (gru_layer, norm_layer) in enumerate(zip(self.gru, self.layernorm)):
            embedded, _ = gru_layer(embedded)
            embedded = embedded[:, :, :self.latent_dim] + embedded[:, :, self.latent_dim:]  # sum bidirectional outputs
            embedded = norm_layer(embedded)
        # output, hidden_n = self.gru(x)
        embedded = self.out(embedded)
        mask_nonzero_matrix = torch.clone(embedded)
        (batch, row) = mask_nonzero
        mask_nonzero_matrix[batch, row, :] = torch.zeros_like(mask_nonzero_matrix[0, 0, :])
        embedded  = embedded - mask_nonzero_matrix.detach()

        return embedded

class Post_Attn(nn.Module):
    def __init__(self,h_in):
        super(Post_Attn, self).__init__()
        self.Attn = nn.Linear(2 * h_in,1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x, mask_nonzero):
        (batch, row) = mask_nonzero
        root = torch.zeros_like(x,device=x.device)
        root[batch,row,:] = x[batch,0,:]

        x_plus = torch.cat([x,root],dim=-1)
        attn = self.Attn(x_plus)
        mask_nonzero_matrix = torch.clone(attn)
        mask_nonzero_matrix[batch, row, :] = torch.zeros_like(mask_nonzero_matrix[0, 0, :])
        attn = attn - mask_nonzero_matrix.detach()
        attn.masked_fill_(attn ==0,  float("-inf"))
        attn = self.softmax(attn)
        x = torch.matmul(x.permute(0, 2, 1),attn).squeeze()
        return x, attn

class VAE(nn.Module):
    def __init__(self, f_in=768, f_hid=200, num_layers=2,bidirection=True):
        super(VAE, self).__init__()

        # self.sent_emb = sentence_embedding(f_in, f_hid)
        self.encoder = Encoder(f_in, f_hid, f_hid,num_layers = num_layers,bidirectional =bidirection)
        self.post_attn = Post_Attn(f_hid)

        self.rumor_classifier = nn.Linear(f_hid, 2)


    def forward(self, x):

        mask_nonzero = torch.nonzero(torch.sum(x,dim=-1),as_tuple=True)

        # h = self.sent_emb(x, mask_nonzero)
        h = self.encoder(x, mask_nonzero, random_ = True)
        h_all, attn = self.post_attn(h, mask_nonzero)
        # h_all = torch.mean(h, dim=1)
        pred = self.rumor_classifier(h_all)

        return pred