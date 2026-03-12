import os

import numpy as np
import torch
import torch.autograd as autograd
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.functional import Tensor
from torch.utils.data import DataLoader, TensorDataset

from Variable import *


class MLP(nn.Module):
    def __init__(self, in_nodes, hidden_nodes, out_nodes):
        super(MLP, self).__init__()
        modules = []
        in_dim = in_nodes
        for h_dim in hidden_nodes:
            modules.append(nn.Sequential(nn.Linear(in_dim, h_dim), nn.LeakyReLU()))
            in_dim = h_dim
        modules.append(nn.Sequential(nn.Linear(in_dim, out_nodes)))
        self.net = nn.Sequential(*modules)

    def forward(self, x):
        return self.net(x)


class OPTVAE(nn.Module):
    def __init__(self, x_dim, z_dim, batch_size, lr, kl, device, hidden_nodes=[256, 256]):
        super(OPTVAE, self).__init__()

        self.lr = lr
        self.kl = kl
        self.batch_size = batch_size

        self.x_dim = x_dim
        self.z_dim = z_dim

        self.device = device

        self.encoder = MLP(x_dim, hidden_nodes, z_dim * 2).to(device)
        self.decoder = MLP(z_dim, hidden_nodes, x_dim).to(device)

        self.optimizer = torch.optim.AdamW(list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=lr)

    def reparameterization(self, mu, log_var):
        epsilon = torch.randn_like(log_var)
        z = mu + epsilon * torch.exp(0.5 * log_var)
        return z

    def loss(self, X, fake_X, mu, log_var):
        # reconstruction_loss = F.mse_loss(mu_prime, X, reduction='mean') is wrong!
        reconstruction_loss = torch.mean(((X - fake_X) ** 2).sum(dim=1))

        latent_loss = torch.mean(0.5 * (log_var.exp() + torch.square(mu) - log_var - 1).sum(dim=1))
        return reconstruction_loss + self.kl * latent_loss

    def forward(self, X):
        out = self.encoder(X)
        mu = out[:, :self.z_dim]
        log_var = out[:, self.z_dim:]

        z = self.reparameterization(mu, log_var)
        fake_X = self.decoder(z)
        return fake_X, mu, log_var

    def train(self, data, train_epochs):
        total_loss = 0
        for epoch in np.arange(train_epochs):
            self.encoder.train()
            self.decoder.train()

            X = data[epoch * self.batch_size:(epoch + 1) * self.batch_size].to(self.device)
            self.optimizer.zero_grad()

            mu_prime, mu, log_var = self.forward(X)

            loss = self.loss(X, mu_prime, mu, log_var)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        # print("AvgLoss: {loss:.4f}".format(loss=total_loss / train_epochs))
        return total_loss / train_epochs

    def pretrain(self, upper, lower, train_epochs):
        total_loss = 0
        for epoch in np.arange(train_epochs):
            self.encoder.train()
            self.decoder.train()

            X = torch.rand(self.batch_size, self.x_dim) * (upper - lower) + lower

            self.optimizer.zero_grad()

            mu_prime, mu, log_var = self.forward(X)

            loss = self.loss(X, mu_prime, mu, log_var)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

            # print('Loss: {loss:.4f}'.format(loss=total_loss / len(data_loader)))

        # print("AvgLoss: {loss:.4f}".format(loss=total_loss))

    def model_save(self, data, func_name, epoch, Zscore_data):
        Zscore_data_path = "./model_save/zcsore_data/{}_d{}".format(func_name, self.x_dim)
        data_path = "./model_save/data/{}_d{}".format(func_name, self.x_dim)
        model_path = "./model_save/model/{}_d{}".format(func_name, self.x_dim)

        os.makedirs(Zscore_data_path, exist_ok=True)
        os.makedirs(data_path, exist_ok=True)
        os.makedirs(model_path, exist_ok=True)

        np.savetxt(Zscore_data_path + "/epoch{}.txt".format(epoch), Zscore_data)
        np.savetxt(data_path + "/epoch{}.txt".format(epoch), data)
        torch.save(self.encoder, model_path + "/encoder{}.pth".format(epoch))
        torch.save(self.decoder, model_path + "/decoder{}.pth".format(epoch))


def update_data_compare(
        fake_data, fake_fitness, data, fitness, train_data_show, ADD_SIZE
):
    # data_dimension=data.size()[1]
    data_samples = np.size(fake_data, 0)
    fake_fitness_clear, index_fake = np.unique(fake_fitness, return_index=True)
    fake_fitness_clear = np.expand_dims(fake_fitness_clear, axis=1)
    index = 0
    for i in range(min(ADD_SIZE, len(fake_fitness_clear))):
        if np.max(fitness) > fake_fitness_clear[i]:
            index += 1
            min_data_index = np.argwhere(fake_fitness == fake_fitness_clear[i])
            max_data_index = np.argwhere(fitness == np.max(fitness))
            data[max_data_index[0, 0], :] = fake_data[min_data_index[0, 0], :]
            train_data_show[max_data_index[0, 0], :] = fake_data[
                                                       min_data_index[0, 0], :
                                                       ]
            fitness[max_data_index[0, 0]] = fake_fitness[min_data_index[0, 0], :]

    return data, fitness, train_data_show, index


def update_data_compare_init(fake_data, fake_fitness, data, fitness, epoch):
    ADD_SIZE = fake_data.size()[0]
    data[(epoch * ADD_SIZE): ((epoch + 1) * ADD_SIZE), :] = fake_data
    fitness[(epoch * ADD_SIZE): ((epoch + 1) * ADD_SIZE), :] = fake_fitness
    return data, fitness

