import torch
from OPTVAE_model import *
from Variable import *
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import csv
import os
import numpy as np
from torch.distributions import MultivariateNormal

import time

matplotlib.use("Agg")


def draw(optvae_module, real_data, step_size, epoch, landx, landy, data_mean, data_std, upper, lower, func_name):
    plt.clf()

    plt.title(
        "Epoch: {}".format(
            epoch
        )
    )
    dmin = lower
    dmax = upper

    optvae_module = optvae_module.cpu()

    latent_dim = 4
    # data = np.tile(RW_data, (int(100000 / RW_data.shape[0]), 1))
    data = np.tile(real_data, (int(100000 / real_data.shape[0]), 1)) \
           # + step_size * np.random.randn(100000, 2)
    print(data.shape)
    sampling_data = (data - data_mean) / data_std
    mu_logvar = optvae_module.encoder(torch.tensor(sampling_data, dtype=torch.float32))

    mu = mu_logvar[:, :latent_dim]
    sigma = torch.exp(0.5 * mu_logvar[:, latent_dim:])
    cov_mats = torch.stack([torch.diag(a) for a in sigma])

    z = []
    for i in np.arange(mu.size()[0]):
        mean = mu[i]
        cov_mat = cov_mats[i]
        sample_z = MultivariateNormal(mean, cov_mat).sample()
        z.append(sample_z)
    z = torch.stack(z)

    fake = optvae_module.decoder(z).cpu().detach().numpy()
    fake = fake * data_std + data_mean

    plt.clf()
    plt.title(
        "Epoch: {}".format(
            epoch
        )
    )
    plt.contour(landx[..., 0], landx[..., 1], landy, 10, cmap="gray", alpha=0.7, zorder=1)
    # plt.contourf(landx[..., 0], landx[..., 1], landy, cmap=plt.cm.jet, alpha=0.5)
    plt.scatter(fake[0:, 0], fake[0:, 1], color="black", alpha=0.7, s=0.3)
    # scatter_data = np.tile(real_data, (int(100000 / real_data.shape[0]), 1)) + 0.3 * np.random.randn(100000, 2)
    # plt.scatter(scatter_data[:, 0], scatter_data[:, 1], color="black", alpha=0.7, s=2)
    plt.scatter(real_data[:, 0], real_data[:, 1], color="red", alpha=0.7, s=2)

    path2 = "./img/sca/"
    os.makedirs(path2, exist_ok=True)
    plt.savefig(
        path2 + "epoch_" + str(epoch + 1) + ".png", dpi=150,
    )

    plt.xlim(dmin, dmax)
    plt.ylim(dmin, dmax)

    edges = np.linspace(dmin, dmax, 101)

    H, xedges, yedges = np.histogram2d(fake[:, 0], fake[:, 1], bins=edges)
    H = H.T
    # H = np.log(H - np.min(H))
    # print(H.max(), H.min(), H.sum())
    xcenters = (xedges[:-1] + xedges[1:]) / 2
    ycenters = (yedges[:-1] + yedges[1:]) / 2

    X, Y = np.meshgrid(xcenters, ycenters)
    # X, Y = np.meshgrid(xedges, yedges)
    plt.clf()
    plt.contour(landx[..., 0], landx[..., 1], landy, 10, cmap="gray", alpha=0.7, zorder=1)
    plt.contourf(X, Y, H, 10, cmap=plt.cm.rainbow, alpha=0.5, zorder=2)

    plt.xlim(dmin, dmax)
    plt.ylim(dmin, dmax)
    ax = plt.subplot(111)
    ax.set_aspect('equal')
    # plt.xlim(min(real_data[:, 0]), max(real_data[:, 0]))
    # plt.ylim(min(real_data[:, 1]), max(real_data[:, 1]))
    path1 = "./img/hot/"
    os.makedirs(path1, exist_ok=True)
    plt.savefig(
        path1 + "epoch_" + str(epoch + 1) + ".png", dpi=150,
    )


def toumament_selection(data, data_f, toumament_K, number):
    train_data = []
    # data = data.numpy()
    for i in np.arange(number):
        samInd = np.random.choice(a=data.shape[0], size=toumament_K, replace=True)
        min_index = np.argmin(data_f[samInd])
        min_now = samInd[min_index]
        train_data.append(data[min_now])
    return np.array(train_data)


def spatial_temporal_toumament_selection(recent_data, recent_data_f, spatial_K, temporal_K, number):
    train_data = []
    for i in np.arange(number):
        # temporal toumament selection
        samInd = np.random.choice(a=len(recent_data), size=temporal_K, replace=True)
        max_index = np.argmax(samInd)
        max_now = samInd[max_index]

        # spatial toumament selection
        temporal_data = toumament_selection(recent_data[max_now], recent_data_f[max_now], spatial_K, 1)
        train_data.append(np.squeeze(temporal_data))
    return np.array(train_data)


def OPTVAE_min(
        problem, config_init, problem_id, seed, landx=None, landy=None
):
    evaluations = 0
    temporal_num = config_init.temporal_num
    recent_data = []
    recent_data_f = []

    spatial_K = config_init.spatial_K
    temporal_K = config_init.temporal_K
    DIMENSION = problem.dimension
    pop_size = config_init.pop_size
    fin_size = config_init.MAXFes

    upper = config_init.upper
    lower = config_init.lower
    print(DIMENSION, pop_size, fin_size, upper, lower)

    maxfun = int(config_init.MAXFes / pop_size + 1)

    # Initial model
    optvae_module = OPTVAE(
        x_dim=DIMENSION,
        z_dim=config_init.latent_dim,
        batch_size=config_init.batch_size,
        lr=config_init.lr,
        kl=config_init.kl,
        device=device,
        hidden_nodes=config_init.hidden_nodes
    )
    # optvae_module.weights_init()

    data_history = np.random.rand(config_init.pop_size, DIMENSION) * (upper - lower) + lower
    fitness_history = fitnessf(problem, data_history)
    evaluations += config_init.pop_size
    # data_history, fitness_history = init_history(problem, config_init)

    bestf_init = min(fitness_history)
    max_index = np.argmin(fitness_history)
    bestpoint_x = data_history[max_index, :]
    bestf = np.min(fitness_history)

    print(
        "restart times=%d, epoch=%d, fes=%d, curr_bestf=%.3e, bestf=%.3e, bestpoint_x=%s\n"
        % (0, 0, evaluations, bestf_init, bestf_init, bestpoint_x,)
    )

    train_data_mean = 0
    train_data_std = 0

    step_size = 0.03 * (upper - lower)
    P_s = 0
    u = int(np.ceil(pop_size / 2))
    w = np.log(u + 0.5) - np.log(np.arange(u) + 1)
    w = w / np.sum(w)
    mueff = np.sum(w) ** 2 / np.sum(w ** 2)
    c_s = (mueff + 2) / (DIMENSION + mueff + 5)
    damping = 2.5
    E_N = np.sqrt(DIMENSION) * (1 - 1 / (4 * DIMENSION) + 1 / (21 * DIMENSION ** 2))
    c_s = 1 / 40
    # c_s = 1 / np.sqrt(DIMENSION)

    epoch = 0
    while True:
        train_data = data_history
        # np.savetxt("./dataset/optimization_data/epoch_{}.txt".format(epoch), data_history)

        if epoch % 100 == 0:
            print(
                epoch, pop_size, step_size
            )

        start = time.time()

        all_points_num = config_init.epochs * config_init.batch_size

        if epoch < temporal_num:
            train_data_TS = toumament_selection(train_data, fitness_history, spatial_K, all_points_num)
            recent_data.append(train_data)
            recent_data_f.append(fitness_history)
        else:
            recent_data.append(train_data)
            recent_data_f.append(fitness_history)
            del recent_data[0]
            del recent_data_f[0]
            train_data_TS = spatial_temporal_toumament_selection(recent_data=recent_data,
                                                                 recent_data_f=recent_data_f,
                                                                 spatial_K=spatial_K,
                                                                 temporal_K=temporal_K,
                                                                 number=all_points_num)

        train_data_RW = train_data_TS + step_size * np.random.randn(all_points_num, DIMENSION)

        new_train_data_mean = np.mean(train_data_RW, axis=0)
        new_train_data_std = np.std(train_data_RW, axis=0)
        train_data_mean = train_data_mean + config_init.Zscore_step * (new_train_data_mean - train_data_mean)
        train_data_std = train_data_std + config_init.Zscore_step * (new_train_data_std - train_data_std)
        real_train_data = (train_data_RW - train_data_mean) / train_data_std
        real_train_data_torch = torch.tensor(real_train_data, dtype=torch.float32)

        # train
        train_loss_item = optvae_module.train(
            real_train_data_torch,
            config_init.epochs,
        )

        if ENABLE_MODEL_SAVE:
            if epoch % SAVE_PER_EPOCH == 0:
                optvae_module.model_save(data=train_data, func_name=problem_id, epoch=epoch,
                                         Zscore_data=np.array([train_data_mean, train_data_std]))

        end = time.time()
        if epoch == 0:
            print("train_time", end - start)

        # Sampling
        if epoch < temporal_num:
            sampling_data_TS = toumament_selection(train_data, fitness_history, spatial_K, pop_size)
        else:
            sampling_data_TS = spatial_temporal_toumament_selection(recent_data=recent_data,
                                                                    recent_data_f=recent_data_f,
                                                                    spatial_K=spatial_K,
                                                                    temporal_K=temporal_K,
                                                                    number=pop_size)

        sampling_data_RW = sampling_data_TS + step_size * np.random.randn(sampling_data_TS.shape[0], DIMENSION)

        # Draw
        if DIMENSION == 2 and ENABLE_figure:
            if epoch % SAVE_PER_EPOCH == 0:
                draw(optvae_module, sampling_data_TS, step_size, epoch, landx, landy, train_data_mean,
                     train_data_std, upper, lower, problem_id)

        sampling_data = (sampling_data_RW - train_data_mean) / train_data_std
        sampling_data = torch.tensor(sampling_data, dtype=torch.float32)

        mu_logvar = optvae_module.encoder(sampling_data)
        mu = mu_logvar[:, :config_init.latent_dim]
        sigma = torch.exp(0.5 * mu_logvar[:, config_init.latent_dim:])
        cov_mats = torch.stack([torch.diag(a) for a in sigma])

        z = []
        for i in np.arange(pop_size):
            mean = mu[i]
            cov_mat = cov_mats[i]
            sample_z = MultivariateNormal(mean, cov_mat).sample()
            z.append(sample_z)
        z = torch.stack(z)

        fake_data = optvae_module.decoder(z).squeeze().cpu().detach().numpy()
        fake_data = fake_data * train_data_std + train_data_mean
        fake_fitness = fitnessf(problem, fake_data)
        evaluations += pop_size

        new_sample_rank = np.argsort(fake_fitness)[0:u]
        P_s = (1 - c_s) * P_s + np.sqrt(c_s * (2 - c_s)) * np.mean(
            fake_data[new_sample_rank] - sampling_data_TS[new_sample_rank], axis=0) / step_size
        step_size = step_size * np.exp(c_s / damping * (np.linalg.norm(P_s) / E_N - 1))

        data_history = fake_data
        fitness_history = fake_fitness
        curr_bestf = np.min(fake_fitness)

        max_index = np.argmin(fitness_history)
        bestpoint_x = data_history[max_index, :]

        if epoch % 10 == 0 or (curr_bestf < bestf and epoch > 0):
            print(
                "epoch=%d, fes=%d, curr_bestf=%.3e, bestf=%.3e,step_size=%.7e，K1=%d, K2=%d, loss=%.3e, bestpoint_x=%s\n"
                % (
                    epoch + 1,
                    evaluations,
                    curr_bestf,
                    bestf,
                    step_size,
                    temporal_K,
                    spatial_K,
                    train_loss_item,
                    bestpoint_x,
                )
            )
            if curr_bestf < bestf:
                bestf = curr_bestf
        epoch += 1
        if evaluations > config_init.MAXFes:
            break
