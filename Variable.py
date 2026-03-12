import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable as V
import torch, random
import os
import numpy as np
from scipy.spatial.distance import pdist

import argparse

parser = argparse.ArgumentParser(description="manual to this script")

parser.add_argument("--latent_dim", type=int, default=2)
parser.add_argument("--kl", type=float, default=0.01)
parser.add_argument("--Zscore_step", type=float, default=0.9)
parser.add_argument("--temporal_num", type=int, default=10)
parser.add_argument("--spatial_K", type=int, default=5)
parser.add_argument("--temporal_K", type=int, default=5)

parser.add_argument("--pop", type=int, default=100)
# parser.add_argument("--optset", type=int, default=300)

parser.add_argument("--bbob_func", type=str, default=24)
parser.add_argument("--bbob_inst", type=str, default="1")

parser.add_argument("--dim", type=int, default=40)

parser.add_argument("--my_func", type=str, default="22")
parser.add_argument("--my_ins", type=int, default="1")

parser.add_argument("--max_evals", type=int, default=100000)
parser.add_argument("--benchmark_set", type=str, default="CEC2013")
args = parser.parse_args()

ENABLE_figure = False
ENABLE_MODEL_SAVE = False
SAVE_PER_EPOCH = 1

# para: machine CPU/GPU
# ngpu = 0  # gpu数目
# print(torch.__version__)
# print(torch.cuda.is_available())
# device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
device = torch.device("cpu")
# path_all = "./OPT-VAE-TS_Zscore"
# os.makedirs(path_all, exist_ok=True)

hyperparameter_defaults = dict(
    # para:function
    algorithm="OPT-VAE-STTS_CSA",
    suite_name="bbob",  # see cocoex.known_suite_names
    suite_filter_options=(
        # "instances: 1"  # without filtering a suite has instance_indices 1-15
        "dimensions: {} "
        "function_indices: {} "
        # "dimension_indices: 10,20,40"  # skip dimension 40
        "instance_indices: {} "  # relative to suite instances
        # "year:2019 "  # select instances by year
    ).format(args.dim, args.bbob_func, args.bbob_inst),
    bestf_target=1e-8,

    upper=5,
    lower=-5,

    MAXFes=args.max_evals,
    pop_size=args.pop,
    dimension=args.dim,

    kl=args.kl,
    latent_dim=int(int(args.dim) * float(args.latent_dim)),
    lr=2e-4,
    hidden_nodes=[256, 256],

    Zscore_step=args.Zscore_step,
    temporal_num=args.temporal_num,
    temporal_K=args.temporal_K,
    spatial_K=args.spatial_K,

    batch_size=30,
    epochs=150,
    #

)


def save_hyperparameters(config_init, problem_id, algorithm_name):
    path = "./log/hyperparameters/"
    os.makedirs(path, exist_ok=True)
    np.savetxt(path + "/{}.txt".format(problem_id), np.zeros(1))
    with open(path + "/{}.txt".format(problem_id), "w") as rfile:
        rfile.write("algorithm_name: {}\n".format(algorithm_name))
        rfile.write("\n")

        rfile.write("pop_size: {}\n".format(config_init.pop_size))
        rfile.write("dimension: {}\n".format(config_init.dimension))
        rfile.write("\n")

        rfile.write("upper: {}\n".format(config_init.upper))
        rfile.write("lower: {}\n".format(config_init.lower))
        rfile.write("\n")

        rfile.write("kl: {}\n".format(config_init.kl))
        rfile.write("lr: {}\n".format(config_init.lr))
        rfile.write("hidden nodes: {}\n".format(config_init.hidden_nodes))
        rfile.write("latent dim: {}\n".format(config_init.latent_dim))
        rfile.write("\n")

        rfile.write("temporal_num num: {}\n".format(config_init.temporal_num))
        rfile.write("temporal_K: {}\n".format(config_init.temporal_K))
        rfile.write("spatial_K: {}\n".format(config_init.spatial_K))
        rfile.write("Zscore_step: {}\n".format(config_init.Zscore_step))
        rfile.write("\n")

        rfile.write("batch size: {}\n".format(config_init.batch_size))
        rfile.write("epochs: {}\n".format(config_init.epochs))
        rfile.write("MAXFes: {}\n".format(config_init.MAXFes))


#
# datapath = "PUT_MY_BBOB_DATA_PATH"
# opts = dict(
#     algid="ALG_NAME", comments="PUT MORE DETAILED INFORMATION, PARAMETER SETTINGS ETC"
# )
#
# fit = fgeneric.LoggingFunction(datapath, **opts)


class Dict(dict):
    __setattr__ = dict.__setitem__
    __getattr__ = dict.__getitem__


class Convert(object):
    def __init__(self, samples):
        self.samples = samples

    def to_var(self):
        self.samples = torch.Tensor(self.samples)
        if torch.cuda.is_available():
            self.samples = self.samples.to(device)
        return self.samples

    def to_np(self):
        if self.samples.device == "cpu":
            return self.samples.numpy()
        else:
            return self.samples.data.cpu().numpy()

    def zscore(self):
        x_mean = np.mean(self.samples, 0)
        x_std = np.std(self.samples, 0)
        x_new = (self.samples - x_mean) / x_std
        return x_new, x_mean, x_std

    def reduction(self, para_dict):
        return self.samples * (para_dict.upper - para_dict.lower) + para_dict.lower


def init_history(problem, para_dict):
    fitness_history = np.zeros((para_dict.opt_size, 1))
    data_history = np.random.rand(para_dict.opt_size, problem.dimension)
    data_history = Convert(data_history).reduction(para_dict)
    for i in range(para_dict.opt_size):
        fitness_history[i, :] = problem(data_history[i, :])
    return data_history.astype(np.float32), fitness_history.astype(np.float32)


def fitnessf(problem, x):
    size = x.shape[0]
    fitness = np.zeros(size)
    for i in range(size):
        fitness[i] = problem(x[i, :])
    return fitness


def min_distance(data, size):
    x = data
    x1 = pdist(x)
    x2 = np.sort(x1)[0:size]
    x3 = np.mean(x2)

    return x3
    # return np.mean(np.sort(pdist(to_np(data)))[0:size])

# def problem_sin(samples):
#     X = samples[0]
#     Y = samples[1]
#     # bestpoint:-5,2.5
#     t1 = X + 5
#     t2 = 50 * np.sin(t1 * 3) + 20 * Y - 50
#     # data = np.vstack((t1, t2)).T
#     fitness1 = t1 ** 2 + t2 ** 2
#     """fitness=10*(2-np.cos(2*np.pi*t1)-np.cos(2*np.pi*t2))"""
#     fitness2 = (Y ** 2 + X ** 2) - 10 * (np.cos(2 * np.pi * X) + np.cos(2 * np.pi * Y))
#     F = np.log(fitness1 / 100 + 1) + 0.05 * fitness2 + 1
#     """F = np.log(fitness1/100+1)"""
#     if F.ndim == 1:
#         F = np.expand_dims(F, axis=1)  # 在相应的axis轴上扩展维度
#     return F


# class Problem:
#     def __init__(self, func, dimension, upper, lower):
#         self.maxFes = 0
#         self.solutions = []
#         self.fitness = []
#         self.func = func
#         self.id = func.id
#         self.dimension = dimension
#         self.upper = upper
#         self.lower = lower
#         self.save_file = "./record/{}_d{}.txt".format(
#             func.id, dimension
#         )
#         os.makedirs(self.save_file, exist_ok=True)
#
#     def __call__(self, x):
#         self.maxFes += 1
#         self.solutions.append(x)
#         fit = self.func(x)
#         self.fitness.append(fit)
#         # with open(self.save_file, "a+") as rfile:
#         #     rfile.write("{} {}\n".format(self.maxFes, fit))
#         return fit
