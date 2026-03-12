import os
import time

import matplotlib.pyplot as plt
import cocoex
import numpy as np
import Variable
from OPTVAE import OPTVAE_min

config_init = Variable.Dict(Variable.hyperparameter_defaults)


def genPath(config_init):
    return (
            "pop"
            + str(config_init.pop_size)
            + "_kl"
            + str(config_init.kl)
    )


def main():
    suite = cocoex.Suite(
        config_init.suite_name, "", config_init.suite_filter_options
    )
    algorithm_name = config_init.algorithm

    print(
        "*** algorithm %s on suite %s ***"
        % (algorithm_name, config_init.suite_name)
    )
    output_folder = ""
    output_folder += "{}_on_{}/{}".format(
        algorithm_name, config_init.suite_name, genPath(config_init),
    )

    observer = cocoex.Observer(
        config_init.suite_name,
        "result_folder: {0} algorithm_name: {1}".format(
            output_folder, algorithm_name
        ),
    )
    for batch_counter, problem in enumerate(suite):
        problem.observe_with(observer)
        print(
            "\n----> Algorithm=%s,suit=%s  \n" % (algorithm_name, problem.id),
            end="",
        )
        start_time = time.time()
        if algorithm_name == "OPT-VAE-STTS_CSA":
            Variable.save_hyperparameters(config_init, problem.id, algorithm_name)
            if problem.dimension == 2 and Variable.ENABLE_figure:
                config_init.MAXFes = 50000
                plt.clf()
                x1 = np.linspace(config_init.lower, config_init.upper, 101)
                x2 = np.linspace(config_init.lower, config_init.upper, 101)
                X1, X2 = np.meshgrid(x1, x2)
                dx = np.stack([X1, X2], axis=-1)
                print(dx.shape)
                dz = np.array([problem(_) for _ in dx.reshape(-1, 2)]).reshape(*dx.shape[0:2])

                landscape_path = "./model_save/landscape_data/{}".format(problem.id)
                os.makedirs(landscape_path, exist_ok=True)
                np.savetxt(landscape_path + ".txt", dz)

                # dz = np.loadtxt("./BBOB/DATA/dz_24")
                # dz_min = 9999999999
                # min_x1 = 0
                # min_x2 = 0
                # for i in np.arange(x1.shape[0]):
                #     for j in np.arange(x2.shape[0]):
                #         if dz[i][j] < dz_min:
                #             dz_min = dz[i][j]
                #             min_x1 = x1[i]
                #             min_x2 = x2[j]

                # plt.contour(dx[..., 0], dx[..., 1], dz, cmap=plt.cm.jet, alpha=1)
                # plt.scatter(min_x2, min_x1, color="black", s=8)
                # plt.savefig("./BBOB/{}.png".format(batch_counter+1))
                # plt.savefig("./a.png")
                # plt.show()
                OPTVAE_min(
                    problem=problem,
                    config_init=config_init,
                    problem_id=problem.id,
                    seed=0,
                    # device=Variable.device,
                    landx=dx,
                    landy=dz
                )
            else:
                OPTVAE_min(
                    problem=problem,
                    config_init=config_init,
                    problem_id=problem.id,
                    seed=0,
                )
        end_time = time.time()
        print("consumed time: ", end_time - start_time)


if __name__ == "__main__":
    main()
