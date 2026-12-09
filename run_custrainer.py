import os

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import argparse
import multiprocessing as mp
import csv
from copy import deepcopy
from pathlib import Path
from logging import getLogger
from time import time

from recbole.config import Config
from recbole.data import data_preparation
from recbole.utils import (init_logger, init_seed,)

from custom_trainer import CustomTrainer
from model.titrec import TITRec
from seq_dataset import CustomizedSeqDataset
import torch


ROOT_DIR = Path(__file__).parent

data_config_dir = os.path.join(ROOT_DIR, 'config', 'data')
model_config_dir = os.path.join(ROOT_DIR, 'config', 'model')

def save_results_to_csv(results, row_name, base_filename='results'):
    metrics = (list(next(iter(results.values())).keys()) if results else [])

    for metric in metrics:
        filename = f'{base_filename}_{metric}.csv'

        # 检查文件是否已存在，以决定是否写入表头
        try:
            with open(filename, 'x', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([''] + list(results.keys()))
        except FileExistsError:
            pass

        # 追加数据
        with open(filename, 'a', newline='') as file:
            writer = csv.writer(file)

            writer.writerow([row_name] + [ metrics_dict[metric] for metrics_dict in results.values() ])


def create_dataset(config):
    dataset = CustomizedSeqDataset(config)

    if config["save_dataset"]:
        dataset.save()

    return dataset


# ============================================================
# Training Process
# ============================================================
def train_process(model_class, data_config_path, model_config_path, result_queue):

    # --------------------------------------------------------
    # Config
    # --------------------------------------------------------
    config = Config(model=model_class, config_file_list=[ data_config_path, model_config_path ])

    init_seed(config['seed'], config['reproducibility'])

    # --------------------------------------------------------
    # Logger
    # 保留 train process 的 logger，
    # 这样 RecBole trainer.fit() 的训练日志可以正常输出
    # --------------------------------------------------------
    init_logger(config)
    logger = getLogger()

    logger.info(f"Training started: {data_config_path}")

    logger.info(config)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------
    dataset = create_dataset(config)

    logger.info(dataset)

    train_data, valid_data, test_data = data_preparation(config, dataset)

    test_data.trainData_item_counter = deepcopy(train_data.dataset.item_counter)

    valid_data.trainData_item_counter = deepcopy(train_data.dataset.item_counter)

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])

    model = model_class(config, train_data.dataset).to(config['device'])

    logger.info(model)

    # 记录模型总参数量和可训练参数量，便于主进程汇总到文本文件。
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    logger.info(
        f"Model parameters: total={total_parameters:,}, "
        f"trainable={trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------
    trainer = CustomTrainer(config, model)

    # --------------------------------------------------------
    # Reset GPU peak memory
    # --------------------------------------------------------
    if config['device'].type == 'cuda':
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(config['device'])

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------
    training_start_time = time()

    best_valid_score, best_valid_result = trainer.fit(train_data, valid_data, show_progress=config["show_progress"])

    training_end_time = time()

    # --------------------------------------------------------
    # Training peak GPU memory
    # --------------------------------------------------------
    if config['device'].type == 'cuda':
        training_gpu_memory = (torch.cuda.max_memory_allocated(config['device']) / 1024 ** 3)
    else:
        training_gpu_memory = 0.0

    # --------------------------------------------------------
    # Best model path
    # --------------------------------------------------------
    model_file = trainer.saved_model_file

    logger.info(f"Training finished | " f"time: " f"{training_end_time - training_start_time:.2f}s | " f"peak GPU memory: " f"{training_gpu_memory:.2f} GB")

    logger.info(f"Best model saved at: {model_file}")

    logger.info(f"Best valid result: {best_valid_result}")

    # --------------------------------------------------------
    # Return results to main process
    # --------------------------------------------------------
    result_queue.put({
        "model_file": model_file,
        "best_valid_result": best_valid_result,
        "training_time": (training_end_time - training_start_time),
        "training_gpu_memory": training_gpu_memory,
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
    })


# ============================================================
# Testing Process
# ============================================================
def test_process(model_class, data_config_path, model_config_path, model_file, result_queue):
    import torch

    # --------------------------------------------------------
    # Config
    # --------------------------------------------------------
    config = Config(model=model_class, config_file_list=[ data_config_path, model_config_path ])

    init_seed(config['seed'], config['reproducibility'])

    # --------------------------------------------------------
    # Logger
    # 保留 test process 的 logger，
    # 这样 RecBole evaluate() 的日志可以正常输出
    # --------------------------------------------------------
    init_logger(config)
    logger = getLogger()

    logger.info(f"Testing started: {data_config_path}")

    logger.info(config)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------
    dataset = create_dataset(config)

    logger.info(dataset)

    train_data, valid_data, test_data = data_preparation(config, dataset)

    test_data.trainData_item_counter = deepcopy(train_data.dataset.item_counter)

    valid_data.trainData_item_counter = deepcopy(train_data.dataset.item_counter)

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])

    model = model_class(config, train_data.dataset).to(config['device'])

    logger.info(model)

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------
    trainer = CustomTrainer(config, model)

    # --------------------------------------------------------
    # Reset GPU peak memory
    # --------------------------------------------------------
    if config['device'].type == 'cuda':
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(config['device'])

    # --------------------------------------------------------
    # Testing
    # --------------------------------------------------------
    test_start_time = time()

    trainer.model.save_attention = True

    grouped_results = trainer.evaluate(test_data, show_progress=config["show_progress"], model_file=model_file)

    test_end_time = time()

    # --------------------------------------------------------
    # Testing peak GPU memory
    # --------------------------------------------------------
    if config['device'].type == 'cuda':
        testing_gpu_memory = (torch.cuda.max_memory_allocated(config['device']) / 1024 ** 3)
    else:
        testing_gpu_memory = 0.0

    logger.info(f"Testing finished | " f"time: " f"{test_end_time - test_start_time:.2f}s | " f"peak GPU memory: " f"{testing_gpu_memory:.2f} GB")

    logger.info(f"Test result: {grouped_results}")

    # --------------------------------------------------------
    # Return results to main process
    # --------------------------------------------------------
    result_queue.put({ "grouped_results": grouped_results, "testing_time": (test_end_time - test_start_time), "testing_gpu_memory": testing_gpu_memory })


# ============================================================
# Main Process
# ============================================================
def main(model_class, data_config_path, model_config_path):

    # ========================================================
    # 使用 spawn
    # ========================================================
    ctx = mp.get_context('spawn')

    # ========================================================
    # Training Process
    # ========================================================
    train_queue = ctx.Queue()

    train_p = ctx.Process(target=train_process, args=(model_class, data_config_path, model_config_path, train_queue))

    print(f"[MAIN] Starting training process...")

    train_p.start()
    train_p.join()

    # --------------------------------------------------------
    # Check training process
    # --------------------------------------------------------
    if train_p.exitcode != 0:
        raise RuntimeError(f"Training process failed! " f"exit code = {train_p.exitcode}")

    train_result = train_queue.get()

    model_file = train_result["model_file"]

    best_valid_result = train_result[
        "best_valid_result"
    ]

    training_time = train_result[
        "training_time"
    ]

    training_gpu_memory = train_result[
        "training_gpu_memory"
    ]

    # print(
    #     f"[MAIN] Training process finished | "
    #     f"time: {training_time:.2f}s | "
    #     f"peak GPU memory: "
    #     f"{training_gpu_memory:.2f} GB"
    # )

    # print(
    #     f"[MAIN] Best model: {model_file}"
    # )

    # print(
    #     f"[MAIN] Best valid result: "
    #     f"{best_valid_result}"
    # )

    # ========================================================
    # 此时训练进程已经完全退出
    #
    # CUDA context 已经被销毁
    # 训练进程的 GPU 显存不会带到测试进程
    # ========================================================

    # ========================================================
    # Testing Process
    # ========================================================
    test_queue = ctx.Queue()

    test_p = ctx.Process(target=test_process, args=(model_class, data_config_path, model_config_path, model_file, test_queue))

    print(f"[MAIN] Starting testing process...")

    test_p.start()
    test_p.join()

    # --------------------------------------------------------
    # Check testing process
    # --------------------------------------------------------
    if test_p.exitcode != 0:
        raise RuntimeError(f"Testing process failed! " f"exit code = {test_p.exitcode}")

    test_result = test_queue.get()

    grouped_results = test_result[
        "grouped_results"
    ]

    testing_time = test_result[
        "testing_time"
    ]

    testing_gpu_memory = test_result[
        "testing_gpu_memory"
    ]

    # print(
    #     f"[MAIN] Testing process finished | "
    #     f"time: {testing_time:.2f}s | "
    #     f"peak GPU memory: "
    #     f"{testing_gpu_memory:.2f} GB"
    # )

    # print(
    #     f"[MAIN] Test result: {grouped_results}"
    # )

    # ========================================================
    # 添加训练 / 测试时间
    # ========================================================
    metrics = (list(next(iter(grouped_results.values())).keys()) if grouped_results else [])

    grouped_results['training_time(s)'] = {
        metric: training_time
        for metric in metrics
    }

    grouped_results['testing_time(s)'] = {
        metric: testing_time
        for metric in metrics
    }

    # ========================================================
    # 添加训练 / 测试峰值 GPU 显存
    # ========================================================
    grouped_results['training_gpu_memory(G)'] = {
        metric: f"{training_gpu_memory:.2f} G"
        for metric in metrics
    }

    grouped_results['testing_gpu_memory(G)'] = {
        metric: f"{testing_gpu_memory:.2f} G"
        for metric in metrics
    }

    # 将模型参数量作为结果表中的两行指标，与该实验的评估结果对应。
    grouped_results['total_parameters'] = {
        metric: train_result['total_parameters']
        for metric in metrics
    }
    grouped_results['trainable_parameters'] = {
        metric: train_result['trainable_parameters']
        for metric in metrics
    }

    # ========================================================
    # 保存结果
    # ========================================================
    base_filename = os.path.splitext(os.path.basename(model_config_path))[0]

    experiment_name = f"{base_filename}_{Path(data_config_path).stem}"

    # 创建 results 文件夹
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    save_results_to_csv(
        grouped_results,
        row_name=experiment_name,
        base_filename=str(results_dir / base_filename)
    )

    print("[MAIN] Results saved")
    print(
        f"{'=' * 70}\n"
        f"Finished experiment: {experiment_name}\n"
        f"{'=' * 70}\n"
    )

# ============================================================
# Entry
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--model_config_file', type=str, default='TITRec.yaml')

    parser.add_argument('--data_config_file', type=str, default='beauty.yaml')

    args = parser.parse_args()

    model_class = TITRec

    model_config_file = args.model_config_file
    data_config_file = args.data_config_file

    data_config_path = os.path.join(data_config_dir, data_config_file)

    model_config_path = os.path.join(model_config_dir, model_config_file)

    main(model_class, data_config_path, model_config_path)