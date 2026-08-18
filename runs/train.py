"""Train and evaluate sequential recommender from Hydra config.
"""

import os
import time
import inspect

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate, get_class
from omegaconf import DictConfig
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from src.datasets import PaddingCollateFn
from src.metrics import Evaluator
from src.postprocess import preds2recs
from src.preprocess.data_stats import base_stats
from src.run_utils import count_parameters
from src.trackers import ExperimentTracker


def prepare_data(config: DictConfig, semantic_ids=None):

    seq_rec_data_path = os.getenv("SEQ_REC_DATA_PATH")
    data_path = os.path.join(seq_rec_data_path, 'split', config.dataset.name, config.split_name)

    data = {}
    for subset in ("train", "validation", "test_input", "test_target"):
        subset_path = os.path.join(data_path, f'{subset}.parquet')
        data[subset] = pd.read_parquet(subset_path)

        if config.item_id_offset is not None:
            data[subset].item_id += config.item_id_offset

        print(f'{subset} shape', data[subset].shape)
        print(f'{subset} stats\n', base_stats(data[subset], extended=False))

    if semantic_ids is not None:
        item_count = int(semantic_ids.max())
    else:
        item_count = data['train'].item_id.max()

    print(f'Item count: {item_count}')

    return data, item_count, semantic_ids


def create_dataloaders(train, validation, config, semantic_ids=None):

    validation_size = config.dataloader.validation_size
    validation_users = validation.user_id.unique()
    if validation_size and (validation_size < len(validation_users)):
        validation_users = np.random.choice(validation_users, size=validation_size, replace=False)
        validation = validation[validation.user_id.isin(validation_users)]
        print(f'validation-it-training stats', base_stats(validation, extended=False))

    extra_kwargs = {'semantic_ids': semantic_ids} if semantic_ids is not None else {}

    train_kwargs = filter_kwargs(config.dataset_params.train_dataset._target_, **extra_kwargs)
    train_dataset = instantiate(config.dataset_params.train_dataset, df=train, random_state=int(config.random_state), **train_kwargs)

    eval_kwargs = filter_kwargs(config.dataset_params.predict_dataset._target_, **extra_kwargs)
    eval_dataset = instantiate(config.dataset_params.predict_dataset, df=validation, validation_mode=True, **eval_kwargs)

    left_padding = getattr(config.model, "left_padding", False)
    train_loader = DataLoader(train_dataset, batch_size=config.dataloader.batch_size,
                              shuffle=True, num_workers=config.dataloader.num_workers,
                              collate_fn=PaddingCollateFn(left_padding=left_padding))
    eval_loader = DataLoader(eval_dataset, batch_size=config.dataloader.test_batch_size,
                             shuffle=False, num_workers=config.dataloader.num_workers,
                             collate_fn=PaddingCollateFn(left_padding=left_padding))

    return train_loader, eval_loader


def create_model(config, item_count, semantic_ids=None):

    kwargs = {}
    if hasattr(config.model, "vocab_size_field") and config.model.vocab_size_field is not None:
        kwargs[str(config.model.vocab_size_field)] = item_count + 1

    if semantic_ids is not None:
        kwargs['semantic_ids'] = semantic_ids

    model_node = config.model.specification if hasattr(config.model, "specification") else config.model
    kwargs = filter_kwargs(model_node._target_, **kwargs)
    model = instantiate(model_node, **kwargs)

    if config.compile:
        model = torch.compile(model)
        if hasattr(model, "_forward_with_kv_cache"):
            model._forward_with_kv_cache = torch.compile(model._forward_with_kv_cache, dynamic=True)

    return model


def training(model, train_loader, eval_loader, config, experiment: ExperimentTracker, semantic_ids=None):

    extra_kwargs = {'semantic_ids': semantic_ids} if semantic_ids is not None else {}
    extra_kwargs = filter_kwargs(config.seqrec_module._target_, **extra_kwargs)
    seqrec_module = instantiate(config.seqrec_module, model=model, **extra_kwargs)

    total_params, trainable_params = count_parameters(seqrec_module)
    print(f"Total parameters: {total_params:,} (trainable: {trainable_params:,})")
    experiment.log_scalar("num_params_total", total_params)
    experiment.log_scalar("num_params_trainable", trainable_params)

    model_checkpoint = hydra.utils.instantiate(
        config.model_checkpoint,
        dirpath=os.path.join(config.checkpoint_dir, experiment.experiment_id),
    )
    callbacks = hydra.utils.instantiate(config.callbacks)
    callbacks.append(model_checkpoint)

    trainer = hydra.utils.instantiate(config.trainer, callbacks=callbacks)

    start_time = time.time()
    try:
        trainer.fit(model=seqrec_module,
                    train_dataloaders=train_loader,
                    val_dataloaders=eval_loader)
    except RuntimeError as e:
        remove_best_checkpoint_if_cuda_oom(e, model_checkpoint)
        raise
    finally:
        finalize_training_checkpoint(trainer, seqrec_module, model_checkpoint, experiment)

    training_time = time.time() - start_time
    print('Training time', training_time)
    experiment.log_scalar('training_time', training_time)

    return trainer, seqrec_module


def remove_best_checkpoint_if_cuda_oom(error: RuntimeError, model_checkpoint: ModelCheckpoint):

    if "CUDA out of memory" not in str(error):
        return
    path = model_checkpoint.best_model_path
    if path and os.path.exists(path):
        os.remove(path)
        print(f"Removed checkpoint due to CUDA OOM error: {path}")


def finalize_training_checkpoint(trainer, seqrec_module, model_checkpoint: ModelCheckpoint,
                                 experiment: ExperimentTracker) -> None:

    if getattr(trainer, "interrupted", False):
        print("Detected interruption of training. Removed checkpoint.")
        os.remove(model_checkpoint.best_model_path)
        return

    checkpoint = torch.load(model_checkpoint.best_model_path)
    seqrec_module.load_state_dict(checkpoint["state_dict"])
    best_epoch = checkpoint["epoch"]
    print(f"Model best epoch: {best_epoch}")
    experiment.log_scalar("num_best_epochs", best_epoch)
    print(f"Loaded checkpoint from: {model_checkpoint.best_model_path}")


def predict(trainer, seqrec_module, data, config, experiment: ExperimentTracker,
            semantic_ids=None, prefix='test'):

    start_time = time.time()

    extra_kwargs = {'semantic_ids': semantic_ids} if semantic_ids is not None else {}
    extra_kwargs = filter_kwargs(config.dataset_params.predict_dataset._target_, **extra_kwargs)
    predict_dataset = instantiate(config.dataset_params.predict_dataset, df=data, validation_mode=False, **extra_kwargs)

    left_padding = getattr(config.model, "left_padding", False)
    predict_loader = DataLoader(
        predict_dataset, shuffle=False,
        collate_fn=PaddingCollateFn(left_padding=left_padding),
        batch_size=config.dataloader.test_batch_size,
        num_workers=config.dataloader.num_workers)

    seqrec_module.predict_top_k = max(config.evaluator.top_k)
    preds = trainer.predict(model=seqrec_module, dataloaders=predict_loader)

    recs = preds2recs(preds)
    print('recs shape', recs.shape)
    predict_time = time.time() - start_time
    print(f"{prefix} prediction time", predict_time)

    experiment.log_scalar(f"{prefix}_predict_time", predict_time)
    if config[f"save_{prefix}_predictions"]:
        experiment.log_artifact(f"{prefix}_pred.csv", recs)

    return recs


def evaluate(recs, test, train, experiment: ExperimentTracker, config, prefix='test'):

    start_time = time.time()
    evaluator = Evaluator(metrics=list(config.evaluator.metrics),
                            top_k=list(config.evaluator.top_k),
                            polars_metrics=config.evaluator.polars_metrics)

    metrics_dict = evaluator.compute_metrics(test, recs, train)
    metrics_dict = {prefix + '_' + key: value for key, value in metrics_dict.items()}
    print('metrics\n', metrics_dict)

    for key, value in metrics_dict.items():
        experiment.log_scalar(key, value)

    metrics_df = pd.Series(metrics_dict).to_frame().reset_index()
    metrics_df.columns = ['metric_name', 'metric_value']
    experiment.log_table(df=metrics_df, title=f'{prefix}_metrics', series='dataframe')
    experiment.log_artifact(f'{prefix}_metrics', metrics_df)

    eval_time = time.time() - start_time
    print(f"{prefix} evaluation time", eval_time)
    experiment.log_scalar(f"{prefix}_eval_time", eval_time)

    return metrics_dict


def filter_kwargs(target_str: str, **kwargs):
    """Leave in kwargs only arguments from __init__ of target class."""
    target_class = get_class(target_str)
    sig = inspect.signature(target_class)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}
