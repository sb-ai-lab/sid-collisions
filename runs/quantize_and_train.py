"""Combined pipeline: quantize embeddings into semantic IDs and train a sequential recommender.

Runs quantization and training in a single process, passing the prepared semantic IDs in
memory (no intermediate save). All metrics — both quantization quality and training/eval —
are logged to a single experiment.
"""

import logging
import os

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from runs._resolvers import register_resolvers
from runs.quantize import (evaluate_sids, fit_quantizer, generate_sids,
                           load_categories, load_embeddings)
from runs.train import (create_dataloaders, create_model, evaluate, predict,
                        prepare_data, training)
from src.preprocess.splits import last_item_split
from src.run_utils import fix_seeds, log_peak_memory_stats, reset_peak_memory_stats
from src.trackers import ExperimentTracker


register_resolvers()


@hydra.main(version_base=None, config_path="config", config_name="quantize_and_train")
def main(config: DictConfig):

    print(OmegaConf.to_yaml(config, resolve=True))

    if hasattr(config, "cuda_visible_devices"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(config.cuda_visible_devices)

    reset_peak_memory_stats()

    experiment: ExperimentTracker = instantiate(config.experiment_tracker)
    experiment.log_config(config)
    logging.info(f"Started experiment {experiment.experiment_id}.")

    fix_seeds(config.random_state)

    semantic_ids = run_quantization(config, experiment)
    metrics_val = run_training(config, experiment, semantic_ids)

    log_peak_memory_stats(experiment)
    experiment.finalize()

    if metrics_val is not None:
        return metrics_val[config.optimize_metric]


def run_quantization(config: DictConfig, experiment: ExperimentTracker):

    X = load_embeddings(config.quantization)
    categories = load_categories(
        config.quantization, config.dataset, num_embedding_rows=X.shape[0]
    )
    quantizer = fit_quantizer(X, config, experiment)
    semantics_mapping, raw_sids, sids, collision_codebook_size = generate_sids(
        X, quantizer, config.quantization, experiment
    )
    evaluate_sids(
        raw_sids, X, quantizer, collision_codebook_size, config.quantization, experiment,
        categories=categories,
    )

    return sids


def run_training(config: DictConfig, experiment: ExperimentTracker, semantic_ids: torch.Tensor):

    data, item_count, semantic_ids = prepare_data(config, semantic_ids=semantic_ids)
    train_loader, eval_loader = create_dataloaders(data["train"], data["validation"], config, semantic_ids)

    model = create_model(config, item_count, semantic_ids)
    trainer, seqrec_module = training(model, train_loader, eval_loader, config, experiment, semantic_ids)

    metrics_val = None
    if config.calc_val_metrics:
        validation_input, validation_target = last_item_split(data["validation"])
        recs_val = predict(trainer, seqrec_module, validation_input, config, experiment, semantic_ids, prefix="val")
        metrics_val = evaluate(recs_val, validation_target, data["train"], experiment, config, prefix="val")

    if config.calc_test_metrics:
        test_input, test_target = data["test_input"], data["test_target"]
        recs_test = predict(trainer, seqrec_module, test_input, config, experiment, semantic_ids, prefix="test")
        metrics_test = evaluate(recs_test, test_target, data["train"], experiment, config, prefix="test")

    return metrics_val


if __name__ == "__main__":

    main()
