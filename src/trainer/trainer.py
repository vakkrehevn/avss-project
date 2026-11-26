from src.metrics.prepare import prepare_metrics
from src.metrics.sdr import SDR
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()

        outputs = self.model(**batch)
        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        if self.is_train:
            batch["loss"].backward()  # sum of all losses is always called loss
            self._clip_grad_norm()
            self.optimizer.step()

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item(), n=len(batch["lengths"]))

        prepare_metrics(
            batch, compute_sdr=any(isinstance(m, SDR) for m in metric_funcs)
        )
        for met in metric_funcs:
            metrics.update(met.name, met(**batch), n=len(batch["lengths"]))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        sample_rate = self.config.sample_rate
        num_examples = min(
            self.config.writer.get("num_audio", 1), len(batch["lengths"])
        )
        for i in range(num_examples):
            length = int(batch["lengths"][i])
            self.writer.add_audio(
                f"mix_{i}", batch["mix"][i, :length], sample_rate=sample_rate
            )
            for source_idx in range(batch["sources"].shape[1]):
                self.writer.add_audio(
                    f"target_{i}_{source_idx}",
                    batch["sources"][i, source_idx, :length],
                    sample_rate=sample_rate,
                )
                self.writer.add_audio(
                    f"prediction_{i}_{source_idx}",
                    batch["reodered_predictions"][i, source_idx, :length],
                    sample_rate=sample_rate,
                )
