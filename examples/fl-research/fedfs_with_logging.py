"""Shared logging integration. Does not modify base strategy selection/aggregation."""
import time
import numpy as np
from flwr.common import GetPropertiesIns
from experiment_logger import ExperimentLogger

class _LoggingMixin:
    def _init_logging(self, num_clients, log_dir, strategy_name, target_accuracy):
        self.experiment_logger = ExperimentLogger(num_clients=num_clients, log_dir=log_dir,
            strategy_name=strategy_name, target_accuracy=target_accuracy)
        self._logging_selected = {}
        self._logical_id_by_proxy = {}

    def _logical_id(self, client, server_round):
        proxy_id = str(client.cid)
        # Resolve from the actual client, never assume Flower proxy IDs equal partition IDs.
        response = client.get_properties(
            ins=GetPropertiesIns(config={"enable_proposed_profile": False}),
            timeout=60.0, group_id=server_round)
        if "cid" not in response.properties:
            raise RuntimeError(f"Client {proxy_id} did not provide logical cid")
        logical = str(int(response.properties["cid"]))
        previous = self._logical_id_by_proxy.get(proxy_id)
        if previous is not None and previous != logical:
            raise RuntimeError(f"Proxy {proxy_id} changed logical cid: {previous} -> {logical}")
        self._logical_id_by_proxy[proxy_id] = logical
        return logical

    def configure_fit(self, server_round, parameters, client_manager):
        logger = self.experiment_logger
        logger.start_round(server_round)
        started = time.perf_counter()
        selected = super().configure_fit(server_round, parameters, client_manager)
        logger.record_selection_duration(server_round, time.perf_counter() - started)
        ids = [self._logical_id(client, server_round) for client, _ in selected]
        logger.record_selection(server_round, ids)
        self._logging_selected[server_round] = {str(client.cid): logical for (client, _), logical in zip(selected, ids)}
        print(f"[UNIFIED LOGGING][ROUND {server_round}] selected logical IDs: {ids}")
        return selected

    def aggregate_fit(self, server_round, results, failures):
        # Preserve all algorithm-specific aggregation and feedback first.
        aggregated = super().aggregate_fit(server_round, results, failures)
        logger = self.experiment_logger
        mapping = self._logging_selected.get(server_round, {})
        ids = []
        for client, fit_res in results:
            proxy = str(client.cid)
            if proxy not in mapping:
                raise RuntimeError(f"Result from unselected proxy {proxy}")
            logical = mapping[proxy]
            reported = fit_res.metrics.get("cid")
            if reported is not None and str(int(reported)) != logical:
                raise RuntimeError(f"Logical cid mismatch for proxy {proxy}: {reported} != {logical}")
            ids.append(logical)
        def metric(name):
            return [float(r.metrics.get(name, 0.0)) for _, r in results]
        model_bytes = int(results[0][1].metrics.get("model_bytes", 0)) if results else 0
        logger.record_fit_results(server_round, ids, metric("train_loss"),
            [int(r.num_examples) for _, r in results], metric("fit_duration"),
            metric("samples_per_second"), metric("gpu_memory_mb"), model_bytes)
        logger.record_strategy_metrics(server_round, self._specific_metrics(server_round, results))
        # Preserve the aggregate_fit return values unchanged.
        return aggregated

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        # Never silently fabricate zero accuracy or loss when evaluation is absent.
        if loss is not None and metrics and "accuracy" in metrics:
            self.experiment_logger.record_evaluation(server_round,
                float(metrics["accuracy"]), float(loss))
        else:
            self.experiment_logger._write_all_rounds()
            print(f"[UNIFIED LOGGING] Round {server_round}: evaluation unavailable; blank evaluation metrics")
        return loss, metrics

from flwr.server.strategy import FedFS

class FedFSWithClientLogging(_LoggingMixin, FedFS):
    def __init__(self, num_clients, log_dir="results", target_accuracy=0.70,
                 r_fast=1, r_slow=1, delta_fast=90.0, delta_slow=180.0,
                 epsilon=0.05, *args, **kwargs):
        super().__init__(r_fast=r_fast, r_slow=r_slow, delta_fast=delta_fast,
                         delta_slow=delta_slow, epsilon=epsilon, *args, **kwargs)
        self.num_clients = num_clients
        self._init_logging(num_clients, log_dir, "FedFS", target_accuracy)

    def _specific_metrics(self, server_round, results):
        def values(key):
            return [float(r.metrics.get(key, 0.0)) for _, r in results]
        ratios = values("work_ratio")
        return {
            "fedfs_round_type": str(self._fedfs_round_type(server_round)),
            "fit_deadline_sec": float(self._fedfs_deadline(server_round)),
            "avg_work_ratio": float(np.mean(ratios)) if ratios else 0.0,
            "total_actual_work": float(sum(values("num_examples"))),
            "total_max_possible_work": float(sum(values("max_possible_examples"))),
            "num_partial_clients": sum(bool(r.metrics.get("stopped_by_deadline", False)) for _, r in results),
        }
