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

from flwr.server.strategy.OORT import OORT

class OORTWithClientLogging(_LoggingMixin, OORT):
    def __init__(self, num_clients, log_dir="results", target_accuracy=0.70, *args, **kwargs):
        super().__init__(num_clients=num_clients, *args, **kwargs)
        self._init_logging(num_clients, log_dir, "Oort", target_accuracy)

    def _specific_metrics(self, server_round, results):
        selected_proxies = list(self._logging_selected.get(server_round, {}))
        utilities = [float(self.client_oort_utility.get(p, 0.0)) for p in selected_proxies]
        stat_utilities = [float(r.metrics["oort_stat_utility"]) for _, r in results if "oort_stat_utility" in r.metrics]
        return {
            "num_exploit_clients": int(self.current_num_exploit),
            "num_explore_clients": int(self.current_num_explore),
            "oort_exploration_factor": float(self.current_round_exploration_factor),
            "oort_preferred_duration_T": float(self.preferred_duration_T),
            "avg_oort_utility": float(np.mean(utilities)) if utilities else 0.0,
            "total_oort_stat_utility": float(sum(stat_utilities)),
        }
