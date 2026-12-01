import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

from flwr.common import FitRes, Parameters, Scalar
from flwr.server.client_proxy import ClientProxy

from flwr.server.strategy.proposed import ProposedStrategy

from experiment_logger import ExperimentLogger


class ProposedWithLogging(ProposedStrategy):
    """
    Experimental wrapper around ProposedStrategy.

    ProposedStrategy:
        Implements the client-selection algorithm.

    ExperimentLogger:
        Measures and stores experiment metrics.

    This wrapper only connects the two.
    """

    def __init__(
        self,
        num_clients: int,
        log_dir: str,
        target_accuracy: float = 0.70,
        *args,
        **kwargs,
    ):
        # Guard before ExperimentLogger creates/overwrites common CSV files.
        output_dir = Path(log_dir)
        protected = (
            'round_metrics.csv', 'hardware_specs.csv',
            'selection_details.csv', 'proposed_oort_metrics.csv',
        )
        existing = [str(output_dir / name) for name in protected
                    if (output_dir / name).exists()]
        if existing:
            raise FileExistsError(
                'Refusing to overwrite experiment results: ' + ', '.join(existing)
            )

        super().__init__(*args, **kwargs)

        # Create results directory before creating additional CSV files.
        output_dir.mkdir(parents=True, exist_ok=True)

        self._selection_rows = {}
        self._special_rounds = {}
        self._shortlist_proxy_cids = []
        self._oort_snapshot = {}
        self._detail_fields = [
            'round', 'logical_cid', 'rank',
            'system_capability_score', 'novelty_score', 'combined_score',
            'in_shortlist', 'selected_for_training',
            'oort_selection_utility',
        ]
        self._special_fields = [
            'round', 'final_selector', 'num_eligible_clients',
            'num_scored_candidates', 'num_shortlisted_clients',
            'num_selected_clients', 'num_successful_clients',
            'avg_novelty_score', 'avg_capability_score',
            'avg_combined_score', 'num_exploit_clients',
            'num_explore_clients', 'oort_exploration_factor',
            'oort_preferred_duration_T', 'total_oort_stat_utility',
            'avg_oort_stat_utility', 'avg_oort_selection_utility',
        ]
        self._detail_path = output_dir / 'selection_details.csv'
        self._special_path = output_dir / 'proposed_oort_metrics.csv'
        for path, fields in (
            (self._detail_path, self._detail_fields),
            (self._special_path, self._special_fields),
        ):
            with path.open('x', newline='') as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()

        self.experiment_logger = ExperimentLogger(
            num_clients=num_clients,
            log_dir=log_dir,
            strategy_name="Proposed",
            target_accuracy=target_accuracy,
        )

    def configure_fit(
        self,
        server_round,
        parameters,
        client_manager,
    ):
        # Start timing BEFORE Proposed client profiling,
        # scoring, shortlisting, and final selection.
        self.experiment_logger.start_round(
            server_round
        )

        selected = super().configure_fit(
            server_round,
            parameters,
            client_manager,
        )

        
        # Convert selected Flower/Ray proxy CIDs
        # to logical client CIDs.
        selected_logical_cids = [
            str(
                self.proxy_to_logical_cid.get(
                    proxy_cid,
                    proxy_cid,
                )
            )
            for proxy_cid in self.selected_proxy_cids
        ]

        self.experiment_logger.record_selection(
            server_round=server_round,
            selected_client_ids=selected_logical_cids,
        )
        self._record_selection_details(server_round, selected_logical_cids)

        return selected

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ) -> Tuple[Parameters, Dict[str, Scalar]]:

        aggregated_parameters, aggregated_metrics = (
            super().aggregate_fit(
                server_round,
                results,
                failures,
            )
        )

        # -----------------------------------------------------
        # Extract common fit metrics from successful clients
        # -----------------------------------------------------

        successful_logical_cids = [
            str(cid)
            for cid in self.successful_logical_cids
        ]

        train_losses = [
            float(
                fit_res.metrics.get(
                    "train_loss",
                    0.0,
                )
            )
            for _, fit_res in results
        ]
        num_examples = [
            int(fit_res.num_examples)
            for _, fit_res in results
        ]
        num_examples = [
            int(fit_res.num_examples)
            for _, fit_res in results
        ]

        fit_durations = [
            float(
                fit_res.metrics.get(
                    "fit_duration",
                    0.0,
                )
            )
            for _, fit_res in results
        ]

        samples_per_second = [
            float(
                fit_res.metrics.get(
                    "samples_per_second",
                    0.0,
                )
            )
            for _, fit_res in results
        ]

        gpu_memory_mb = [
            float(
                fit_res.metrics.get(
                    "gpu_memory_mb",
                    0.0,
                )
            )
            for _, fit_res in results
        ]

        model_bytes = 0

        if results:
            model_bytes = int(
                results[0][1].metrics.get(
                    "model_bytes",
                    0,
                )
            )

        self.experiment_logger.record_fit_results(
            server_round=server_round,
            successful_client_ids=successful_logical_cids,
            train_losses=train_losses,
            num_examples=num_examples,
            fit_durations=fit_durations,
            samples_per_second=samples_per_second,
            gpu_memory_mb=gpu_memory_mb,
            model_bytes=model_bytes,
        )
        self._record_oort_fit_results(server_round, results)

        return (
            aggregated_parameters,
            aggregated_metrics,
        )

    def aggregate_evaluate(
        self,
        server_round,
        results,
        failures,
    ):
        loss, metrics = super().aggregate_evaluate(
            server_round,
            results,
            failures,
        )

        accuracy = (
            float(metrics.get("accuracy", 0.0))
            if metrics
            else 0.0
        )

        # Flower's aggregated distributed loss is the
        # authoritative evaluation loss.
        eval_loss = (
            float(loss)
            if loss is not None
            else 0.0
        )

        self.experiment_logger.record_evaluation(
            server_round=server_round,
            accuracy=accuracy,
            eval_loss=eval_loss,
        )

        self._flush_special_csv()
        self._print_complete_summary(server_round)
        return loss, metrics

    # Capture the actual shortlist returned by ProposedStrategy.
    def _select_top_clients_by_combined_score(
        self, server_round, candidate_clients, combined_scores
    ):
        shortlist = super()._select_top_clients_by_combined_score(
            server_round, candidate_clients, combined_scores
        )
        self._shortlist_proxy_cids = list(shortlist)
        return shortlist

    # Capture OORT selection state immediately after the real selection.
    def _select_final_clients(self, server_round, shortlist, combined_scores):
        selected = super()._select_final_clients(
            server_round, shortlist, combined_scores
        )
        self._oort_snapshot = {}
        if self.final_selector == 'oort':
            oort = self.oort_selector
            self._oort_snapshot = {
                'num_exploit_clients': int(oort.current_num_exploit),
                'num_explore_clients': int(oort.current_num_explore),
                'oort_exploration_factor': float(
                    oort.current_round_exploration_factor
                ),
                'oort_preferred_duration_T': float(oort.preferred_duration_T),
                'utility': {
                    str(self.proxy_to_logical_cid[proxy]):
                        oort.client_oort_utility.get(
                            str(self.proxy_to_logical_cid[proxy])
                        )
                    for proxy in shortlist
                },
            }
        return selected

    @staticmethod
    def _mean_or_blank(values):
        values = [float(v) for v in values
                  if v is not None and math.isfinite(float(v))]
        return sum(values) / len(values) if values else ''

    def _record_selection_details(self, server_round, selected_logical_cids):
        scores = self.combined_scores
        shortlist = set(self._shortlist_proxy_cids)
        selected = set(map(str, selected_logical_cids))
        snapshot = self._oort_snapshot
        utility = snapshot.get('utility', {})
        ranked = sorted(scores, key=lambda cid: (
            -float(scores[cid]['combined_score']), str(cid)
        ))
        rows = []
        for rank, proxy in enumerate(ranked, 1):
            info = scores[proxy]
            logical = str(self.proxy_to_logical_cid.get(proxy, proxy))
            rows.append({
                'round': server_round,
                'logical_cid': logical,
                'rank': rank,
                'system_capability_score': info.get('system_capability_score', ''),
                'novelty_score': (info.get('novelty_score')
                                  if info.get('novelty_score') is not None else ''),
                'combined_score': info['combined_score'],
                'in_shortlist': int(proxy in shortlist),
                'selected_for_training': int(logical in selected),
                'oort_selection_utility': (
                    utility.get(logical) if utility.get(logical) is not None else ''
                ),
            })
        self._selection_rows[server_round] = rows
        self._special_rounds[server_round] = {
            'round': server_round,
            'final_selector': self.final_selector,
            'num_eligible_clients': len(self.eligible_clients),
            'num_scored_candidates': len(scores),
            'num_shortlisted_clients': len(shortlist),
            'num_selected_clients': len(selected),
            'avg_novelty_score': self._mean_or_blank(
                x.get('novelty_score') for x in scores.values()
            ),
            'avg_capability_score': self._mean_or_blank(
                x.get('system_capability_score') for x in scores.values()
            ),
            'avg_combined_score': self._mean_or_blank(
                x.get('combined_score') for x in scores.values()
            ),
            'num_exploit_clients': snapshot.get('num_exploit_clients', ''),
            'num_explore_clients': snapshot.get('num_explore_clients', ''),
            'oort_exploration_factor': snapshot.get(
                'oort_exploration_factor', ''
            ),
            'oort_preferred_duration_T': snapshot.get(
                'oort_preferred_duration_T', ''
            ),
            'avg_oort_selection_utility': self._mean_or_blank(
                utility.get(cid) for cid in selected
            ),
        }

    def _record_oort_fit_results(self, server_round, results):
        row = self._special_rounds[server_round]
        row['num_successful_clients'] = len(results)
        values = [fit_res.metrics.get('oort_stat_utility')
                  for _, fit_res in results]
        if self.final_selector == 'oort' and any(v is None for v in values):
            raise ValueError('OORT statistical utility missing from fit result')
        present = [float(v) for v in values if v is not None]
        row['total_oort_stat_utility'] = sum(present) if present else ''
        row['avg_oort_stat_utility'] = self._mean_or_blank(present)

    @staticmethod
    def _write_csv_atomically(path, fields, rows):
        # Never touch an unrelated file. This class owns these paths.
        import os
        import tempfile
        fd, tmp = tempfile.mkstemp(
            prefix='.proposed_log_', dir=str(path.parent), text=True
        )
        try:
            with os.fdopen(fd, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _flush_special_csv(self):
        rounds = sorted(self._special_rounds)
        self._write_csv_atomically(
            self._special_path, self._special_fields,
            [self._special_rounds[r] for r in rounds]
        )
        self._write_csv_atomically(
            self._detail_path, self._detail_fields,
            [item for r in sorted(self._selection_rows)
             for item in self._selection_rows[r]]
        )

    def _print_complete_summary(self, server_round):
        common = self.experiment_logger.round_data.get(server_round, {})
        special = self._special_rounds.get(server_round, {})
        print('\n' + '=' * 60)
        print(f'[ROUND {server_round}] COMPLETE METRICS SUMMARY')
        print('=' * 60)
        for key in (
            'selected_clients', 'successful_clients',
            'num_selected_clients', 'num_successful_clients',
            'avg_train_loss', 'avg_accuracy', 'avg_eval_loss',
            'round_duration_sec', 'avg_fit_duration_sec',
            'total_fit_duration_sec', 'avg_samples_per_second',
            'avg_gpu_memory_mb', 'model_bytes', 'download_bytes',
            'upload_bytes', 'total_transmitted_bytes',
            'total_transmitted_mb', 'jain_fairness',
            'participation_std', 'min_participation',
            'max_participation', 'converged', 'time_to_target_sec',
        ):
            print(f'  {key}: {common.get(key, "")}')
        print('--- Proposed / OORT ---')
        for key in self._special_fields:
            if key != 'round':
                print(f'  {key}: {special.get(key, "")}')
        print('=' * 60 + '\n')
