"""
Job performance model module

Provides model training (initial and incremental) and prediction for
individual job execution times using the Extended Ernest white-box model.
"""
import pickle
import re
from typing import Dict, List, Any, Optional
from collections import defaultdict
import numpy as np

from .utils import calculate_execution_time, parse_iso8601_time, parse_file_size


# Unique physical operator types from Spark execution plans
UNIQUE_NODE_TYPES = [
    "AQEShuffleRead",
    "AdaptiveSparkPlan",
    "BroadcastExchange",
    "BroadcastHashJoin",
    "BroadcastNestedLoopJoin",
    "Exchange",
    "Expand",
    "Filter",
    "HashAggregate",
    "LocalTableScan",
    "Project",
    "ReusedExchange",
    "Scan csv",
    "Sort",
    "SortMergeJoin",
    "Subquery",
    "TakeOrderedAndProject",
    "Union",
    "Window",
    "WindowGroupLimit"
]


class JobPerformanceModel:
    """Job performance model for training and predicting job execution times."""

    def __init__(self, normalize_params: bool = True, alpha: float = 0):
        """
        Initialize the job performance model.

        Args:
            normalize_params: Whether to L1-normalize model parameters before
                aggregation into the knowledge base (default: True).
                When enabled, each parameter vector is divided by its L1 norm
                to retain only proportional relationships among overhead components.
            alpha: Concurrency-dependent resource efficiency exponent (default: 0).
                Controls effective resource estimation via η = n_concurrent^α.
                Effective resource = machines_queue / n_concurrent^(1-α).
                When α=0, effective resources equal machines_queue / n_concurrent.
        """
        # Per-job execution records
        self.job_records: Dict[str, List[Dict[str, Any]]] = {}
        # Per-job fitted model parameters
        self.job_models: Dict[str, Any] = {}
        # Job IDs whose models were obtained by regression fitting (used for retrieval)
        self.fitted_models_cache: set = set()
        # Processed round IDs to avoid duplicate processing
        self.processed_rounds: set = set()
        # Cached parameter prediction model (scaler + predictor) for cold-start complement
        self.param_prediction_cache: Optional[Dict[str, Any]] = None
        # Whether to normalize model parameters in the knowledge base
        self.normalize_params: bool = normalize_params
        # Concurrency-dependent resource efficiency exponent
        self.alpha: float = alpha
        # Imported desensitized knowledge batches from external sources;
        # each batch is a dict with 'features', 'mean_params', 'var_params' as 2-D arrays
        self.imported_knowledge: List[Dict[str, np.ndarray]] = []

    @classmethod
    def train(cls, execution_records: List[Dict],
              normalize_params: bool = True,
              alpha: float = 0) -> 'JobPerformanceModel':
        """
        Train a job performance model from scratch.

        Args:
            execution_records: List of multi-round execution records
            normalize_params: Whether to L1-normalize model parameters in
                the knowledge base (default: True)
            alpha: Concurrency-dependent resource efficiency exponent (default: 0)

        Returns:
            A trained model instance

        Raises:
            ValueError: Missing required fields in input data
            NotImplementedError: Multi-queue scenarios are not supported
        """
        model = cls(normalize_params=normalize_params, alpha=alpha)
        return model.incremental_train(execution_records)

    def incremental_train(self, execution_records: List[Dict]) -> 'JobPerformanceModel':
        """
        Incrementally train the job performance model.

        Steps:
        1. Parse execution records, extract key information (execution time, max CU,
           concurrent job count, input data volume, plan features), and organize by job.
        2. For jobs with multiple records, fit the performance model via regression.
           For jobs with only one record, retrieve similar queries from the model cache
           and aggregate their parameters via KNN.

        Args:
            execution_records: List of multi-round execution records

        Returns:
            self - the updated model instance

        Raises:
            ValueError: Missing required fields in input data
            NotImplementedError: Multi-queue scenarios are not supported
        """
        # Step 1: Parse execution records and organize by job
        parsed_records = self._parse_execution_records(execution_records)

        # Step 2: First pass - fit models for jobs with multiple records
        fitted_jobs = []
        single_record_jobs = []
        for job_id, records in parsed_records.items():
            # Merge new records into existing ones
            if job_id not in self.job_records:
                self.job_records[job_id] = []
            self.job_records[job_id].extend(records)

            total_records = len(self.job_records[job_id])

            if total_records > 1:
                # Multiple records: fit performance model
                self._fit_job_model(job_id)
                fitted_jobs.append(job_id)
            elif total_records == 1:
                # Single record: defer to second pass
                single_record_jobs.append(job_id)

        # Retrain parameter prediction models if any fitted models were updated
        if fitted_jobs:
            self._train_param_prediction_models()

        # Step 3: Second pass - complement models for single-record jobs
        for job_id in single_record_jobs:
            self._complement_job_model_from_cache(job_id)

        return self

    def _parse_execution_records(
        self,
        execution_records: List[Dict]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Parse execution records, extract key information, and organize by job.

        For each job execution record, extracts:
        - Execution time (seconds)
        - Queue max CU count
        - Average concurrent job count
        - Total input data volume (from execution plan)
        - Plan features (desensitized operator input row ratios)

        Args:
            execution_records: List of multi-round execution records

        Returns:
            Dict mapping job_id to list of parsed records

        Raises:
            ValueError: Missing required fields in input data
            NotImplementedError: Multi-queue data provided
        """
        job_records_by_id = defaultdict(list)

        for round_record in execution_records:
            if 'round_id' not in round_record:
                raise ValueError("Input data missing required field: round_id")
            if 'cu_config' not in round_record:
                raise ValueError("Input data missing required field: cu_config")
            if 'jobs' not in round_record:
                raise ValueError("Input data missing required field: jobs")

            round_id = round_record['round_id']

            # Skip already processed rounds
            if round_id in self.processed_rounds:
                continue

            cu_config = round_record['cu_config']
            jobs = round_record['jobs']

            if len(cu_config) > 1:
                raise NotImplementedError("Only single-queue scenarios are supported; multi-queue config provided")

            queue_name = list(cu_config.keys())[0]
            max_cu = cu_config[queue_name]

            jobs_info = self._parse_jobs_in_round(
                jobs=jobs,
                round_id=round_id,
                queue_name=queue_name,
                max_cu=max_cu
            )

            for job_info in jobs_info:
                job_id = job_info['job_id']
                job_records_by_id[job_id].append(job_info)

            self.processed_rounds.add(round_id)

        return dict(job_records_by_id)

    def _parse_jobs_in_round(
        self,
        jobs: List[Dict],
        round_id: str,
        queue_name: str,
        max_cu: int
    ) -> List[Dict[str, Any]]:
        """
        Parse all jobs within a single execution round.

        Args:
            jobs: List of jobs in this round
            round_id: Round identifier
            queue_name: Queue name
            max_cu: Maximum CU count for the queue

        Returns:
            List of parsed job information dicts

        Raises:
            ValueError: Job data missing required fields
        """
        jobs_info = []

        # Compute average concurrent job count for each job
        job_overlaps = self._calculate_concurrent_jobs(jobs)

        for job in jobs:
            required_fields = ['job_id', 'queue', 'start_time', 'end_time', 'plan']
            for field in required_fields:
                if field not in job:
                    raise ValueError(f"Job data missing required field: {field}")

            job_id = job['job_id']
            queue = job['queue']
            start_time_str = job['start_time']
            end_time_str = job['end_time']
            plan = job['plan']

            if queue != queue_name:
                raise ValueError(f"Job queue {queue} does not match config queue {queue_name}")

            execution_time = calculate_execution_time(start_time_str, end_time_str)

            # Extract plan features and input data volume in a single pass
            plan_result = self._extract_plan_features_and_volume(plan)
            plan_features = plan_result['features']
            input_data_volume = plan_result['volume']

            concurrent_jobs = job_overlaps.get(job_id, 1.0)

            job_info = {
                'job_id': job_id,
                'execution_time': execution_time,
                'max_cu': max_cu,
                'concurrent_jobs': concurrent_jobs,
                'input_data_volume': input_data_volume,
                'plan_features': plan_features,
                'round_id': round_id,
                'queue': queue,
                'start_time': start_time_str,
                'end_time': end_time_str,
                'plan': plan
            }

            jobs_info.append(job_info)

        return jobs_info

    def _calculate_concurrent_jobs(self, jobs: List[Dict]) -> Dict[str, float]:
        """
        Calculate the average number of concurrent jobs during each job's execution.

        Uses cumulative overlap duration: for each job, sums the overlap duration
        with all other jobs (including itself), then divides by the job's own duration.

        Args:
            jobs: List of jobs

        Returns:
            Dict mapping job_id to average concurrent job count
        """
        job_concurrency = {}

        # Pre-parse all job times
        job_times = {}
        for job in jobs:
            job_id = job['job_id']
            start_time = parse_iso8601_time(job['start_time'])
            end_time = parse_iso8601_time(job['end_time'])
            job_times[job_id] = (start_time, end_time)

        for job in jobs:
            job_id = job['job_id']
            start_time, end_time = job_times[job_id]

            if start_time >= end_time:
                job_concurrency[job_id] = 1.0
                continue

            job_duration = (end_time - start_time).total_seconds()

            # Sum overlap durations with all jobs
            total_overlap_duration = 0.0

            for other_job in jobs:
                other_job_id = other_job['job_id']
                other_start, other_end = job_times[other_job_id]

                overlap_start = max(start_time, other_start)
                overlap_end = min(end_time, other_end)

                if overlap_start < overlap_end:
                    overlap_duration = (overlap_end - overlap_start).total_seconds()
                    total_overlap_duration += overlap_duration

            # Average concurrency = total overlap duration / job duration
            if job_duration > 0:
                avg_concurrency = total_overlap_duration / job_duration
            else:
                avg_concurrency = 1.0

            job_concurrency[job_id] = avg_concurrency

        return job_concurrency

    def _extract_plan_features_and_volume(self, plan: Dict) -> Dict[str, Any]:
        """
        Extract desensitized features and total input data volume from the execution plan.

        Traverses all plan nodes once to simultaneously extract operator-level statistics
        (for desensitized feature vectors) and total read size (for data volume).

        Args:
            plan: Execution plan dict (must contain a 'nodes' field)

        Returns:
            Dict with 'features' (numpy array) and 'volume' (float, in GiB)
        """
        nodes = plan.get('nodes', [])

        if not nodes:
            return {
                'features': np.zeros(len(UNIQUE_NODE_TYPES), dtype=np.float64),
                'volume': 0.0
            }

        features_data = {
            'node_type_counts': defaultdict(int),
            'node_type_input_rows': defaultdict(int),
            'node_type_output_rows': defaultdict(int),
            'node_type_scan_file_size_mib': defaultdict(float)
        }

        total_read_size_gib = 0.0

        for node in nodes:
            title = node.get('title', '')
            contents = node.get('contents', '')

            # Normalize title
            if title.startswith('Scan csv '):
                title = 'Scan csv'
            if title.endswith('(skew=true)'):
                title = title[:-len('(skew=true)')]

            features_data['node_type_counts'][title] += 1

            # Parse contents to extract row counts and file sizes
            if contents:
                lines = contents.split('\n')
                output_rows = None
                file_size_mib = None

                for i, line in enumerate(lines):
                    line = line.strip()

                    if line.startswith('number of output rows:'):
                        rows_str = line.split(':', 1)[1].strip().replace(',', '')
                        output_rows = int(rows_str)

                    elif line.startswith('size of files read:'):
                        size_str = line.split(':', 1)[1].strip()
                        if size_str:
                            size_gib = parse_file_size(size_str, 'GiB')
                            total_read_size_gib += size_gib
                            file_size_mib = parse_file_size(size_str, 'MiB')

                    # Alternative file size format
                    elif line.startswith('size of files read total'):
                        if i + 1 < len(lines):
                            next_line = lines[i + 1].strip()
                            pattern = r'(\d+(?:\.\d+)?)\s*([A-Za-z]+)'
                            match = re.match(pattern, next_line)
                            if match:
                                size_str = match.group(0)
                                size_gib = parse_file_size(size_str, 'GiB')
                                total_read_size_gib += size_gib
                                file_size_mib = parse_file_size(size_str, 'MiB')

                if output_rows is not None:
                    features_data['node_type_output_rows'][title] += output_rows
                    if 'Scan' in title:
                        features_data['node_type_input_rows'][title] += output_rows
                    else:
                        features_data['node_type_input_rows'][title] += output_rows

                if 'Scan' in title and file_size_mib is not None:
                    features_data['node_type_scan_file_size_mib'][title] += file_size_mib

        plan_features_dict = {
            'total_node_type_counts': dict(features_data['node_type_counts']),
            'total_node_type_input_rows': dict(features_data['node_type_input_rows']),
            'total_node_type_output_rows': dict(features_data['node_type_output_rows']),
            'total_node_type_scan_file_size_mib': dict(features_data['node_type_scan_file_size_mib'])
        }

        features = self._extract_flattened_features(plan_features_dict, UNIQUE_NODE_TYPES)

        return {
            'features': features,
            'volume': total_read_size_gib if total_read_size_gib > 0 else 0.0
        }

    def _fit_job_model(self, job_id: str, lasso_alpha: float = 0.01):
        """
        Fit a mean-variance performance model for a job with multiple execution records.

        Uses Lasso regression for both the mean model (predicting execution time)
        and the variance model (predicting log-squared residuals).

        Args:
            job_id: Job identifier
            lasso_alpha: Lasso regularization parameter (default: 0.01)
        """
        records = self.job_records[job_id]

        if len(records) < 2:
            return

        # Extract training data
        execution_times = []
        cores_list = []
        parallelisms_list = []
        data_scales_list = []

        for record in records:
            execution_times.append(record['execution_time'])
            cores_list.append(record['max_cu'])
            parallelisms_list.append(record['concurrent_jobs'])
            data_scales_list.append(record['input_data_volume'])

        execution_times = np.array(execution_times)
        cores = np.array(cores_list)
        parallelisms = np.array(parallelisms_list)
        data_scales = np.array(data_scales_list)

        # Build feature matrix
        A_train = self._build_feature_matrix(cores, parallelisms, data_scales)

        # Fit mean model (Lasso)
        try:
            from sklearn.linear_model import Lasso
        except ImportError:
            raise ImportError("scikit-learn is required for model training. Run: pip install scikit-learn")

        mean_regressor = Lasso(alpha=lasso_alpha, fit_intercept=True, positive=True, max_iter=10000)
        mean_regressor.fit(A_train, execution_times)

        # Fit variance model on log-squared residuals
        predicted_mean = mean_regressor.predict(A_train)
        residuals = execution_times - predicted_mean
        variance_targets = residuals ** 2
        variance_targets = np.maximum(variance_targets, 1e-10)
        log_variance_targets = np.log(variance_targets)

        # Transform features for variance model (log of squared features)
        A_train_extended = A_train.copy()
        A_train_extended[:, 1:] = np.log(np.maximum(A_train[:, 1:], 1e-10) ** 2)

        variance_regressor = Lasso(alpha=lasso_alpha, fit_intercept=True, positive=True, max_iter=10000)
        variance_regressor.fit(A_train_extended, log_variance_targets)

        # Save model
        self.job_models[job_id] = {
            'mean_model': mean_regressor,
            'variance_model': variance_regressor,
            'n_records': len(records),
            'source': 'fitted'
        }

        self.fitted_models_cache.add(job_id)

    def _build_feature_matrix(self, cores: np.ndarray, parallelisms: np.ndarray,
                             data_scales: np.ndarray) -> np.ndarray:
        """
        Build the Extended Ernest feature matrix with effective resource estimation.

        Features include terms modeling constant overhead, parallel computation,
        communication overhead, and data-scale-dependent patterns.

        Args:
            cores: CU count array
            parallelisms: Average concurrency array
            data_scales: Data scale array (GiB)

        Returns:
            Feature matrix
        """
        cores = np.array(cores)
        parallelisms = np.array(parallelisms)
        data_scales = np.array(data_scales)

        # Prevent division by zero
        parallelisms = np.maximum(parallelisms, 1e-6)

        # Effective resource estimation: cores / n_concurrent^(1-α)
        normalized_cores = cores / (parallelisms ** (1 - self.alpha))

        normalized_cores = np.maximum(normalized_cores, 1e-10)
        data_scales = np.maximum(data_scales, 1e-10)

        # Build feature matrix
        A = np.column_stack([
            np.ones_like(cores),                                              # theta_0: constant overhead
            data_scales / normalized_cores,                                   # theta_1: data_scale / effective_machines
            np.log(normalized_cores),                                         # theta_5: log(effective_machines)
            normalized_cores,                                                 # theta_6: effective_machines
            np.log(data_scales / normalized_cores) * (data_scales / normalized_cores),  # theta_14: log(x) * x
            1 / normalized_cores,                                             # theta_30: 1 / effective_machines
        ])

        return A

    def _find_critical_point(self, model, max_cu: int, data_scale: float) -> Optional[float]:
        """
        Find the critical point (local minimum) of predicted execution time
        with respect to normalized_cores for adaptive truncation.

        Args:
            model: Fitted Lasso model
            max_cu: Maximum CU value (defines search range)
            data_scale: Data scale (GiB)

        Returns:
            Critical point value, or None if no minimum exists
        """
        search_min = 1.0
        search_max = float(max_cu)

        # Progressive refinement search
        search_steps = [1.0, 0.1, 0.01]
        current_min = search_min
        current_max = search_max

        for step in search_steps:
            search_points = np.arange(current_min, current_max + step, step)

            if len(search_points) < 3:
                break

            test_cores = search_points
            test_parallelisms = np.ones(len(search_points))
            test_data_scales = np.full(len(search_points), data_scale)

            A_test = self._build_feature_matrix(test_cores, test_parallelisms, test_data_scales)
            function_values = model.predict(A_test)

            # Find local minima
            local_minima_indices = []
            for i in range(1, len(function_values) - 1):
                if function_values[i] < function_values[i-1] and function_values[i] < function_values[i+1]:
                    local_minima_indices.append(i)

            # Fall back to global minimum if no local minimum found (excluding boundaries)
            if not local_minima_indices:
                min_idx = np.argmin(function_values)
                if min_idx != 0 and min_idx != len(search_points) - 1:
                    local_minima_indices = [min_idx]

            if local_minima_indices:
                # Select the rightmost (largest) minimum
                rightmost_idx = max(local_minima_indices)
                rightmost_point = search_points[rightmost_idx]

                if step == search_steps[-1]:
                    if 0.1 <= rightmost_point <= 1000:
                        return rightmost_point
                    else:
                        return None

                # Narrow search range
                current_min = max(search_min, rightmost_point - 2 * step)
                current_max = min(search_max, rightmost_point + 2 * step)
            else:
                return None

        return None

    def _apply_normalized_cores_threshold(self, cores: float, parallelism: float,
                                          threshold: float) -> float:
        """
        Apply adaptive truncation by clamping normalized_cores to the threshold.

        Args:
            cores: CU count
            parallelism: Concurrency level
            threshold: Truncation threshold

        Returns:
            Adjusted parallelism such that normalized_cores does not exceed the threshold
        """
        if threshold is None:
            return parallelism

        parallelism = max(parallelism, 1e-6)
        normalized_cores = cores / parallelism

        if normalized_cores > threshold:
            return cores / threshold

        return parallelism

    def _predict_with_models(self, mean_model, variance_model, max_cu: int,
                            concurrent_jobs: float, input_data_volume: float) -> Dict[str, float]:
        """
        Predict execution time mean and variance using given models.

        Args:
            mean_model: Mean prediction model
            variance_model: Variance prediction model
            max_cu: Queue maximum CU count
            concurrent_jobs: Number of concurrent jobs
            input_data_volume: Input data volume (GiB)

        Returns:
            Dict with 'mean' and 'variance'
        """
        cores = np.array([max_cu])
        parallelisms = np.array([concurrent_jobs])
        data_scales = np.array([input_data_volume])

        A = self._build_feature_matrix(cores, parallelisms, data_scales)

        predicted_mean = mean_model.predict(A)[0]

        A_extended = A.copy()
        A_extended[:, 1:] = np.log(np.maximum(A[:, 1:], 1e-10) ** 2)
        log_variance = variance_model.predict(A_extended)[0]
        predicted_variance = np.exp(log_variance)

        return {
            'mean': predicted_mean,
            'variance': predicted_variance
        }

    def _train_param_prediction_models(self, param_prediction_method: str = 'knn',
                                       standardize_features: bool = True):
        """
        Train parameter prediction models for cold-start complement.

        Collects features and model parameters from all fitted models
        (plus any imported desensitized knowledge), then trains a KNN
        predictor for parameter estimation.

        Args:
            param_prediction_method: Prediction method ('knn')
            standardize_features: Whether to standardize features
        """
        if not self.fitted_models_cache and not self.imported_knowledge:
            return

        source_features = []
        source_mean_params = []
        source_var_params = []

        # Collect from locally fitted models
        for source_job_id in self.fitted_models_cache:
            if source_job_id not in self.job_models:
                continue

            model_data = self.job_models[source_job_id]

            features = self._get_average_plan_features(source_job_id)
            if features is None:
                continue

            mean_params = self._extract_model_parameters(model_data['mean_model'])
            var_params = self._extract_model_parameters(model_data['variance_model'])

            if self.normalize_params:
                mean_params = self._normalize_params(mean_params)
                var_params = self._normalize_params(var_params)

            source_features.append(features)
            source_mean_params.append(mean_params)
            source_var_params.append(var_params)

        # Include imported desensitized knowledge (already normalized)
        for batch in self.imported_knowledge:
            source_features.extend(batch['features'])
            source_mean_params.extend(batch['mean_params'])
            source_var_params.extend(batch['var_params'])

        if not source_features:
            return

        X_train = np.array(source_features)
        y_mean = np.array(source_mean_params)
        y_var = np.array(source_var_params)

        # Feature standardization
        feature_scaler = None
        if standardize_features:
            try:
                from sklearn.preprocessing import StandardScaler
                feature_scaler = StandardScaler()
                X_train_scaled = feature_scaler.fit_transform(X_train)
            except ImportError:
                X_train_scaled = X_train
        else:
            X_train_scaled = X_train

        mean_predictor = self._build_parameter_predictor(
            X_train_scaled, y_mean, param_prediction_method
        )
        var_predictor = self._build_parameter_predictor(
            X_train_scaled, y_var, param_prediction_method
        )

        self.param_prediction_cache = {
            'feature_scaler': feature_scaler,
            'mean_predictor': mean_predictor,
            'variance_predictor': var_predictor,
            'param_prediction_method': param_prediction_method,
            'standardize_features': standardize_features
        }

    def _build_parameter_predictor(self, X_train: np.ndarray, y_train: np.ndarray,
                                   method: str = 'knn'):
        """
        Build a parameter predictor for cold-start model complement.

        Args:
            X_train: Training features
            y_train: Training labels (model parameters)
            method: Prediction method ('knn')

        Returns:
            Trained predictor
        """
        if method == 'knn':
            from sklearn.neighbors import KNeighborsRegressor
            n_neighbors = min(5, len(X_train))
            predictor = KNeighborsRegressor(
                n_neighbors=n_neighbors,
                weights='distance',
                n_jobs=-1
            )
            predictor.fit(X_train, y_train)
            return predictor
        else:
            raise ValueError(f"Unsupported parameter prediction method: {method}")

    def _complement_job_model_from_cache(self, job_id: str, lasso_alpha: float = 0.01):
        """
        Complement a cold-start job's model using KNN retrieval from the knowledge base.

        Retrieves similar queries via desensitized features, aggregates their normalized
        parameters, and calibrates via reference-point-based linear scaling.

        Args:
            job_id: Job identifier
            lasso_alpha: Lasso regularization parameter
        """
        if len(self.job_records[job_id]) != 1:
            return

        if self.param_prediction_cache is None:
            return

        target_features = self._get_average_plan_features(job_id)
        if target_features is None:
            return

        cache = self.param_prediction_cache
        feature_scaler = cache['feature_scaler']
        mean_predictor = cache['mean_predictor']
        variance_predictor = cache['variance_predictor']

        X_test = np.array([target_features])

        if feature_scaler is not None:
            X_test_scaled = feature_scaler.transform(X_test)
        else:
            X_test_scaled = X_test

        predicted_mean_params = mean_predictor.predict(X_test_scaled)
        predicted_var_params = variance_predictor.predict(X_test_scaled)

        try:
            from sklearn.linear_model import Lasso
        except ImportError:
            return

        mean_regressor = Lasso(alpha=lasso_alpha, fit_intercept=True, positive=True, max_iter=10000)
        variance_regressor = Lasso(alpha=lasso_alpha, fit_intercept=True, positive=True, max_iter=10000)

        # Set model parameters (last element is intercept)
        mean_regressor.coef_ = predicted_mean_params[0][:-1]
        mean_regressor.intercept_ = predicted_mean_params[0][-1]

        variance_regressor.coef_ = predicted_var_params[0][:-1]
        variance_regressor.intercept_ = predicted_var_params[0][-1]

        # Get reference record for linear scaling
        reference_record = self.job_records[job_id][0]
        reference_cu = reference_record['max_cu']
        reference_time = reference_record['execution_time']
        reference_parallelism = reference_record['concurrent_jobs']
        reference_data_volume = reference_record['input_data_volume']

        # Scale model parameters to match the reference point
        mean_regressor, variance_regressor = self._scale_model_to_reference(
            mean_regressor, variance_regressor, reference_cu, reference_time,
            reference_parallelism, reference_data_volume
        )

        # Save complemented model (not added to fitted_models_cache)
        self.job_models[job_id] = {
            'mean_model': mean_regressor,
            'variance_model': variance_regressor,
            'n_records': 1,
            'source': 'complemented'
        }

    def _get_average_plan_features(self, job_id: str) -> Optional[np.ndarray]:
        """
        Get the average plan features for a job across all its execution records.

        Args:
            job_id: Job identifier

        Returns:
            Average feature vector, or None if unavailable
        """
        if job_id not in self.job_records:
            return None

        records = self.job_records[job_id]
        if not records:
            return None

        features_list = []
        for record in records:
            features = record.get('plan_features')
            if features is not None:
                features_list.append(features)

        if not features_list:
            return None

        return np.mean(features_list, axis=0)

    def _extract_model_parameters(self, model) -> np.ndarray:
        """
        Extract parameters from a Lasso model (including intercept).

        Args:
            model: Lasso regression model

        Returns:
            Parameter array (coefficients + intercept)
        """
        if hasattr(model, 'coef_'):
            params = model.coef_.copy()
            if hasattr(model, 'intercept_'):
                params = np.append(params, model.intercept_)
            return params
        else:
            return np.array(model)

    @staticmethod
    def _normalize_params(params: np.ndarray) -> np.ndarray:
        """
        L1-normalize a parameter vector to retain only proportional relationships.

        Divides each parameter by the L1 norm of the full vector:
        θ̄_i = θ_i / Σ_j |θ_j|

        This removes absolute magnitude information while preserving the
        proportional relationships among overhead components.

        Args:
            params: Raw parameter vector

        Returns:
            Normalized parameter vector
        """
        l1_norm = np.sum(np.abs(params))
        if l1_norm > 0:
            return params / l1_norm
        return params.copy()

    def _predict_parameters(self, X_train: np.ndarray, y_train: np.ndarray,
                           X_test: np.ndarray, method: str = 'knn') -> np.ndarray:
        """
        Predict model parameters using the specified method.

        Args:
            X_train: Training features
            y_train: Training labels (parameters)
            X_test: Test features
            method: Prediction method ('knn')

        Returns:
            Predicted parameters
        """
        if method == 'knn':
            from sklearn.neighbors import KNeighborsRegressor
            n_neighbors = min(5, len(X_train))
            predictor = KNeighborsRegressor(
                n_neighbors=n_neighbors,
                weights='distance',
                n_jobs=-1
            )
            predictor.fit(X_train, y_train)
            return predictor.predict(X_test)
        else:
            raise ValueError(f"Unsupported parameter prediction method: {method}")

    def _scale_model_to_reference(self, mean_model, variance_model, reference_cu: int,
                                  reference_time: float, reference_parallelism: float,
                                  reference_data_volume: float):
        """
        Scale model parameters so that the prediction at the reference point
        matches the reference execution time (linear scaling).

        Args:
            mean_model: Mean prediction model
            variance_model: Variance prediction model
            reference_cu: Reference CU count
            reference_time: Reference execution time
            reference_parallelism: Reference concurrency level
            reference_data_volume: Reference data volume

        Returns:
            (scaled_mean_model, scaled_variance_model)
        """
        from copy import deepcopy

        scaled_mean_model = deepcopy(mean_model)
        scaled_variance_model = deepcopy(variance_model)

        current_prediction = self._predict_with_models(
            scaled_mean_model, scaled_variance_model,
            reference_cu, reference_parallelism, reference_data_volume
        )
        current_mean = current_prediction['mean']
        current_variance = current_prediction['variance']

        if current_mean > 0:
            scale_factor = reference_time / current_mean

            if self.normalize_params:
                var_multiplier = scale_factor
            else:
                var_multiplier = max(scale_factor, 1/scale_factor, 1)
            reference_variance = min(
                current_variance * var_multiplier,
                (reference_time / 2) ** 2
            )

            if current_variance > 0:
                var_scale_factor = reference_variance / current_variance
            else:
                var_scale_factor = 1.0

            # Scale mean model parameters
            if hasattr(scaled_mean_model, 'coef_'):
                scaled_mean_model.coef_ = scaled_mean_model.coef_ * scale_factor
                if hasattr(scaled_mean_model, 'intercept_'):
                    scaled_mean_model.intercept_ = scaled_mean_model.intercept_ * scale_factor
            else:
                scaled_mean_model = scaled_mean_model * scale_factor

            # Scale variance model parameters (additive in log space)
            if hasattr(scaled_variance_model, 'intercept_'):
                scaled_variance_model.intercept_ = scaled_variance_model.intercept_ + np.log(var_scale_factor)
        else:
            # Fallback: adjust intercept only
            if hasattr(scaled_mean_model, 'intercept_'):
                scaled_mean_model.intercept_ = scaled_mean_model.intercept_ + reference_time - current_mean

                reference_variance = (reference_time / 2) ** 2
                if current_variance > 0:
                    var_scale_factor = reference_variance / current_variance
                    scaled_variance_model.intercept_ = scaled_variance_model.intercept_ + np.log(var_scale_factor)

        return scaled_mean_model, scaled_variance_model

    def predict(self, job_id: str, max_cu: int, concurrent_jobs: float,
                input_data_volume: float, enable_critical_point: bool = True) -> Dict[str, float]:
        """
        Predict execution time (mean and variance) for a job.

        Args:
            job_id: Job identifier
            max_cu: Queue maximum CU count
            concurrent_jobs: Number of concurrent jobs
            input_data_volume: Input data volume (GiB)
            enable_critical_point: Whether to apply adaptive truncation (default: True)

        Returns:
            Dict with 'mean' and 'variance'

        Raises:
            ValueError: Model for the job does not exist
        """
        if job_id not in self.job_models:
            raise ValueError(f"Model for job {job_id} does not exist; please train the model first")

        model = self.job_models[job_id]
        mean_regressor = model['mean_model']
        variance_regressor = model['variance_model']

        # Apply adaptive truncation if enabled
        adjusted_concurrent_jobs = concurrent_jobs
        if enable_critical_point:
            critical_point = self._find_critical_point(mean_regressor, max_cu, input_data_volume)
            if critical_point is not None:
                adjusted_concurrent_jobs = self._apply_normalized_cores_threshold(
                    max_cu, concurrent_jobs, critical_point
                )

        result = self._predict_with_models(
            mean_regressor, variance_regressor,
            max_cu, adjusted_concurrent_jobs, input_data_volume
        )

        return {
            'mean': max(result['mean'], 1.0),
            'variance': max(result['variance'], 1.0)
        }

    def _extract_flattened_features(
        self,
        plan_data: Dict,
        unique_node_types: List[str]
    ) -> np.ndarray:
        """
        Extract a flattened desensitized feature vector from plan data.

        Uses only operator input row ratios as features, providing privacy-preserving
        workload characterization for similar query retrieval.

        Args:
            plan_data: Execution plan statistics
            unique_node_types: List of standardized operator types

        Returns:
            Flattened feature vector (input row ratios per operator type)
        """
        node_type_input_rows = plan_data.get('total_node_type_input_rows', {})

        features = []

        total_input_rows = sum(node_type_input_rows.values())

        if total_input_rows <= 0:
            return np.zeros(len(unique_node_types), dtype=np.float64)

        for node_type in unique_node_types:
            input_rows = node_type_input_rows.get(node_type, 0)
            ratio = input_rows / total_input_rows
            features.append(ratio)

        return np.array(features, dtype=np.float64)

    def export_knowledge(self, path: str):
        """
        Export desensitized knowledge base for cross-tenant sharing.

        Saves only the mapping from desensitized plan features (operator input
        row ratios) to L1-normalized model parameters as a compressed NPZ file.
        The exported data contains no raw execution logs, SQL content, or
        absolute performance magnitudes.

        Args:
            path: Output file path (.npz)
        """
        features_list = []
        mean_params_list = []
        var_params_list = []

        for job_id in self.fitted_models_cache:
            if job_id not in self.job_models:
                continue

            features = self._get_average_plan_features(job_id)
            if features is None:
                continue

            model_data = self.job_models[job_id]
            mean_params = self._extract_model_parameters(model_data['mean_model'])
            var_params = self._extract_model_parameters(model_data['variance_model'])

            # Always normalize for export (desensitization)
            mean_params = self._normalize_params(mean_params)
            var_params = self._normalize_params(var_params)

            features_list.append(features)
            mean_params_list.append(mean_params)
            var_params_list.append(var_params)

        np.savez_compressed(
            path,
            features=np.array(features_list),
            mean_params=np.array(mean_params_list),
            var_params=np.array(var_params_list),
        )

    def import_knowledge(self, path: str) -> 'JobPerformanceModel':
        """
        Import desensitized knowledge and merge into the model's knowledge base.

        The imported entries (plan features -> normalized parameters) are added
        to the training data of the parameter prediction models, enabling
        cross-tenant cold-start support.

        Args:
            path: Knowledge file path (.npz) exported by export_knowledge()

        Returns:
            self - the updated model instance
        """
        data = np.load(path)
        self.imported_knowledge.append({
            'features': data['features'],
            'mean_params': data['mean_params'],
            'var_params': data['var_params'],
        })

        # Retrain parameter prediction models with merged data
        if self.fitted_models_cache or self.imported_knowledge:
            self._train_param_prediction_models()

        return self

    def save(self, path: str):
        """
        Save the model to a file.

        Args:
            path: File path (.pkl)
        """
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> 'JobPerformanceModel':
        """
        Load a model from a file.

        Args:
            path: Model file path

        Returns:
            Loaded model instance
        """
        with open(path, 'rb') as f:
            model = pickle.load(f)
        # Backward compatibility for older model files
        if not hasattr(model, 'normalize_params'):
            model.normalize_params = True
        if not hasattr(model, 'imported_knowledge'):
            model.imported_knowledge = []
        if not hasattr(model, 'alpha'):
            model.alpha = 0
        return model
