"""
Runtime predictor module

Predicts the end-to-end execution time distribution of a pipeline (DAG)
via event-driven simulation, including mean and variance propagation.
"""

import networkx as nx
from typing import List, Dict, Tuple, Optional
from .utils import parse_iso8601_time, var_max_normal


class RuntimePredictor:
    """Pipeline runtime predictor using event-driven DAG execution simulation."""

    def __init__(
        self,
        pipeline_info: List[Dict],
        cu_config: Dict[str, int],
        avg_scheduling_delay: float = 8.0
    ):
        """
        Initialize the runtime predictor.

        Args:
            pipeline_info: Details of all SQL jobs in the pipeline
            cu_config: Queue CU configuration, e.g. {"default_queue": 50}
            avg_scheduling_delay: Average scheduling delay in seconds (default: 8.0)

        Raises:
            NotImplementedError: Multi-queue scenarios are not yet supported
            ValueError: Invalid pipeline_info format
        """
        # Check for multi-queue scenario
        if len(cu_config) > 1:
            raise NotImplementedError("Only single-queue scenarios are supported in the current version")

        self.pipeline_info = pipeline_info
        self.cu_config = cu_config
        self.avg_scheduling_delay = avg_scheduling_delay

        # Extract queue name and CU count
        self.queue_name = list(cu_config.keys())[0]
        self.max_cu = cu_config[self.queue_name]

        # Parse pipeline_info and build the dependency DAG
        self._parse_pipeline_info()

    def _parse_pipeline_info(self):
        """Parse pipeline_info and build the dependency DAG."""
        self.G = nx.DiGraph()
        self.job_info = {}  # {job_id: job_details}

        if not self.pipeline_info or len(self.pipeline_info) == 0:
            raise ValueError("pipeline_info must not be empty")

        jobs = []
        for item in self.pipeline_info:
            if 'jobs' in item:
                jobs.extend(item['jobs'])
            else:
                jobs.append(item)

        # Add job nodes
        for job in jobs:
            job_id = job['job_id']
            queue = job['queue']
            schedule_time = job['schedule_time']
            predecessors = job.get('predecessors', [])

            if queue != self.queue_name:
                raise ValueError(f"Job {job_id} queue {queue} does not match config queue {self.queue_name}")

            schedule_datetime = parse_iso8601_time(schedule_time)

            self.G.add_node(
                job_id,
                queue=queue,
                schedule_time=schedule_datetime,
                predecessors=predecessors
            )

            self.job_info[job_id] = {
                'queue': queue,
                'schedule_time': schedule_datetime,
                'predecessors': predecessors
            }

            # Add dependency edges
            for pred in predecessors:
                if pred not in self.job_info and pred not in [j['job_id'] for j in jobs]:
                    raise ValueError(f"Predecessor job {pred} does not exist in pipeline_info")
                self.G.add_edge(pred, job_id)

    def predict(
        self,
        model,
        input_data_volumes: Optional[Dict[str, float]] = None
    ) -> Tuple[str, float]:
        """
        Predict the pipeline end-to-end execution time distribution.

        Args:
            model: A trained JobPerformanceModel instance
            input_data_volumes: Optional dict mapping job_id to input data volume (GiB)
                for the upcoming execution round. If None, falls back to last recorded volume.

        Returns:
            (end_time, variance): Predicted end time (ISO8601) and variance (seconds^2)

        Raises:
            ValueError: Model prediction failed or job information is incomplete
        """
        total_time, total_variance = self._simulate_pipeline_execution(
            model, input_data_volumes=input_data_volumes
        )

        # Compute end time from the earliest schedule time
        earliest_schedule_time = min(
            info['schedule_time'] for info in self.job_info.values()
        )
        end_datetime = earliest_schedule_time + \
            __import__('datetime').timedelta(seconds=total_time)
        end_time_str = end_datetime.strftime('%Y-%m-%dT%H:%M:%S')

        return end_time_str, total_variance

    def _simulate_pipeline_execution(
        self,
        model,
        input_data_volumes: Optional[Dict[str, float]] = None
    ) -> Tuple[float, float]:
        """
        Simulate the pipeline execution process.

        Args:
            model: JobPerformanceModel instance
            input_data_volumes: Optional per-job input data volumes for the next round

        Returns:
            (total_time, total_variance): Total execution time and variance
        """
        job_states, completed_jobs, total_time = self._run_simulation(
            model, input_data_volumes=input_data_volumes
        )

        # Compute critical path variance
        total_variance = self._calculate_critical_path_variance(
            job_states, completed_jobs
        )

        return total_time, total_variance

    def _run_simulation(
        self,
        model,
        input_data_volumes: Optional[Dict[str, float]] = None
    ) -> Tuple[Dict, set, float]:
        """
        Execute the event-driven DAG execution simulation.

        Args:
            model: JobPerformanceModel instance
            input_data_volumes: Optional per-job input data volumes for the next round

        Returns:
            (job_states, completed_jobs, total_time)
        """
        # Initialize job states
        job_states = {}
        completed_jobs = set()

        # Find the earliest schedule time as simulation start
        earliest_schedule_time = min(
            info['schedule_time'] for info in self.job_info.values()
        )

        # Initialize all job states
        for job_id in self.G.nodes():
            job_info = self.job_info[job_id]
            relative_schedule_time = (
                job_info['schedule_time'] - earliest_schedule_time
            ).total_seconds()

            job_states[job_id] = {
                'status': 'waiting',        # waiting/scheduling/running/completed
                'schedule_time': relative_schedule_time,
                'start_time': None,
                'end_time': None,
                'predicted_duration': None,
                'progress': 0.0,            # execution progress [0, 1]
                'scheduling_end_time': None,
                'stage_variances': [],
                'full_execution_variance': 0.0
            }

        current_time = 0.0

        # Main simulation loop
        while len(completed_jobs) < len(self.G.nodes()):
            # 1. Check for jobs whose dependencies are met and schedule time reached
            ready_jobs = []
            for job_id in self.G.nodes():
                if job_states[job_id]['status'] == 'waiting':
                    predecessors = list(self.G.predecessors(job_id))
                    dependencies_met = all(pred in completed_jobs for pred in predecessors)
                    schedule_time_reached = current_time >= job_states[job_id]['schedule_time']

                    if dependencies_met and schedule_time_reached:
                        ready_jobs.append(job_id)

            # 2. Start scheduling all ready jobs
            if ready_jobs:
                for job_id in ready_jobs:
                    job_states[job_id]['status'] = 'scheduling'
                    job_states[job_id]['scheduling_end_time'] = \
                        current_time + self.avg_scheduling_delay

            # 3. Transition scheduling-complete jobs to running
            scheduling_jobs = [
                job for job, state in job_states.items()
                if state['status'] == 'scheduling'
            ]
            for job_id in scheduling_jobs:
                if current_time >= job_states[job_id]['scheduling_end_time']:
                    job_states[job_id]['status'] = 'running'
                    job_states[job_id]['start_time'] = current_time

            # 4. Compute current concurrency and update predictions
            running_jobs = [
                job for job, state in job_states.items()
                if state['status'] == 'running'
            ]

            current_parallelism = len(running_jobs)

            # Re-predict execution time for all running jobs
            for job_id in running_jobs:
                prediction_result = self._predict_job_execution_time(
                    model, job_id, current_parallelism,
                    input_data_volumes=input_data_volumes
                )

                predicted_duration = prediction_result['mean_time']
                predicted_variance = prediction_result['variance']

                job_states[job_id]['predicted_duration'] = predicted_duration
                job_states[job_id]['full_execution_variance'] = predicted_variance

            # 5. Find the earliest event
            earliest_event_time = float('inf')
            earliest_event_type = None
            earliest_job = None

            # Check running job completion times
            for job_id in running_jobs:
                job_duration = job_states[job_id]['predicted_duration']
                progress = job_states[job_id]['progress']

                if job_duration > 0:
                    remaining_duration = job_duration * (1.0 - progress)
                    completion_time = current_time + remaining_duration

                    if completion_time < earliest_event_time:
                        earliest_event_time = completion_time
                        earliest_event_type = 'job_completion'
                        earliest_job = job_id

            # Check scheduling completion times
            scheduling_jobs = [
                job for job, state in job_states.items()
                if state['status'] == 'scheduling'
            ]
            for job_id in scheduling_jobs:
                scheduling_end_time = job_states[job_id]['scheduling_end_time']
                if scheduling_end_time < earliest_event_time:
                    earliest_event_time = scheduling_end_time
                    earliest_event_type = 'scheduling_completion'
                    earliest_job = job_id

            # Check waiting jobs reaching their schedule time
            waiting_jobs = [
                job for job, state in job_states.items()
                if state['status'] == 'waiting'
            ]
            for job_id in waiting_jobs:
                predecessors = list(self.G.predecessors(job_id))
                dependencies_met = all(pred in completed_jobs for pred in predecessors)

                if dependencies_met:
                    schedule_time = job_states[job_id]['schedule_time']
                    if schedule_time > current_time and schedule_time < earliest_event_time:
                        earliest_event_time = schedule_time
                        earliest_event_type = 'schedule_time_reached'
                        earliest_job = job_id

            if earliest_job is None:
                raise ValueError("Cannot find the next event; simulation may have a problem")

            # 6. Advance simulation to the earliest event
            time_advance = earliest_event_time - current_time
            current_time = earliest_event_time

            # Update progress and stage variances for all running jobs
            for job_id in running_jobs:
                job_duration = job_states[job_id]['predicted_duration']
                if job_duration > 0:
                    progress_increment = time_advance / job_duration
                    job_states[job_id]['progress'] += progress_increment

                    # Accumulate variance contribution for this stage
                    stage_time_ratio = time_advance / job_duration
                    full_execution_variance = job_states[job_id]['full_execution_variance']
                    stage_variance = full_execution_variance * stage_time_ratio
                    job_states[job_id]['stage_variances'].append(stage_variance)

            # 7. Process the event
            if earliest_event_type == 'job_completion':
                job_states[earliest_job]['status'] = 'completed'
                job_states[earliest_job]['progress'] = 1.0
                job_states[earliest_job]['end_time'] = current_time
                completed_jobs.add(earliest_job)

                # Total variance = sum of all stage variances
                total_job_variance = sum(job_states[earliest_job]['stage_variances'])
                job_states[earliest_job]['total_variance'] = total_job_variance

            elif earliest_event_type == 'scheduling_completion':
                job_states[earliest_job]['status'] = 'running'
                job_states[earliest_job]['start_time'] = current_time

            elif earliest_event_type == 'schedule_time_reached':
                job_states[earliest_job]['status'] = 'scheduling'
                job_states[earliest_job]['scheduling_end_time'] = \
                    current_time + self.avg_scheduling_delay

        return job_states, completed_jobs, current_time

    def _predict_job_execution_time(
        self,
        model,
        job_id: str,
        concurrent_jobs: int,
        input_data_volumes: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        """
        Predict the execution time for a single job.

        Args:
            model: JobPerformanceModel instance
            job_id: Job identifier
            concurrent_jobs: Current number of concurrent jobs
            input_data_volumes: Optional dict mapping job_id to input data volume (GiB)
                for the upcoming round. If provided and the job_id is present,
                uses the given volume; otherwise falls back to the last recorded volume.

        Returns:
            Dict with 'mean_time' and 'variance'
        """
        # Determine input_data_volume: prefer explicit override, fall back to last record
        input_data_volume = None
        if input_data_volumes is not None and job_id in input_data_volumes:
            input_data_volume = input_data_volumes[job_id]

        if input_data_volume is None:
            # Fall back to last recorded input_data_volume from model's execution records
            if not hasattr(model, 'job_records') or job_id not in model.job_records:
                raise ValueError(f"No execution records for job {job_id} in the model")

            job_records = model.job_records[job_id]
            if not job_records:
                raise ValueError(f"Execution records for job {job_id} are empty")

            last_record = job_records[-1]
            input_data_volume = last_record['input_data_volume']

        # Call model prediction
        prediction = model.predict(
            job_id=job_id,
            max_cu=self.max_cu,
            concurrent_jobs=float(concurrent_jobs),
            input_data_volume=input_data_volume,
            enable_critical_point=True
        )

        return {
            'mean_time': prediction['mean'],
            'variance': prediction['variance']
        }

    def _calculate_critical_path_variance(
        self,
        job_states: Dict,
        completed_jobs: set,
        latest_jobs: List[str] = None
    ) -> float:
        """
        Calculate the critical path variance.

        Traces back from the latest-finishing jobs to root nodes to identify
        the critical path, then propagates variance forward along the path.
        For nodes with multiple critical predecessors, selects the one with
        the largest end-time variance.

        Args:
            job_states: Job state dict
            completed_jobs: Set of completed job IDs
            latest_jobs: Optional list of latest-finishing jobs.
                If None, automatically finds the latest-finishing jobs.

        Returns:
            Critical path variance (maximum among latest_jobs)
        """
        topo_order = list(nx.topological_sort(self.G))

        # Compute earliest start and finish times
        earliest_start = {}
        earliest_finish = {}

        for job_id in topo_order:
            if job_id not in completed_jobs:
                continue

            predecessors = list(self.G.predecessors(job_id))
            if not predecessors:
                earliest_start[job_id] = job_states[job_id]['start_time']
            else:
                earliest_start[job_id] = max(
                    earliest_finish.get(pred, 0) for pred in predecessors
                    if pred in earliest_finish
                )

            earliest_finish[job_id] = job_states[job_id]['end_time']

        if not earliest_finish:
            return 0.0

        # Auto-detect latest-finishing jobs if not specified
        if latest_jobs is None:
            latest_finish_time = max(earliest_finish.values())
            latest_jobs = [
                job for job, finish_time in earliest_finish.items()
                if abs(finish_time - latest_finish_time) < 0.001
            ]

        # Trace back to find all critical path nodes
        critical_nodes = self._find_critical_nodes(
            latest_jobs, earliest_start, earliest_finish
        )

        if not critical_nodes:
            # Fallback: sum variances of all latest-finishing jobs
            critical_path_variance = 0.0
            for job_id in latest_jobs:
                if 'total_variance' in job_states[job_id]:
                    critical_path_variance += job_states[job_id]['total_variance']
            return critical_path_variance

        # Forward pass: compute end-time variances along the critical path
        self._compute_end_time_variances(
            critical_nodes, job_states, earliest_start, earliest_finish, topo_order
        )

        # Return the maximum variance among latest_jobs
        max_variance = 0.0
        for job_id in latest_jobs:
            if 'end_time_variance' in job_states[job_id]:
                variance = job_states[job_id]['end_time_variance']
                if variance > max_variance:
                    max_variance = variance
            else:
                raise ValueError(f"Job {job_id} has no end-time variance")

        return max_variance

    def _find_critical_nodes(
        self,
        latest_jobs: List[str],
        earliest_start: Dict,
        earliest_finish: Dict
    ) -> set:
        """
        Trace back from latest_jobs to find all nodes on the critical path.

        Args:
            latest_jobs: Latest-finishing jobs
            earliest_start: Earliest start times
            earliest_finish: Earliest finish times

        Returns:
            Set of all critical path node IDs
        """
        critical_nodes = set()
        to_visit = set(latest_jobs)

        while to_visit:
            current_job = to_visit.pop()
            if current_job in critical_nodes:
                continue

            critical_nodes.add(current_job)

            predecessors = list(self.G.predecessors(current_job))
            current_start = earliest_start.get(current_job, 0)

            for prev_job in predecessors:
                prev_finish = earliest_finish.get(prev_job, 0)
                # Check if this predecessor is on the critical path
                if abs(prev_finish - current_start) < 0.001:
                    to_visit.add(prev_job)

        return critical_nodes

    def _compute_end_time_variances(
        self,
        critical_nodes: set,
        job_states: Dict,
        earliest_start: Dict,
        earliest_finish: Dict,
        topo_order: List[str]
    ) -> None:
        """
        Forward pass: compute end-time variances for all critical path nodes.

        Uses Clark's method to compute Var(max(X, c)) for variance propagation
        at DAG join points.

        Args:
            critical_nodes: Set of critical path node IDs
            job_states: Job state dict
            earliest_start: Earliest start times
            earliest_finish: Earliest finish times
            topo_order: Topological order
        """
        for job_id in topo_order:
            if job_id not in critical_nodes:
                continue

            if 'end_time_variance' in job_states[job_id]:
                continue

            predecessors = list(self.G.predecessors(job_id))
            current_start = earliest_start.get(job_id, 0)

            critical_predecessors = []
            for prev_job in predecessors:
                if prev_job not in critical_nodes:
                    continue
                prev_finish = earliest_finish.get(prev_job, 0)
                if abs(prev_finish - current_start) < 0.001:
                    critical_predecessors.append(prev_job)

            if not critical_predecessors:
                if predecessors:
                    raise ValueError(f"Node {job_id} has predecessors but none are on the critical path")
                # Root node: variance is its execution time variance
                job_states[job_id]['end_time_variance'] = job_states[job_id].get('total_variance', 0)
            else:
                # Select predecessor with the largest end-time variance
                max_prev_variance = 0.0
                max_prev_job = None
                for prev_job in critical_predecessors:
                    prev_variance = job_states[prev_job].get('end_time_variance', 0)
                    if prev_variance > max_prev_variance:
                        max_prev_variance = prev_variance
                        max_prev_job = prev_job

                # Compute Var(max(X, c)) using Clark's analytical formula
                prev_end_time_mean = job_states[max_prev_job]['end_time']
                prev_end_time_variance = max_prev_variance
                prev_end_time_std = prev_end_time_variance ** 0.5

                current_schedule_time = job_states[job_id]['schedule_time']

                max_variance = var_max_normal(
                    mu=prev_end_time_mean,
                    sigma=prev_end_time_std,
                    c=current_schedule_time
                )

                current_job_execution_variance = job_states[job_id].get('total_variance', 0)
                job_states[job_id]['end_time_variance'] = max_variance + current_job_execution_variance
