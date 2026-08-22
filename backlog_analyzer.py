"""
Backlog probability analyzer module

Analyzes the backlog (deadline violation) probability for individual jobs
or the entire pipeline.
"""

from typing import List, Dict, Optional
from .utils import parse_iso8601_time, _Phi


class BacklogAnalyzer:
    """Pipeline backlog probability analyzer."""

    def __init__(
        self,
        pipeline_info: List[Dict],
        cu_config: Dict[str, int],
        deadline_info: List[Dict],
        avg_scheduling_delay: float = 8.0
    ):
        """
        Initialize the backlog probability analyzer.

        Args:
            pipeline_info: Details of all SQL jobs in the pipeline
            cu_config: Queue CU configuration, e.g. {"default_queue": 50}
            deadline_info: Deadline information for jobs or the entire pipeline
            avg_scheduling_delay: Average scheduling delay in seconds (default: 8.0)

        Raises:
            NotImplementedError: Multi-queue scenarios are not yet supported
            ValueError: Invalid pipeline_info or deadline_info format
        """
        # Check for multi-queue scenario
        if len(cu_config) > 1:
            raise NotImplementedError("Only single-queue scenarios are supported in the current version")

        self.pipeline_info = pipeline_info
        self.cu_config = cu_config
        self.deadline_info = deadline_info
        self.avg_scheduling_delay = avg_scheduling_delay

        # Extract queue name and CU count
        self.queue_name = list(cu_config.keys())[0]
        self.max_cu = cu_config[self.queue_name]

        # Validate deadline_info format
        if not self.deadline_info or len(self.deadline_info) == 0:
            raise ValueError("deadline_info must not be empty")

        for deadline in self.deadline_info:
            if 'job_id' not in deadline or 'deadline' not in deadline:
                raise ValueError("Each entry in deadline_info must contain 'job_id' and 'deadline' fields")

        # Parse deadline_info
        self.deadlines = {}  # {job_id: deadline_datetime}
        for deadline in self.deadline_info:
            job_id = deadline['job_id']
            deadline_str = deadline['deadline']
            self.deadlines[job_id] = parse_iso8601_time(deadline_str)

        # Create RuntimePredictor instance to reuse its simulation logic
        from .runtime_predictor import RuntimePredictor
        self.predictor = RuntimePredictor(
            pipeline_info=self.pipeline_info,
            cu_config=self.cu_config,
            avg_scheduling_delay=self.avg_scheduling_delay
        )

    def analyze(self, model, input_data_volumes: Optional[Dict[str, float]] = None) -> List[Dict]:
        """
        Analyze backlog probability for individual jobs or the entire pipeline.

        Args:
            model: A trained JobPerformanceModel instance
            input_data_volumes: Optional dict mapping job_id to input data volume (GiB)
                for the upcoming execution round. If None, falls back to last recorded volume.

        Returns:
            List of backlog probability entries, each containing 'job_id' and 'probability'

        Raises:
            ValueError: Model prediction failed or job information is incomplete
        """
        # Run simulation to obtain job states
        job_states, completed_jobs, total_time = self.predictor._run_simulation(
            model, input_data_volumes=input_data_volumes
        )

        # Find the earliest schedule time as the reference point
        earliest_schedule_time = min(
            info['schedule_time'] for info in self.predictor.job_info.values()
        )

        # Compute backlog probability for each deadline
        backlog_info = []

        for job_id, deadline_datetime in self.deadlines.items():
            if job_id == 'all':
                # Backlog probability for the entire pipeline
                mean_end_time = total_time
                variance = self.predictor._calculate_critical_path_variance(
                    job_states, completed_jobs
                )
            else:
                # Backlog probability for a specific job
                if job_id not in job_states:
                    raise ValueError(f"Job {job_id} does not exist in pipeline_info")

                if job_id not in completed_jobs:
                    raise ValueError(f"Job {job_id} was not completed in the simulation")

                # Mean end time of the job
                mean_end_time = job_states[job_id]['end_time']

                # End time variance: trace back from this job as the latest job
                variance = self.predictor._calculate_critical_path_variance(
                    job_states, completed_jobs, latest_jobs=[job_id]
                )

            # Compute deadline in relative time (relative to earliest schedule time)
            deadline_relative = (deadline_datetime - earliest_schedule_time).total_seconds()

            # Compute backlog probability: P(end_time > deadline)
            # end_time ~ N(mean_end_time, variance)
            if variance > 0:
                std_dev = variance ** 0.5
                z = (deadline_relative - mean_end_time) / std_dev
                # P(X > deadline) = 1 - Phi(z)
                probability = 1.0 - _Phi(z)
            else:
                # Zero variance, degenerate to deterministic
                if mean_end_time > deadline_relative:
                    probability = 1.0
                else:
                    probability = 0.0

            # Clamp probability to [0, 1]
            probability = max(0.0, min(1.0, probability))

            backlog_info.append({
                'job_id': job_id,
                'probability': probability
            })

        return backlog_info
