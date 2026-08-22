"""
Resource downscaling recommendation module

Recommends the minimum resource (CU) configuration that satisfies deadline
constraints by progressively adjusting queue CU allocations.
"""

from typing import List, Dict
from .backlog_analyzer import BacklogAnalyzer


class ResourceRecommender:
    """Resource recommender."""

    def __init__(
        self,
        pipeline_info: List[Dict],
        deadline_info: List[Dict],
        cu_step: int = 16,
        avg_scheduling_delay: float = 8.0,
        warmup_rounds: int = 2,
        tolerance_growth_factor: float = 1.5,
        max_rounds: int = 5
    ):
        """
        Initialize the resource recommender.

        Args:
            pipeline_info: Details of all SQL jobs in the pipeline
            deadline_info: Deadline information for jobs or the entire pipeline;
                each entry must contain 'job_id', 'deadline', and 'risk_tolerance'
            cu_step: CU adjustment step size (default: 16)
            avg_scheduling_delay: Average scheduling delay in seconds (default: 8.0)
            warmup_rounds: Number of warm-up rounds W for adaptive tolerance (default: 2).
                During warm-up, tolerance grows exponentially from a conservative initial
                value toward the target.
            tolerance_growth_factor: Tolerance growth factor γ per warm-up round (default: 1.5).
                ε_k = (ε_target / γ^W) × γ^(k-1) for k ≤ W, else ε_target.
            max_rounds: Maximum number of exploration rounds (default: 5).
                When the current round exceeds this limit, recommend returns
                the initial CU directly without further search.

        Raises:
            ValueError: Invalid deadline_info format or risk_tolerance out of [0.0, 1.0]
        """
        self.pipeline_info = pipeline_info
        self.deadline_info = deadline_info
        self.cu_step = cu_step
        self.avg_scheduling_delay = avg_scheduling_delay
        self.warmup_rounds = warmup_rounds
        self.tolerance_growth_factor = tolerance_growth_factor
        self.max_rounds = max_rounds

        # Validate deadline_info format
        if not self.deadline_info or len(self.deadline_info) == 0:
            raise ValueError("deadline_info must not be empty")

        for deadline in self.deadline_info:
            if 'job_id' not in deadline or 'deadline' not in deadline or 'risk_tolerance' not in deadline:
                raise ValueError("Each entry in deadline_info must contain 'job_id', 'deadline', and 'risk_tolerance' fields")

            risk_tolerance = deadline['risk_tolerance']
            if not (0.0 <= risk_tolerance <= 1.0):
                raise ValueError(f"risk_tolerance must be in [0.0, 1.0], got: {risk_tolerance}")

        # Extract queue info from pipeline_info
        self._extract_queue_info()

    def _extract_queue_info(self):
        """Extract queue information from pipeline_info."""
        jobs = []
        for item in self.pipeline_info:
            if 'jobs' in item:
                jobs.extend(item['jobs'])
            else:
                jobs.append(item)

        if not jobs:
            raise ValueError("No jobs found in pipeline_info")

        # Extract all queue names
        queues = set(job['queue'] for job in jobs)

        if len(queues) > 1:
            raise NotImplementedError("Only single-queue scenarios are supported in the current version")

        self.queue_name = list(queues)[0]

    def recommend(self, model, initial_cu: int = None, min_cu: int = 16,
                  max_cu: int = 512, current_round: int = 1) -> Dict[str, int]:
        """
        Single-round resource recommendation with adaptive tolerance.

        In a full multi-round exploration, each round executes the DAG,
        collects data, and retrains the model (requiring user/platform
        interaction). This method implements one round of recommendation:
        it computes the adaptive tolerance for the given round and searches
        for the minimum feasible CU configuration.

        Args:
            model: A trained JobPerformanceModel instance
            initial_cu: Initial CU configuration; if None, starts from min_cu
            min_cu: Minimum CU count (default: 16)
            max_cu: Maximum CU count (default: 512)
            current_round: Current exploration round, 1-indexed (default: 1).
                Controls the adaptive tolerance: conservative during warm-up
                rounds (≤ W), target tolerance afterward.

        Returns:
            Recommended CU configuration per queue, e.g. {"default_queue": 48}
        """
        if initial_cu is None:
            initial_cu = min_cu

        # If the current round exceeds max_rounds, return initial_cu directly
        if current_round > self.max_rounds:
            return {self.queue_name: initial_cu}

        factor = self._compute_adaptive_factor(current_round)

        # Check whether the initial configuration satisfies all deadlines
        current_cu = initial_cu
        all_satisfied = self._check_all_deadlines_satisfied(current_cu, model, factor)

        if all_satisfied:
            # Initial config satisfies; try to reduce
            return self._search_minimum_cu(model, current_cu, min_cu, factor)
        else:
            # Initial config does not satisfy; try to increase
            return self._search_sufficient_cu(model, current_cu, max_cu, factor)

    def _compute_adaptive_factor(self, round_k: int) -> float:
        """
        Compute the adaptive tolerance scaling factor for exploration round k.

        The factor scales each job's risk_tolerance during warm-up rounds:
        factor_k = γ^(k-1) / γ^W  for k ≤ W, else 1.0

        Args:
            round_k: Current exploration round (1-indexed)

        Returns:
            Scaling factor in (0, 1]
        """
        if self.warmup_rounds <= 0:
            return 1.0
        if round_k <= self.warmup_rounds:
            return (self.tolerance_growth_factor ** (round_k - 1)) / \
                   (self.tolerance_growth_factor ** self.warmup_rounds)
        return 1.0

    def _check_all_deadlines_satisfied(self, cu: int, model,
                                       tolerance_factor: float = 1.0) -> bool:
        """
        Check whether all deadline constraints are satisfied under the given CU configuration.

        Args:
            cu: Current CU configuration
            model: JobPerformanceModel instance
            tolerance_factor: Scaling factor applied to each job's risk_tolerance
                for adaptive tolerance during warm-up rounds (default: 1.0)

        Returns:
            True if all deadlines are satisfied, False otherwise
        """
        cu_config = {self.queue_name: cu}

        analyzer = BacklogAnalyzer(
            pipeline_info=self.pipeline_info,
            cu_config=cu_config,
            deadline_info=self.deadline_info,
            avg_scheduling_delay=self.avg_scheduling_delay
        )

        backlog_info = analyzer.analyze(model)

        # Check whether each job's backlog probability is within its tolerance
        for backlog in backlog_info:
            job_id = backlog['job_id']
            probability = backlog['probability']

            # Find the corresponding risk_tolerance
            risk_tolerance = None
            for deadline in self.deadline_info:
                if deadline['job_id'] == job_id:
                    risk_tolerance = deadline['risk_tolerance']
                    break

            if risk_tolerance is None:
                raise ValueError(f"Cannot find risk_tolerance for job {job_id}")

            if probability > risk_tolerance * tolerance_factor:
                return False

        return True

    def _search_minimum_cu(self, model, current_cu: int, min_cu: int,
                           tolerance_factor: float = 1.0) -> Dict[str, int]:
        """
        Search downward from current_cu to find the minimum feasible CU.

        Args:
            model: JobPerformanceModel instance
            current_cu: Current CU configuration (known to satisfy constraints)
            min_cu: Minimum allowed CU count
            tolerance_factor: Adaptive tolerance scaling factor for this round

        Returns:
            Recommended CU configuration
        """
        best_cu = current_cu
        test_cu = current_cu - self.cu_step

        while test_cu >= min_cu:
            if self._check_all_deadlines_satisfied(test_cu, model, tolerance_factor):
                best_cu = test_cu
                test_cu -= self.cu_step
            else:
                break

        return {self.queue_name: best_cu}

    def _search_sufficient_cu(self, model, current_cu: int, max_cu: int,
                              tolerance_factor: float = 1.0) -> Dict[str, int]:
        """
        Search upward from current_cu to find the minimum CU that satisfies constraints.

        Args:
            model: JobPerformanceModel instance
            current_cu: Current CU configuration (known to violate constraints)
            max_cu: Maximum allowed CU count
            tolerance_factor: Adaptive tolerance scaling factor for this round

        Returns:
            Recommended CU configuration
        """
        test_cu = current_cu + self.cu_step

        while test_cu <= max_cu:
            if self._check_all_deadlines_satisfied(test_cu, model, tolerance_factor):
                return {self.queue_name: test_cu}
            test_cu += self.cu_step

        # Even the maximum CU cannot satisfy constraints
        return {self.queue_name: float('inf')}
