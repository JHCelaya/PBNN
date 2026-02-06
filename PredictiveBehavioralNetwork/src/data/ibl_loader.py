from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from one.api import ONE


@dataclass
class SessionBehavior:
    """Class to hold behavioral data from a single IBL session.

    Attributes:
        session_id: The UUID of the session.
        subject: The subject name.
        date: The date of the session.
        trials: DataFrame containing trial-by-trial behavior.
        wheel: Optional dictionary containing wheel position and timestamps.
        metadata: Dictionary containing additional session metadata.
    """

    session_id: str
    subject: str
    date: str
    trials: pd.DataFrame
    wheel: Optional[Dict[str, np.ndarray]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_trials(self) -> int:
        """Return the number of trials in the session."""
        return len(self.trials)

    @property
    def performance(self) -> float:
        """Return the fraction of correct trials."""
        if self.n_trials == 0:
            return 0.0
        return self.trials["correct"].mean()

    def __repr__(self) -> str:
        return (
            f"SessionBehavior(subject='{self.subject}', date='{self.date}', "
            f"n_trials={self.n_trials}, performance={self.performance:.2f})"
        )


class IBLDataLoader:
    """Class to load behavioral data using the IBL ONE API."""

    def __init__(self, url: str = "https://openalyx.internationalbrainlab.org"):
        """Initialize the ONE API connection.

        Args:
            url: The URL of the Alyx instance.
        """
        self._one = ONE(
            base_url=url, mode="local"
        )  # Use local mode to defaults or configured cache

    def find_sessions(
        self,
        subject: Optional[str] = None,
        date_range: Optional[List[str]] = None,
        project: str = "ibl_neuropixel_brainwide_01",
    ) -> List[str]:
        """Search for sessions based on criteria.

        Args:
            subject: Filter by subject name.
            date_range: List of [start_date, end_date].
            project: Filter by project name (default to brainwide map).

        Returns:
            List of session EIDs (UUID strings).
        """
        query_args: Dict[str, Any] = {"project": project}
        if subject:
            query_args["subject"] = subject
        if date_range:
            query_args["date_range"] = date_range

        # Filter for sessions that likely have behavior data
        query_args["task_protocol"] = "biased"

        eids = self._one.search(**query_args)
        return list(eids)

    def load_behavior(self, eid: str) -> SessionBehavior:
        """Load behavioral data for a given session.

        Args:
            eid: The session UUID.

        Returns:
            A SessionBehavior object.
        """
        # Load necessary datasets
        # We need trials data: choice, feedbackType, contrast, intervals, response_time, etc.
        dataset_types = [
            "trials.choice",
            "trials.feedbackType",
            "trials.contrastLeft",
            "trials.contrastRight",
            "trials.stimOn_times",
            "trials.response_times",
            "trials.feedback_times",
        ]

        try:
            data = self._one.load_object(eid, "trials", attribute=dataset_types)
        except Exception as e:
            # Fallback or error handling
            raise ValueError(f"Could not load trials for session {eid}: {e}")

        # Construct DataFrame
        # Handle contrasts (fill NaNs with 0 for the other side)
        contrast_left = getattr(data, "contrastLeft", np.zeros(len(data.choice)))
        contrast_right = getattr(data, "contrastRight", np.zeros(len(data.choice)))
        
        # Ensure they are arrays (sometimes load_object returns None for missing attributes if not strict)
        if contrast_left is None: contrast_left = np.zeros(len(data.choice))
        if contrast_right is None: contrast_right = np.zeros(len(data.choice))

        contrast_left = np.nan_to_num(contrast_left, nan=0.0)
        contrast_right = np.nan_to_num(contrast_right, nan=0.0)

        # Calculate signed contrast: positive for right, negative for left
        signed_contrast = contrast_right - contrast_left

        # Determine correctness: 1 if feedbackType is 1, 0 otherwise
        # feedbackType: 1 for correct, -1 for incorrect
        correct = (data.feedbackType == 1).astype(int)

        # Reaction time
        reaction_time = data.response_times - data.stimOn_times

        df = pd.DataFrame(
            {
                "choice": data.choice,  # -1 for left, 1 for right, 0 for no go
                "feedback_type": data.feedbackType,
                "contrast_left": contrast_left,
                "contrast_right": contrast_right,
                "signed_contrast": signed_contrast,
                "stim_on_time": data.stimOn_times,
                "response_time": data.response_times,
                "reaction_time": reaction_time,
                "correct": correct,
            }
        )

        # Get metadata
        details = self._one.get_details(eid)
        
        return SessionBehavior(
            session_id=eid,
            subject=details["subject"],
            date=str(details["start_time"].date()),
            trials=df,
            metadata=details,
        )


def _default_loader() -> IBLDataLoader:
    return IBLDataLoader()


def get_good_sessions(subject: str) -> List[str]:
    """Convenience wrapper to find sessions for a subject."""
    loader = _default_loader()
    return loader.find_sessions(subject=subject)


def load_session_behavior(eid: str) -> SessionBehavior:
    """Convenience wrapper to load a session."""
    loader = _default_loader()
    return loader.load_behavior(eid)
