import pytest
import pandas as pd
import numpy as np
from src.data.ibl_loader import SessionBehavior

@pytest.fixture
def sample_trials():
    """Create a sample trials DataFrame."""
    return pd.DataFrame({
        "choice": [1, -1, 1, 1, -1],
        "correct": [1, 1, 0, 1, 0],
        "reaction_time": [0.2, 0.3, 0.4, 0.25, 0.35],
        "signed_contrast": [0.5, -0.5, 1.0, 0.25, -0.25]
    })

@pytest.fixture
def sample_session(sample_trials):
    """Create a sample SessionBehavior object."""
    return SessionBehavior(
        session_id="test-session-123",
        subject="mouse-001",
        date="2023-01-01",
        trials=sample_trials,
        metadata={"lab": "cortexlab"}
    )

def test_session_initialization(sample_session):
    """Test that the session is initialized correctly."""
    assert sample_session.session_id == "test-session-123"
    assert sample_session.subject == "mouse-001"
    assert sample_session.date == "2023-01-01"
    assert sample_session.n_trials == 5

def test_performance_calculation(sample_session):
    """Test the performance property."""
    # correct is [1, 1, 0, 1, 0] -> sum is 3, len is 5 -> 0.6
    assert sample_session.performance == 0.6

def test_empty_session():
    """Test behavior with empty trials."""
    empty_trials = pd.DataFrame(columns=["choice", "correct"])
    session = SessionBehavior(
        session_id="empty",
        subject="none",
        date="2023-01-01",
        trials=empty_trials
    )
    assert session.n_trials == 0
    assert session.performance == 0.0

def test_repr(sample_session):
    """Test string representation."""
    repr_str = str(sample_session)
    assert "mouse-001" in repr_str
    assert "2023-01-01" in repr_str
    assert "n_trials=5" in repr_str
    assert "performance=0.60" in repr_str
