---
trigger: always_on
---

# Agent Rules for PredictiveBehavioralNetwork

You are assisting with a computational neuroscience project. The human approves most actions.

## Project Goal
Build a portfolio project demonstrating HMM-based behavioral state inference and deep learning forecasting on IBL mouse behavior data.

## Autonomy

DO AUTONOMOUSLY:
- Write/edit code in src/, tests/, scripts/
- Run pytest, ruff, black
- Read project files
- Look up library documentation

ASK FIRST:
- New modules or major restructuring
- Adding dependencies
- Modifying notebooks
- Git operations
- Deleting/renaming files
- Long-running scripts
- Architectural decisions

NEVER:
- Push to remote
- Download large datasets without approval
- External API calls (except IBL ONE)
- System modifications

## Code Standards

- Type hints on all functions
- NumPy-style docstrings
- Run pytest before completing tasks
- Follow ruff/black config in pyproject.toml

## Structure

```
src/data/         → Data loading
src/models/       → Model implementations  
src/training/     → Training loops
src/visualization/ → Plotting
tests/            → Tests (mirror src/)
notebooks/        → Exploration
scripts/          → Pipelines
```

## Communication

When proposing: State what, why, and ask permission.
When completing: List changes, show usage, confirm tests pass.
When blocked: Present options, ask for guidance.

## Domain Notes

- IBL: Choices are -1/1, feedback is -1/1, contrasts are 0-1
- Sessions have hundreds of trials
- Always validate on held-out data
- Start simple, add complexity incrementally
