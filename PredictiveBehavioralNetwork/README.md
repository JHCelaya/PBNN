# Predictive Behavioral Network

A computational neuroscience project demonstrating HMM-based behavioral state inference and deep learning forecasting on IBL (International Brain Laboratory) mouse behavior data.

## Project Phases

1.  **HMM State Inference**: Modeling discrete behavioral states (e.g., engaged, disengaged, biased) from choice and reaction time data.
2.  **Behavioral Forecasting**: Using deep learning (RNNs/Transformers) to predict future choices and reaction times.
3.  **Neural Alignment**: correlating inferred latent states with neural recordings (if available).

## Installation

```bash
git clone <repository-url>
cd PredictiveBehavioralNetwork

# Create the environment
mamba env create -f environment.yml

# Activate environment
mamba activate pbn

# Install the package in editable mode
pip install -e .
```

## Structure

-   `src/data`: IBL data loading and preprocessing.
-   `src/models`: Neural network and HMM implementations.
-   `src/visualization`: Plotting utilities.
-   `notebooks/`: Exploratory analysis and experiments.
-   `scripts/`: Batch processing scripts.
-   `tests/`: Unit tests.

## License

MIT License
