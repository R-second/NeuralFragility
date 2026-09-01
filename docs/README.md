# NeuralFragility technical documentation

The repository [README](../README.md) is the shortest path from a CSV file to a complete analysis. Use these pages when you need implementation-level details:

| Goal | Document |
|---|---|
| Analyze my own CSV or troubleshoot input validation | [CSV input](csv_input.md) |
| Understand every saved result file and metadata field | [Result files](results.md) |
| Run analyses from Python or use lower-level numerical functions | [Python API](python_api.md) |
| Process the specialized BrainVision/OpenNeuro example | [Real-data workflow](real_data.md) |
| Reproduce numerical Figures 3–11 | [Paper figures](paper_figures.md) |
| Understand the model, normalization, methods, and array conventions | [Algorithms and conventions](algorithms.md) |

These documents describe the current repository implementation. The generic CSV workflow performs no EEG-specific preprocessing; see [Real-data workflow](real_data.md) for the separate specialized pipeline.
