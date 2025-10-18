# PyConcept

![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

[//]: # ([![GitHub Workflow Status]&#40;https://img.shields.io/github/workflow/status/your-username/pyconcept/Python%20CI?label=tests&#41;]&#40;https://github.com/your-username/pyconcept/actions&#41;)

[//]: # ([![PyPI]&#40;https://img.shields.io/pypi/v/pyconcept.svg&#41;]&#40;https://pypi.org/project/pyconcept/&#41;)

## Introduction

`PyConcept` is a powerful Python package dedicated to the evolutionary analysis and causal relationship mining of academic research concepts. It leverages data from the OpenAlex open academic data platform and offers a suite of modular functionalities to help researchers deeply understand how scientific concepts evolve, burst, and the causal connections that exist between different concepts over time.

**Key Features Include:**

*   **Data Fetching (`data_fetch`)**: Flexibly retrieves academic papers and concept data from OpenAlex.
*   **Temporal Network Construction (`temporal_network`)**: Builds dynamic concept networks that change over time, based on concept co-occurrence relationships in papers.
*   **Dynamic Metrics Calculation (`temporal_metrics`)**: Computes and tracks various dynamic metrics for concepts within the network, such as centrality, clustering coefficients, and core-periphery status.
*   **Concept Burst Detection (`burst_detection`)**: Identifies statistically significant burst points in the weighted degree time series of concepts.
*   **Concept Burst Prediction (`burst_prediction`)**: Utilizes machine learning models to predict future burst trends of concepts.
*   **Dynamic Community Analysis (`community_analysis`)**: Detects the evolution of concept communities, analyzes community characteristics, and tracks node trajectories within communities.
*   **Granger Causality Analysis (`granger_causality`)**: Tests Granger causal relationships between different concept time series.

## Installation
install the latest version from GitHub or contribute to development:
```bash
#1.Clone the repository:
git clone https://github.com/your-username/pyconcept.git
cd pyconcept
#2.Install dependencies: 
pip install -r requirements.txt
#3.Install the package:
pip install .
```
## Quick Start
examples/sle_analysis.py provides a simple example demonstrating how to use PyConcept to fetch data, build networks, and calculate metrics.

## Contributing
Contributions are welcome! If you have any suggestions for improvements, new features, or bug reports, please submit them via GitHub issues or pull requests.

## License
This project is licensed under the MIT License. See the LICENSE file for details.

## Contact
Author: James-r-1219
Email: jxchen6854@163.com
GitHub: https://github.com/James-r-1219/PyConcept