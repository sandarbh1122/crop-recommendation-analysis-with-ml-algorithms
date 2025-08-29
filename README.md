# Crop Recommendation Analysis with ML Algorithms

A comprehensive machine learning project that analyzes soil and climate data to recommend the best crops for cultivation using multiple ML algorithms.

## Overview

This project uses three different machine learning algorithms to predict crop recommendations based on:
- **N** (Nitrogen content in soil)
- **P** (Phosphorus content in soil) 
- **K** (Potassium content in soil)
- **Temperature** (in Celsius)
- **Humidity** (relative humidity in %)
- **pH** (pH value of soil)
- **Rainfall** (rainfall in mm)

## Algorithms Used

1. **K-Nearest Neighbors (KNN)**: Finds the optimal number of neighbors for classification
2. **Decision Tree**: Determines the best maximum depth for the tree
3. **Random Forest**: Analyzes performance across different depths with training/testing accuracy

## Dataset

The analysis uses the Crop Recommendation Dataset containing 2200+ samples with soil and climate parameters for 22 different crop types.

## Files

- `crop_recommendation_analysis.py` - Main analysis script
- `Crop_recommendation.csv` - Dataset file
- `requirements.txt` - Python dependencies
- `run_analysis.bat` - Windows batch file for easy execution

## Installation

1. Clone this repository:
```bash
git clone <your-repo-url>
cd crop-recommendation-analysis-with-ml-algorithms
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Run the batch file (Windows)
Double-click `run_analysis.bat` in the project directory.

### Option 2: Run manually
```bash
python crop_recommendation_analysis.py
```

## Output

The script will:
- Display dataset information
- Show training/testing data splits
- Generate three visualization plots:
  - KNN accuracy vs neighbors
  - Decision Tree accuracy vs depth
  - Random Forest performance metrics
- Print best parameters and accuracy scores for each algorithm

## Requirements

- Python 3.7+
- numpy
- pandas
- matplotlib
- scikit-learn

## Results

The analysis typically shows:
- **KNN**: Best performance with optimal neighbor count
- **Decision Tree**: Optimal depth for maximum accuracy
- **Random Forest**: Best overall performance with training/testing accuracy comparison

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this analysis.

## License

This project is open source and available under the MIT License.
