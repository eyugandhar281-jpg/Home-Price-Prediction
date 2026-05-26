# Home Price Prediction with XGBoost

A beginner-friendly machine learning project using Python, Pandas, NumPy, Matplotlib, Scikit-learn, and XGBoost.

## Project Structure

```
home-price-prediction/
│
├── data/
│   └── housing.csv
├── notebook/
│   └── analysis.ipynb
├── src/
│   └── main.py
├── requirements.txt
└── README.md
```

## What this project does

- Loads a housing dataset from `data/housing.csv`
- Cleans the data
- Explores the dataset with simple visualizations
- Selects useful features
- Splits the data into training and test sets
- Trains an XGBoost regression model
- Evaluates the model using MAE, MSE, and R2 score
- Plots feature importance and actual vs predicted prices
- Predicts house price for a new sample input

## Installation

Open a terminal in VS Code and run:

```bash
pip install pandas numpy matplotlib scikit-learn xgboost
```

## Run the project

In the VS Code terminal, run:

```bash
python src/main.py
```

## If the CSV file is missing

The `src/main.py` script can create a sample dataset automatically if `data/housing.csv` is not found.

## Files

- `data/housing.csv`: sample dataset with income, number of schools, number of hospitals, crime rate, and house price.
- `src/main.py`: main Python script with data loading, cleaning, EDA, model training, evaluation, and prediction.
- `notebook/analysis.ipynb`: notebook version of the workflow for interactive exploration.
- `requirements.txt`: required Python packages.

## Notes for VS Code beginners

1. Open the folder `d:\XGBoost` in VS Code.
2. Open `src/main.py` and inspect the commented code.
3. Use the built-in terminal (`Ctrl+``) to run the script.
4. If you want to use the notebook, open `notebook/analysis.ipynb` in VS Code and run cells one by one.
