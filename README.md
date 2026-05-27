# Day 10 - AdaBoost Classification on Titanic Dataset

This project is part of my Machine Learning learning journey, where I implemented the
**AdaBoost Classifier** on the Titanic dataset to predict passenger survival.

## Project Overview

AdaBoost, short for **Adaptive Boosting**, is an ensemble learning algorithm that combines
multiple weak learners to build a stronger classifier. In this project, I used the Titanic
dataset and built a classification pipeline that includes preprocessing, encoding, train-test 
splitting, model training, and evaluation.

The project demonstrates a complete machine learning workflow on structured tabular data 
using Python and Scikit-learn.

## Dataset

The dataset used in this project is `titanic.csv`.

### Target Variable
- `survived`

### Features Used
- `pclass`
- `sex`
- `age`
- `sibsp`
- `parch`
- `fare`
- `embarked`
- `class`
- `who`
- `adult_male`
- `embark_town`
- `alive`
- `alone`

## Preprocessing Steps

The following preprocessing steps were applied before training the model:

- Loaded the dataset using Pandas
- Imputed missing values in:
  - `age` using mean
  - `fare` using mean
  - `embarked` using most frequent value
  - `embark_town` using most frequent value
- Dropped the `deck` column due to a high number of missing values
- Applied `OrdinalEncoder` to categorical columns:
  - `sex`
  - `embarked`
  - `class`
  - `who`
  - `embark_town`
  - `alive`
- Converted boolean columns to integers:
  - `adult_male`
  - `alone`

## Model Used

The model used in this project is:

```python
AdaBoostClassifier(
    n_estimators=100,
    learning_rate=1.0,
    random_state=0
)
```

## Train-Test Split

The dataset was divided into training and testing sets using:

- `test_size = 0.30`
- `random_state = 0`
- `stratify = y`

## Evaluation Metric

The model was evaluated using **accuracy score**.

```python
print("Accuracy:", accuracy_score(y_test, y_pred))
```

## Result

The notebook output currently shows:

```python
Accuracy: 1.0
```

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Google Colab / Jupyter Notebook

## Project Workflow

1. Import required libraries
2. Load the Titanic dataset
3. Handle missing values
4. Drop highly missing or unnecessary columns
5. Encode categorical features
6. Convert boolean features into numeric format
7. Split data into training and testing sets
8. Train AdaBoost classifier
9. Make predictions
10. Evaluate model accuracy

## Learning Outcomes

Through this project, I learned:

- How AdaBoost works for classification problems
- How to preprocess mixed-type tabular datasets
- How to handle missing values using `SimpleImputer`
- How to encode categorical features using `OrdinalEncoder`
- How to train and evaluate an ensemble model using Scikit-learn

## Future Improvements

- Perform hyperparameter tuning
- Use cross-validation for more robust evaluation
- Compare AdaBoost with Random Forest, XGBoost, and Logistic Regression
- Analyze feature importance
- Validate whether the very high accuracy indicates possible target leakage

## Files

```bash
day_10_ml_adaboost/
│── day_10(ml)_.ipynb
│── titanic.csv
│── README.md
```

## Author

**Arvind**

## Note

This project is part of my ongoing **Day 10 in Machine Learning** series, where I consistently build and document machine learning concepts with hands-on implementation.
