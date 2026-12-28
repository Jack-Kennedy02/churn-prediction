# Predicting Credit Card Customer Churn

Which credit card customers are about to leave, and who should the bank contact first? This project explores what sets churned customers apart, then builds a model to flag the ones at risk.

## Result

Gradient boosting with a 0.3 threshold **caught 282 of the 325 customers who left (87%)** in a test set of 2,026 customers it had never seen. **89% of its flags were correct.**

## Key findings

- **Card activity is the clearest sign of churn.** Churned customers made a median of 43 transactions, compared with 71 for existing customers.
- **At least half of churned customers had no revolving balance.** The median for existing customers was $1,364.
- **Churn rises with inactivity.** It reaches 21.5% at 3 inactive months, compared with 16.1% overall.

## Model comparison

Average scores from 5-fold cross-validation on the training data, at the default 0.5 threshold:

| Model | Precision | Recall | ROC-AUC |
|---|---|---|---|
| Logistic regression | 0.764 | 0.577 | 0.924 |
| Random forest | 0.922 | 0.773 | 0.986 |
| **Gradient boosting** | **0.930** | **0.848** | **0.990** |

I then lowered the threshold to 0.3 to catch more customers before they leave, using only the training data to choose it.

## Recommendation

Run the model monthly and contact customers with a 30% or higher chance of leaving, ideally before they reach 3 inactive months. Test a cash back offer on a random half of flagged customers to find out whether it keeps them.

## Limitations

- Recall was lower on the test set (87%) than in cross-validation (92%).
- The threshold assumes that losing a customer costs more than an unnecessary offer. The bank's real costs are unknown.
- The model uses gender, which raises fairness concerns. It should be retrained without gender and compared before use.
- The data can't show whether customers stopped using their card before or after deciding to leave.

## Data

10,127 credit card customers, from the [Credit Card Customers](https://www.kaggle.com/sakshigoyal7/credit-card-customers) dataset on Kaggle.

## How to run

1. Install the libraries: `pip install pandas scikit-learn matplotlib seaborn scipy notebook`
2. Run the notebooks in order:
   - `notebooks/01_cleaning_eda.ipynb` checks and cleans the raw data
   - `notebooks/02_eda.ipynb` explores what separates churned customers
   - `notebooks/03_modeling.ipynb` builds, compares and tests the models
