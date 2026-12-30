# Bank Customer Churn: EDA and Prediction

Analysis of 10,000 bank customers to find who is most likely to leave (churn), plus a model that predicts it. About 20% of the 
10,000 customers in this dataset churned.

Data: Bank Customer Churn dataset from Kaggle ("https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset")

Tools: Python, pandas, matplotlib, seaborn, scikit-learn

## Key findings
- **Age:** churn is under 12% for customers under 40 but over 50% for those in their 50s, nearly 3x the average.
- **Products:** 2 products is safest (about 8% churn). 3 to 4 products churn at 83% to 100% (small groups).
- **Germany:** about 32% churn, double France and Spain, even when comparing only customers with a balance.
- **Activity:** inactive members churn about 27% vs 14% for active ones.
- **Gender:** women churn more than men (about 25% vs 16%), in every age group.
- **No effect on their own:** tenure, credit card, salary, credit score.

## Model
Trained on 80% of the data, tested on 20% (2,000 customers). The test set was kept unseen during preprocessing.

| Model | Churn recall | Churn precision | ROC-AUC |
|---|---|---|---|
| Logistic regression | 0.19 | 0.59 | 0.775 |
| Logistic regression (balanced) | 0.70 | 0.39 | 0.777 |
| **Random forest (balanced)** | 0.73 at cutoff 0.4 | 0.53 at cutoff 0.4 | **0.856** |

- The random forest separates leavers from stayers best. (AUC 0.851 in 5-fold cross-validation).
- All features were kept: removing four weak ones lowered AUC to 0.817.
- At cutoff 0.4 the model catches about 73% of leavers, and about 53% of flagged customers really leave.

## Recommendations
- Flag at-risk customers with the model, starting with ages 40 to 60, inactive members and Germany.
- Review how 3 to 4 product bundles are sold.
- Set the cutoff by cost: lower it if a retention offer is cheap compared with losing a customer.

## Limitations
- Shows patterns, not causes.
- The 3 to 4 product groups are small, so their exact rates are uncertain.

## Files
- `analysis.ipynb`: cleaning and EDA
- `model.ipynb`: model building (needs `clean_bank_churn.csv`, created by the EDA notebook)

## How to run
1. `pip install pandas matplotlib seaborn scikit-learn`
2. Put the dataset in the same folder as the notebooks.
3. Run `analysis.ipynb`, then `model.ipynb`.

## Author
**Lalitha Budidi**

[LinkedIn] (https://www.linkedin.com/in/lalitha-budidi/?isSelfProfile=true)