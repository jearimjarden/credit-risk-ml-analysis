#🚀 Credit Risk ML Analysis with Decision-Oriented Evaluation

A machine learning analysis project focused on predicting loan default risk while addressing class imbalance, model limitations, and business-driven decision thresholds.

#🔥 Why This Project Stands Out
- 🧠 Uses PRC-AUC instead of accuracy for imbalanced classification
- 📊 Performs model behavior and failure analysis, not just training
- ⚖️ Connects ML output to business decision-making (threshold tuning)
- 🔍 Identifies data limitations as the main bottleneck, not model choice
- 📉 Explains why ROC-AUC can be misleading in imbalanced datasets

# Problem
This project try to predict if the person has serious deliquency in 2 years or not.

 This is a supervised binary classification problem where:
 - 1 indicates a high-risk borrower
 - 0 indicates a low-risk borrower
 
The goal is not only to build a predictive model, but to support decision-making in loan approval.

Incorrect predictions have real consequences:
- False negatives (missed defaulters) lead to financial loss
- False positives (rejected good borrowers) reduce business opportunity

# Dataset
The dataset used is the "Give Me Some Credit" dataset, containing anonymized financial and behavioral features.

Key characteristics:

- Imbalanced dataset:
  Approximately 139,974 non-default cases vs 10,026 default cases

- Feature properties:
  All features are numerical, including credit utilization, debt ratio, and payment history

- Missing data:
  Missing values exist in:
  - MonthlyIncome
  - NumberOfDependents  
  These were imputed using mean values

- Correlation:
  Several delinquency-related features are highly correlated:
  - NumberOfTime30-59DaysPastDueNotWorse
  - NumberOfTime60-89DaysPastDueNotWorse
  - NumberOfTimes90DaysLate

This suggests overlapping information about payment behavior rather than independent signals.


# Approach

Two models were trained:

- Logistic Regression (baseline, interpretable)
- Random Forest (non-linear, capable of capturing complex patterns)

The objective was to compare linear vs non-linear decision boundaries.

Evaluation was performed using PRC-AUC due to class imbalance.

Results from cross-validation:
- Logistic Regression: 0.234
- Random Forest: 0.390

Interpretation:

The significantly better performance of Random Forest indicates that:
- The relationship between features and default risk is not purely linear
- There exists usable signal in the data

However, the overall PRC-AUC remains relatively low, suggesting:
- Weak separability between classes
- Significant overlap between default and non-default cases

# Evaluation Strategy

Accuracy is not used as a primary metric due to class imbalance.

In this dataset, the majority class (non-default) dominates. 
A model can achieve high accuracy by simply predicting all samples as non-default, 
while completely failing to identify actual defaulters.

Therefore, accuracy does not reflect the model’s ability to detect the minority class.

Instead, PRC-AUC (Precision-Recall Curve AUC) is used as the main evaluation metric.

PRC-AUC focuses on:
- Precision: how many predicted defaulters are actually correct
- Recall: how many actual defaulters are successfully detected

This makes it more suitable for imbalanced problems where the minority class is critical.

ROC-AUC is used as a secondary metric.

ROC-AUC measures the model’s ability to rank positive samples higher than negative ones 
across all thresholds, independent of class distribution.

However, ROC-AUC can still appear high even when the model performs poorly on the minority class, 
because it considers true negatives heavily.

Therefore:
- PRC-AUC reflects real-world performance on defaulters
- ROC-AUC reflects overall ranking ability

# Key Insights

ROC-AUC can be misleading in imbalanced datasets.

ROC-AUC measures how well the model ranks positive samples above negative ones. 
However, due to the large number of negative samples, the model can achieve a high ROC-AUC 
even if it performs poorly on identifying actual defaulters.

This makes ROC-AUC insufficient for evaluating real-world performance in this problem.

PRC-AUC provides a more realistic view.

PRC-AUC evaluates the precision-recall tradeoff across thresholds, focusing on the minority class. 
A low PRC-AUC indicates that the model struggles to confidently distinguish defaulters from non-defaulters.

From the probability distribution:

- Many samples from both classes fall within the 0.4–0.6 range
- Very few positive samples have high predicted probabilities (> 0.6)

This indicates strong overlap between classes and weak separability.

As a result:
- Increasing the threshold improves precision but sharply reduces recall
- Decreasing the threshold improves recall but significantly reduces precision

Although the F1 score peaks around thresholds 0.4–0.6, the absolute value remains low, 
indicating that neither precision nor recall is strong.

This suggests that:
- The model captures some signal from the data
- However, the signal is weak and insufficient for confident decision boundaries

# Failure Analysis

The model fails to clearly separate positive (default) and negative (non-default) classes.

This is evident from the predicted probability distribution:
- A large number of both classes fall within the 0.4–0.6 range
- Very few positive samples receive high confidence scores (> 0.8)

This indicates that the model is uncertain when predicting defaults and lacks strong decision boundaries.

Why the model fails:

The primary issue is not the model, but the data.

The features provide only weak signal for distinguishing defaulters from non-defaulters:
- Many borrowers share similar financial profiles (e.g., similar debt ratio or credit usage) but have different outcomes
- Delinquency-related features are correlated, meaning they repeat similar information rather than adding new signal
- Important real-world factors are missing, leading to incomplete representation of risk

As a result:
- The model can learn general patterns (reflected by relatively higher ROC-AUC)
- But it cannot confidently separate the two classes (reflected by low PRC-AUC)

What data is missing:

The dataset lacks features that capture key real-world risk drivers, such as:
- Income stability (e.g., job type, employment duration)
- Sudden financial shocks (e.g., medical expenses, job loss)
- Behavioral signals over time (e.g., transaction patterns, spending trends)

Without these features:
- Different risk profiles appear similar in the data
- The model is forced to make decisions based on incomplete and ambiguous signals

# Decision Layer


From a business perspective, the cost of giving a loan to a high-risk borrower (false negative) is significantly higher than rejecting a low-risk borrower (false positive).

Therefore, the model should prioritize recall over precision.

A lower threshold (around 0.4) is selected to increase recall and capture more potential defaulters.

At this threshold:
- More high-risk borrowers are correctly identified (higher recall)
- More low-risk borrowers may be incorrectly rejected (lower precision)

If the threshold is increased:
- Precision improves (fewer false positives)
- But recall drops, meaning more high-risk borrowers are missed

This creates unacceptable financial risk, as more loans would be given to borrowers likely to default.

If the threshold is decreased further:
- Recall increases, minimizing the chance of missing defaulters
- However, precision drops significantly, leading to excessive rejection of good customers

Given the weak separability of the model:
- No threshold provides both strong precision and recall
- The decision must align with business risk tolerance

In this case, prioritizing recall with a threshold around 0.4 provides a safer strategy to minimize financial loss.