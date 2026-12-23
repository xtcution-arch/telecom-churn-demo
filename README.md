# Telecom churn prediction

This independent exercise revisits a problem from a telecom internship. All features and labels are simulated. No employer data, internal code or business results are included.

Run `python3 churn.py` with Python 3.9 or later. It writes scores.csv with the test features, simulated labels and leaf scores.

If a retention team could contact only 10% of customers, how many churners would it reach? The script trains a binary decision tree on 2,000 simulated customers using weighted Gini impurity, a maximum depth of four and a minimum of 30 observations per leaf. The score is the training churn rate in that leaf.

In a separate sample of 500 customers, 80 churned. The 50 highest scores captured 26 of them (32.5% recall). Ties follow input order. Random selection would capture eight on average. The simulation explicitly assigns higher risk to some groups, so this test illustrates the method only. Real deployment would require validation on later cohorts.
