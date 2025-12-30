**Customer Churn Prediction – Machine Learning Project**

**Overview**



This project focuses on analysing customer data and building a machine learning model to predict customer churn. The goal is to identify patterns in customer behaviour that can help organisations proactively reduce customer attrition and improve retention strategies.



The project follows a complete data science workflow, including data cleaning, exploratory data analysis, feature engineering, model development, and performance evaluation.



**Dataset**



The dataset contains customer-level information including:



* Customer demographics (age, gender, marital status)
* Income classification
* Customer interaction data
* Churn status (target variable)



The churn label was provided in a separate sheet and merged with customer data using a unique customer ID, reflecting real-world data integration practices.



**Exploratory Data Analysis**



Exploratory analysis was performed to:



* Understand the structure and quality of the data
* Identify class imbalance in churn outcomes
* Analyse demographic distributions
* Detect potential issues affecting model performance
* Visualisations such as histograms and bar charts were used to support analysis.



**Data Preprocessing**



The following preprocessing steps were applied:



* Handling missing values
* Encoding categorical variables using one-hot encoding
* Removing datetime features unsuitable for modelling
* Converting boolean values to numerical format



**Feature scaling**



Train-test split with stratification



These steps ensured the dataset was clean and ready for machine learning.



**Model Development**



A Random Forest Classifier was selected due to its strong performance on structured data and ability to model non-linear relationships.



Key modelling choices:



* 200 decision trees
* Class weighting to handle imbalance
* 80/20 train-test split



**Model Performance**



* Accuracy: ~64%
* Precision (Churn): 0.16
* Recall (Churn): 0.17
* F1-score (Churn): 0.16



Although overall accuracy is moderate, the model highlights common challenges in churn prediction, particularly class imbalance and low churn frequency.



**Key Insights**

* Churn prediction is highly affected by class imbalance
* The model performs well on non-churned customers
* Recall for churned customers remains the main challenge
* Feature engineering and resampling could significantly improve results



**Technologies Used**



* Python
* Pandas \& NumPy
* Matplotlib
* Scikit-learn
* Jupyter Notebook



**Conclusion**



This project demonstrates an end-to-end machine learning workflow for customer churn prediction, from raw data processing to model evaluation. It highlights both the technical and analytical challenges involved in working with real-world datasets and provides a strong foundation for further model development and business deployment.

