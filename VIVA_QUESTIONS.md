# Viva Questions & Answers

1. **What is the objective of this project?**  
   To estimate final examination marks from attendance, study hours, previous marks and assignment completion using regression models.

2. **What is machine learning?**  
   Machine learning is a way for computers to learn patterns from data and use those patterns to make predictions.

3. **Which type of machine learning is used?**  
   Supervised learning, because the training dataset includes input features and a known target (`final_marks`).

4. **Why is this a regression problem?**  
   The target is a continuous numeric value (marks), not a class label.

5. **Which algorithms are compared?**  
   Linear Regression, Random Forest Regression and Decision Tree Regression.

6. **What is Linear Regression?**  
   A model that estimates a numeric target using a linear relationship between input variables and the target.

7. **What is a Decision Tree Regressor?**  
   A tree-based model that splits data into groups using feature conditions and predicts a numeric value.

8. **What is Random Forest Regression?**  
   An ensemble that averages predictions from multiple decision trees to improve stability.

9. **What is train-test splitting?**  
   Dividing data into training records used to fit a model and test records used to evaluate it on unseen examples.

10. **What is cross-validation?**  
    Repeating model evaluation across multiple data folds so results are less dependent on one train-test split.

11. **What is R²?**  
    A metric that measures how well predictions explain variation in the target. It can be negative.

12. **What is MAE?**  
    Mean Absolute Error, the average absolute difference between actual and predicted marks.

13. **What is RMSE?**  
    Root Mean Squared Error, which gives more weight to larger prediction errors.

14. **Why is preprocessing inside a pipeline?**  
    So imputation and scaling are fitted only on training folds, reducing data leakage.

15. **Why is StandardScaler used?**  
    It standardizes feature scales for algorithms such as Linear Regression.

16. **Why does Random Forest not require scaling?**  
    Tree-based models split by feature thresholds and generally do not depend on feature scale.

17. **What is data leakage?**  
    When information from test data improperly influences model training or preprocessing.

18. **What is Streamlit?**  
    A Python framework for creating interactive data applications and dashboards.

19. **What is Plotly used for?**  
    Creating interactive charts and visualizations.

20. **What are the limitations?**  
    The included data is synthetic, predictions are estimates, and model performance on real students may differ.

21. **Can this system predict multiple students?**  
    Yes. The Batch Prediction tab accepts a CSV with the four input features and exports predictions.

22. **Is the prediction guaranteed?**  
    No. It is a model-based estimate and should not be treated as a guaranteed exam result.
