# Import Required Modules

from data_preprocessing import load_invoice_data,validate_data,clean_data,get_features,scale_features
from clustering import (find_best_cluster,
plot_elbow,
plot_silhouette,
train_cluster_model,
add_cluster
)
from cluster_validation import cluster_analysis,perform_ttest

from model_training import split_data,scale_data,train_logistic,train_random_forest,train_xgboost

from model_evaluation import (evaluate_model,
classification_report_table,
confusion_matrix_plot,
compare_models,
select_best_model)

from hyperparameter_tuning import tune_xgboost

# Load Dataset

data_path='Data/inventory.db'

df=load_invoice_data(data_path)

# Data Validation & Cleaning
df_validation=validate_data(df)
df_clean=clean_data(df)

# Feature Extraction
X=get_features(df_clean)

# Scale Data for Clustering
X_scaled=scale_features(X)

# Find Optimal Number of Clusters
cluster_result=find_best_cluster(X_scaled)
plot_elbow(cluster_result)
plot_silhouette(cluster_result)

# Train K-Means Clustering Model
cluster=train_cluster_model(X_scaled,cluster_result['best_k'])
final_df=add_cluster(df_clean,cluster)

# Cluster Validation

cluster_analysis(final_df)

exclude_cols = [ "ponumber","Cluster"]

metrics=[col for col in final_df.columns if col not in exclude_cols]

results, significant_features, non_significant_features=perform_ttest(final_df,metrics)

# Train-Test Split
X_train,X_test,y_train,y_test=split_data(final_df,significant_features)

# Scale Data for Classification
X_train_scaled,X_test_scaled=scale_data(X_train,X_test)

# Train Classification Models

logistic_model=train_logistic(X_train_scaled,y_train)

random_forest_model=train_random_forest(X_train_scaled,y_train)

xgb_model=train_xgboost(X_train_scaled,y_train)

# Evaluate Baseline Models
model_results=[]
model_results.append(evaluate_model(logistic_model,X_test_scaled,y_test,'Logistic regression'))
model_results.append(evaluate_model(random_forest_model,X_test_scaled,y_test,'Random Forest Classifier'))
model_results.append(evaluate_model(xgb_model,X_test_scaled,y_test,'XGB Classifier'))

# Compare Models & Select Best
comparison=compare_models(model_results)

best_model_name=select_best_model(comparison)

# Hyperparameter Tuning

if best_model_name == 'XGB Classifier':

        best_model=tune_xgboost(X_train_scaled,y_train)

elif best_model_name=='Random Forest Classifier':

        best_model=tune_random_forest(X_train_scaled,y_train)
elif best_model_name== 'Logistic regression':

        best_model=tune_logistic(X_train_scaled,y_train)

# Final Model Evaluation

evaluate_model(best_model, X_test_scaled, y_test, best_model_name)

# Visualization

confusion_matrix_plot(best_model,X_test_scaled,y_test)


classification_report_table(best_model,X_test_scaled,y_test)

                            