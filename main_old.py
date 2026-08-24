import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, mean_squared_error
from sklearn.model_selection import cross_val_score


# 1) Loading Dataset
housing = pd.read_csv("housing.csv")

# 2) Creating a Stratified Test set
housing['income_cat'] = pd.cut(housing['median_income'],
                               bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf], labels =[1, 2, 3, 4, 5])

split = StratifiedShuffleSplit(n_splits = 1 , test_size = 0.2, random_state = 42)

for train_index, test_index in split.split(housing, housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop('income_cat', axis=1) # We will work on this data for training the model
    strat_test_set = housing.loc[test_index].drop('income_cat', axis=1)
    
# We will now work on the copy of the training set to avoid any modifications to the original data
housing = strat_train_set.copy()

# 3) List the features and the labels
housing_labels = housing['median_house_value'].copy()
housing = housing.drop('median_house_value', axis=1)

print(housing, housing_labels)

# 4) Seperating the numerical and categorical columns
num_attribs = housing.drop('ocean_proximity', axis=1).columns.tolist()
cat_attribs = ['ocean_proximity']

# 5) Lets Create a pipeline  

# Pipeline for numerical columns
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Pipeline for categorical columns
cat_pipeline = Pipeline([
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# 6) Combining the numerical and categorical pipelines
full_pipeline = ColumnTransformer([
    ('num', num_pipeline, num_attribs),
    ('cat', cat_pipeline, cat_attribs)
])

# 7) Transforming the data using the pipeline
housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared.shape)

# 8) Training the model


# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
# lin_rmse = root_mean_squared_error(housing_labels, lin_preds) # we dont want Rmse to be squared
lin_rmses = -cross_val_score(lin_reg, housing_prepared, housing_labels, scoring="neg_mean_squared_error", cv=10)
# print("The root mean squared error for Linear Regression is : ", lin_rmse)
print(pd.Series(lin_rmses).describe())

# Decision Tree Model
dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing_prepared, housing_labels)
dec_preds = dec_reg.predict(housing_prepared)
#dec_rmse = root_mean_squared_error(housing_labels, dec_preds) # we dont want Rmse to be squared
dec_rmses = -cross_val_score(dec_reg, housing_prepared, housing_labels, scoring="neg_mean_squared_error", cv=10)
# print("The root mean squared error for Decision Tree Model is : ", dec_rmse)
print(pd.Series(dec_rmses).describe())


# Random Forest Model
rf_reg = RandomForestRegressor()
rf_reg.fit(housing_prepared, housing_labels)
rf_preds = rf_reg.predict(housing_prepared)
# rf_rmse = root_mean_squared_error(housing_labels, rf_preds) # we dont want Rmse to be squared
rf_rmses = -cross_val_score(rf_reg, housing_prepared, housing_labels, scoring="neg_mean_squared_error", cv=10)
# print("The root mean squared error for Random Forest Model is : ", rf_rmse)
print(pd.Series(rf_rmses).describe())


# Here we can see that the Random Forest Model is performing better than the other two models. So we will use this model for our final predictions.