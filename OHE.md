```python
X_train_float = X_train.select_dtypes(["float32", "float16", "float64"])
X_test_float = X_test.select_dtypes(["float32", "float16", "float64"])
X_train_obj = X_train.select_dtypes(["object"])
X_test_obj = X_test.select_dtypes(["object"])
ohe = {}

for column in X_train_obj.columns:
    ohe[column] = OneHotEncoder(handle_unknown='ignore')
    ohe[column].fit(X_train_obj.loc[:, [column]])

    new_df = pd.DataFrame(ohe[column].transform(X_train_obj.loc[:, [column]]).toarray(), columns=list(ohe[column].categories_[0]), index=X_train.index)
    new_df.columns = [column+"=="+x for x in new_df.columns]
    X_train_obj = pd.concat([X_train_obj.drop(column, axis=1), new_df], axis=1)

    new_df = pd.DataFrame(ohe[column].transform(X_test_obj.loc[:, [column]]).toarray(), columns=list(ohe[column].categories_[0]), index=X_test.index)
    new_df.columns = [column+"=="+x for x in new_df.columns]
    X_test_obj = pd.concat([X_test_obj.drop(column, axis=1), new_df], axis=1)
X_train = pd.concat([X_train_float, X_train_obj], axis=1)
X_test = pd.concat([X_test_float, X_test_obj], axis=1)

```