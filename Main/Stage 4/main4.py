#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import pandas as pd
import tensorflow as tf

print("--Get data--")
input_data = pd.read_csv('../Stage 1/data-cleaned.csv')

# Followed pandas docs https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html
print("--Convert to dataframe--")
df = pd.DataFrame(input_data)


# In[ ]:


# used pandas docs for dataframe functions https://pandas.pydata.org/docs/reference/frame.html
missing_values = df.isnull().sum()
duplicate_rows = df.duplicated().sum()
statistics = df.describe()

summary_df = pd.DataFrame({
    "Metric": ["Missing Values", "Duplicate Rows"],
    "Count": [missing_values.sum(), duplicate_rows]
})

print("--Missing Value Counts--")
print(missing_values.to_string())  
print(f"\nDuplicate Rows: {duplicate_rows}\n")

print("--General Stats--")
print(statistics)


# In[ ]:


from sklearn.model_selection import train_test_split

# this section of code was based on https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
X = df.drop(columns=["User_ID", "Calories"])
y = df["Calories"] 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.14, random_state=42
)

print('--', len(X_train), 'test set--')
print('--', len(X_test), 'test set--')


# In[ ]:


# Added one-hot encoding for Stage 4
# Adapted from previous assignment for 433
gender_categories = ['male', 'female'] 
gender_lookup = tf.keras.layers.StringLookup(vocabulary=gender_categories, output_mode='one_hot')

gender_train = gender_lookup(np.array(X_train['Gender']))
gender_test = gender_lookup(np.array(X_test['Gender']))

X_train = X_train.drop(columns=['Gender'])
X_test = X_test.drop(columns=['Gender'])

X_train = np.concatenate([X_train, gender_train.numpy()], axis=1)
X_test = np.concatenate([X_test, gender_test.numpy()], axis=1)


# In[ ]:


print("--Process Data--")
tf.convert_to_tensor(X_test)
tf.convert_to_tensor(X_train)

normalizer = tf.keras.layers.Normalization(axis=-1)
normalizer.adapt(np.array(X_train))
x_train = normalizer(np.array(X_train))
x_test = normalizer(np.array(X_test))


# In[ ]:


# STAGE 2 MODEL
print("--Model Stage 2--")

model = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1, activation='linear') 
])

model.compile(optimizer='adam', loss='mse', metrics=['mae']) 

model.fit(x_train, y_train, epochs=10, batch_size=128, validation_data=(x_test, y_test), verbose=2)


from sklearn.metrics import median_absolute_error, r2_score

print("--Evaluate model--")
y_train_pred = model.predict(x_train)
y_test_pred = model.predict(x_test)

# Used MAE from  scikit-learn for the following calculations https://scikit-learn.org/stable/modules/generated/sklearn.metrics.median_absolute_error.html
train_mae = median_absolute_error(y_train, y_train_pred, multioutput='raw_values')
test_mae = median_absolute_error(y_test, y_test_pred, multioutput='raw_values')

print(f"Train / Test MAE: {train_mae} / {test_mae}")


# In[ ]:


# STAGE 3 MODEL
print("--Model Stage 3--")

model2 = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(1, activation='linear') 
])

model2.compile(optimizer='adam', loss='mse', metrics=['mae']) 

model2.fit(x_train, y_train, epochs=60, batch_size=128, validation_data=(x_test, y_test), verbose=2)


# In[ ]:


from sklearn.metrics import median_absolute_error

print("--Evaluate model--")
y_train_pred2 = model2.predict(x_train)
y_test_pred2 = model2.predict(x_test)

# Used MAE from  scikit-learn for the following calculations https://scikit-learn.org/stable/modules/generated/sklearn.metrics.median_absolute_error.html
train_mae2 = median_absolute_error(y_train, y_train_pred2, multioutput='raw_values')
test_mae2 = median_absolute_error(y_test, y_test_pred2, multioutput='raw_values')

print(f"Train / Test MAE: {train_mae2} / {test_mae2}")


# In[107]:


# STAGE 4 MODEL
from tensorflow.keras import regularizers

print("--Model Stage 4--")

model3 = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.005)),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.005)),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.005)),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(1, activation='linear'),
])

model3.compile(optimizer='adam', loss='mse', metrics=['mae']) 

model3.fit(x_train, y_train, epochs=50, batch_size=128, validation_data=(x_test, y_test), verbose=2)


# In[108]:


from sklearn.metrics import median_absolute_error

print("--Evaluate model--")
y_train_pred3 = model3.predict(x_train)
y_test_pred3 = model3.predict(x_test)

# Used MAE from  scikit-learn for the following calculations https://scikit-learn.org/stable/modules/generated/sklearn.metrics.median_absolute_error.html
train_mae3 = median_absolute_error(y_train, y_train_pred3, multioutput='uniform_average')
test_mae3 = median_absolute_error(y_test, y_test_pred3, multioutput='uniform_average')

print(f"Train / Test MAE: {train_mae3:.4f} / {test_mae3:.4f}")

