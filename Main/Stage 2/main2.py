#!/usr/bin/env python
# coding: utf-8

# In[28]:


import numpy as np
import pandas as pd
import tensorflow as tf

print("--Get data--")
input_data = pd.read_csv('../Stage 1/data-cleaned.csv')

# Followed pandas docs https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html
print("--Convert to dataframe--")
df = pd.DataFrame(input_data)


# In[31]:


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


# In[34]:


from sklearn.model_selection import train_test_split

# this section of code was based on https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
X = df.drop(columns=["User_ID", "Gender", "Calories"])
y = df["Calories"] 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.14, random_state=42
)

print('--', len(X_train), 'test set--')
print('--', len(X_test), 'test set--')


# In[35]:


import tensorflow as tf
import numpy as np

print("--Process Data--")
tf.convert_to_tensor(X_test)
tf.convert_to_tensor(X_train)

normalizer = tf.keras.layers.Normalization(axis=-1)
normalizer.adapt(np.array(X_train))
x_train= normalizer(np.array(X_train))
x_test = normalizer(np.array(X_test))

print("X_train shape:", x_train.shape)
print("X_test shape:", x_test.shape)


# In[36]:


import tensorflow as tf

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


# In[38]:


from sklearn.metrics import median_absolute_error, r2_score

print("--Evaluate model--")
y_train_pred = model.predict(x_train)
y_test_pred = model.predict(x_test)

# Used MAE from  scikit-learn for the following calculations https://scikit-learn.org/stable/modules/generated/sklearn.metrics.median_absolute_error.html
train_mae = median_absolute_error(y_train, y_train_pred, multioutput='raw_values')
test_mae = median_absolute_error(y_test, y_test_pred, multioutput='raw_values')

print(f"Train / Test MAE: {train_mae} / {test_mae}")

