#!/usr/bin/env python
# coding: utf-8

# In[17]:


import numpy as np
import pandas as pd
import tensorflow as tf

print("--Get data--")
input_data = pd.read_csv('../Stage 1/data-cleaned.csv')

# Followed pandas docs https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html
print("--Convert to dataframe--")
df = pd.DataFrame(input_data)


# In[18]:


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


# In[19]:


from sklearn.model_selection import train_test_split

# this section of code was based on https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
X = df.drop(columns=["User_ID", "Gender", "Calories"])
y = df["Calories"] 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.14, random_state=42
)

print('--', len(X_train), 'test set--')
print('--', len(X_test), 'test set--')


# In[20]:


print("--Process Data--")
tf.convert_to_tensor(X_test)
tf.convert_to_tensor(X_train)

normalizer = tf.keras.layers.Normalization(axis=-1)
normalizer.adapt(np.array(X_train))
x_train= normalizer(np.array(X_train))
x_test = normalizer(np.array(X_test))

print("X_train shape:", x_train.shape)
print("X_test shape:", x_test.shape)


# In[23]:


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


# In[24]:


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


# In[25]:


from sklearn.metrics import median_absolute_error

print("--Evaluate model--")
y_train_pred2 = model2.predict(x_train)
y_test_pred2 = model2.predict(x_test)

# Used MAE from  scikit-learn for the following calculations https://scikit-learn.org/stable/modules/generated/sklearn.metrics.median_absolute_error.html
train_mae2 = median_absolute_error(y_train, y_train_pred2, multioutput='raw_values')
test_mae2 = median_absolute_error(y_test, y_test_pred2, multioutput='raw_values')

print(f"Train / Test MAE: {train_mae2} / {test_mae2}")


# In[33]:


# Visualizations

import matplotlib.pyplot as plt
import seaborn as sns

col = X_test["Duration"]

plt.figure(figsize=(10, 5))
sns.scatterplot(x=col, y=y_test, label="Actual", alpha=0.5)
plot1 = sns.scatterplot(x=col, y=y_test_pred.flatten(), label="Predicted", alpha=0.5)

plt.xlabel("Duration")
plt.ylabel("Calories")
plt.title("Duration vs. Predicted Calories")
plt.legend()
plot1.figure.savefig('plot1.jpg')
plt.show()

error = y_test - y_test_pred.flatten()

plt.figure(figsize=(10, 5))
plot2 = sns.scatterplot(x=col, y=error, alpha=0.5)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel("Duration")
plt.ylabel("Prediction Error (Actual - Predicted)")
plt.title("Prediction Error vs. Duration")
plot2.figure.savefig('plot2.jpg')
plt.show()

error2 = y_test - y_test_pred2.flatten()

plt.figure(figsize=(10, 5))
plot3 = sns.scatterplot(x=col, y=error2, alpha=0.5)
plt.axhline(0, color='r', linestyle='--') 
plt.xlabel("Duration")
plt.ylabel("Prediction Error (Actual - Predicted)")
plt.title("Prediction Error vs. Duration")
plot3.figure.savefig('plot3.jpg')
plt.show()


