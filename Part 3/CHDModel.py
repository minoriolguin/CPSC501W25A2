#!/usr/bin/env python
# coding: utf-8

# # Original Author: Minori Olguin

# In[24]:


import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

tf.random.set_seed(1234)

print("--Get data--")
input_data = pd.read_csv('heart.csv')

print("--Convert to dataframe--")
df = pd.DataFrame(input_data)

print("--Split data--")
# the next section was based on https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
# and https://github.com/scikit-learn/scikit-learn/blob/98ed9dc73/sklearn/model_selection/_split.py#L2734
X_train, X_test, y_train, y_test = train_test_split(
    df, df['chd'], test_size=0.14, random_state=42, stratify=df["chd"]
)

X_train.to_csv('heart_train.csv', index=False)
X_test.to_csv('heart_test.csv', index=False)


# In[25]:


# This part of the assignment is based on a previous assignment I wrote for CPSC 433
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import regularizers

print("--Get data--")
heart_test = pd.read_csv('heart_test.csv')
heart_train = pd.read_csv('heart_train.csv')

heart_test['famhist'] = heart_test['famhist'].map({'Present':1, 'Absent':0})
heart_train['famhist'] = heart_train['famhist'].map({'Present':1, 'Absent':0})

X_test = heart_test.drop(columns=['row.names', 'chd'])
X_train = heart_train.drop(columns=['row.names', 'chd'])

y_test = heart_test['chd']
y_train = heart_train['chd']

print('--', len(X_test), 'test set--')
print('--', len(X_train), 'train set--')

print("--Process data--")
# Normalizing data
normalizer = tf.keras.layers.Normalization(axis=-1)
normalizer.adapt(np.array(X_train))
X_train_normalized = normalizer(X_train)
X_test_normalized = normalizer(np.array(X_test))

# Converting data to tensor
X_train_tensor = tf.convert_to_tensor(X_train_normalized)
X_test_tensor = tf.convert_to_tensor(X_test_normalized)
y_train_tensor = tf.convert_to_tensor(y_train)
y_test_tensor = tf.convert_to_tensor(y_test)


# In[158]:


import tensorflow as tf
from tensorflow.keras import regularizers

print("--Make model--")

model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.008)),
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.008)),
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.008)),
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.008)),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(1, activation='relu'),
])

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("--Fit model--")
history = model.fit(X_train_tensor, y_train_tensor,epochs=50,validation_data=(X_test_tensor, y_test_tensor),verbose=2)


# In[160]:


print("--Evaluate model--")
model_loss1, model_acc1 = model.evaluate(X_train_tensor, y_train_tensor, verbose=2)
model_loss2, model_acc2 = model.evaluate(X_test_tensor, y_test_tensor, verbose=2)
print(f"Train / Test Accuracy: {model_acc1*100:.1f}% / {model_acc2*100:.1f}%")
# code modified from MNIST-Starter.ipynb


# In[161]:


# model.save("CHDModel.keras")


# In[162]:


# CHDmodel = tf.keras.models.load_model('CHDModel.keras')
# model_loss1, model_acc1 = model.evaluate(X_train_tensor, y_train_tensor, verbose=2)
# model_loss2, model_acc2 = model.evaluate(X_test_tensor, y_test_tensor, verbose=2)
# print(f"Train / Test Accuracy: {model_acc1*100:.1f}% / {model_acc2*100:.1f}%")


# In[163]:


import matplotlib.pyplot as plt

history_dict = history.history
training_accuracy = history_dict['accuracy']
validation_accuracy = history_dict['val_accuracy']
training_loss = history_dict['loss']
validation_loss = history_dict['val_loss']
epochs = range(1, len(training_loss) + 1)

# Plot training and validation loss
plt.figure(figsize=(10, 5))
plt.plot(epochs, training_loss, 'b-', label='Training Loss')  
plt.plot(epochs, validation_loss, 'r--', label='Validation Loss')  
plt.title('Training and Validation Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Binary Cross-Entropy Loss')
plt.legend()

plt.show()

# code adapted from https://www.tensorflow.org/tutorials/keras/overfit_and_underfit 

