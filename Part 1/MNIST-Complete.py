#!/usr/bin/env python
# coding: utf-8

# #Original Author: Jonathan Hudson
# #CPSC 501 W25

# In[2]:


import tensorflow as tf

tf.random.set_seed(1234)

print("--Get data--")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("--Process data--")
x_train, x_test = x_train / 255.0, x_test / 255.0


# In[5]:


print("--Make model--")
model = tf.keras.models.Sequential([
  tf.keras.layers.Flatten(input_shape=(28, 28)),
  tf.keras.layers.Dense(256, activation='relu'),
  tf.keras.layers.Dropout(0.3),
  tf.keras.layers.Dense(128, activation='relu'),
  tf.keras.layers.Dropout(0.2),
  tf.keras.layers.Dense(64, activation='relu'),
  tf.keras.layers.Dense(10, activation='softmax')
  ])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("--Fit model--")
model.fit(x_train, y_train, epochs=25, verbose=2)


# In[6]:


print("--Evaluate model--")
model_loss1, model_acc1 = model.evaluate(x_train,  y_train, verbose=2)
model_loss2, model_acc2 = model.evaluate(x_test,  y_test, verbose=2)
print(f"Train / Test Accuracy: {model_acc1*100:.1f}% / {model_acc2*100:.1f}%")


# In[7]:


# model.save("MNIST.keras")

# model = tf.keras.models.load_model('MNIST.keras')
# model_loss1, model_acc1 = model.evaluate(x_train,  y_train, verbose=2)
# model_loss2, model_acc2 = model.evaluate(x_test,  y_test, verbose=2)
# print(f"Train / Test Accuracy: {model_acc1*100:.1f}% / {model_acc2*100:.1f}%")

