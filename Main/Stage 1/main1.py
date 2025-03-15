#!/usr/bin/env python
# coding: utf-8

# #Original Author: Minori Olguin

# In[ ]:


import numpy as np
import pandas as pd
import tensorflow as tf

print("--Get data--")
input_data = pd.read_csv('data-input.csv')

# Followed pandas docs https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html
print("--Convert to dataframe--")
df = pd.DataFrame(input_data)

print("--Output to csv--")
df.to_csv('data.csv', index=False)


# In[83]:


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


print("--Output to cleaned csv--")
df.to_csv('data-cleaned.csv', index=False)


# In[72]:


import seaborn as sns
import matplotlib.pyplot as plt

# followed seaborn tutorial for  the graphs and syntax https://seaborn.pydata.org/tutorial/introduction.html

pair_plot = sns.pairplot(df, hue="Gender")
pair_plot.figure.savefig('pair_plot.jpg')
plt.show()

plt.figure(figsize=(10, 5)) 
plot1 = sns.lineplot(data=df,x='Body_Temp', y='Calories',hue='Gender')
plot1.figure.savefig('plot1.jpg')
plot1.set_title("Body Temp and Calories Burned Line Plot with Gender Hue")
plt.show()

plt.figure(figsize=(10, 5)) 
plot2 = sns.scatterplot(data=df,x='Duration', y='Calories',hue='Gender')
plot2.figure.savefig('plot2.jpg')
plot2.set_title("Duration and Calories Burned Scatter Plot with Gender Hue")
plt.show()

plt.figure(figsize=(10, 5)) 
plot3 = sns.lineplot(data=df,x='Heart_Rate', y='Calories',hue='Gender')
plot3.figure.savefig('plot3.jpg')
plot3.set_title("Heart Rate and Calories Burned Line Plot with Gender Hue")
plt.show()

