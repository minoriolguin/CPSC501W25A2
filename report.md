# MAIN

## Main 1
### Where the data came from
<p> I am using a dataset on Calories Burned, there are 8 columns of data including, height, weight, gender, heart rate, duration (of workout), and body temp. There is also an id, but this won't be used in the predictions. I found the dataset on kaggle.com (https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction made available on Kaggle on: February 5, 2025). </p>
1. This dataset contains 1 table of data.
2. The table consists of 9 columns.
3. 8 of which are used as input columns.
4. 7 of the columns are numerical input.
5. 1 input column is text/category based.
6. The output/target column is calories burnt which is a numerical column.
7. The dataset consists of 15000 rows of data.
<p> See README.md for a snapshot of the data. </p>

### Why the data did not need to be cleaned
<p> I did not need to clean the data because the dataset was complete with no missing values. Additionally, I ran several tests to ensure that the data was not dirty to check for common problems with datasets. First, I checked for duplicated values, then I checked for missing values. Once both these checks were complete, I printed out the general stats to look for any out of place information (red flags 🚩). </p> 

### Code of checks run on data 
```bash python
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
```
### Screenshots of program output
<img src="images/missing_duplicate_data.png" alt="" width="250"/>

<img src="images/general_stats_data.png" alt="" width="800"/>

### Analysis of output 
<p> However, the output showed 🟢 (clean) data. The only thing that I found unusual was the minimum for Calories Burned was 1.0. At first, I thought this was a mistake, but I checked the data manually, (ctrl + f ftw), and found that each of these 1.0 Calories Burned corresponded to workouts with a duration of 1 min. I decided that this was ok, even if it is a bit unusual for a person to do a 1 minute workout. </p>

### Data Visualization
<p> For the data visualization, I decide to start by making a pair plot to see if there were any correlations that were visible, I found that heart rate, body temp, and duration (of workout) seemed to have the strongest correlation visually with calories burned, so I chose to represent these 3 relationships in my data visualizations. </p>

### Visual 1: Calories Burned with relation to Body Temp
#### plot1.jpg
![plot 1](Main/Stage%201/plot1.jpg)
<p> This visual shows the relationship between Body Temp and Calories Burned. The graph clearly shows that as a persons body temperature increases, the amount of calories they burned also increases. I added in the gender hue to see if this was also a factor, however, it doesn't see to have any affect as the two lines are very closely aligned. There does appear to be a strong correlation between calories burned and body temperature, which makes sense to me. I did look into appropriate body temperatures during exercise as I though 41 degrees was quite high, but it seems close to the temperature (40.0 degrees) that the US national institute of health is claiming to be normal based on individual factors (https://www.ncbi.nlm.nih.gov/books/NBK499843/). </p>

### Visual 2: Calories Burned with relation to Workout Duration
#### plot2.jpg
![plot 2](Main/Stage%201/plot2.jpg)
<p> This scatter plot shows that the duration of the workout has a correlation to the amount of calories burned. As we can see the shortest workouts have the lowest amount of calories burned and aside from a couple outliers, the longest workouts have the highest amount of calories burned. While this is expected behavior, it is interesting to see that gender does not have much of an impact. It does look like female data points tend to be closer to the mean and less likely to have outliers. I do think it is unusual that they have workouts of duration 1.0 minutes long or any number less than 5.0. </p>

### Visual 3: Calories Burned with relation to Heart Rate
#### plot3.jpg
![plot 3](Main/Stage%201/plot3.jpg)
<p> The third visual is of heart rate in correlation to calories. The graph clearly shows an increase in calories burned with an increase in heart rate. The heart rates seem pretty standard for what I've experienced myself when working out. I did not feel the need to look further into them. Here, we can see that again, gender does not have much of an impact on the calories burned and heart rate graph, however there is a slight difference as we get to the higher heart rates where the male group seems to have slightly better caloric burn as the heart rate increases, while the female group also does, it remains a bit below the male groups mean. </p>

## Main 2
### Choice of Columns for Input and Output Variables
<p> For the model, I chose to do a regression model with continuous values for prediction data. I chose the Age, Height, Weight, Duration, Heart_Rate, and Body_Temp as numeric input variables. For the numeric output variable, I chose to do Calories (calories burned). I ended up dropping the Gender and User_ID columns as Gender is categorical and will be added in later, and User_ID is not relevant to the amount of Calories burned. Overall, I chose to keep the variables that had an impact on the Calories column. I chose Calories as the target column because given the dataset, it seems like the most useful thing to predict as many people who work out probably are easily able to record all the other variables, and rely on those metrics to estimate their caloric burn in the real world. </p>

### Data Splitting Decisions

```python 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.14, random_state=42
)
```
<p> I ended up splitting the data using a sci-kit train test split with random state, as the dataset is of a decent size, I wanted there to be a lack of bias and thought a random split would be best. Also, based on a previous class, I made the test size to be 1/7th (~14%) of the size of the dataset which resulted in 12900 train set size and 2100 test set size. </p>

### Model Design
 what choices you made in your simple model design (paragraph),

```python 
# Sequential model with 3 hidden layers with activation function relu, no flatten layer was needed as the input was a 1D array
model = tf.keras.Sequential([
    # first hidden layer, with 256 neurons firing, followed by a dropout layer of 30%
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    # second hidden layer, with 128 neurons firing, followed by a dropout layer of 20%
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    # third hidden layer, with 64 neurons firing
    tf.keras.layers.Dense(64, activation='relu'),
    # output layer, outputs a single number with linear activation function
    tf.keras.layers.Dense(1, activation='linear') 
])
```
<p> I ended up using a similar model to the model I created in MNIST-Starter.ipynb, the only differences being the lack of a flatten layer and a different output layer. These differences are because of the different input and output format of the data. Where MNIST was images, this is an input of numeric data that is already changed into a 1D array. The output is different as well because I expect the model to return a single float, rather than a classification. The dropout layers are set to 30% and 20% to reduce any change of overfitting. The relu activation function was selected for all the dropout and dense layers. The hidden layers have 256, 128 and 64 neurons, I tried adjusting a few numbers and decided that this was a good starting point for the dataset so there's still room for improvement in subsequent stages.  </p>

### Hyper-parameters

```python 
# Adam optimizer selected with Mean Squared Error loss function, measured accuracy by the Mean Average Error 
model.compile(optimizer='adam', loss='mse', metrics=['mae']) 

# Decided on 10 epochs for this model as it is just a start, batch size of 128 larger than the default of 32 because it accelerates the training process
model.fit(x_train, y_train, epochs=10, batch_size=128, validation_data=(x_test, y_test), verbose=2)
```
<p> I ended up using the adam optimizer because of it's flexibility and efficiency with training. I used a loss function of MSE as I found this was the best option for regression models with continuous target variables. The metric for accuracy used is MAE (mean average error), I found on Scikit-learn that this is the most common way to measyre accuracy for a model like this. For the epochs, I chose 10 epochs for a starting point, I know that I'll be able to adjust this in later stages and find a more refined number that will optimize results, I found increasing from 10-30 already shows significant improvements. For the batch size, I ended up choosing 128 because it speeds up the learning process. The training was running quite fast, so I decided to increase the batch size. </p>

### Current Accuracy 

<img src="images/stage2_MAE.png" alt="" width="400"/>
<p> The current accuracy of my data I have a rough train MAE of 2.3371 and a rough test MAE of 2.3371 as well. These outputs when perfect will be 0.0. Based on the current MAE's we can see there is some room for improvement here. The mean average error measures how many calories off from the actual value that the model is guessing. This is surprisingly accurate (imo) due to the simplicity of the model. </p>

## Main 3

## Main 4

# Part 1
### Hyper-parameters 
```python 
# Original hyper-parameters from MNIST-Starter.ipynb
model.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=1, verbose=2) 

# My models hyper-parameters 
# Changes made include the optimizer and the number of epochs 
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=25, verbose=2)
```
<p> The hyper-parameters for my model include the adam optimizer, sparse_categorical_crossentropy loss function, accuracy metric, and 25 epochs. I changed from sgd to the adam optimizer based on a comment in lecture that said almost all neural networks use the adam optimizer, and because it is know to be a good option for learning with little memory required with high efficiency. The accuracy metric allows the model to track accuracy during training. The sparse categorical crossentroy calculates the loss between the labels and the predictions (https://keras.io/api/losses/probabilistic_losses/#sparsecategoricalcrossentropy-class). The number of epochs in my model seemed to produce optimal results around 25 epochs. </p>

### Model
```python
# Original model from MNIST-Starter.ipynb
print("--Make model--")
model = tf.keras.models.Sequential([
  tf.keras.layers.Flatten(input_shape=(28, 28)),
  tf.keras.layers.Dense(10, activation='softmax')
])

# My model 
# Changes made include addition of 3 dense layers with relu activation function and 2 dropout layers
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
```
<p> My model is a sequential model that includes an input layer that flattens the MNIST images into a 1D array, 3 hidden dense layers using the relu activation function, 2 dropout layers to help reduce overfitting, and an output layer with softmax activation that has 10 neurons to classify the images in one of ten categories (digits 0-9). The first hidden dense layer has 256 neurons, the second one has half that amount at 128 neurons and the thrid has half of the second's amount with 64. The first dropout is set to a rate of 30% while the second one is set to 20%.  </p>

### Results

<p> Overall, my model show significant performance improvement with a test accuracy of 98.5%. The biggest improvement occurred with the change of the sgd to adam optimizer which was the first change I made and it changed the test accuracy from 88% to 91.5%. </p>

```python 
# Original model optimizer from MNIST-Starter.ipynb
model.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# My models optimizer changed from sgd to adam
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
```
<p>I ended up adding in layers one at a time, and with each layer I changed the amount of neurons to find an optimal amount. I found that the results were not always what I expected, for example, increasing the epochs beyond 25 led to a reduction in test data accuracy, while 20-24 epochs would give 97.8-98.3% accuracy. Changing the neurons to less or more also led to a reduction in accuracy. </p> 

```python 
# Original hyper-parameters from MNIST-Starter.ipynb
model.fit(x_train, y_train, epochs=1, verbose=2) 

# My model: Changed the number of epochs from 1 to 25
model.fit(x_train, y_train, epochs=25, verbose=2)
```
<p> Additionally the dropout layers were necessary because the model began to show signs of overfitting potentially because of the high amount of neurons that I used. I found that the first dropout layer of 30% already led to significant improvements in the test data accuracy while the training data accuracy went down slightly, it was more aligned with the test data results after adding in the dropout layers. </p>

```python
# Original model from MNIST-Starter.ipynb
model = tf.keras.models.Sequential([
  tf.keras.layers.Flatten(input_shape=(28, 28)),
  tf.keras.layers.Dense(10, activation='softmax')
])

# My model 
# Changes made include addition of 3 dense layers with relu activation function and 2 dropout layers
model = tf.keras.models.Sequential([
  tf.keras.layers.Flatten(input_shape=(28, 28)),
  tf.keras.layers.Dense(256, activation='relu'),
  tf.keras.layers.Dropout(0.3),
  tf.keras.layers.Dense(128, activation='relu'),
  tf.keras.layers.Dropout(0.2),
  tf.keras.layers.Dense(64, activation='relu'),
  tf.keras.layers.Dense(10, activation='softmax')
  ])
```
# Part 2

# Part 3