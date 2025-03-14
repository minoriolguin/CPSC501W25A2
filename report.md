# MAIN

## Main 1
### Where the data came from
<p> I am using a dataset on Calories Burned, there are 8 columns of data including, height, weight, gender, heart rate, duration (of workout), and body temp. There is also an id, but this won't be used in the predictions. I found the dataset on kaggle.com (https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction made available on Kaggle on: February 5, 2025) with a Creative Commons (CC:0 public domain) License. </p>

1. This dataset contains 1 table of data.
2. The table consists of 9 columns. 
3. 8 of which are used as input columns.
4. 7 of the columns are numerical input.
5. 1 input column is text/category based. 
6. The output/target column is colories burnt which is a numerical column. 
7. The dataset consists of 15000 rows of data. 

<p> See the screenshot below to get a better idea of what the data looks like. </p>

![Calories Burnt Prediction Dataset Table Screenshot](Images/cal_burnt_prediction_data_screenshot.png)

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

<img src="Images/stage2_MAE.png" alt="" width="400"/>
<p> The current accuracy of my data I have a rough train MAE of 2.2424 and a rough test MAE of 2.1668 as well. These outputs when perfect will be 0.0. Based on the current MAE's we can see there is some room for improvement here. The mean average error measures how many calories off from the actual value that the model is guessing. This is surprisingly accurate (imo) due to the simplicity of the model. </p>

## Main 3
### Visualization of Predicted vs. Actual Data

<img src="Main/Stage 3/plot1.jpg" alt="" width="600"/>
<p> I chose to visualize the calorie predictions with the Duration column. The reason is because I noticed a strong correlation between duration of workout and calories burned in the data set and the visualizations I did earlier, I thought it would be interesting to see if the model was able to use this to accurately predict the calories burned based on the strong correlation. This graph is using the stage 2 model and is quite accurate the predictions (orange) are fairly close to the actual (blue). I tried plotting the stage 3 model to see if it would be noticeably different and it was difficult to see any major differences between the two graphs. I ended up asking ChatGPT how I could see the improvement because the MAE improved quite a bit. I ended up receiving a suggestion to plot the errors by subtracting y_test from y_test_pred. That lead to the following two graphs being produced where there is a noticeable difference where in the second graph, there is less deviation from the actual (red line). </p>

<img src="Main/Stage 3/plot2.jpg" alt=""/>

<img src="Main/Stage 3/plot3.jpg" alt=""/>

### Changes to my Model

<p>  I ended up making small changes to the model from Stage 2 rather than using the same idea that I had in Part 2, because in Part 2 I changed the model entirely, here I decided to make adjustments as I was still seeing significant improvements to the MAE.x I had to make many changes to improve the accuracy of my model from the first version in stage 2. I first began by adding in 3 more hidden layers all with less neurons than in the first model, two layers with 32 neurons and one with 16 neurons, all with relu activation function. This led to a significant decrease in performance with the MAE being anywhere between 9.0-18.0 depending on which layers I included and the number of epochs. I noticed as I increased the number of epochs to 200 or 500 the accuracy was significantly worse as well with the MAE around 15. </p>


```python
# Stage 2 Model and Hyper-Parameters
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

# Stage 3 Model and Hyper-Parameters
model = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    
    tf.keras.layers.Dense(1, activation='linear') 
])

model.compile(optimizer='adam', loss='mse', metrics=['mae']) 

model.fit(x_train, y_train, epochs=60, batch_size=128, validation_data=(x_test, y_test), verbose=2)
```
<p> After seeing that the layers with smaller amounts of neurons were not working, I got rid of the layers with less neurons and tired adding layers with more neurons. I landed on having 3 layers with 512, 256 and 128 neurons. I decided to leave the optimizer as Adam as it seems to be preforming well. I ended up with 60 epochs as I found beyond that, the accuracy seemed to decrease. I left the batch size the same and added one more dropout layer after the final hidden layer. The output layer remained the same as the previous model in stage 2 with one neuron and a linear activation function. </p>

<img src="Images/stage3_MAE.png" alt="" width="400"/>
<p> As you can see from the image above, there was significant improvements from ~2.4 to ~1.3 MAE. </p>


## Main 4
### Additional Changes to Model
<p> I ended up making several changes to my original model, first I added in my categorical data using one-hot-encoding. </p>

```python 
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
```
<p> The reason I decided to use one-hot encoding is because a linear regression model can confuse the values 0 and 1 to have meaning, where here they are just categories that should not be taken to be male or female is 100% and male or female is 0%. I ended up implementing it by adapting code for one-hot encoding from a previous assignment I wrote for CPSC 433. </p>

### Dealing with Overfitting and Underfitting
```python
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
```
<p> The other changes I made all had to do with the model. After completing Part 3, I decided to add regularization into my model. I ended up reducing the dropout rate because it seemed like there was underfitting due to the model not being able to pickup patterns based on the high dropout in combination with regularization. I reduced the regularization from 0.008 to 0.005 from my Part 3 model. I did try reducing it further, but it ended up lowering the accuracy, so I left it at 0.005. I also tried increasing and decreasing the neurons, epochs and amount of layers, but this resulted in MAE's of about ~15-30 which is significantly worse then my current best. </p>

### Results 
<img src="Images/stage4_MAE.png" alt="" width="400"/>
<p> Overall the changes that I made after completing Parts 2 & 3 and Stages 1-3, resulted in my model's MAE for test data to be ~0.8818, about 0.3 better than all the previous models. I thought this was a big improvement as all other changes that I had attempted, resulted in high MAE's. </p>

### Additional Model Decisions
<p> There are no additional decisions I made for my model that were not covered in previous sections. </p>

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
##### Note: This section was adapted from a previous assignment I wrote for CPSC 433
### Lines of Code Added to predict_test.ipynb

```python 
    model = tf.keras.models.load_model(sys.argv[2])

    prediction = model.predict(img)[0]
    predicted_label = np.argmax(prediction)
```
<p> Denoted by "# added code here" and "# end added code" in predict_test.ipynb for clarity. </p>

### Description of Partial Model 
<p> My MNIST-Complete accuracy was 98.5% and from there without any changes, my notMNIST-Partial model had a Train/Test Accuracy of 92.8% / 94.3%. </p>

<p> The model is a sequential model, first an input layer flattens the 28x28 pixel image, which is necessary for the following layers which expect a 1D input. It’s a feed-forward network so the neurons are passed forward to the next layer without any cycling. The optimizer is ‘adam’ and the loss function is ‘sparse categorical crossentropy’, the model goes through 25 epochs. The Adam optimizer is known to work well with images and the sparse categorical crossentropy loss function works well with multi-class classification with labels.  The input layer is followed by 3 hidden layers and one output layer. The first hidden layer is a fully connected dense layer which has 256 neurons and a relu activation function.  The Rectified Linear Unit (relu) activation function recognized when the desired features are present and treats their presence as linear and when those features aren’t present it’s treated as 0. This method helps the model to focus and retain data on features and patterns that are useful. This layer is followed by a dropout function which deactivates the neurons at random, the function deactivates 0.3 (30%) of the neurons before passing on the data to the next layer. The second hidden layer consists of a Dense function containing 128 neurons, and a relu activation function. This layer is also followed by a dropout function which randomly deactivates 0.2 (20%) of the neurons before passing on the data to the next layer. The final hidden layer has a Dense function with 64 neurons and a relu activation function. This layer feeds directly into the output layer, which is a dense layer with 10 neurons, one for each class in the data set and a softmax activation function which allows the model to calculate probabilities for each class. </p>

### Original Partial Model Label and the Three Images
<p> This test set is taken from notMNIST it includes the image indices 85, 127, and 654. The first image depicts a C in cursive like font, the partial model was 55% confident that it was the letter I. The second image depicts a letter B, but the top of the B does look like the letter D, the partial model is 29% confident that the B is a D. However, it was unsure about which letter it was, as the percentage was fairly spread between A, B, J and D, while to me, it is clearly a B. The last image in the dataset I chose, is a J, it mislabeled it as an I and did so with a confidence of 53%, I recognize it as a J, and it's not surprising to me that the model struggled with this one because it's cursive. 

Below are screenshots of the model’s results: </p>
<img src="Images/notMNIST_incorrect_results.png" alt="" width="300"/>

### Changes to the Model and How/Why the Improved the Performance
<p> The first change I made, shown below, I added a layer to include a 512 layer because I thought that more neurons would help increase the accuracy, but it decreased the accuracy. I changed the Dropout layers and Dense layers multiple times, failing to reach 95% accuracy. </p>

``` python
model = tf.keras.models.Sequential([
  tf.keras.layers.Flatten(input_shape=(28, 28, 1)),
  tf.keras.layers.Dense(512, activation='relu'),
  tf.keras.layers.Dropout(0.5),
  tf.keras.layers.Dense(256, activation='relu'),
  tf.keras.layers.Dropout(0.3),
  tf.keras.layers.Dense(128, activation='relu'),
  tf.keras.layers.Dropout(0.2),
  tf.keras.layers.Dense(10, activation='softmax')
])
```
<p> After looking through the slides (from CPSC 433), I decided to pivot and implement a CNN model because they are better at image recognition. I ended up basing my code off Alexnet. The first implementation resulted in a 94.8% accuracy for the test set. I decided to stick with this model and adjusted the amount of convolution layers, the dropout amount, and the pool size. After many adjustments, the model was evaluating the test set at 96.2% accuracy consistently. 
	
The improvement shown between the two models is drastic and is a result from using convolution layers, batch normalization, and max pooling. I ended up leaving the activation function as relu because that’s what the Alexnet activation function was, and it was delivering the desired results. The dropout rates stayed mostly consistent, I did make them all the same, versus before having the one dropout rate higher. 

My new model is also a sequential feed-forward model which does not contain any cycling or loops. The model works quite a bit differently than the first model I used. This model consists of an input layer, 2 convolution layers, 1 dense layer and 1 dense output layer. The optimizer being used is still Adam and the loss function remains sparse categorical crossentropy, I left these the same as the problem hadn’t changed so these still seemed like the most suitable functions for optimization and loss as it was still a multi-class classification with labels and still based on an image dataset. The epochs remained at 20 as after that, I began to notice overfitting as the training accuracy would increase but the test accuracy would decrease, likely being a result of the model focusing on learning the training data really well and not being able to recognize new data. 

The input layer is the first convolution layer in this model, the kernel size is 3x3, giving the convolution layer a 3x3 filter for the model to scan the image and detect features, this layer has 64 filters, and I specified the input shape here because I no longer have the flatten to begin. This layer includes a batch normalization function that helps with regularization and prevents overfitting, the relu function is still being used in this model. After the activation, I have a max pooling function which helps average and map data. The last part of the convolution layer includes a dropout layer which randomly deactivates 20% of all neurons. The second convolution layer is the same as the first layer, the only difference is there is 32 neurons instead of 64. The third layer includes a flatten for a dense function which can only take 1D input, the dense layer has 256 neurons, this layer also has batch normalization and uses the relu activation function, followed by a 20% dropout function. The last layer is the output layer, the output layer has a dense function which has 10 neurons for each class and has the softmax activation function so the model can calculate the probabilities for each class. </p>

### New Complete Model Label and the Three Images
<p> After my adjustments, my model had a training and test accuracy of 98.4% / 96.2%. As shown in the images below the improvement from notMNIST-Partial.keras to notMNIST-Complete.keras was significant. While notMNIST-Partial.keras incorrectly guessed that the first image was an G with 47% confidence, the second image was a D with 37% confidence and the third image was an I with 53% confidence. notMNIST-Complete.keras clearly identifies all 3 images correctly with 100% accuracy for image 2 and image 3, and 88% for image 1. Overall the model shows significant improvement in identifying the selected images which as a human, I can easily classify as the correct classes. </p>

<img src="Images/notMNIST_correct_results.png" alt="" width="300"/>

# Part 3
### Data-Splitting Decisions
```python
X_train, X_test, y_train, y_test = train_test_split(
    df, df['chd'], test_size=0.14, random_state=42, stratify=df["chd"]
)
```
I decided to split the data based on the same ratio as MNIST dataset split of 1/7 of the total data being test examples and 6/7 being training examples. I decided to use Scikit learn to split the data as I explored this for Stage 3 of the main project. I used test_train_split() and used random=42 and stratify by 'chd' after reading the following websites (https://www.geeksforgeeks.org/splitting-data-for-machine-learning-models/, https://stackoverflow.com/questions/65318931/stratifiedkfold-vs-kfold-in-scikit-learn, https://www.geeksforgeeks.org/stratified-k-fold-cross-validation/). The dataset was really small, so I thought that using a stratify function would help. 

### Handling Non-Numerical Input Data
```python 
heart_test['famhist'] = heart_test['famhist'].map({'Present':1, 'Absent':0})
heart_train['famhist'] = heart_train['famhist'].map({'Present':1, 'Absent':0})
```
For the non-numerical input data, I decided to use label encoding because the column only had 2 categories of input, 'Absent' or 'Present'. It was a lot simpler than one-hot encoding which I've used in previous assignments and was easily implemented due to the binary nature of the input.

### Dealing with Overfitting and Underfitting
```python 
# model I made last semester to preform on a small dataset
model = tf.keras.models.Sequential([

  tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.008)),
  tf.keras.layers.Dropout(0.4),
  
  tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.008)),
  tf.keras.layers.Dropout(0.4),

  tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.008)),
  tf.keras.layers.Dropout(0.4),
  
  tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.008)),
  tf.keras.layers.Dropout(0.4),
  tf.keras.layers.Dense(1, activation='relu'),
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("--Fit model--")
history = model.fit(x_train, drafted_train, epochs=30, validation_data=(x_test, drafted_test), verbose=2)
```
<p> To deal with overfitting and underfitting I ended up having to be very careful with how many epochs I decided to use and also had to use a high dropout rate. I started with a model that I made in a previous assignment (shown in code snippet above) for CPSC 433 that was also used on a small dataset. I changed a layers to 512 neurons and added on another layer. 

In my previous assignment I had this rational for adding regularizers and dropout layers:
"I added regularizers and dropout layers to help the model combat the overfitting. I was able to significantly improve the model so that the test accuracy began improving alongside the training accuracy. I decided to add a bit more complexity to my model and continue to take measures to reduce overfitting."

I had a similar experience in this assignment where the model was very sensitive to small changes made. I found that layers with more neurons followed by a dropout layer was the most effective way to achieve high accuracy on the test data.
</p>

### Hyper-Parameters and Results
```python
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

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("--Fit model--")
history = model.fit(X_train_tensor, y_train_tensor,epochs=50,validation_data=(X_test_tensor, y_test_tensor),verbose=2)
```
<p> The results ended up being fairly good, I ended up saving a model with 80% accuracy on the test data (W). As for my hyper-parameters, I ended up using the Adam optimizer with the binary crossentropy loss function and measuring by accuracy. I found that 50 epochs was giving fairly good test and training accuracy, while if I increased the epochs to 60 or decreased them to 40, my accuracy lowered by 5-20%. I ended up using the adam optimizer and keeping the regularizers at 0.008 because it worked well for me last time I had to combat overfitting/underfitting. I did change the dropout rates several times to see if this would improve the accuracy, but I found any change, decrease/increase caused a significantly lower accuracy for both test and training data. I had to adjust the number of neurons several times, but I ended up getting the best results with the consistent number of 512 neurons. For the activation function, I ended up trying sigmoid and tanh, and when I did, the training accuracy was about the same, but the test accuracy was about 5% lower, so I ended up sticking with relu. </p>
