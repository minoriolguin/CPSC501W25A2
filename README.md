# Machine Learning and Data Science Project
## Main Dataset Source and Description
#### Calories Burnt Prediction Dataset
[https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction](https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction) (Made available on Kaggle on: February 5, 2025)

<p> I will be using the calories burnt prediction dataset that I found on kaggle with a Creative Commons (CC:0 public domain) Licence. </p>

1. This dataset contains 1 table of data.
2. The table consists of 9 columns. 
3. 8 of which are used as input columns.
4. 7 of the columns are numerical input.
5. 1 input column is text/category based. 
6. The output/target column is colories burnt which is a numerical column. 
7. The dataset consists of 15000 rows of data. 

<p> See the screenshot below to get a better idea of what the data looks like. </p>

![Calories Burnt Prediction Dataset Table Screenshot](Images/cal_burnt_prediction_data_screenshot.png)

## System Requirements

```bash 
pip install -r requirements.txt
```
Or use setup.txt provided by Professor Johnathan Hudson to create a virtual environment with the necessary installs.

## Main

The main project involves using workout data to predict calories burned. I made a linear regression model that predicts with a MAE of ~0.8818 on the Test data. The data was split randomly with a split ratio of 1/7 of the dataset was used for testing and 6/7 was used for training. The main contains 4 stages which each show a different stage of the model in it's creation process. 

## Part 1

This project involves creating a basic model that is able to predict MNIST labels. The saved model predicts the labels on the test dataset with 98.5% accuracy. The code was based on a starter file provided by Professor Johnathan Hudson.

## Part 2

This project involves creating a basic model that is able to predict notMNIST labels. The saved model predicts the labels on the test dataset with 96.2% accuracy. The code was based on several starter files provided by Professor Johnathan Hudson.

## Part 3

This project involves creating a basic model that is designed to target over and underfitting. The dataset is relatively small and the first part of the project involved making decisions on splitting the data into test and train data. The next step was to increase the accuracy of the model, the saved model uses regularization and dropout to combat the overfitting. The saved model has an accuracy of 80% on the test data. The code was based on several starter files provided by Professor Johnathan Hudson.

# Run the Project Using Docker
If you want run the models without downloading the repo, you can use docker instead. Follow the steps below:
1. Install Docker
2. Clone this repo 

```bash 
git clone https://csgit.ucalgary.ca/minori.olguin/cpsc501w25a2.git
cd cpsc501w25a2
```
3. Build docker image
```bash
docker build -t cpsc501w25a2 .
```
4. Run Docker Container
```bash
docker run -it cpsc501w25a2
```
5. Use ls to see available directories, cd into desired directory and call the python file using python3 and filename (see example below).

```bash 
cd Main/Stage\ 1/
python3 main1.py
```
6. Use command 'exit' to leave the container

### Commands from Top Level Directory
```bash 
cd Main/Stage\ 1/
python3 main1.py

cd Main/Stage\ 2/
python3 main2.py

cd Main/Stage\ 3/
python3 main3.py

cd Main/Stage\ 4/
python3 main4.py

cd Part\ 1/
python3 MNIST-Complete.py

cd Part\ 2/
python3 notMNIST-Partial.py
python3 notMNIST-Complete.py
python3 predict_test.py

cd Part\ 3/
python3 CHDModel.py
```
