# MAIN

## Main 1
<p> I am using a dataset on Calories Burned, there are 8 columns of data including, height, weight, gender, heart rate, duration (of workout), and body temp. There is also an id, but this won't be used in the predictions. I found the dataset on kaggle.com (https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction made available on Kaggle on: February 5, 2025). </p>
1. This dataset contains 1 table of data.
2. The table consists of 9 columns.
3. 8 of which are used as input columns.
4. 7 of the columns are numerical input.
5. 1 input column is text/category based.
6. The output/target column is colories burnt which is a numerical column.
7. The dataset consists of 15000 rows of data.
<p> See README.md for a snapshot of the data. </p>

<p> I did not need to clean the data because the dataset was complete with no missing values. Additionally, I ran several tests to ensure that the data was not dirty to check for common problems with datasets. First, I checked for duplicated values, then I checked for missing values. Once both these checks were complete, I printed out the general stats to look for any out of place information (red flags 🚩). </p> 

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
![Missing/Duplicate Values Data](images/general_stats_data.png)
![General Stats Data](images/missing_duplicate_data.png)

<p> However, the output showed 🟢 (clean) data. The only thing that I found unusual was the minimum for Calories Burned was 1.0. At first, I thought this was a mistake, but I checked the data manually, (ctrl + f ftw), and found that each of these 1.0 Calories Burned corresponded to workouts with a duration of 1 min. I decided that this was ok, even if it is a bit unusual for a person to do a 1 minute workout. </p>

<p> For the data visualization, I decide to start by making a pair plot to see if there were any correlations that were visible, I found that heart rate, body temp, and duration (of workout) seemed to have the strongest correlation visually with calories burned, so I chose to represent these 3 relationships in my data visualizations. </p>

### Visual 1: Calories Burned with relation to Body Temp
#### plot1.jpg
<p> </p>

### Visual 2: Calories Burned with relation to Workout Duration
#### plot2.jpg
<p> </p>

### Visual 3: Calories Burned with relation to Heart Rate
#### plot3.jpg
<p> </p>

## Main 2

## Main 3

## Main 4

# Part 1


# Part 2

# Part 3