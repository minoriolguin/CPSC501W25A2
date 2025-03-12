# MAIN

## Main 1
### Where the data came from
<p> I am using a dataset on Calories Burned, there are 8 columns of data including, height, weight, gender, heart rate, duration (of workout), and body temp. There is also an id, but this won't be used in the predictions. I found the dataset on kaggle.com (https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction made available on Kaggle on: February 5, 2025). </p>
1. This dataset contains 1 table of data.
2. The table consists of 9 columns.
3. 8 of which are used as input columns.
4. 7 of the columns are numerical input.
5. 1 input column is text/category based.
6. The output/target column is colories burnt which is a numerical column.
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
![plot 1](plot1.jpg)
<p> This visual shows the relationship between Body Temp and Calories Burned. The graph clearly shows that as a persons body temperature increases, the amount of calories they burned also increases. I added in the gender hue to see if this was also a factor, however, it doesn't see to have any affect as the two lines are very closely aligned. There does appear to be a strong correlation between calories burned and body temperature, which makes sense to me. I did look into appropriate body temperatures during exercise as I though 41 degrees was quite high, but it seems close to the temperature (40.0 degrees) that the US national institute of health is claiming to be normal based on individual factors (https://www.ncbi.nlm.nih.gov/books/NBK499843/). </p>

### Visual 2: Calories Burned with relation to Workout Duration
#### plot2.jpg
![plot 2](plot2.jpg)
<p> This scatter plot shows that the duration of the workout has a correlation to the amount of calories burned. As we can see the shortest workouts have the lowest amount of calories burned and aside from a couple outliers, the longest workouts have the highest amount of calories burned. While this is expected behavior, it is interesting to see that gender does not have much of an impact. It does look like female data points tend to be closer to the mean and less likely to have outliers. I do think it is unusual that they have workouts of duration 1.0 minutes long or any number less than 5.0. </p>

### Visual 3: Calories Burned with relation to Heart Rate
#### plot3.jpg
![plot 3](plot3.jpg)
<p> The third visual is of heart rate in correlation to calories. The graph clearly shows an increase in calories burned with an increase in heart rate. The heart rates seem pretty standard for what I've experienced myself when working out. I did not feel the need to look further into them. Here, we can see that again, gender does not have much of an impact on the calories burned and heart rate graph, however there is a slight difference as we get to the higher heart rates where the male group seems to have slightly better caloric burn as the heart rate increases, while the female group also does, it remains a bit below the male groups mean. </p>

## Main 2

## Main 3

## Main 4

# Part 1

# Part 2

# Part 3