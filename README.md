## Project Introduction

This project investigates the relationship between U.S. life expectancy and various economic, social, and healthcare indicators from 2000 to 2024, using data retrieved through the World Bank API.

Life expectancy serves as the dependent variable, while indicators such as GDP per capita, unemployment, inflation, infant mortality, and healthcare expenditure serve as independent variables.

The analysis combines data extraction, preprocessing, descriptive statistics, data visualization, correlation analysis, and simple and multiple linear regression to explore the relationships between these variables and assess their statistical significance.


## Regression Analysis Results

Simple linear regression was used to evaluate the individual relationship between each independent variable and life expectancy. Multiple linear regression was then performed to examine their combined association with the dependent variable.

The multiple regression model achieved an in-sample R² of 0.9481 and an overall p-value of 0.001027, indicating statistical significance. However, none of the individual predictors were statistically significant at the 0.05 significance level.

Differences between simple regression results can be attributed to the use of different samples due to missing observations. Multicollinearity and limited sample size should also be considered when interpreting the results.
