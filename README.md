# Ames Housing Analytics | MSDS 6371

## Project Overview

This project applies statistical inference and multiple linear regression to analyze and predict residential home sale prices in Ames, Iowa. Developed as part of the MSDS 6371 graduate data science course, the project combines statistical modeling, data preprocessing, feature engineering, model selection, regression diagnostics, and interactive visualization using R and Shiny.

## Interactive Shiny Application

[Launch Ames Housing Analytics](YOUR_SHINY_APP_URL)

The application provides two interactive components:

- **Analysis 1 — Statistical Inference:** Explore the relationship between living area and sale price across selected neighborhoods, including regression curves, confidence intervals, model comparisons, assumption testing, and influential observation analysis.
- **Analysis 2 — Home Price Prediction:** Enter property characteristics to estimate residential sale prices using a pre-trained multiple linear regression model with a 95% prediction interval.

## Analysis 1 — Statistical Inference

Investigate how residential sale prices are associated with above-ground living area and whether this relationship differs across three Ames neighborhoods:

- NAmes — North Ames
- Edwards
- BrkSide — Brookside

The statistical methodology includes:

- Exploratory data analysis
- Multiple linear regression with neighborhood interaction effects
- Logarithmic transformations of sale price and living area
- Common-slope, parallel-slope, and neighborhood-specific regression models
- Parameter estimation and 95% confidence intervals
- Percentage change in sale price per additional 100 square feet of living area
- Breusch–Pagan tests for constant variance
- Residual diagnostics
- Cook's distance and leverage analysis
- Influential observation and sensitivity analysis
- Nested model comparisons using ANOVA
- Model evaluation using adjusted R², CV PRESS, and AIC

## Analysis 2 — Predictive Modeling

Develop a multiple linear regression model to predict residential sale prices across all Ames neighborhoods.

### Data Preprocessing

- Missing value imputation using training-data medians and modes
- Structural missing value treatment
- Categorical variable encoding
- Rare category pooling
- Removal of constant and redundant predictors
- Consistent training and testing design matrices
- Logarithmic transformation of sale price

### Model Development

- Forward AIC selection
- Backward AIC elimination
- Stepwise AIC selection
- Custom multiple linear regression
- Interaction between overall housing quality and log-transformed living area
- Sensitivity analysis excluding influential observations
- Model evaluation and Kaggle submission generation

### Model Deployment

The custom regression model is trained separately from the Shiny application. The fitted model and required preprocessing metadata are serialized using R's RDS format.

The Shiny application loads the saved model to generate predictions without repeating computationally expensive model selection procedures.

## Repository Structure

| File | Description |
|---|---|
| `6371 Project.R` | Complete statistical analysis and model development |
| `build_models.R` | Final predictive model training, preprocessing, validation, and serialization |
| `app.R` | Interactive R Shiny application |
| `.gitignore` | Exclusion rules for datasets, generated models, and local files |
| `README.md` | Project documentation |

## Data Source

This project uses the Ames Housing dataset from the Kaggle competition:

[House Prices — Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)

The dataset contains residential housing characteristics, including living area, neighborhood, construction quality, basement size, garage capacity, and other property features used to explain and predict sale prices.

### Data and Model Availability

The following files are intentionally excluded from the public repository:

- `train.csv`
- `test.csv`
- `ames_final_model.rds`

The original datasets can be obtained directly from Kaggle. The serialized predictive model can be reproduced locally by running `build_models.R`.

## Installation and Local Execution

### Step 1 — Download the repository

Clone or download this repository from GitHub.

### Step 2 — Obtain the datasets

Download `train.csv` and `test.csv` from the Kaggle competition and place them in a directory named `house-prices-advanced-regression-techniques`.

### Step 3 — Install required R packages

```r
install.packages(c(
  "shiny",
  "ggplot2",
  "dplyr",
  "lmtest",
  "scales"
))
```

### Step 4 — Build the predictive model

Set the R working directory to the project root and execute:

```r
source("build_models.R")
```

This generates `ames_final_model.rds`, containing the fitted predictive model and the preprocessing metadata required for consistent predictions.

Model training only needs to be repeated when the underlying data or modeling methodology changes.

### Step 5 — Launch the application

```r
shiny::runApp("app.R")
```

The application performs Analysis 1 directly and loads the saved regression model for Analysis 2.

## Technologies

| Technology | Purpose |
|---|---|
| R | Statistical computing and regression modeling |
| Shiny | Interactive web application development |
| ggplot2 | Statistical visualization |
| dplyr | Data manipulation and preprocessing |
| lmtest | Regression assumption testing |
| scales | Visualization formatting |
| RDS | Model serialization |
| Kaggle | Housing datasets and predictive model evaluation |
| shinyapps.io | Web application deployment |

## Skills Demonstrated

- Applied statistical inference
- Simple and multiple linear regression
- Statistical hypothesis testing
- Confidence and prediction intervals
- Regression assumption validation
- Influential observation analysis
- Feature engineering and selection
- Predictive modeling
- Data preprocessing
- Model serialization and deployment
- Interactive dashboard development
- Reproducible statistical workflows

## Academic Context

Developed as a graduate-level project for MSDS 6371 within the Master of Science in Data Science program.

The project demonstrates the practical application of classical statistical modeling techniques to real-world residential real estate valuation, emphasizing model interpretability, statistical rigor, predictive performance, and reproducibility.

## Acknowledgments

- MSDS 6371 course instructors
- Kaggle and the Ames Housing dataset contributors
- The R and Shiny open-source communities
