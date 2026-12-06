#Load packages#
library(dplyr)
library(ggplot2)
library(lmtest)

#Bring in training data#
housing_train <- read.csv(file.choose())

glimpse(housing_train)

#Filter to the three neighborhoods and convert living area to 100 sq ft#
housing_AMES <- housing_train %>%
  filter(Neighborhood %in% c("NAmes", "Edwards", "BrkSide")) %>%
  mutate(Neighborhood = factor(Neighborhood), LivingArea100 = GrLivArea / 100)

#Check number of homes by neighborhood#
housing_AMES %>% count(Neighborhood)

#Review sale price and living area#
summary(housing_AMES[c("SalePrice", "GrLivArea")])

#Plot sale price vs living area by neighborhood#
ggplot(housing_AMES, aes(LivingArea100, SalePrice, color = Neighborhood)) +
  geom_point(alpha = 0.6) + geom_smooth(method = "lm", se = FALSE) +
  labs(title = "Sale Price vs. Living Area by Neighborhood",
       x = "Living Area (100 sq ft)", y = "Sale Price ($)") + theme_minimal()

#Fit model to compare the relationship by neighborhood#
fit_ames <- lm(SalePrice ~ LivingArea100 * Neighborhood, data = housing_AMES)
summary(fit_ames)

#Check assumptions of the model#
par(mfrow = c(2, 2))
plot(fit_ames)
par(mfrow = c(1, 1))

#Identify homes with the highest Cook's distance#
ames_influence <- housing_AMES %>%
  mutate(CooksD = cooks.distance(fit_ames), Leverage = hatvalues(fit_ames)) %>%arrange(desc(CooksD))

#Review the 10 homes with the highest Cook's distance#
ames_influence %>% select(Id, Neighborhood, SalePrice, GrLivArea, CooksD, Leverage) %>% head(10)

#Review details of the two largest homes#
housing_AMES %>% filter(Id %in% c(1299, 524)) %>% select(Id, Neighborhood, SalePrice, GrLivArea, SaleCondition, SaleType)

#Refit model without home 1299 to check its effect#
fit_ames_check <- update(fit_ames, data = filter(housing_AMES, Id != 1299))
summary(fit_ames_check)

#Check assumptions after excluding home 1299#
par(mfrow = c(2, 2))
plot(fit_ames_check)
par(mfrow = c(1, 1))

#Review influential homes after excluding home 1299#
housing_AMES %>% filter(Id != 1299) %>%
  mutate(CooksD = cooks.distance(fit_ames_check),
         Leverage = hatvalues(fit_ames_check)) %>%
  arrange(desc(CooksD)) %>%
  select(Id, Neighborhood, SalePrice, GrLivArea, CooksD, Leverage) %>% head(5)

#Review sale details of the two largest homes#
housing_AMES %>% filter(Id %in% c(1299, 524)) %>% select(Id, Neighborhood, SalePrice, GrLivArea, SaleCondition, SaleType)

#Create data excluding homes over 4000 sq ft#
housing_AMES_clean <- housing_AMES %>% filter(GrLivArea <= 4000)
nrow(housing_AMES_clean)

#Refit model using the filtered data#
fit_ames_clean <- update(fit_ames, data = housing_AMES_clean)
summary(fit_ames_clean)

#Check assumptions of the updated model#
par(mfrow = c(2, 2))
plot(fit_ames_clean)
par(mfrow = c(1, 1))

#Log transform sale price to reduce skewness and unequal variance#
fit_ames_log <- lm(log(SalePrice) ~ LivingArea100 * Neighborhood, data = housing_AMES_clean)
summary(fit_ames_log)

#Check assumptions of the log model#
par(mfrow = c(2, 2))
plot(fit_ames_log)
par(mfrow = c(1, 1))

#Test equal variance for both models#
bptest(fit_ames_clean)
bptest(fit_ames_log)

#Log transform sale price and living area#
fit_ames_loglog <- lm(log(SalePrice) ~ log(LivingArea100) * Neighborhood, data = housing_AMES_clean)
summary(fit_ames_loglog)

#Check assumptions of the log model#
par(mfrow = c(2, 2))
plot(fit_ames_loglog)
par(mfrow = c(1, 1))

#Test equal variance#
bptest(fit_ames_loglog)

#Compare models using adjusted R squared and CV PRESS#
ames_models <- list(LogY = fit_ames_log, LogXY = fit_ames_loglog)
data.frame(Model = names(ames_models),
           Adjusted_R2 = sapply(ames_models, function(m) summary(m)$adj.r.squared),
           CV_PRESS = sapply(ames_models, function(m)
             sum((residuals(m) / (1 - hatvalues(m)))^2)))

#Compare residual spread by neighborhood#
housing_AMES_clean %>% mutate(residual = residuals(fit_ames_log)) %>%
  group_by(Neighborhood) %>%
  summarise(homes = n(), residual_sd = sd(residual), .groups = "drop")

#Fit separate models for each neighborhood#
ames_neighborhood_models <- lapply(split(housing_AMES_clean, housing_AMES_clean$Neighborhood),
  function(d) lm(log(SalePrice) ~ LivingArea100, data = d))

#Test equal variance within each neighborhood#
lapply(ames_neighborhood_models, bptest)

#Write the same log model with a separate slope for each neighborhood#
ames_slopes <- lm(log(SalePrice) ~ Neighborhood + Neighborhood:LivingArea100, data = housing_AMES_clean)

#Identify the neighborhood slopes#
slope_rows <- grep(":LivingArea100", names(coef(ames_slopes)))

#Calculate percent changes and confidence intervals#
slope_results <- 100 * expm1(cbind(Estimate = coef(ames_slopes)[slope_rows], confint(ames_slopes)[slope_rows, ]))
rownames(slope_results) <- levels(housing_AMES_clean$Neighborhood)
round(slope_results, 2)

#Fit model without neighborhood#
fit_ames_common <- lm(log(SalePrice) ~ LivingArea100, data = housing_AMES_clean)

#Add neighborhood with a common slope#
fit_ames_parallel <- update(fit_ames_common, . ~ . + Neighborhood)

#Compare common, parallel, and separate neighborhood lines#
anova(fit_ames_common, fit_ames_parallel, fit_ames_log)

#Compare common, parallel, and separate neighborhood lines#
ames_models <- list(Common = fit_ames_common, Parallel = fit_ames_parallel, Interaction = fit_ames_log)

#Calculate adjusted R squared and CV PRESS on log sale prices#
ames_comparison <- data.frame(Model = names(ames_models),
                              Adjusted_R2 = sapply(ames_models, function(m) summary(m)$adj.r.squared),
                              CV_PRESS = sapply(ames_models, function(m)
                                sum((residuals(m) / (1 - hatvalues(m)))^2)), row.names = NULL)

#Round and view model comparison#
ames_comparison[, 2:3] <- round(ames_comparison[, 2:3], 4)
ames_comparison

#Calculate fitted prices from the log model#
ames_plot_data <- housing_AMES_clean %>% mutate(FittedPrice = exp(predict(fit_ames_log, newdata = housing_AMES_clean)))

#Plot sale price and fitted curves by neighborhood#
ggplot(ames_plot_data, aes(GrLivArea, SalePrice, color = Neighborhood)) +
  geom_point(alpha = 0.5) + geom_line(aes(y = FittedPrice), linewidth = 1) +
  scale_y_continuous(labels = scales::label_dollar()) +
  labs(title = "Sale Price vs. Living Area by Neighborhood",
       subtitle = "Lines show fitted geometric mean sale prices",
       x = "Living Area (sq ft)", y = "Sale Price ($)") + theme_minimal()

#Create training data for Analysis 2 using all neighborhoods#
housing_train2 <- housing_train

#Bring in test data. Select test.csv#
housing_test <- read.csv(file.choose())

#Check number of homes and columns#
dim(housing_train2)
dim(housing_test)

#Check missing values in training and test data#
train_missing <- sort(colSums(is.na(housing_train2)), decreasing = TRUE)
test_missing <- sort(colSums(is.na(housing_test)), decreasing = TRUE)
train_missing[train_missing > 0]
test_missing[test_missing > 0]

#Identify basement and garage columns#
bsmt_cols <- c("BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2")
garage_cols <- c("GarageType", "GarageFinish", "GarageQual", "GarageCond")

#Replace missing values when the feature is absent#
mark_none <- function(x, absent) replace(as.character(x), which(is.na(x) & absent), "None")

#Use related columns to identify absent features#
recode_absence <- function(d) {
  d %>% mutate(
    across(all_of(c("Alley", "Fence")), ~ mark_none(.x, TRUE)),
    PoolQC = mark_none(PoolQC, PoolArea == 0),
    FireplaceQu = mark_none(FireplaceQu, Fireplaces == 0),
    MiscFeature = mark_none(MiscFeature, MiscVal == 0),
    MasVnrType = mark_none(MasVnrType, MasVnrArea == 0),
    across(all_of(bsmt_cols), ~ mark_none(.x, TotalBsmtSF == 0)),
    across(all_of(garage_cols), ~ mark_none(.x, GarageArea == 0))) }

#Apply the same rules to training and test data#
housing_train2 <- recode_absence(housing_train2)
housing_test <- recode_absence(housing_test)

#Review remaining missing values#
lapply(list(Train = housing_train2, Test = housing_test), function(d) {
  missing <- sort(colSums(is.na(d)), decreasing = TRUE)
  missing[missing > 0] })

#Record missing garage years as zero when no garage exists#
housing_train2 <- housing_train2 %>%
  mutate(GarageYrBlt = replace(GarageYrBlt,
                               which(is.na(GarageYrBlt) & GarageType == "None"), 0))

housing_test <- housing_test %>%
  mutate(GarageYrBlt = replace(GarageYrBlt,
                               which(is.na(GarageYrBlt) & GarageType == "None"), 0))

#Identify numeric predictors and exclude ID and sale price#
numeric_cols <- names(housing_train2)[sapply(housing_train2, is.numeric)]
numeric_cols <- setdiff(numeric_cols, c("Id", "SalePrice"))

#Fill missing numeric values using training medians#
for (nm in numeric_cols) {
  values <- housing_train2[[nm]]
  if (nm == "GarageYrBlt") values <- values[values > 0]
  fill <- median(values, na.rm = TRUE)
  housing_train2[[nm]][is.na(housing_train2[[nm]])] <- fill
  housing_test[[nm]][is.na(housing_test[[nm]])] <- fill}

#Update absent feature labels after filling numeric values#
housing_train2 <- recode_absence(housing_train2)
housing_test <- recode_absence(housing_test)

#Identify categorical predictors#
category_cols <- setdiff(names(housing_train2), c(numeric_cols, "Id", "SalePrice"))

#Fill missing categories using the most common observed feature value#
for (nm in category_cols) {
  housing_train2[[nm]] <- as.character(housing_train2[[nm]])
  housing_test[[nm]] <- as.character(housing_test[[nm]])
  values <- housing_train2[[nm]]
  values <- values[!is.na(values) & values != "None"]
  fill <- names(sort(table(values), decreasing = TRUE))[1]
  housing_train2[[nm]][is.na(housing_train2[[nm]])] <- fill
  housing_test[[nm]][is.na(housing_test[[nm]])] <- fill}

#Confirm no missing values remain#
sum(is.na(housing_train2))
sum(is.na(housing_test))

#Prepare all neighborhoods and log transform sale price#
ames_model_data <- housing_train2 %>% mutate(LogSalePrice = log(SalePrice)) %>%
  select(-Id, -SalePrice) %>% mutate(across(where(is.character), as.factor),
         MSSubClass = factor(MSSubClass), MoSold = factor(MoSold))

#Fit the starting models for AIC selection#
fit_ames_null <- lm(LogSalePrice ~ 1, data = ames_model_data)
fit_ames_full <- lm(LogSalePrice ~ ., data = ames_model_data)

#Check for redundant coefficients#
names(coef(fit_ames_full))[is.na(coef(fit_ames_full))]

#Review categories with fewer than five homes#
category_counts <- lapply(Filter(is.factor, ames_model_data), table)
rare_levels <- lapply(category_counts, function(x) x[x < 5])
rare_levels[lengths(rare_levels) > 0]

#Prepare test predictors and identify categorical columns#
ames_test_data <- housing_test %>% select(-Id)
factor_cols <- names(ames_model_data)[sapply(ames_model_data, is.factor)]

#Pool uncommon categories using training counts#
for (nm in factor_cols) {
  train_x <- as.character(ames_model_data[[nm]])
  test_x <- as.character(ames_test_data[[nm]])
  counts <- table(train_x)
  rare <- names(counts[counts < 5])
  
  #Combine a single rare observation with the next smallest category#
  if (length(rare) > 0 && sum(counts[rare]) == 1)
    rare <- union(rare, names(sort(counts))[1:2])
  
  train_x[train_x %in% rare] <- "Other"
  test_x[test_x %in% rare] <- "Other"
  
  #Handle test categories that were not observed in training#
  fallback <- if ("Other" %in% train_x) "Other" else
    names(sort(table(train_x), decreasing = TRUE))[1]
  test_x[!test_x %in% train_x] <- fallback
  
  ames_model_data[[nm]] <- factor(train_x)
  ames_test_data[[nm]] <- factor(test_x, levels = levels(factor(train_x)))}

#Remove predictors that now have only one value#
constant_cols <- names(ames_model_data)[sapply(ames_model_data, function(x) length(unique(x)) == 1)]
constant_cols
ames_model_data <- ames_model_data %>% select(-all_of(constant_cols))
ames_test_data <- ames_test_data %>% select(-all_of(constant_cols))

#Refit starting models after grouping categories#
fit_ames_null <- lm(LogSalePrice ~ 1, data = ames_model_data)
fit_ames_full <- lm(LogSalePrice ~ ., data = ames_model_data)

#Check for remaining redundant coefficients#
names(coef(fit_ames_full))[is.na(coef(fit_ames_full))]

#Create numeric and categorical indicator columns#
train_matrix <- model.matrix(fit_ames_full)
test_matrix <- model.matrix(delete.response(terms(fit_ames_full)),
    data = ames_test_data, contrasts.arg = fit_ames_full$contrasts, xlev = fit_ames_full$xlevels)

#Keep independent columns and exclude the intercept column#
keep_columns <- fit_ames_full$qr$pivot[seq_len(fit_ames_full$rank)]
keep_columns <- keep_columns[colnames(train_matrix)[keep_columns] != "(Intercept)"]

#Apply the same column selection to training and test data#
test_matrix <- test_matrix[, colnames(train_matrix), drop = FALSE]
train_x <- as.data.frame(train_matrix[, keep_columns, drop = FALSE])
test_x <- as.data.frame(test_matrix[, keep_columns, drop = FALSE])
names(train_x) <- make.names(names(train_x), unique = TRUE)
names(test_x) <- names(train_x)

#Create matching datasets for model selection and prediction#
ames_aic_train <- data.frame(LogSalePrice = ames_model_data$LogSalePrice, train_x)
ames_aic_test <- test_x

#Refit starting models without redundant columns#
fit_ames_null <- lm(LogSalePrice ~ 1, data = ames_aic_train)
fit_ames_full <- lm(LogSalePrice ~ ., data = ames_aic_train)
stopifnot(!anyNA(coef(fit_ames_full)))

#Define the available predictors for AIC selection#
aic_scope <- list(lower = ~1, upper = reformulate(names(train_x)))

#Run forward selection using AIC#
fit_forward <- step(fit_ames_null, scope = aic_scope, direction = "forward", trace = 0)

#Run backward elimination using AIC#
fit_backward <- step(fit_ames_full, scope = aic_scope, direction = "backward", trace = 0)

#Run stepwise selection using AIC#
fit_stepwise <- step(fit_ames_null, scope = aic_scope, direction = "both", trace = 0)

#Compare AIC values#
AIC(fit_forward, fit_backward, fit_stepwise)

#Log transform living area in training and test data#
ames_aic_train$LogLivingArea <- log(housing_train2$GrLivArea)
ames_aic_test$LogLivingArea <- log(housing_test$GrLivArea)

#Build custom model with an interaction between quality and living area#
fit_custom <- update(fit_backward, . ~ . + OverallQual * LogLivingArea, data = ames_aic_train)

#Calculate CV PRESS and flag observations with leverage near one#
cv_press <- function(m) {h <- hatvalues(m)
  if (any(1 - h <= 1e-8)) return(NA_real_)
  sum((residuals(m) / (1 - h))^2) }

#Compare all four models#
ames_final_models <- list(Forward = fit_forward, Backward = fit_backward,
                          Stepwise = fit_stepwise, Custom = fit_custom)
model_results <- data.frame(Model = names(ames_final_models),
                            Adjusted_R2 = sapply(ames_final_models, function(m) summary(m)$adj.r.squared),
                            CV_PRESS = sapply(ames_final_models, cv_press),
                            AIC = sapply(ames_final_models, AIC), row.names = NULL)

#Round and view model results#
model_results[, 2:4] <- round(model_results[, 2:4], 4)
model_results

#Check assumptions of the custom model#
par(mfrow = c(2, 2))
plot(fit_custom)
par(mfrow = c(1, 1))

#Test equal variance#
bptest(fit_custom)

#Identify homes with the highest Cook's distance#
custom_influence <- housing_train2 %>%
  mutate(CooksD = cooks.distance(fit_custom), Leverage = hatvalues(fit_custom),
         StudentizedResidual = rstudent(fit_custom)) %>%
  arrange(desc(CooksD))

#Review the 10 homes with the highest Cook's distance#
custom_influence %>%
  select(Id, Neighborhood, SalePrice, GrLivArea, SaleCondition,
         CooksD, Leverage, StudentizedResidual) %>% head(10)

#Temporarily exclude the two influential partial sales#
keep_custom <- !housing_train2$Id %in% c(1299, 524)
fit_custom_check <- update(fit_custom, data = ames_aic_train[keep_custom, ])

#Check assumptions of the sensitivity model#
par(mfrow = c(2, 2))
plot(fit_custom_check)
par(mfrow = c(1, 1))
bptest(fit_custom_check)

#Review fit and CV PRESS for the sensitivity model#
c(Homes = nobs(fit_custom_check),
  Adjusted_R2 = summary(fit_custom_check)$adj.r.squared,
  CV_PRESS = cv_press(fit_custom_check))

#Create the common training sample excluding the two partial sales#
ames_aic_clean <- ames_aic_train[keep_custom, ]

#Fit starting models using the original AIC candidate predictors#
fit_null_clean <- lm(LogSalePrice ~ 1, data = ames_aic_clean)
fit_full_clean <- lm(reformulate(names(train_x), response = "LogSalePrice"), data = ames_aic_clean)

#Run forward selection using AIC#
fit_forward_clean <- step(fit_null_clean, scope = aic_scope, direction = "forward", trace = 0)

#Run backward elimination using AIC#
fit_backward_clean <- step(fit_full_clean, scope = aic_scope, direction = "backward", trace = 0)

#Run stepwise selection using AIC#
fit_stepwise_clean <- step(fit_null_clean, scope = aic_scope, direction = "both", trace = 0)

#Build the custom model from the updated backward model#
fit_custom_clean <- update(fit_backward_clean, . ~ . + OverallQual * LogLivingArea, data = ames_aic_clean)

#Compare all four models using the same training sample#
ames_clean_models <- list(Forward = fit_forward_clean, Backward = fit_backward_clean,
                          Stepwise = fit_stepwise_clean, Custom = fit_custom_clean)

clean_results <- data.frame(Model = names(ames_clean_models),
                            Adjusted_R2 = sapply(ames_clean_models, function(m) summary(m)$adj.r.squared),
                            CV_PRESS = sapply(ames_clean_models, cv_press),
                            AIC = sapply(ames_clean_models, AIC), row.names = NULL)

#Round and view the updated comparison#
clean_results[, 2:4] <- round(clean_results[, 2:4], 4)
clean_results

#Confirm models have no redundant coefficients#
stopifnot(all(sapply(ames_clean_models, function(m) m$rank == length(coef(m)))))

#Confirm test rows and member IDs match#
stopifnot(nrow(ames_aic_test) == nrow(housing_test), !anyNA(housing_test$Id), anyDuplicated(housing_test$Id) == 0)

#Predict sale prices and convert log predictions back to dollars#
ames_submissions <- lapply(ames_clean_models, function(m)
  data.frame(Id = housing_test$Id, SalePrice = exp(predict(m, newdata = ames_aic_test))))

#Check that every prediction is finite and positive#
stopifnot(all(sapply(ames_submissions, function(d)
  nrow(d) == 1459 && all(is.finite(d$SalePrice) & d$SalePrice > 0))))

#Create a folder for the submission files#
submission_dir <- file.path(getwd(), "Kaggle_Submissions")
dir.create(submission_dir, showWarnings = FALSE)

#Save one submission file for each model#
for (nm in names(ames_submissions))
  write.csv(ames_submissions[[nm]],
            file.path(submission_dir, paste0(nm, "_submission.csv")), row.names = FALSE)

#View the folder location and saved filenames#
normalizePath(submission_dir)
list.files(submission_dir)

#Check assumptions of the final custom model#
par(mfrow = c(2, 2))
plot(fit_custom_clean)
par(mfrow = c(1, 1))
bptest(fit_custom_clean)

#Review influential homes in the final training sample#
final_custom_influence <- housing_train2[keep_custom, ] %>%
  mutate(CooksD = cooks.distance(fit_custom_clean),
         Leverage = hatvalues(fit_custom_clean),
         StudentizedResidual = rstudent(fit_custom_clean)) %>%
  arrange(desc(CooksD))

#View the 10 homes with the highest Cook's distance#
final_custom_influence %>%
  select(Id, Neighborhood, SalePrice, GrLivArea, SaleCondition,
         CooksD, Leverage, StudentizedResidual) %>% head(10)