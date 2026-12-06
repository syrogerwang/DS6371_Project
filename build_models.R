# build_models.R | MSDS 6371 - final Analysis 2 model only
# Run once from the folder containing app.R. Rebuild after changing the data/model.
# The Analysis 1 regressions are intentionally kept in app.R.
# install.packages("dplyr")
library(dplyr)

data_dir <- Sys.getenv("AMES_DATA_DIR", unset = "")
if (!nzchar(data_dir)) {
  candidates <- c("house-prices-advanced-regression-techniques", ".",
                  "../house-prices-advanced-regression-techniques")
  ok <- file.exists(file.path(candidates, "train.csv")) &
        file.exists(file.path(candidates, "test.csv"))
  if (!any(ok)) stop("Cannot find train.csv and test.csv. Set AMES_DATA_DIR to their folder.")
  data_dir <- candidates[which(ok)[1]]
}
housing_train2 <- read.csv(file.path(data_dir, "train.csv"), stringsAsFactors = FALSE)
housing_test <- read.csv(file.path(data_dir, "test.csv"), stringsAsFactors = FALSE)
stopifnot(!anyNA(housing_train2[c("Id", "SalePrice", "GrLivArea")]),
          all(housing_train2$SalePrice > 0), all(housing_train2$GrLivArea > 0),
          all(housing_test$GrLivArea > 0), !anyDuplicated(housing_train2$Id))
message("Preparing predictors using the original project rules...")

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
stopifnot(!anyNA(housing_train2), !anyNA(housing_test))

#Prepare all neighborhoods and log transform sale price#
ames_model_data <- housing_train2 %>% mutate(LogSalePrice = log(SalePrice)) %>%
  select(-Id, -SalePrice) %>% mutate(across(where(is.character), as.factor),
         MSSubClass = factor(MSSubClass), MoSold = factor(MoSold))


#Prepare test predictors and identify categorical columns#
ames_test_data <- housing_test %>% select(-Id)
factor_cols <- names(ames_model_data)[sapply(ames_model_data, is.factor)]

#Pool uncommon categories using training counts#
pooling <- list()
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
  pooling[[nm]] <- list(rare = rare, fallback = fallback,
                       levels = levels(factor(train_x)))
  test_x[!test_x %in% train_x] <- fallback
  
  ames_model_data[[nm]] <- factor(train_x)
  ames_test_data[[nm]] <- factor(test_x, levels = levels(factor(train_x)))}

#Remove predictors that now have only one value#
constant_cols <- names(ames_model_data)[sapply(ames_model_data, function(x) length(unique(x)) == 1)]
constant_cols
ames_model_data <- ames_model_data %>% select(-all_of(constant_cols))
ames_test_data <- ames_test_data %>% select(-all_of(constant_cols))

#Refit full model after grouping categories#
fit_ames_full <- lm(LogSalePrice ~ ., data = ames_model_data)

# Save the original encoding before the full model variable is reused.
encoding_terms <- delete.response(terms(fit_ames_full))
attr(encoding_terms, ".Environment") <- baseenv()
encoding_contrasts <- fit_ames_full$contrasts
encoding_levels <- fit_ames_full$xlevels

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

#Check that the independent design is full rank before cleaning#
fit_ames_full <- lm(LogSalePrice ~ ., data = ames_aic_train)
stopifnot(!anyNA(coef(fit_ames_full)))

#Define the available predictors for AIC selection#
aic_scope <- list(lower = ~1, upper = reformulate(names(train_x)))


# Reproduce ONLY the final custom model from the original project.
# The earlier forward/stepwise/full-sample fits do not feed this final model.
ames_aic_train$LogLivingArea <- log(housing_train2$GrLivArea)
ames_aic_test$LogLivingArea <- log(housing_test$GrLivArea)
keep_custom <- !housing_train2$Id %in% c(1299, 524)
ames_aic_clean <- ames_aic_train[keep_custom, , drop = FALSE]
fit_full_clean <- lm(reformulate(names(train_x), response = "LogSalePrice"),
                     data = ames_aic_clean)
message("Running backward AIC selection on the cleaned training sample...")
fit_backward_clean <- step(fit_full_clean, scope = aic_scope,
                           direction = "backward", trace = 0)
fit_custom_clean <- update(fit_backward_clean, . ~ . + OverallQual * LogLivingArea,
                           data = ames_aic_clean)
stopifnot(fit_custom_clean$rank == length(coef(fit_custom_clean)),
          !anyNA(coef(fit_custom_clean)))

# Map the selected dummy columns to their original, human-readable input fields.
# Save the encoding, not the preliminary fitted models or full training/test data.
raw_terms <- attr(encoding_terms, "term.labels")
column_map <- setNames(raw_terms[attr(train_matrix, "assign")[keep_columns]], names(train_x))
column_map <- c(column_map, LogLivingArea = "GrLivArea")
needed <- all.vars(delete.response(terms(fit_custom_clean)))
stopifnot(all(needed %in% names(column_map)))
raw_fields <- unique(unname(column_map[needed]))
preferred <- c("Neighborhood", "GrLivArea", "OverallQual", "OverallCond", "YearBuilt",
               "YearRemodAdd", "FullBath", "HalfBath", "BedroomAbvGr", "TotalBsmtSF",
               "GarageCars", "GarageArea", "LotArea")
raw_fields <- c(intersect(preferred, raw_fields), sort(setdiff(raw_fields, preferred)))

# Defaults are a real, preprocessed training house near the median sale price.
# A complete row lets the original full design matrix be reconstructed exactly.
clean_rows <- housing_train2[keep_custom, , drop = FALSE]
ref <- which.min(abs(clean_rows$SalePrice - median(clean_rows$SalePrice)))
reference <- clean_rows[ref, setdiff(names(clean_rows), c("Id", "SalePrice")), drop = FALSE]
# Input choices are the original (pre-pooling) categories; no dummy columns are exposed.
fields <- lapply(raw_fields, function(nm) {
  x <- clean_rows[[nm]]
  if (nm %in% factor_cols) {
    list(type = "category", choices = sort(unique(as.character(housing_train2[[nm]]))),
         default = as.character(reference[[nm]]))
  } else {
    list(type = "numeric", default = as.numeric(reference[[nm]]),
         min = min(x), max = max(x), integer = all(x == round(x)))
  }
})
names(fields) <- raw_fields
recipe <- list(terms = encoding_terms, contrasts = encoding_contrasts,
               xlevels = encoding_levels, pooling = pooling,
               matrix_columns = colnames(train_matrix),
               kept_columns = colnames(train_matrix)[keep_columns],
               encoded_names = names(train_x), required = needed)

# A prediction row is already complete/imputed: no missing-value estimation happens
# in Shiny. Apply the saved training factor pooling and exact dummy encoding.
encode_home <- function(d, recipe) {
  for (nm in names(recipe$xlevels)) {
    rule <- recipe$pooling[[nm]]
    x <- as.character(d[[nm]])
    x[x %in% rule$rare] <- "Other"
    x[!x %in% rule$levels] <- rule$fallback
    d[[nm]] <- factor(x, levels = recipe$xlevels[[nm]])
  }
  mat <- model.matrix(recipe$terms, data = d, contrasts.arg = recipe$contrasts,
                      xlev = recipe$xlevels)
  stopifnot(all(recipe$matrix_columns %in% colnames(mat)))
  out <- as.data.frame(mat[, recipe$kept_columns, drop = FALSE])
  names(out) <- recipe$encoded_names
  out$LogLivingArea <- log(d$GrLivArea)
  out[, recipe$required, drop = FALSE]
}

# Verify the saved encoding reproduces the original project's design and predictions
# on every test house (using the imputed test rows before factor pooling).
message("Verifying the prediction encoding against the project test matrix...")
encoded_test <- encode_home(housing_test, recipe)
expected <- ames_aic_test[, needed, drop = FALSE]
stopifnot(isTRUE(all.equal(as.matrix(encoded_test), as.matrix(expected),
                            check.attributes = FALSE, tolerance = 1e-12)))
original_pred <- predict(fit_custom_clean, newdata = ames_aic_test)
new_pred <- predict(fit_custom_clean, newdata = encoded_test)
stopifnot(isTRUE(all.equal(unname(original_pred), unname(new_pred), tolerance = 1e-12)),
          all(is.finite(exp(new_pred)) & exp(new_pred) > 0))
ref_encoded <- encode_home(reference, recipe)
stopifnot(isTRUE(all.equal(as.numeric(predict(fit_custom_clean, newdata = ref_encoded)),
                            as.numeric(predict(fit_custom_clean, newdata = ames_aic_clean[ref, , drop = FALSE])),
                            tolerance = 1e-12)))

# Save a single final lm plus the metadata required for valid new-house prediction.
# Detach the formula environment from the build workspace.
attr(fit_custom_clean$terms, ".Environment") <- baseenv()
artifact <- list(version = 1L, model = fit_custom_clean, recipe = recipe,
                 fields = fields, reference = reference,
                 reference_id = clean_rows$Id[ref],
                 training_homes = nobs(fit_custom_clean),
                 adjusted_r2 = summary(fit_custom_clean)$adj.r.squared,
                 built_at = Sys.time())
saveRDS(artifact, "ames_final_model.rds")
message("Saved ", normalizePath("ames_final_model.rds"), " (final custom model and prediction metadata).")
