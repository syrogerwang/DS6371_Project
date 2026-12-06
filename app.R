# MSDS 6371 Project - Ames Housing Analytics - inference and final-model prediction
# Install packages once if needed:
# install.packages(c("shiny", "ggplot2", "scales", "dplyr", "lmtest"))
# Keep the Kaggle data folder beside app.R, as in the original app.

library(shiny)
library(ggplot2)
library(dplyr)
library(lmtest)

neighborhoods <- c("NAmes", "Edwards", "BrkSide")
colors <- c(NAmes = "#2563A6", Edwards = "#C46A24", BrkSide = "#28816F")

# Load training data using the original app's relative path.
# Prefer the original project folder; also support a flat directory or AMES_DATA_DIR.
data_dir <- Sys.getenv("AMES_DATA_DIR", unset = "")
if (!nzchar(data_dir)) {
  candidates <- c("house-prices-advanced-regression-techniques", ".", 
                  "../house-prices-advanced-regression-techniques")
  found <- candidates[file.exists(file.path(candidates, "train.csv"))]
  if (!length(found)) stop("train.csv not found. Put the Kaggle data folder beside app.R or set AMES_DATA_DIR to its absolute path.")
  data_dir <- found[1]
}
data_dir <- normalizePath(data_dir, mustWork = TRUE)
train <- read.csv(file.path(data_dir, "train.csv"), stringsAsFactors = FALSE)

# Leave-one-out CV PRESS, calculated on the fitted response scale.
cv_press <- function(m) {
  h <- hatvalues(m)
  if (any(1 - h <= 1e-8)) return(NA_real_)
  sum((residuals(m) / (1 - h))^2)
}

# Shared summaries; PRESS is conditional on the already selected model.
metrics <- function(models) {
  data.frame(Model = names(models), Homes = sapply(models, nobs),
             Adjusted_R2 = sapply(models, function(m) summary(m)$adj.r.squared),
             CV_PRESS = sapply(models, cv_press), AIC = sapply(models, AIC),
             row.names = NULL)
}
bp_results <- function(models) {
  do.call(rbind, lapply(names(models), function(nm) {
    b <- lmtest::bptest(models[[nm]])
    data.frame(Model = nm, BP = unname(b$statistic), df = unname(b$parameter),
               p_value = b$p.value)
  }))
}
influence_rows <- function(d, m, n = 10) {
  stopifnot(nrow(d) == nobs(m))
  out <- d[, intersect(c("Id", "Neighborhood", "SalePrice", "GrLivArea", "SaleCondition", "SaleType"), names(d)), drop = FALSE]
  out$CooksD <- unname(cooks.distance(m))
  out$Leverage <- unname(hatvalues(m))
  out$StudentizedResidual <- unname(rstudent(m))
  head(out[order(out$CooksD, decreasing = TRUE, na.last = TRUE), ], n)
}
coef_table <- function(m) {
  co <- coef(summary(m))
  ci <- confint(m)
  data.frame(Term = rownames(co), Estimate = co[,1], SE = co[,2],
             t = co[,3], p_value = co[,4], Lower95 = ci[rownames(co),1],
             Upper95 = ci[rownames(co),2], row.names = NULL)
}
# Load only the final Analysis 2 model; Analysis 1 still works if it is absent.
model_path <- Sys.getenv("AMES_MODEL_RDS", unset = "ames_final_model.rds")
final_bundle <- NULL
model_problem <- NULL
if (file.exists(model_path)) {
  final_bundle <- tryCatch(readRDS(model_path), error = function(e) {
    model_problem <<- conditionMessage(e); NULL
  })
  if (!is.null(final_bundle) && (!is.list(final_bundle) ||
                                 !identical(final_bundle$version, 1L) || !inherits(final_bundle$model, "lm") ||
                                 is.null(final_bundle$fields) || is.null(final_bundle$recipe) || is.null(final_bundle$reference))) {
    final_bundle <- NULL
    model_problem <- "RDS has an incompatible format; rebuild it using the new build_models.R."
  }
} else {
  model_problem <- "ames_final_model.rds not found. Run source('build_models.R') in the project folder, then restart the app."
}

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

analysis1_ui <- tabPanel("Analysis 1 - Inference",
                         h3("Century 21 Ames"),
                         p("NAmes, Edwards and BrkSide | relationship between price and living area"),
                         sidebarLayout(
                           sidebarPanel(
                             selectInput("neighborhood", "Select neighborhood:",
                                         choices = c("All three neighborhoods" = "All", neighborhoods),
                                         selected = "NAmes"),
                             checkboxInput("show_fit", "Show fitted geometric mean sale price", TRUE),
                             checkboxInput("show_ci", "Show 95% confidence band", TRUE),
                             checkboxInput("show_excluded", "Show homes over 4,000 sq. ft. (excluded from fit)", FALSE),
                             tags$hr(),
                             helpText("The model uses log(SalePrice) with living area in increments of 100 sq. ft., neighborhood, and their interaction."),
                             helpText("The neighborhood selector changes the display, not the model's training sample.")
                           ),
                           mainPanel(
                             tabsetPanel(
                               tabPanel("Price vs. living area",
                                        br(),
                                        textOutput("sample_info"),
                                        plotOutput("pricePlot", height = "470px"),
                                        h4("Estimated effect of an additional 100 sq. ft."),
                                        tableOutput("slopeTable"),
                                        helpText("Effects and 95% confidence intervals are percentage changes in fitted geometric mean sale price, not dollar changes.")),
                               tabPanel("Model comparison",
                                        br(),
                                        h4("Competing models on the cleaned training sample"),
                                        tableOutput("modelTable"),
                                        helpText("Adjusted R-squared, leave-one-out CV PRESS and AIC are calculated on log sale prices. Higher adjusted R-squared and lower PRESS/AIC are preferred."),
                                        h4("Nested model comparison (partial F tests)"),
                                        tableOutput("anovaTable"),
                                        helpText("Common: one intercept and slope. Parallel: separate intercepts, common slope. Interaction: separate intercepts and slopes.")),
                               tabPanel("Model diagnostics",
                                        br(),
                                        h4("Log-price interaction model"),
                                        plotOutput("diagnosticPlot", height = "620px"),
                                        h4("Ten observations with highest Cook's distance"),
                                        tableOutput("influenceTable"),
                                        helpText("Diagnostics use the full cleaned three-neighborhood sample. Large Cook's distances or leverage values flag observations for review; they do not automatically justify removal.")),
                               tabPanel("Exploration & sensitivity", br(),
                                        h4("Training sample and neighborhood counts"), tableOutput("a1_counts"),
                                        verbatimTextOutput("a1_summary"),
                                        h4("Original untransformed regression lines"), plotOutput("a1_rawplot", height = "430px"),
                                        h4("Review homes 1299 and 524 in the three neighborhoods"), tableOutput("a1_special"),
                                        h4("Model development: original, without ID 1299, cleaned, log and log-log"),
                                        tableOutput("a1_development"),
                                        helpText("Dollar and log-dollar metrics, and metrics from different samples, are not directly comparable. The log and log-log models share the same response and cleaned sample."),
                                        selectInput("a1_stage", "Model to inspect", c("Original", "Without 1299", "Cleaned raw", "Log Y", "Log X and Y")),
                                        plotOutput("a1_stageplot", height = "620px"),
                                        h4("Regression coefficients and 95% intervals"), tableOutput("a1_stagecoef"),
                                        h4("Most influential homes for selected model"), tableOutput("a1_stageinfluence")),
                               tabPanel("Assumptions & transformations", br(),
                                        h4("Log-price vs log-log models on common cleaned sample"), tableOutput("a1_transforms"),
                                        h4("Breusch-Pagan tests: cleaned raw, log and log-log models"), tableOutput("a1_bp"),
                                        h4("Residual spread by neighborhood (log-price model)"), tableOutput("a1_spread"),
                                        h4("Separate neighborhood log models: Breusch-Pagan tests"), tableOutput("a1_localbp"),
                                        helpText("Small p-values provide evidence against constant error variance; a large p-value does not prove an assumption holds."))
                             )
                           )
                         )
)


# Analysis 2: prediction only, no model training or model selection at runtime.
field_labels <- c(Neighborhood = "Neighborhood", GrLivArea = "Above-ground living area (sq. ft.)",
                  OverallQual = "Overall quality (1-10)", OverallCond = "Overall condition (1-10)",
                  YearBuilt = "Year built", YearRemodAdd = "Remodel year", FullBath = "Full bathrooms",
                  HalfBath = "Half bathrooms", BedroomAbvGr = "Above-ground bedrooms",
                  TotalBsmtSF = "Total basement area (sq. ft.)", GarageCars = "Garage capacity (cars)",
                  GarageArea = "Garage area (sq. ft.)", LotArea = "Lot area (sq. ft.)",
                  MSSubClass = "Dwelling type (MSSubClass)", MoSold = "Month sold")
field_label <- function(nm) if (nm %in% names(field_labels)) unname(field_labels[nm]) else nm
analysis2_ui <- tabPanel("Analysis 2 - Predict home price",
                         h3("Predict a home sale price across Ames"),
                         p("Final custom log-price regression: backward AIC selection plus the quality-by-log-living-area interaction."),
                         uiOutput("prediction_page")
)
ui <- navbarPage("Ames Housing Analytics | MSDS 6371", analysis1_ui, analysis2_ui)

server <- function(input, output, session) {
  # Use the training data loaded at startup.
  training_data <- reactive({
    d <- train
    required <- c("Neighborhood", "GrLivArea", "SalePrice")
    validate(need(all(required %in% names(d)),
                  "The CSV must contain Neighborhood, GrLivArea and SalePrice."))
    validate(need(is.numeric(d$GrLivArea) && is.numeric(d$SalePrice),
                  "GrLivArea and SalePrice must be numeric."))
    d
  })
  
  # Match the filtering and scaling in 6371 Project.R.
  housing_AMES <- reactive({
    d <- training_data()
    d <- d[d$Neighborhood %in% neighborhoods &
             is.finite(d$GrLivArea) & d$GrLivArea > 0 &
             is.finite(d$SalePrice) & d$SalePrice > 0, , drop = FALSE]
    d$Neighborhood <- factor(d$Neighborhood)
    d$LivingArea100 <- d$GrLivArea / 100
    validate(need(nrow(d) > 0, "No valid records found for the three neighborhoods."))
    d
  })
  
  housing_AMES_clean <- reactive({
    d <- subset(housing_AMES(), GrLivArea <= 4000)
    d$Neighborhood <- droplevels(d$Neighborhood)
    validate(need(all(neighborhoods %in% levels(d$Neighborhood)),
                  "Training data must contain all three neighborhoods after filtering."))
    distinct_areas <- tapply(d$LivingArea100, d$Neighborhood,
                             function(x) length(unique(x)))
    validate(need(all(distinct_areas >= 2) && nrow(d) > 6,
                  "Not enough distinct living-area values to fit the interaction model."))
    d
  })
  
  # Fit once to all three neighborhoods; changing the selector does not refit.
  ames_models <- reactive({
    d <- housing_AMES_clean()
    list(
      Common = lm(log(SalePrice) ~ LivingArea100, data = d),
      Parallel = lm(log(SalePrice) ~ LivingArea100 + Neighborhood, data = d),
      Interaction = lm(log(SalePrice) ~ LivingArea100 * Neighborhood, data = d)
    )
  })
  
  fit_ames_log <- reactive({ ames_models()$Interaction })
  
  selected_rows <- function(d, neighborhood) {
    if (neighborhood == "All") d else subset(d, Neighborhood == neighborhood)
  }
  
  output$sample_info <- renderText({
    d <- selected_rows(housing_AMES(), input$neighborhood)
    clean <- selected_rows(housing_AMES_clean(), input$neighborhood)
    paste0("Homes in selected view: ", nrow(d),
           " | Used in model: ", nrow(clean),
           " | Excluded (over 4,000 sq. ft.): ", nrow(d) - nrow(clean))
  })
  
  output$pricePlot <- renderPlot({
    d <- selected_rows(housing_AMES_clean(), input$neighborhood)
    all_d <- selected_rows(housing_AMES(), input$neighborhood)
    excluded <- subset(all_d, GrLivArea > 4000)
    m <- fit_ames_log()
    
    # Predict only across the observed, cleaned range of each neighborhood.
    grid <- do.call(rbind, lapply(split(d, d$Neighborhood, drop = TRUE), function(g) {
      area <- seq(min(g$GrLivArea), max(g$GrLivArea), length.out = 100)
      data.frame(GrLivArea = area, LivingArea100 = area / 100,
                 Neighborhood = factor(as.character(g$Neighborhood[1]),
                                       levels = m$xlevels$Neighborhood))
    }))
    ci <- exp(predict(m, newdata = grid, interval = "confidence", level = 0.95))
    grid$FittedPrice <- ci[, "fit"]
    grid$Lower <- ci[, "lwr"]
    grid$Upper <- ci[, "upr"]
    
    p <- ggplot(d, aes(x = GrLivArea, y = SalePrice, color = Neighborhood))
    if (input$show_fit && input$show_ci) {
      p <- p + geom_ribbon(data = grid,
                           aes(x = GrLivArea, ymin = Lower, ymax = Upper, fill = Neighborhood),
                           inherit.aes = FALSE, alpha = 0.16)
    }
    p <- p + geom_point(alpha = 0.6, size = 2)
    if (input$show_fit) {
      p <- p + geom_line(data = grid, aes(y = FittedPrice), linewidth = 1.1)
    }
    if (input$show_excluded && nrow(excluded) > 0) {
      p <- p + geom_point(data = excluded, aes(shape = "Excluded from model"),
                          size = 3.5, stroke = 1.2) +
        scale_shape_manual(name = NULL, values = c("Excluded from model" = 4))
    }
    subtitle <- if (input$show_fit && input$show_ci) {
      "Fitted geometric mean sale prices with 95% pointwise confidence bands"
    } else if (input$show_fit) {
      "Lines show fitted geometric mean sale prices"
    } else {
      "Observed sale prices"
    }
    p + scale_color_manual(values = colors) +
      scale_fill_manual(values = colors, guide = "none") +
      scale_y_continuous(labels = scales::label_dollar()) +
      scale_x_continuous(labels = scales::label_comma()) +
      labs(title = paste("Sale Price vs. Living Area:",
                         if (input$neighborhood == "All") "All three neighborhoods" else input$neighborhood),
           subtitle = subtitle, x = "Living Area (sq. ft.)", y = "Sale Price ($)",
           color = "Neighborhood") +
      theme_minimal(base_size = 13) +
      theme(legend.position = "bottom", panel.grid.minor = element_blank())
  })
  
  output$slopeTable <- renderTable({
    # Same model in separate-slope form, matching the project script.
    d <- housing_AMES_clean()
    ames_slopes <- lm(log(SalePrice) ~ Neighborhood + Neighborhood:LivingArea100, data = d)
    slope_rows <- grep(":LivingArea100", names(coef(ames_slopes)), fixed = TRUE)
    slope_results <- 100 * expm1(cbind(coef(ames_slopes)[slope_rows],
                                       confint(ames_slopes)[slope_rows, , drop = FALSE]))
    result <- data.frame(Neighborhood = sub(":LivingArea100", "", sub("^Neighborhood", "", names(coef(ames_slopes))[slope_rows])),
                         `Change (%)` = slope_results[, 1],
                         `95% CI lower (%)` = slope_results[, 2],
                         `95% CI upper (%)` = slope_results[, 3],
                         check.names = FALSE, row.names = NULL)
    selected_rows(result, input$neighborhood)
  }, digits = 2, striped = TRUE, bordered = TRUE)
  
  output$modelTable <- renderTable({
    models <- ames_models()
    data.frame(Model = names(models),
               `Adjusted R-squared` = sapply(models, function(m) summary(m)$adj.r.squared),
               `CV PRESS` = sapply(models, cv_press),
               AIC = sapply(models, AIC), check.names = FALSE, row.names = NULL)
  }, digits = 4, striped = TRUE, bordered = TRUE)
  
  output$anovaTable <- renderTable({
    models <- ames_models()
    a <- anova(models$Common, models$Parallel, models$Interaction)
    data.frame(Model = names(models), `Residual df` = a$Res.Df, RSS = a$RSS,
               `Added df` = a$Df, F = a$F, `p-value` = format.pval(a$`Pr(>F)`, digits = 4, eps = 0.0001),
               check.names = FALSE)
  }, digits = 4, striped = TRUE, bordered = TRUE, na = "-")
  
  output$diagnosticPlot <- renderPlot({
    old <- par(mfrow = c(2, 2), mar = c(4, 4, 3, 1))
    on.exit(par(old))
    plot(fit_ames_log(), which = c(1, 2, 3, 5))
  })
  
  output$influenceTable <- renderTable({
    d <- housing_AMES_clean()
    m <- fit_ames_log()
    result <- data.frame(Id = if ("Id" %in% names(d)) d$Id else rownames(d),
                         Neighborhood = d$Neighborhood,
                         GrLivArea = d$GrLivArea, SalePrice = d$SalePrice,
                         `Cook's D` = cooks.distance(m), Leverage = hatvalues(m),
                         check.names = FALSE, row.names = NULL)
    head(result[order(result[["Cook's D"]], decreasing = TRUE), ], 10)
  }, digits = 4, striped = TRUE, bordered = TRUE)
  # Analysis 1: reproduce the intermediate models and assumption checks.
  stages1 <- reactive({
    raw <- housing_AMES(); clean <- housing_AMES_clean()
    check <- subset(raw, Id != 1299)
    list(models = list(Original = lm(SalePrice ~ LivingArea100 * Neighborhood, data = raw),
                       `Without 1299` = lm(SalePrice ~ LivingArea100 * Neighborhood, data = check),
                       `Cleaned raw` = lm(SalePrice ~ LivingArea100 * Neighborhood, data = clean),
                       `Log Y` = fit_ames_log(),
                       `Log X and Y` = lm(log(SalePrice) ~ log(LivingArea100) * Neighborhood, data = clean)),
         data = list(Original = raw, `Without 1299` = check, `Cleaned raw` = clean, `Log Y` = clean, `Log X and Y` = clean))
  })
  output$a1_counts <- renderTable({
    d <- housing_AMES(); c <- housing_AMES_clean()
    data.frame(Neighborhood = neighborhoods, Original = as.integer(table(factor(d$Neighborhood, levels = neighborhoods))),
               Cleaned = as.integer(table(factor(c$Neighborhood, levels = neighborhoods))))
  })
  output$a1_summary <- renderPrint(summary(housing_AMES()[c("SalePrice", "GrLivArea")]))
  output$a1_rawplot <- renderPlot({
    d <- selected_rows(housing_AMES(), input$neighborhood)
    ggplot(d, aes(LivingArea100, SalePrice, color = Neighborhood)) + geom_point(alpha = 0.6) +
      geom_smooth(method = "lm", formula = y ~ x, se = FALSE) + scale_color_manual(values = colors) +
      scale_y_continuous(labels = scales::label_dollar()) + theme_minimal() +
      labs(x = "Living area (100 sq. ft.)", y = "Sale price ($)")
  })
  output$a1_special <- renderTable({
    d <- housing_AMES(); d[d$Id %in% c(1299, 524), intersect(c("Id", "Neighborhood", "SalePrice", "GrLivArea", "SaleCondition", "SaleType"), names(d)), drop = FALSE]
  })
  output$a1_development <- renderTable({
    out <- metrics(stages1()$models); out$Response <- c(rep("Dollars", 3), rep("Log dollars", 2)); out
  }, digits = 4)
  output$a1_stageplot <- renderPlot({
    req(input$a1_stage); old <- par(mfrow = c(2, 2), mar = c(4, 4, 3, 1)); on.exit(par(old))
    plot(stages1()$models[[input$a1_stage]], which = c(1, 2, 3, 5))
  })
  output$a1_stagecoef <- renderTable({ req(input$a1_stage); coef_table(stages1()$models[[input$a1_stage]]) }, digits = 5)
  output$a1_stageinfluence <- renderTable({
    req(input$a1_stage); s <- stages1(); influence_rows(s$data[[input$a1_stage]], s$models[[input$a1_stage]])
  }, digits = 4)
  output$a1_transforms <- renderTable(metrics(stages1()$models[c("Log Y", "Log X and Y")]), digits = 4)
  output$a1_bp <- renderTable(bp_results(stages1()$models[c("Cleaned raw", "Log Y", "Log X and Y")]), digits = 6)
  output$a1_spread <- renderTable({
    housing_AMES_clean() %>% mutate(residual = residuals(fit_ames_log())) %>% group_by(Neighborhood) %>%
      summarise(homes = n(), residual_sd = sd(residual), .groups = "drop")
  }, digits = 5)
  output$a1_localbp <- renderTable({
    models <- lapply(split(housing_AMES_clean(), housing_AMES_clean()$Neighborhood),
                     function(d) lm(log(SalePrice) ~ LivingArea100, data = d))
    bp_results(models)
  }, digits = 6)
  
  
  # Prediction uses only the saved final model and its encoding metadata.
  output$prediction_page <- renderUI({
    if (is.null(final_bundle)) return(tags$div(class = "alert alert-warning", model_problem))
    fields <- final_bundle$fields
    make_input <- function(nm) {
      f <- fields[[nm]]
      id <- paste0("house_", nm)
      if (identical(f$type, "category")) {
        selectInput(id, field_label(nm), choices = f$choices, selected = f$default)
      } else {
        # Limits are the observed training range, not physical feasibility checks.
        numericInput(id, field_label(nm), value = f$default, min = f$min, max = f$max,
                     step = if (isTRUE(f$integer)) 1 else 0.1)
      }
    }
    common <- intersect(c("Neighborhood", "GrLivArea", "OverallQual", "OverallCond", "YearBuilt",
                          "YearRemodAdd", "FullBath", "HalfBath", "BedroomAbvGr", "TotalBsmtSF",
                          "GarageCars", "GarageArea", "LotArea"), names(fields))
    other <- setdiff(names(fields), common)
    field_grid <- function(nms) {
      if (!length(nms)) return(NULL)
      rows <- split(nms, ceiling(seq_along(nms) / 3))
      tagList(lapply(rows, function(group) fluidRow(lapply(group, function(nm) column(4, make_input(nm))))))
    }
    tagList(
      p(paste0("Fitted using ", format(final_bundle$training_homes, big.mark = ","),
               " training homes | Adjusted R-squared (log price): ", round(final_bundle$adjusted_r2, 4))),
      sidebarLayout(
        sidebarPanel(width = 3,
                     h4("Estimated sale price"),
                     tags$div(style = "font-size: 26px; font-weight: 600; color: #2563A6;", textOutput("pred_price")),
                     h4("95% prediction interval"), textOutput("pred_interval"),
                     helpText("Exponentiated fitted log price (geometric mean; not an arithmetic mean). The interval assumes the fitted regression error model is appropriate; it is not a guarantee."),
                     actionButton("predict_home", "Predict sale price", class = "btn-primary"),
                     br(), br(), actionButton("reset_home", "Reset example home"),
                     br(), br(), textOutput("prediction_status")),
        mainPanel(width = 9,
                  h4("Home characteristics"),
                  p(paste0("Defaults come from a real preprocessed training home (ID ", final_bundle$reference_id,
                           "). Change the characteristics you know and review the remaining inputs. Unchanged fields retain the example values.")),
                  field_grid(common),
                  if (length(other)) tags$details(open = "open", tags$summary("Additional model-required characteristics"), field_grid(other)),
                  helpText("All inputs used by the final fitted model are included. Category codes follow the Kaggle data dictionary. Keep related fields consistent (e.g., garage size, capacity and quality). Numeric inputs must remain within observed training ranges; combinations may still be unusual."),
                  tags$details(tags$summary("Final regression formula"), verbatimTextOutput("final_formula")))))
  })
  output$final_formula <- renderPrint({ req(final_bundle); formula(final_bundle$model) })
  prediction <- reactiveVal(NULL)
  prediction_error <- reactiveVal(NULL)
  observeEvent(input$reset_home, {
    req(final_bundle)
    for (nm in names(final_bundle$fields)) {
      f <- final_bundle$fields[[nm]]
      if (identical(f$type, "category")) {
        updateSelectInput(session, paste0("house_", nm), selected = f$default)
      } else {
        updateNumericInput(session, paste0("house_", nm), value = f$default)
      }
    }
    prediction(NULL); prediction_error(NULL)
  })
  observeEvent(input$predict_home, {
    req(final_bundle)
    prediction(NULL); prediction_error(NULL)
    tryCatch({
      d <- final_bundle$reference
      values <- list()
      for (nm in names(final_bundle$fields)) {
        f <- final_bundle$fields[[nm]]
        x <- input[[paste0("house_", nm)]]
        if (is.null(x) || length(x) != 1L || is.na(x)) stop(paste("Enter", field_label(nm)))
        if (identical(f$type, "category")) {
          if (!x %in% f$choices) stop(paste("Invalid category for", field_label(nm)))
          d[[nm]] <- as.character(x)
        } else {
          if (!is.finite(x) || x < f$min || x > f$max) stop(paste(field_label(nm), "must be between", f$min, "and", f$max))
          if (isTRUE(f$integer) && x != round(x)) stop(paste(field_label(nm), "must be a whole number"))
          d[[nm]] <- as.numeric(x)
        }
        values[[nm]] <- x
      }
      encoded <- encode_home(d, final_bundle$recipe)
      log_pred <- predict(final_bundle$model, newdata = encoded, interval = "prediction", level = 0.95)
      prices <- exp(log_pred[1, ])
      if (any(!is.finite(prices) | prices <= 0)) stop("Model returned an invalid price. Review the inputs.")
      prediction(list(prices = prices, values = values))
    }, error = function(e) prediction_error(conditionMessage(e)))
  }, ignoreInit = TRUE)
  dollars <- function(x) scales::dollar(x, accuracy = 1)
  output$pred_price <- renderText({ if (is.null(prediction())) "--" else dollars(prediction()$prices[["fit"]]) })
  output$pred_interval <- renderText({
    if (is.null(prediction())) return("--")
    p <- prediction()$prices
    paste(dollars(p[["lwr"]]), "to", dollars(p[["upr"]]))
  })
  output$prediction_status <- renderText({
    if (!is.null(prediction_error())) return(prediction_error())
    p <- prediction()
    if (is.null(p)) return("Review the characteristics, then select Predict sale price.")
    changed <- any(vapply(names(p$values), function(nm) !isTRUE(all.equal(input[[paste0("house_", nm)]], p$values[[nm]])), logical(1)))
    if (changed) "Inputs changed. Select Predict sale price again to update the displayed estimate." else "Prediction calculated using the saved final model."
  })
}
shinyApp(ui = ui, server = server)
