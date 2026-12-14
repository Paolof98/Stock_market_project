### DataCamp Project: forecasting models

library(tidyverse)
library(dplyr)
library(readr)
library(sf)
library(ggplot2)
library(fpp2) # package from the "Forecasting in R" DataCamp course
library(glmnet)
library(caret)
library(randomForest)
library(ranger)
library(writexl)
library(gridExtra)
library(car)


# PART 1: Load in data

## 1) Daily market data
Daily_Market_Data <- readr::read_csv("C:/Users/Paolo/Desktop/Project/Data from SQL/daily_market_data.csv")


## 2) Monthly frequency Long term
Data_Monthly_LT <- readr::read_csv("C:/Users/Paolo/Desktop/Project/Data from SQL/economy_stockmarket_monthly.csv")


## 3) Monthly frequency Medium term
Data_Monthly_MT <- readr::read_csv("C:/Users/Paolo/Desktop/Project/Data from SQL/economy_sm_monthly_mt.csv")


## 4) Quarterly frequency Long term
Data_Quarterly_LT <- readr::read_csv("C:/Users/Paolo/Desktop/Project/Data from SQL/economy_stockmarket_quarterly.csv")


## 5) Quarterly frequency Medium term
Data_Quarterly_MT <- readr::read_csv("C:/Users/Paolo/Desktop/Project/Data from SQL/economy_sm_quarterly_mt.csv")




# Create time series from data

## Daily stock market data
ts_Stockmarket <- ts(Daily_Market_Data[, 2:11], start = c(1998, 12), frequency = 252)


## Monthly frequency Long term
ts_MonthlyLT <- ts(Data_Monthly_LT[, 2:19], start = c(1956, 2), frequency = 12)


## Monthly frequency Medium term
ts_MonthlyMT <- ts(Data_Monthly_MT[, 2:19], start = c(1999, 2), frequency = 12)


## Quarterly frequency Long term
ts_QuarterlyLT <- ts(Data_Quarterly_LT[, 2:19], start = c(1956, 2), frequency = 4)


## Monthly frequency Long term
ts_QuarterlyMT <- ts(Data_Quarterly_MT[, 2:19], start = c(1999, 1), frequency = 4)








# PART 2: Regression Analysis

Data_Quarterly_MT <- Data_Quarterly_MT %>%
  mutate(
    tech_return = (avg_technology / lag(avg_technology) - 1) * 100,
    inflation = cpi,
    inflation_change = inflation - lag(inflation),
    ir_change = interest_rate_us - lag(interest_rate_us),
    er_change = (euro_dollar / lag(euro_dollar) - 1) * 100
  )





Data_Quarterly_MT <- Data_Quarterly_MT %>%
  mutate(
    inflation_yoy = cpi,

    tech_return = (avg_technology /
                   lag(avg_technology) - 1) * 100,

    tech_log_price = log(avg_technology),

    tech_log_return = 100 * (
      log(avg_technology) -
      lag(log(avg_technology))
    ),

    inflation_change = inflation_yoy -
                       lag(inflation_yoy),

    ir_change = interest_rate_us -
                lag(interest_rate_us),

    er_change = (euro_dollar /
                 lag(euro_dollar) - 1) * 100
  )





# 4 REGRESSION SPECIFICATIONS

## 1
Techreg.lm <- lm(
  avg_technology ~ gdp_growth_rate +
    interest_rate_us + inflation_yoy + euro_dollar,
  data = Data_Quarterly_MT
)

summary(Techreg.lm)



## 2
Techreg_returns1.lm <- lm(
  tech_return ~ gdp_growth_rate +
    interest_rate_us + inflation_yoy + euro_dollar,
  data = Data_Quarterly_MT
)

summary(Techreg_returns1.lm)



## 3
Techreg_returns2.lm <- lm(
  tech_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(Techreg_returns2.lm)







## 4
Techreg_returns3.lm <- lm(
  tech_return ~ gdp_growth_rate +
    ir_change + inflation_change + er_change,
  data = Data_Quarterly_MT
)

summary(Techreg_returns3.lm)



Techreg_returns5.lm <- lm(
  tech_return ~ gdp_growth_rate +
    interest_rate_us + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(Techreg_returns5.lm)


# Best one: model 3








variables <- c(
  "avg_technology",
  "tech_return",
  "gdp_growth_rate",
  "interest_rate_us",
  "ir_change",
  "inflation_yoy",
  "inflation_change",
  "euro_dollar",
  "er_change"
)

stationarity_results <- data.frame(
  Variable = variables,
  ADF = sapply(variables, function(v) {
    adf.test(na.omit(Data_Quarterly_MT[[v]]))$p.value
  }),
  KPSS_Level = sapply(variables, function(v) {
    kpss.test(
      na.omit(Data_Quarterly_MT[[v]]),
      null = "Level"
    )$p.value
  }),
  KPSS_Trend = sapply(variables, function(v) {
    kpss.test(
      na.omit(Data_Quarterly_MT[[v]]),
      null = "Trend"
    )$p.value
  }),
  row.names = NULL
)

print(stationarity_results)



AIC(
  Techreg_returns1.lm,
  Techreg_returns2.lm,
  Techreg_returns3.lm
)

BIC(
  Techreg_returns1.lm,
  Techreg_returns2.lm,
  Techreg_returns3.lm
)



bptest(Techreg_returns2.lm)

library(car)

vif(Techreg_returns2.lm)





coeftest(
  Techreg_returns2.lm,
  vcov. = NeweyWest(
    Techreg_returns2.lm,
    lag = 4,
    prewhite = FALSE
  )
)




adf_inflation <- ur.df(
  na.omit(Data_Quarterly_MT$inflation_yoy),
  type = "drift",
  lags = 8,
  selectlags = "BIC"
)

summary(adf_inflation)



## Stationarity of tech returns
adf_returns <- ur.df(
  na.omit(Data_Quarterly_MT$tech_return),
  type = "drift",
  lags = 8,
  selectlags = "BIC"
)

summary(adf_returns)

kpss.test(
  na.omit(Data_Quarterly_MT$tech_return),
  null = "Level",
  lshort = FALSE
)



# Autocorrelation
bgtest(Techreg_returns2.lm, order = 1)
bgtest(Techreg_returns2.lm, order = 4)

# Heteroskedasticity
bptest(Techreg_returns2.lm)

# Multicollinearity
vif(Techreg_returns2.lm)

# HAC robust standard errors
coeftest(
  Techreg_returns2.lm,
  vcov. = NeweyWest(
    Techreg_returns2.lm,
    lag = 4,
    prewhite = FALSE
  )
)



Data_Quarterly_MT <- Data_Quarterly_MT %>%
  mutate(
    financials_return = (avg_financials / lag(avg_financials) - 1) * 100,
    healthcare_return = (avg_healthcare / lag(avg_healthcare) - 1) * 100,
    cd_return = (avg_consumer_discretionary / lag(avg_consumer_discretionary) - 1) * 100,
    utilities_return = (avg_utilities / lag(avg_utilities) - 1) * 100,
    industrials_return = (avg_industrials / lag(avg_industrials) - 1) * 100,
    cs_return = (avg_consumer_staples / lag(avg_consumer_staples) - 1) * 100,
    gold_return = (avg_gold_us_price / lag(avg_gold_us_price) - 1) * 100,
    sandp_return = (avg_sandp_close / lag(avg_sandp_close) - 1) * 100,
    bitcoin_return = (avg_bitcoin_close / lag(avg_bitcoin_close) - 1) * 100
  )




# PART 2: Regression Analysis

# Stock market returns = B0 + B1(GDPgrowth) + B2(IR_change) + B3(Inflation_yoy) + B4(ER_change). Quarterly data

## Tech
Tech.lm <- lm(
  tech_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(Tech.lm)


## Financials
Financials.lm <- lm(
  financials_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(Financials.lm)


## Healthcare
Healthcare.lm <- lm(
  healthcare_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(Healthcare.lm)


## Consumer discretionary
CD.lm <- lm(
  cd_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(CD.lm)


## Utilities
Utilities.lm <- lm(
  utilities_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(Utilities.lm)


## Industrials
Industrials.lm <- lm(
  industrials_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(Industrials.lm)


## Consumer staples
CS.lm <- lm(
  cs_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(CS.lm)


## Gold
Gold.lm <- lm(
  gold_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(Gold.lm)


## S&P 500
SandP.lm <- lm(
  sandp_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(SandP.lm)


## Bitcoin
Bitcoin.lm <- lm(
  bitcoin_return ~ gdp_growth_rate +
    ir_change + inflation_yoy + er_change,
  data = Data_Quarterly_MT
)

summary(Bitcoin.lm)




models <- list(
  Tech = Tech.lm,
  Financials = Financials.lm,
  Healthcare = Healthcare.lm,
  Consumer_Discretionary = CD.lm,
  Utilities = Utilities.lm,
  Industrials = Industrials.lm,
  Consumer_Staples = CS.lm,
  Gold = Gold.lm,
  SP500 = SandP.lm,
  Bitcoin = Bitcoin.lm
)



round(sapply(models, coef), 3)




### TRY SIMPLER MODEL:
# stock returns = B0 + B1(GDPgrowth) + B2(IRs) + B3(CPI)
## Tech
Techreg_s.lm <- lm(formula = avg_technology ~ gdp_growth_rate + interest_rate_us + cpi, data = Data_Quarterly_MT)

summary(Techreg_s.lm)









stepwise_model <- step(lm(avg_technology ~ gdp_growth_rate + interest_rate_us + cpi + 
                          euro_dollar + avg_vix_close + avg_gold_us_price, 
                          data = Data_Quarterly_MT), direction = "both")
summary(stepwise_model)


vif(stepwise_model)



stepwise_model_Nog <- step(lm(avg_technology ~ gdp_growth_rate + interest_rate_us + cpi + 
                          euro_dollar + avg_vix_close, 
                          data = Data_Quarterly_MT), direction = "both")
summary(stepwise_model_Nog)


vif(stepwise_model_Nog)




# Extract R-squared and Adjusted R-squared: simple vs stepwise
cat("\nTechreg_s.lm R-squared:", summary(Techreg_s.lm)$r.squared, 
    "Adjusted R-squared:", summary(Techreg_s.lm)$adj.r.squared)

cat("\nstepwise_model R-squared:", summary(stepwise_model)$r.squared, 
    "Adjusted R-squared:", summary(stepwise_model)$adj.r.squared)

# Extract AIC and BIC
cat("\nTechreg_s.lm AIC:", AIC(Techreg_s.lm), "BIC:", BIC(Techreg_s.lm))
cat("\nstepwise_model AIC:", AIC(stepwise_model), "BIC:", BIC(stepwise_model)) 


# HENCE MODEL IS:
# stock returns = B0 + B1log(gdp growth rate) + B3(CPI) + B4(ER) + B5(Gold price)

## Tech
Techreg_SW.lm <- lm(formula = avg_technology ~ log(gdp_growth_rate) + cpi + euro_dollar + avg_gold_us_price, data = Data_Quarterly_MT)

summary(Techreg_SW.lm)

## Financials
Financials_SW.lm <- lm(formula = avg_financials ~ gdp_growth_rate + cpi + euro_dollar + avg_gold_us_price, data = Data_Quarterly_MT)

summary(Financials_SW.lm)


## Healthcare
Healthcare_SW.lm <- lm(formula = avg_healthcare ~ gdp_growth_rate + cpi + euro_dollar + avg_gold_us_price, data = Data_Quarterly_MT)

summary(Healthcare_SW.lm)


## Consumer discretionary
CD_SW.lm <- lm(formula = avg_consumer_discretionary ~ gdp_growth_rate + cpi + euro_dollar + avg_gold_us_price, data = Data_Quarterly_MT)

summary(CD_SW.lm)


## Utilities
Utilities_SW.lm <- lm(formula = avg_utilities ~ log(gdp_growth_rate) + cpi + euro_dollar + avg_gold_us_price, data = Data_Quarterly_MT)

summary(Utilities_SW.lm)


## Industrials
Industrials_SW.lm <- lm(formula = avg_industrials ~ gdp_growth_rate + cpi + euro_dollar + avg_gold_us_price, data = Data_Quarterly_MT)

summary(Industrials_SW.lm)


## Consumer staples
CS_SW.lm <- lm(formula = avg_consumer_staples ~ gdp_growth_rate + cpi + euro_dollar + avg_gold_us_price, data = Data_Quarterly_MT)

summary(CS_SW.lm)


## S&P500
SandP_SW.lm <- lm(formula = avg_sandp_close ~ gdp_growth_rate + cpi + euro_dollar + avg_gold_us_price, data = Data_Quarterly_MT)

summary(SandP_SW.lm)


## Bitcoin
Bitcoin_SW.lm <- lm(formula = avg_bitcoin_close ~ gdp_growth_rate + cpi + euro_dollar + avg_gold_us_price, data = Data_Quarterly_MT)

summary(Bitcoin_SW.lm)



cor(Data_Quarterly_MT[, c("interest_rate_us", "gdp_growth_rate", "cpi", "euro_dollar", "avg_gold_us_price", "avg_vix_close")])



ggplot(Data_Quarterly_MT, aes(x = interest_rate_us, y = avg_technology)) +
  geom_point() +
  geom_smooth(method = "lm", formula = y ~ poly(x, 2), col = "blue") +
  labs(title = "Non-Linear Relationship between Interest Rates and Stocks")



lm_nonlinear <- lm(avg_technology ~ interest_rate_us + I(interest_rate_us^2) + cpi + euro_dollar, data = Data_Quarterly_MT)
summary(lm_nonlinear)




library(lmtest)
granger_test <- grangertest(avg_technology ~ interest_rate_us, order = 1, data = Data_Quarterly_MT)
granger_test




# PART 3: Autoplots

## Daily stock market data
autoplot(ts_Stockmarket, facets = TRUE)

## Monthly frequency Long term
autoplot(ts_MonthlyLT, facets = TRUE)

## Monthly frequency Medium term
autoplot(ts_MonthlyMT, facets = TRUE)

## Quarterly frequency Long term
autoplot(ts_QuarterlyLT, facets = TRUE) 

## Quarterly frequency Medium term. 
autoplot(ts_QuarterlyMT, facets = TRUE) # GDP=1, CPI=2, unemployment rate=3, IR=4, GDPgrowth=5, ER=6, quarterdate=7, tech=8, financials=9, healthcare=10, consumer discretionary=11 etc
