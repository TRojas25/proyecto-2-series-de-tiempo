library(tseries)
library(e1071)
library(outliers)
library(dplyr)
library(ggplot2)
library(forecast)
library(prophet)
library(lubridate)

#mydata <- read.csv("C:/Users/tomas/OneDrive/Escritorio/Rstudio codes/Series de tiempo/proyecto 2/monthly-beer-production-in-austr.csv.xls")
mydata <- read.csv("C:/Users/Felipe/Desktop/Series/Proyecto 2/monthly-beer-production-in-austr.csv.xls")

beer_ts <- ts(mydata$Monthly.beer.production, 
              start = c(1956, 1),   # Año 1956, mes 1
              frequency = 12)       # Mensual -> 12 periodos por año

plot(beer_ts, main = "Producción mensual de cerveza en Australia", ylab="Millones de litros")

#ARIMA AUTOMATICO
best_arima <- auto.arima(beer_ts, seasonal = TRUE, stepwise = FALSE, approximation = FALSE)
best_arima

#PREDICCION 12 MESES DESPUES
forecast_arima <- forecast(best_arima, h = 12)
forecast_arima

#Plots
plot(forecast_arima, main = "Predicción SARIMA", ylab="Millones de litros", xlab="Años")
decomp_result <- decompose(beer_ts, type = "multiplicative")
plot(decomp_result)

#B)
hw_model1 <- hw(beer_ts, seasonal = "multiplicative", h = 12)  # h=12 para 1 año
hw_model1
hw_model1_fore <- forecast(hw_model1, h=12)

hw_model2 <- hw(beer_ts, seasonal = "additive", h = 12)  # h=12 para 1 año
hw_model2
hw_model2_fore <- forecast(hw_model2, h=12)

ets_model <- ets(beer_ts)
ets_model
ets_forecast <- forecast(ets_model, h = 12)

plot(hw_model1_fore, main = "Predicción de HW-Multiplicativo", ylab="Millones de litros")
plot(hw_model2_fore, main = "Predicción de HW-Aditivo", ylab="Millones de litros")
plot(ets_forecast, main = "Predicción de Ets", ylab="Millones de litros")

accuracy(hw_model1)
accuracy(hw_model2)
accuracy(ets_forecast)

summary(hw_model1)
summary(hw_model2)

#C)
# ----------------------------------------------------------
# DIVISIÓN 80-20 MANTENIENDO ORDEN TEMPORAL
# ----------------------------------------------------------

total_obs <- length(beer_ts)
train_size <- floor(0.8 * total_obs)

# Calcular fecha final del train (80%)
train_end_year <- 1956 + (train_size - 1) %/% 12
train_end_month <- (train_size - 1) %% 12 + 1

# Calcular fecha inicio del test (20%)
test_start_year <- 1956 + train_size %/% 12
test_start_month <- train_size %% 12 + 1

# Crear subseries
beer_train <- window(beer_ts, end = c(train_end_year, train_end_month))
beer_test <- window(beer_ts, start = c(test_start_year, test_start_month))

cat("=== DIVISIÓN 80-20 ===\n")
cat("Total observaciones:", total_obs, "\n")
cat("Train (80%):", length(beer_train), "observaciones\n")
cat("Test (20%):", length(beer_test), "observaciones\n")
cat("Período train: 1956-01 a", train_end_year, "-", sprintf("%02d", train_end_month), "\n")
cat("Período test: ", test_start_year, "-", sprintf("%02d", test_start_month), " a 1995-08\n")

# ----------------------------------------------------------
# MODELOS CON DIVISIÓN 80-20
# ----------------------------------------------------------

# a) SARIMA
cat("\n=== AJUSTANDO SARIMA ===\n")
best_arima_train <- auto.arima(beer_train, seasonal = TRUE, 
                               stepwise = FALSE, approximation = FALSE)
forecast_arima_test <- forecast(best_arima_train, h = length(beer_test))
pred_arima <- as.numeric(forecast_arima_test$mean)

# b) Modelos de Suavizamiento
cat("\n=== AJUSTANDO MODELOS DE SUAVIZAMIENTO ===\n")
hw_mult_train <- hw(beer_train, seasonal = "multiplicative", h = length(beer_test))
hw_add_train <- hw(beer_train, seasonal = "additive", h = length(beer_test))
ets_train <- ets(beer_train)
ets_forecast <- forecast(ets_train, h = length(beer_test))

pred_hw_mult <- as.numeric(hw_mult_train$mean)
pred_hw_add <- as.numeric(hw_add_train$mean)
pred_ets <- as.numeric(ets_forecast$mean)

# c) Prophet

# Preparar datos de entrenamiento
df_prophet_train <- data.frame(
  ds = seq(as.Date("1956-01-01"), by = "month", length.out = length(beer_train)),
  y = as.numeric(beer_train)
)

# Holidays para el período de entrenamiento
start_year <- 1956
end_year <- train_end_year

create_holidays <- function(start_year, end_year) {
  years <- start_year:end_year
  bind_rows(
    data.frame(holiday = "New_Year", ds = as.Date(paste0(years, "-01-01"))),
    data.frame(holiday = "Australia_Day", ds = as.Date(paste0(years, "-01-26"))),
    data.frame(holiday = "Christmas", ds = as.Date(paste0(years, "-12-25")))
  )
}

beer_holidays_train <- create_holidays(start_year, end_year)

# Ajustar Prophet
m_prophet_train <- prophet(df_prophet_train,
                           yearly.seasonality = TRUE,
                           seasonality.mode = "multiplicative",
                           holidays = beer_holidays_train,
                           changepoint.prior.scale = 0.05,    # Más suavizado
                           seasonality.prior.scale = 10,      # Más peso a estacionalidad
                           holidays.prior.scale = 10)

# Pronóstico
future_test <- make_future_dataframe(m_prophet_train, 
                                     periods = length(beer_test), 
                                     freq = "month")
forecast_prophet_test <- predict(m_prophet_train, future_test)
pred_prophet <- tail(forecast_prophet_test$yhat, length(beer_test))



# CÁLCULO DE MÉTRICAS CON 80-20

compute_metrics <- function(forecast, actual, model_name) {
  errors <- actual - forecast
  data.frame(
    Modelo = model_name,
    MAD = round(mean(abs(errors)), 4),
    RMSE = round(sqrt(mean(errors^2)), 4),
    MAPE = round(mean(abs(errors/actual)) * 100, 2),
    Observaciones = length(actual)
  )
}

# Calcular métricas sobre test para todos los modelos
metrics_comparison <- rbind(
  compute_metrics(pred_arima, beer_test, "SARIMA"),
  compute_metrics(pred_hw_mult, beer_test, "HW Multiplicativo"),
  compute_metrics(pred_hw_add, beer_test, "HW Aditivo"),
  compute_metrics(pred_ets, beer_test, "ETS Automático"),
  compute_metrics(pred_prophet, beer_test, "Prophet")
)

cat("\n=== Metricas sobre datos test ===\n")
print(metrics_comparison)


# Función para calcular métricas en training 
compute_train_metrics <- function(model, train_data, model_name, model_type) {
  
  if(model_type == "sarima") {
    train_predictions <- fitted(model)
  }
  else if(model_type == "hw") {
    train_predictions <- as.numeric(model$fitted)
  }
  else if(model_type == "ets") {
    train_predictions <- model$fitted
  }
  else if(model_type == "prophet") {
    train_future <- model$history[, c("ds", "y")]
    train_forecast <- predict(model, train_future)
    train_predictions <- train_forecast$yhat
  }
  
  train_errors <- train_data - train_predictions
  train_mad <- mean(abs(train_errors))
  train_rmse <- sqrt(mean(train_errors^2))
  train_mape <- mean(abs(train_errors/train_data)) * 100
  
  data.frame(
    Modelo = model_name,
    MAD_train = round(train_mad, 4),
    RMSE_train = round(train_rmse, 4),
    MAPE_train = round(train_mape, 2),
    Observaciones_train = length(train_data)
  )
}

# Metricas sobre datos de entrenamiento para proceder a evaluar sobreajuste
metrics_train <- rbind(
  compute_train_metrics(best_arima_train, beer_train, "SARIMA", "sarima"),
  compute_train_metrics(hw_mult_train, beer_train, "HW Multiplicativo", "hw"),
  compute_train_metrics(hw_add_train, beer_train, "HW Aditivo", "hw"),
  compute_train_metrics(ets_train, beer_train, "ETS Automático", "ets"),
  compute_train_metrics(m_prophet_train, beer_train, "Prophet", "prophet")
)

cat("\n=== MÉTRICAS EN TRAINING ===\n")
print(metrics_train)


#prediccion 1 año al futuro con prophet

# Crear feriados para todo el período de datos y 1 año futuro
start_year <- 1956
end_year   <- 1995 + 1   # incluye un año futuro

create_holidays <- function(start_year, end_year) {
  years <- start_year:end_year
  dplyr::bind_rows(
    data.frame(holiday = "New_Year",      ds = as.Date(paste0(years, "-01-01"))),
    data.frame(holiday = "Australia_Day", ds = as.Date(paste0(years, "-01-26"))),
    data.frame(holiday = "Christmas",     ds = as.Date(paste0(years, "-12-25")))
  )
}

holidays_full <- create_holidays(start_year, end_year)


dates <- seq(
  from = as.Date("1956-01-01"),
  by = "month",
  length.out = length(beer_ts)
)

prophet_full <- data.frame(
  ds = dates,
  y  = as.numeric(beer_ts)
)

# Crear feriados completos (incluye futuro)
holidays_full <- create_holidays(1956, 1996)

# Ajustar Prophet con toda la serie
m_prophet_full <- prophet(
  prophet_full,
  yearly.seasonality = TRUE,
  weekly.seasonality = FALSE,
  daily.seasonality = FALSE,
  seasonality.mode = "multiplicative",
  holidays = holidays_full,
  changepoint.prior.scale = 0.05,
  seasonality.prior.scale = 10,
  holidays.prior.scale = 10
)

# Predicción 12 meses al futuro
future_1year <- make_future_dataframe(m_prophet_full, periods = 12, freq = "month")
forecast_1year <- predict(m_prophet_full, future_1year)

# Los datos históricos reales están en el modelo Prophet
historical_data <- data.frame(
  ds = m_prophet_full$history$ds,
  y = m_prophet_full$history$y
)

# Los valores ajustados del modelo
fitted_data <- forecast_1year[1:nrow(historical_data), c("ds", "yhat", "yhat_lower", "yhat_upper")]

# Datos de predicción futura
future_data <- tail(forecast_1year, 12)

# Crear el gráfico
ggplot() +
  # 1. Datos históricos observados (puntos)
  geom_point(data = historical_data, aes(x = ds, y = y), 
             color = "black", size = 0.8, alpha = 0.7) +
  # 2. Línea de ajuste del modelo en período histórico
  geom_line(data = fitted_data, aes(x = ds, y = yhat), 
            color = "blue", linewidth = 0.6, alpha = 0.7) +
  # 3. Predicción futura (EN ROJO como en tu imagen)
  geom_ribbon(data = future_data, aes(x = ds, ymin = yhat_lower, ymax = yhat_upper), 
              fill = "pink", alpha = 0.3) +
  geom_line(data = future_data, aes(x = ds, y = yhat), 
            color = "red", linewidth = 1.2) +
  geom_point(data = future_data, aes(x = ds, y = yhat), 
             color = "red", size = 1.5) +
  # 4. Formato del gráfico
  ggtitle("Predicción usando Prophet") +
  labs(y = "Millones de litros", x = "Años") +
  theme_bw() +
  theme(
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    axis.title = element_text(size = 12)
  )


# Predicción Prophet para 12 meses al futuro
future_1year <- make_future_dataframe(m_prophet_full, periods = 12, freq = "month")
forecast_1year <- predict(m_prophet_full, future_1year)
prophet_pred <- tail(forecast_1year$yhat, 12)

cat("Predicciones Prophet para los próximos 12 meses:\n")
print(prophet_pred)

cat("\n=== CREANDO GRÁFICO UNIFICADO DE LOS TRES MODELOS (ÚLTIMOS 5 AÑOS) ===\n")

# Determinar el mejor modelo de suavizamiento según las métricas
best_smooth_model <- metrics_comparison %>%
  filter(Modelo %in% c("HW Multiplicativo", "HW Aditivo", "ETS Automático")) %>%
  arrange(RMSE) %>%
  slice(1) %>%
  pull(Modelo)

cat("Mejor modelo de suavizamiento:", best_smooth_model, "\n")

# Seleccionar el forecast correspondiente al mejor modelo
if(best_smooth_model == "HW Multiplicativo") {
  best_hw_forecast <- hw_model1_fore
} else if(best_smooth_model == "HW Aditivo") {
  best_hw_forecast <- hw_model2_fore
} else {
  best_hw_forecast <- ets_forecast
}

# Obtener los últimos 5 años de datos históricos
historical_time <- time(beer_ts)
historical_values <- as.numeric(beer_ts)

# Encontrar el índice de los últimos 5 años (60 meses)
last_5_years_index <- tail(seq_along(historical_time), 60)

# Filtrar datos históricos para últimos 5 años
recent_historical_time <- historical_time[last_5_years_index]
recent_historical_values <- historical_values[last_5_years_index]

# Tiempo para predicciones futuras
last_year <- as.numeric(tail(historical_time, 1))
forecast_time <- seq(last_year + 1/12, by = 1/12, length.out = 12)

# Crear dataframe para el gráfico (solo últimos 5 años + predicciones)
plot_data <- data.frame(
  Time = c(recent_historical_time, forecast_time),
  Value = c(recent_historical_values, rep(NA, 12)),
  Type = c(rep("Historical", length(recent_historical_time)), rep("Forecast", 12))
)

# Crear el gráfico unificado (solo últimos 5 años)
unified_plot <- ggplot() +
  # 1. Datos históricos (últimos 5 años)
  geom_line(data = plot_data[plot_data$Type == "Historical", ], 
            aes(x = Time, y = Value, color = "Datos Históricos"), linewidth = 0.8) +
  geom_point(data = plot_data[plot_data$Type == "Historical", ], 
             aes(x = Time, y = Value, color = "Datos Históricos"), size = 1, alpha = 0.8) +
  
  # 2. SARIMA - Bandas de confianza y predicción
  geom_ribbon(data = data.frame(
    Time = forecast_time,
    Lower = as.numeric(forecast_arima$lower[,2]),
    Upper = as.numeric(forecast_arima$upper[,2])
  ), aes(x = Time, ymin = Lower, ymax = Upper), 
  fill = "blue", alpha = 0.2) +
  
  geom_line(data = data.frame(
    Time = forecast_time,
    Value = as.numeric(forecast_arima$mean)
  ), aes(x = Time, y = Value, color = "SARIMA"), linewidth = 1.2) +
  
  geom_point(data = data.frame(
    Time = forecast_time,
    Value = as.numeric(forecast_arima$mean)
  ), aes(x = Time, y = Value, color = "SARIMA"), size = 2) +
  
  # 3. Holt-Winters - Bandas de confianza y predicción
  geom_ribbon(data = data.frame(
    Time = forecast_time,
    Lower = as.numeric(best_hw_forecast$lower[,2]),
    Upper = as.numeric(best_hw_forecast$upper[,2])
  ), aes(x = Time, ymin = Lower, ymax = Upper), 
  fill = "green", alpha = 0.2) +
  
  geom_line(data = data.frame(
    Time = forecast_time,
    Value = as.numeric(best_hw_forecast$mean)
  ), aes(x = Time, y = Value, color = best_smooth_model), linewidth = 1.2) +
  
  geom_point(data = data.frame(
    Time = forecast_time,
    Value = as.numeric(best_hw_forecast$mean)
  ), aes(x = Time, y = Value, color = best_smooth_model), size = 2) +
  
  # 4. Prophet - Bandas de confianza y predicción
  geom_ribbon(data = data.frame(
    Time = forecast_time,
    Lower = tail(forecast_1year$yhat_lower, 12),
    Upper = tail(forecast_1year$yhat_upper, 12)
  ), aes(x = Time, ymin = Lower, ymax = Upper), 
  fill = "red", alpha = 0.2) +
  
  geom_line(data = data.frame(
    Time = forecast_time,
    Value = prophet_pred
  ), aes(x = Time, y = Value, color = "Prophet"), linewidth = 1.2) +
  
  geom_point(data = data.frame(
    Time = forecast_time,
    Value = prophet_pred
  ), aes(x = Time, y = Value, color = "Prophet"), size = 2) +
  
  # 5. Línea vertical para separar histórico de predicción
  geom_vline(xintercept = last_year, linetype = "dashed", 
             color = "darkred", linewidth = 0.8) +
  
  # 6. Escala de colores para la leyenda
  {
    if(best_smooth_model == "HW Multiplicativo") {
      scale_color_manual(
        name = "Modelos",
        values = c(
          "Datos Históricos" = "black",
          "SARIMA" = "blue",
          "HW Multiplicativo" = "green",
          "Prophet" = "red"
        )
      )
    } else if(best_smooth_model == "HW Aditivo") {
      scale_color_manual(
        name = "Modelos",
        values = c(
          "Datos Históricos" = "black",
          "SARIMA" = "blue",
          "HW Aditivo" = "green",
          "Prophet" = "red"
        )
      )
    } else {
      scale_color_manual(
        name = "Modelos",
        values = c(
          "Datos Históricos" = "black",
          "SARIMA" = "blue",
          "ETS Automático" = "green",
          "Prophet" = "red"
        )
      )
    }
  } +
  
  # 7. Formato y estética
  ggtitle("Comparación de Modelos: Predicciones a 12 Meses (Últimos 5 Años + Predicción)") +
  labs(subtitle = paste("Incluyendo bandas de confianza del 95% - Mejor suavizamiento:", best_smooth_model),
       y = "Millones de litros", 
       x = "Año") +
  theme_bw() +
  theme(
    plot.title = element_text(size = 16, face = "bold", hjust = 0.5),
    plot.subtitle = element_text(size = 12, hjust = 0.5),
    axis.title = element_text(size = 12),
    # LEYENDA EN ESQUINA SUPERIOR IZQUIERDA
    legend.position = c(0.02, 0.98),
    legend.justification = c(0, 1),
    legend.background = element_rect(fill = "white", color = "black", linewidth = 0.2),
    legend.box.background = element_rect(fill = "white", color = "black"),
    legend.key = element_rect(fill = "white"),
    # Hacer el gráfico más grande en la ventana
    plot.margin = margin(20, 20, 20, 20)
  ) +
  # Anotación para línea vertical
  annotate("text", x = last_year + 0.05, y = max(recent_historical_values) * 0.95,
           label = "Inicio predicción", color = "darkred", hjust = 0, size = 3.5) +
  # Ajustar límites del eje x para mejor visualización
  scale_x_continuous(limits = c(min(recent_historical_time) - 0.1, max(forecast_time) + 0.1))

print(unified_plot)


cat("=== ANÁLISIS DEFINITIVO DE ESTACIONALIDAD ===\n")

# El período más probable para series de cerveza es ANUAL (12 meses)
cat("🔍 Para series de ventas de cerveza, la estacionalidad típica es ANUAL (12 meses)\n")
cat("📊 Basado en conocimiento del dominio: picos en verano, valles en invierno\n")

# Verificar visualmente la estacionalidad anual
cat("\n📈 Generando gráficos de validación...\n")

# 1. Gráfico estacional anual
seasonal_plot <- ggseasonplot(beer_ts, period = 12, year.labels = TRUE) +
  ggtitle("Patrón Estacional Anual (12 meses) - Ventas de Cerveza") +
  ylab("Millones de litros") +
  theme_minimal()

# 2. Gráfico de subseries estacionales
subseries_plot <- ggsubseriesplot(beer_ts) +
  ggtitle("Subseries Estacionales por Mes") +
  ylab("Millones de litros") +
  theme_minimal()

# 3. Boxplots por mes
meses <- cycle(beer_ts)
boxplot_data <- data.frame(
  Valor = as.numeric(beer_ts),
  Mes = factor(meses, labels = month.abb)
)

boxplot_estacional <- ggplot(boxplot_data, aes(x = Mes, y = Valor)) +
  geom_boxplot(fill = "lightblue", alpha = 0.7) +
  ggtitle("Distribución de Ventas por Mes") +
  ylab("Millones de litros") +
  theme_minimal()

# Mostrar los gráficos
print(seasonal_plot)
print(subseries_plot)
print(boxplot_estacional)


#1.d Periodograma
p <- spec.pgram(mydata$Monthly.beer.production, log = "no")  
plot(p$freq, p$spec, type = "l", 
     xlab = "Frecuencia",
     ylab = "Densidad espectral",
     main = "")
# Encontrar índice de la frecuencia máxima
freq_orden <- order(p$spec,decreasing = TRUE)

# Frecuencia dominante
idx_dom <- freq_orden[1]
f_dom <- p$freq[idx_dom]
f_dom
periodo_dom <- 1 / f_dom
periodo_dom
# Segunda frecuencia más alta
idx_segundo <- freq_orden[2]
f_segundo <- p$freq[idx_segundo]
f_segundo
periodo_segundo <- 1/f_segundo
periodo_segundo

# Intervalo de confianza del 95% para la densidad espectral
alpha <- 0.05
gl <- 2 * p$df # grados de libertad efectivos
chi2_low <- qchisq(1 - alpha/2, gl)
chi2_up  <- qchisq(alpha/2, gl)

lower <- gl * p$spec / chi2_low
upper <- gl * p$spec / chi2_up

# Graficar
plot(p$freq, p$spec, type="l", xlab="Frecuencia", ylab="Densidad espectral")
lines(p$freq, lower, col="blue", lty=2)
lines(p$freq, upper, col="blue", lty=2)
points(f_dom, p$spec[idx_dom], col="red", pch=19)
points(p$freq[idx_dom2], p$spec[idx_dom2], col="red", pch=19)  # Segunda frecuencia


#Otra forma mediante bootstrap, 
boot_periodo <- function(data, idx) {
  x_boot <- data[idx]
  p_boot <- spec.pgram(x_boot, spans = c(5,5), taper = 0.1, plot = FALSE)
  f_dom_boot <- p_boot$freq[which.max(p_boot$spec)]
  return(1 / f_dom_boot)
}

library(boot)
b <- boot(mydata$Monthly.beer.production, boot_periodo, R = 5000)
boot.ci(b, type = "perc")

# --- Analizar distribución bootstrap de periodos ---

boot_periodos <- b$t  # vector con los 5000 periodos bootstrap

#Graficar histograma 
hist(boot_periodos, breaks = 40, prob = TRUE,
     main = "Distribución bootstrap de períodos", xlab = "Período")
lines(density(boot_periodos), lwd = 2)
abline(v = c(12, 420), col = c("red", "blue"), lty = 2, lwd = 2)

# Calcular qué porcentaje de réplicas cayó cerca de cada pico
prop_corto <- mean(boot_periodos < 100)   # alrededor de T=12
prop_largo <- mean(boot_periodos >= 100)  # alrededor de T=420
cat("Modo corto (<100):", round(prop_corto, 2),
    "| Modo largo (>=100):", round(prop_largo, 2), "\n")

# Intervalos de confianzas
ci_corto <- quantile(boot_periodos[boot_periodos < 100], c(0.025, 0.975))
ci_largo <- quantile(boot_periodos[boot_periodos >= 100], c(0.025, 0.975))

cat("IC modo corto (95%):", ci_corto[1], "-", ci_corto[2], "\n")
cat("IC modo largo (95%):", ci_largo[1], "-", ci_largo[2], "\n")
