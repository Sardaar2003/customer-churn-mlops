-- =========================================================================
-- BIGQUERY TRANSFORMATION PIPELINE - CUSTOMER CHURN PREDICTION
-- =========================================================================

-- Create Curated Dataset if not exists
CREATE SCHEMA IF NOT EXISTS `churn_curated`
OPTIONS(
  location="us-central1",
  description="Validated and cleaned Customer Churn data"
);

-- Create Feature Dataset if not exists
CREATE SCHEMA IF NOT EXISTS `churn_features`
OPTIONS(
  location="us-central1",
  description="Features layer optimized for machine learning models"
);

-- -------------------------------------------------------------------------
-- CURATED LAYER: Data Cleaning, Casting, and Validation
-- -------------------------------------------------------------------------
CREATE OR REPLACE TABLE `churn_curated.telco_churn_validated`
OPTIONS(
  description="Cleaned and validated IBM Telco Churn records"
) AS
WITH raw_data AS (
  SELECT
    TRIM(CAST(customerID AS STRING)) AS customer_id,
    TRIM(CAST(gender AS STRING)) AS gender,
    CAST(SeniorCitizen AS INT64) AS senior_citizen,
    TRIM(CAST(Partner AS STRING)) AS partner,
    TRIM(CAST(Dependents AS STRING)) AS dependents,
    CAST(tenure AS INT64) AS tenure,
    TRIM(CAST(PhoneService AS STRING)) AS phone_service,
    TRIM(CAST(MultipleLines AS STRING)) AS multiple_lines,
    TRIM(CAST(InternetService AS STRING)) AS internet_service,
    TRIM(CAST(OnlineSecurity AS STRING)) AS online_security,
    TRIM(CAST(OnlineBackup AS STRING)) AS online_backup,
    TRIM(CAST(DeviceProtection AS STRING)) AS device_protection,
    TRIM(CAST(TechSupport AS STRING)) AS tech_support,
    TRIM(CAST(StreamingTV AS STRING)) AS streaming_tv,
    TRIM(CAST(StreamingMovies AS STRING)) AS streaming_movies,
    TRIM(CAST(Contract AS STRING)) AS contract,
    TRIM(CAST(PaperlessBilling AS STRING)) AS paperless_billing,
    TRIM(CAST(PaymentMethod AS STRING)) AS payment_method,
    CAST(MonthlyCharges AS FLOAT64) AS monthly_charges,
    -- Handle blanks/spaces in TotalCharges for new customers (tenure = 0)
    SAFE_CAST(NULLIF(TRIM(CAST(TotalCharges AS STRING)), '') AS FLOAT64) AS total_charges,
    TRIM(CAST(Churn AS STRING)) AS churn
  FROM `churn_raw.telco_churn_raw`
)
SELECT
  customer_id,
  gender,
  senior_citizen,
  partner,
  dependents,
  tenure,
  phone_service,
  multiple_lines,
  internet_service,
  online_security,
  online_backup,
  device_protection,
  tech_support,
  streaming_tv,
  streaming_movies,
  contract,
  paperless_billing,
  payment_method,
  monthly_charges,
  -- Impute TotalCharges as 0.0 or monthly_charges if tenure is 0 and it's null
  COALESCE(total_charges, CASE WHEN tenure = 0 THEN 0.0 ELSE monthly_charges * tenure END) AS total_charges,
  churn,
  CURRENT_TIMESTAMP() AS processed_at
FROM raw_data
WHERE
  customer_id IS NOT NULL 
  AND customer_id != ''
  -- Validation constraints: ignore invalid rows
  AND tenure >= 0
  AND monthly_charges >= 0.0
  AND churn IN ('Yes', 'No', 'true', 'false'); -- Map potential bool representation from auto-detect


-- -------------------------------------------------------------------------
-- FEATURE LAYER: Feature Engineering & One-Hot Encoding
-- -------------------------------------------------------------------------
CREATE OR REPLACE TABLE `churn_features.telco_churn_features`
OPTIONS(
  description="Feature table prepared for model training"
) AS
SELECT
  customer_id,
  
  -- Target Label (Handle Yes/No as well as true/false representations from BQ auto-detect)
  CASE WHEN churn IN ('Yes', 'true') THEN 1 ELSE 0 END AS label,
  
  -- Demographics
  CASE WHEN gender = 'Male' THEN 1 ELSE 0 END AS is_male,
  senior_citizen,
  CASE WHEN partner IN ('Yes', 'true') THEN 1 ELSE 0 END AS has_partner,
  CASE WHEN dependents IN ('Yes', 'true') THEN 1 ELSE 0 END AS has_dependents,
  
  -- Contract & Tenure
  tenure,
  CASE WHEN contract = 'Month-to-month' THEN 1 ELSE 0 END AS contract_month_to_month,
  CASE WHEN contract = 'One year' THEN 1 ELSE 0 END AS contract_one_year,
  CASE WHEN contract = 'Two year' THEN 1 ELSE 0 END AS contract_two_year,
  
  -- Billing & Payments
  CASE WHEN paperless_billing IN ('Yes', 'true') THEN 1 ELSE 0 END AS paperless_billing_enabled,
  CASE WHEN payment_method = 'Electronic check' THEN 1 ELSE 0 END AS pay_electronic_check,
  CASE WHEN payment_method = 'Mailed check' THEN 1 ELSE 0 END AS pay_mailed_check,
  CASE WHEN payment_method = 'Bank transfer (automatic)' THEN 1 ELSE 0 END AS pay_bank_transfer,
  CASE WHEN payment_method = 'Credit card (automatic)' THEN 1 ELSE 0 END AS pay_credit_card,
  
  -- Internet Service Types
  CASE WHEN internet_service = 'DSL' THEN 1 ELSE 0 END AS internet_dsl,
  CASE WHEN internet_service = 'Fiber optic' THEN 1 ELSE 0 END AS internet_fiber,
  CASE WHEN internet_service = 'No' THEN 1 ELSE 0 END AS internet_none,
  
  -- Subscriptions & Services (Binary flags for active status)
  CASE WHEN phone_service IN ('Yes', 'true') THEN 1 ELSE 0 END AS phone_service_active,
  CASE WHEN multiple_lines = 'Yes' THEN 1 ELSE 0 END AS multiple_lines_active,
  CASE WHEN online_security = 'Yes' THEN 1 ELSE 0 END AS online_security_active,
  CASE WHEN online_backup = 'Yes' THEN 1 ELSE 0 END AS online_backup_active,
  CASE WHEN device_protection = 'Yes' THEN 1 ELSE 0 END AS device_protection_active,
  CASE WHEN tech_support = 'Yes' THEN 1 ELSE 0 END AS tech_support_active,
  CASE WHEN streaming_tv = 'Yes' THEN 1 ELSE 0 END AS streaming_tv_active,
  CASE WHEN streaming_movies = 'Yes' THEN 1 ELSE 0 END AS streaming_movies_active,
  
  -- Financial Metrics
  monthly_charges,
  total_charges,
  
  -- Engineered Ratios & Interaction Terms
  SAFE_DIVIDE(monthly_charges, total_charges + 0.001) AS monthly_to_total_charges_ratio,
  
  (
    CASE WHEN phone_service IN ('Yes', 'true') THEN 1 ELSE 0 END +
    CASE WHEN multiple_lines = 'Yes' THEN 1 ELSE 0 END +
    CASE WHEN online_security = 'Yes' THEN 1 ELSE 0 END +
    CASE WHEN online_backup = 'Yes' THEN 1 ELSE 0 END +
    CASE WHEN device_protection = 'Yes' THEN 1 ELSE 0 END +
    CASE WHEN tech_support = 'Yes' THEN 1 ELSE 0 END +
    CASE WHEN streaming_tv = 'Yes' THEN 1 ELSE 0 END +
    CASE WHEN streaming_movies = 'Yes' THEN 1 ELSE 0 END
  ) AS total_services_count
FROM `churn_curated.telco_churn_validated`;
