-- Feature pipeline. One row per application (sk_id_curr) in feat.model_table.
-- All history features use only records dated on/before the application
-- (all DAYS_* columns are negative days relative to the application date).
CREATE SCHEMA IF NOT EXISTS feat;

-- 1. Bureau balance -> per bureau credit (monthly delinquency status history)
DROP TABLE IF EXISTS feat.bb_per_credit;
CREATE TABLE feat.bb_per_credit AS
SELECT sk_id_bureau,
       count(*)                                              AS bb_months,
       avg((status IN ('1','2','3','4','5'))::int)           AS bb_late_share,
       max(CASE WHEN status ~ '^[0-5]$' THEN status::int END) AS bb_worst_status
FROM raw.bureau_balance
WHERE months_balance <= 0
GROUP BY sk_id_bureau;

-- 2. Bureau (external credit history) -> per applicant
DROP TABLE IF EXISTS feat.bureau_agg;
CREATE TABLE feat.bureau_agg AS
SELECT b.sk_id_curr,
       count(*)                                              AS bur_n_credits,
       count(*) FILTER (WHERE credit_active = 'Active')      AS bur_n_active,
       count(*) FILTER (WHERE credit_active = 'Closed')      AS bur_n_closed,
       count(*) FILTER (WHERE days_credit > -365)            AS bur_n_last_12m,
       count(DISTINCT credit_type)                           AS bur_n_credit_types,
       sum(amt_credit_sum)                                   AS bur_sum_credit,
       sum(amt_credit_sum_debt)                              AS bur_sum_debt,
       sum(amt_credit_sum_debt) / NULLIF(sum(amt_credit_sum), 0) AS bur_debt_to_credit,
       sum(amt_credit_sum_overdue)                           AS bur_sum_overdue,
       max(amt_credit_max_overdue)                           AS bur_max_overdue,
       max(credit_day_overdue)                               AS bur_max_days_overdue,
       sum(cnt_credit_prolong)                               AS bur_n_prolong,
       avg(days_credit)                                      AS bur_avg_days_credit,
       min(days_credit)                                      AS bur_oldest_credit_days,
       max(days_credit)                                      AS bur_newest_credit_days,
       avg(bb.bb_late_share)                                 AS bur_avg_late_share,
       max(bb.bb_worst_status)                               AS bur_worst_status
FROM raw.bureau b
LEFT JOIN feat.bb_per_credit bb USING (sk_id_bureau)
WHERE b.days_credit <= 0
GROUP BY b.sk_id_curr;

-- 3. Previous Home Credit applications -> per applicant
DROP TABLE IF EXISTS feat.prev_agg;
CREATE TABLE feat.prev_agg AS
SELECT sk_id_curr,
       count(*)                                                    AS prev_n_apps,
       count(*) FILTER (WHERE name_contract_status = 'Approved')   AS prev_n_approved,
       count(*) FILTER (WHERE name_contract_status = 'Refused')    AS prev_n_refused,
       count(*) FILTER (WHERE name_contract_status = 'Canceled')   AS prev_n_canceled,
       avg((name_contract_status = 'Refused')::int)                AS prev_refusal_rate,
       count(*) FILTER (WHERE days_decision > -365)                AS prev_n_last_12m,
       avg(amt_credit)                                             AS prev_avg_credit,
       avg(amt_credit / NULLIF(amt_application, 0))                AS prev_avg_credit_to_applied,
       avg(amt_annuity)                                            AS prev_avg_annuity,
       avg(cnt_payment)                                            AS prev_avg_term,
       avg(rate_down_payment)                                      AS prev_avg_down_rate,
       max(days_decision)                                          AS prev_last_decision_days,
       max(days_decision) FILTER (WHERE name_contract_status = 'Approved') AS prev_last_approved_days
FROM raw.previous_application
WHERE days_decision <= 0
GROUP BY sk_id_curr;

-- 4. Instalment payment behaviour (strongest behavioural signal) -> per applicant
DROP TABLE IF EXISTS feat.inst_agg;
CREATE TABLE feat.inst_agg AS
SELECT sk_id_curr,
       count(*)                                                       AS inst_n,
       avg((days_entry_payment > days_instalment)::int)               AS inst_late_rate,
       avg(GREATEST(days_entry_payment - days_instalment, 0))         AS inst_avg_days_late,
       max(GREATEST(days_entry_payment - days_instalment, 0))         AS inst_max_days_late,
       avg(amt_payment / NULLIF(amt_instalment, 0))                   AS inst_pay_ratio,
       avg((amt_payment < amt_instalment - 0.01)::int)                AS inst_underpay_rate,
       avg((days_entry_payment > days_instalment)::int)
           FILTER (WHERE days_instalment > -365)                      AS inst_late_rate_12m,
       sum(amt_instalment - amt_payment) FILTER (WHERE amt_payment < amt_instalment) AS inst_total_shortfall
FROM raw.installments_payments
WHERE days_entry_payment IS NOT NULL AND days_entry_payment <= 0
GROUP BY sk_id_curr;

-- 5. Credit card balances -> per applicant
DROP TABLE IF EXISTS feat.cc_agg;
CREATE TABLE feat.cc_agg AS
SELECT sk_id_curr,
       count(*)                                                            AS cc_n_months,
       avg(amt_balance / NULLIF(amt_credit_limit_actual, 0))               AS cc_avg_utilization,
       max(amt_balance / NULLIF(amt_credit_limit_actual, 0))               AS cc_max_utilization,
       max(sk_dpd)                                                         AS cc_max_dpd,
       avg((sk_dpd > 0)::int)                                              AS cc_dpd_share,
       avg(amt_payment_current / NULLIF(amt_inst_min_regularity, 0))       AS cc_pay_to_min_ratio,
       avg(amt_drawings_atm_current)                                       AS cc_avg_atm_drawings
FROM raw.credit_card_balance
WHERE months_balance <= 0
GROUP BY sk_id_curr;

-- 6. POS / cash loan monthly snapshots -> per applicant
DROP TABLE IF EXISTS feat.pos_agg;
CREATE TABLE feat.pos_agg AS
SELECT sk_id_curr,
       count(*)                                          AS pos_n_months,
       max(sk_dpd)                                       AS pos_max_dpd,
       avg((sk_dpd > 0)::int)                            AS pos_dpd_share,
       avg((name_contract_status = 'Completed')::int)    AS pos_completed_share
FROM raw.pos_cash_balance
WHERE months_balance <= 0
GROUP BY sk_id_curr;

-- 7. Final model table: application + derived ratios + all aggregates
DROP TABLE IF EXISTS feat.model_table;
CREATE TABLE feat.model_table AS
SELECT *
FROM (
SELECT a.sk_id_curr,
       a.target,
       a.code_gender,                                       -- kept for fairness audit only, NOT a model feature
       a.name_contract_type, a.flag_own_car, a.flag_own_realty, a.cnt_children,
       a.name_income_type, a.name_education_type, a.name_family_status,
       a.name_housing_type, a.occupation_type, a.organization_type,
       a.region_rating_client_w_city, a.region_population_relative,
       a.amt_income_total, a.amt_credit, a.amt_annuity, a.amt_goods_price,
       a.ext_source_1, a.ext_source_2, a.ext_source_3,
       a.days_birth / -365.0                                 AS age_years,
       CASE WHEN a.days_employed = 365243 THEN NULL ELSE a.days_employed / -365.0 END AS employed_years,
       a.days_registration, a.days_id_publish, a.days_last_phone_change,
       a.amt_credit / NULLIF(a.amt_income_total, 0)          AS credit_to_income,
       a.amt_annuity / NULLIF(a.amt_income_total, 0)         AS annuity_to_income,
       a.amt_credit / NULLIF(a.amt_goods_price, 0)           AS credit_to_goods,
       a.amt_credit / NULLIF(a.amt_annuity, 0)               AS implied_term,
       a.amt_req_credit_bureau_year, a.amt_req_credit_bureau_qrt
FROM raw.application_train a
) app
LEFT JOIN feat.bureau_agg b USING (sk_id_curr)
LEFT JOIN feat.prev_agg   p USING (sk_id_curr)
LEFT JOIN feat.inst_agg   i USING (sk_id_curr)
LEFT JOIN feat.cc_agg     c USING (sk_id_curr)
LEFT JOIN feat.pos_agg    s USING (sk_id_curr);
