# Nacha ACH Fraud Monitoring and WEB Debit Validation

## WEB Debit Commercially Reasonable Fraud Detection
Under Nacha Operating Rules, originators of internet-initiated ACH debit entries (WEB debits) must employ a commercially reasonable fraudulent transaction detection system to screen payments before submission. Beginning with Nacha's updated fraud-monitoring phases, receiving depository financial institutions (RDFIs) and non-consumer originators must also monitor unusual credit push activity indicative of payroll impersonation or vendor BEC scams.

## Mandatory Account Validation for First-Use WEB Debits
For the first time an online consumer account number is used for a WEB debit—or when the account number changes—originators must validate that the target checking/savings account is open and able to accept ACH entries. Acceptable methods include instant bank-account verification APIs, zero-dollar prenote verification, or dual random micro-deposit challenges.

## Return Rate Thresholds (R01, R10, R29)
Nacha enforces strict monitoring caps on unauthorized ACH debit return rates (reason codes R05, R07, R10, R29, R51) at 0.5%, administrative return rates at 3.0%, and overall debit return rates at 15.0%. Crossing these ratios triggers compliance inquiries, fines, and mandatory remediation of onboarding KYC controls.
