# PCI DSS v4.0 Payment Card Security Controls

## Protecting Stored Primary Account Numbers (PAN)
Under PCI DSS v4.0 Requirement 3, Primary Account Numbers (PAN) must be rendered unreadable anywhere they are stored using strong cryptography, truncation, or one-way cryptographic hashing. CVV2/CVC2 card verification codes and magnetic-stripe track data must never be stored after transaction authorization, even in encrypted form or inside ML feature audit logs.

## PAN Masking and Tokenization in Analytics
PCI DSS Requirement 3.4 restricts displaying full PANs to personnel with a documented business need; fraud operations dashboards and customer portals must mask the middle digits, showing at most the first six (BIN) and last four digits. Tokenization replaces sensitive card numbers with non-reversible surrogate tokens in application databases and fraud-scoring pipelines so model training data cannot expose raw cardholder credentials.

## Centralized Audit Logging and Anomaly Monitoring
Requirement 10 mandates tamper-evident audit logs recording user ID, event type, timestamp (synchronized via NTP), origination source, and affected card token for all administrative actions and fraud rule changes. Logs should be reviewed daily by automated SIEM correlation or analyst workflows to detect unauthorized bulk PAN exports or privilege escalation.
