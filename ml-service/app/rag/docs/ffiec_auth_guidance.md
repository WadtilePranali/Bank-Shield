# FFIEC Layered Security and Access Controls

## Layered Security Against Account Takeover (ATO)
FFIEC guidance states that single-factor or static knowledge-based questions are insufficient for high-risk banking transactions. Financial institutions should combine multi-factor authentication with layered behavioral and transactional controls: IP geolocation velocity checks (impossible travel), user-agent/device fingerprint recognition, and out-of-band confirmation before wire transfers.

## Anomaly Detection and High-Risk Indicators
Banks must monitor session transitions alongside dollar value. Typical Account Takeover sequences start with a login from an unrecognized IP/ASN, followed rapidly by an email/phone contact change, a password reset, and an immediate transfer attempting to empty the entire available balance. Combining pre-transaction history (`transactions_1h`, `transactions_24h`, `is_new_device`) with amount z-scores captures these multi-step attacks.

## Customer Awareness and Out-of-Band Callback Verification
For commercial or unusually large retail wire instructions, FFIEC recommends independent out-of-band callback verification using previously verified phone numbers on file rather than contact details supplied inside the suspect payment request, reducing Business Email Compromise (BEC) losses.
