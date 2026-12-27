# EMV 3-D Secure and Card-Not-Present (CNP) Fraud Controls

## EMV 3-D Secure (3DS2) Frictionless vs Challenge Flow
EMV 3-D Secure (3DS2) allows merchants and payment gateways to transmit over 100 risk signals—including device fingerprint, billing/shipping address match, and customer account tenure—directly to the card issuer's Access Control Server (ACS). Low-risk transactions complete via frictionless authentication in milliseconds, while suspicious transactions trigger a Challenge Flow using app biometric approval or FIDO/OTP step-up.

## Defending Against Card Testing and BIN Attacks
Card testing occurs when fraudsters run automated bursts of small-amount Card-Not-Present authorizations (`transactions_1h` spikes with tiny `amount` values) across e-commerce checkouts to verify stolen PAN lists or enumerate expiry/CVV combinations. Rate-limiting failed CVV/AVS mismatches per IP/merchant session, enforcing CAPTCHA/device telemetry, and blocking sequential BIN bursts curb card-testing probes.

## AVS, CVV, and Merchant Category Code Risk
While Address Verification Service (AVS) and CVV2 mismatch checks reduce stolen-card replay in CNP commerce, fraudsters frequently exploit digital goods, gift-card merchants, and high-velocity gaming/crypto MCCs (`is_high_risk_merchant`) that fulfill instantly before chargebacks arrive. Combining 3DS2 liability shift with real-time velocity rules prevents instant digital cash-out.
