# NIST SP 800-63B Digital Identity Guidelines

## Authenticator Assurance Levels (AAL1, AAL2, AAL3)
NIST SP 800-63B defines three Authenticator Assurance Levels. AAL1 permits single-factor authentication for low-risk access. AAL2 requires proof of possession and control of two distinct authentication factors (for example, something the user knows such as a password plus something the user possesses such as a TOTP authenticator or cryptographic key). AAL3 requires hardware-based cryptographic authenticators with verifier-impersonation resistance such as FIDO2/WebAuthn hardware tokens.

## Restricted Use of PSTN / SMS Out-of-Band OTP
SP 800-63B classifies SMS and voice PSTN out-of-band verification as a restricted authenticator due to SIM swapping, SS7 interception, and call forwarding attacks. Financial institutions deploying AAL2 should avoid relying solely on SMS OTP for high-value wire or beneficiary changes and instead prefer phishing-resistant FIDO2/WebAuthn, push approvals with number matching, or app-based TOTP.

## Rate Limiting and Session Re-Authentication
To prevent brute-force guessing on 6-digit OTPs or memorized secrets, verifiers must enforce rate limiting of no more than 100 consecutive failed authentication attempts before throttling or temporary lockout. NIST SP 800-63B further specifies AAL2 session re-authentication at least every 12 hours or after 15 minutes of inactivity, and mandatory step-up re-authentication prior to sensitive actions such as changing credentials or adding external payees.
