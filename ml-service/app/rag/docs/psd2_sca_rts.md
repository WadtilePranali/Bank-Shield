# PSD2 Strong Customer Authentication and Dynamic Linking

## Two Independent Elements of SCA
Under the European Banking Authority Regulatory Technical Standards (RTS) on PSD2 Strong Customer Authentication (SCA), electronic payment initiation requires at least two independent elements categorized as Knowledge (something only the user knows), Possession (something only the user possesses), and Inherence (something the user is, such as biometrics). Compromising one element must not compromise the reliability of the remaining elements.

## Dynamic Linking for Electronic Payments
Article 5 of the PSD2 RTS mandates Dynamic Linking: the authentication code generated for a payment must be cryptographically tied to both the exact transaction amount and the specific payee identifier. If either the amount or recipient IBAN/merchant changes after authentication starts, the code becomes invalid, preventing man-in-the-browser tampering attacks.

## Transaction Risk Analysis (TRA) Exemptions
Payment service providers may apply real-time Transaction Risk Analysis (TRA) exemptions for remote payments up to 500 EUR only if the provider's overall fraud rate stays below statutory reference thresholds (for example, 0.13% for 100 EUR, 0.06% for 250 EUR, and 0.01% for 500 EUR) and real-time risk scoring evaluates device, behavioral history, and payee anomalies.
