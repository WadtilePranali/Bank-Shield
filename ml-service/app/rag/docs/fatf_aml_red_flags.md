# FATF Red Flag Indicators for Structuring and Money Mules

## Structuring (Smurfing) Below Reporting Thresholds
FATF red-flag typologies identify structuring when multiple deposits or outbound transfers are split into amounts just below statutory currency or AML reporting thresholds within a short window (e.g., 24 hours). High transaction velocity (`transactions_24h`) combined with consistent sub-threshold amounts indicates automated evasion.

## Money Mule Pass-Through Accounts
Money mule accounts act as intermediaries that receive stolen funds or authorized push payment scam proceeds and rapidly transfer or cash out nearly 100% of the incoming credit (`amount ≈ oldbalanceOrg`) across unrelated destinations, leaving near-zero balance within minutes. Newly opened accounts receiving large inbound transfers followed immediately by crypto or cross-border cash-out are prime mule indicators.

## Country Mismatch and High-Risk Corridors
Unexplained mismatches between a customer's registered residential country and transaction origin/merchant jurisdiction (`country_mismatch = 1`), especially involving unverified shell merchants or jurisdictions with strategic AML deficiencies, justify escalation to Enhanced Due Diligence (EDD) and temporary block-and-review holds.
