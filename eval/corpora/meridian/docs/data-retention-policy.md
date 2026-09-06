# Data Retention and Deletion Policy

Document owner: Legal and Compliance
Revision: 3.1
Effective: 1 March 2026
Data Protection Officer: Henrik Vasa

## 1. Purpose

This policy states how long Meridian retains each category of data and what
happens at the end of the retention period. It exists to satisfy GDPR Article
5(1)(e) and the record-keeping requirements of German commercial and tax law.

Retention periods differ by category. Applying the wrong period to a category is
the most common compliance finding in our internal audits, so the categories are
defined narrowly and should not be generalised.

## 2. Retention schedule

| Category | Retention | Basis |
|---|---|---|
| Financial records and tax documentation | 10 years | §147 AO (German Fiscal Code) |
| Commercial correspondence and contracts | 6 years | §257 HGB |
| Operational logs (application, access, audit) | 18 months | Legitimate interest; security investigation |
| Route generation records | 24 months | Contractual; customer dispute resolution |
| Kestrel telemetry and sensor readings | 90 days | ADR-013; volume |
| Employee records (during employment) | Duration of employment | Contract |
| Employee records (after departure) | 3 years after final payment | Employment-law limitation |
| Recruitment records (unsuccessful candidates) | 6 months | GDPR minimisation |
| CCTV at warehouse facilities | 30 days | Works council agreement |
| On-call handover notes | 90 days | Operational |
| Incident postmortems | Indefinite | Institutional learning |

## 3. Categories that are frequently confused

### 3.1 Financial records versus commercial correspondence

**Financial records** means invoices, ledgers, tax filings, payroll records, and
anything a tax authority could demand under §147 AO. These are retained for
**10 years**.

**Commercial correspondence and contracts** means the agreements themselves,
negotiation correspondence, and amendment records. These are retained for
**6 years** under §257 HGB.

A signed vendor contract is commercial correspondence. An invoice issued under
that contract is a financial record. The same vendor relationship therefore
produces documents on two different clocks. Do not apply one period to both.

### 3.2 Operational logs versus route generation records

**Operational logs** are the application, access and audit logs produced by
Tallow, Skiff and the Control Plane — retained **18 months**.

**Route generation records** are the routes themselves and their inputs, which
customers may dispute — retained **24 months**.

A log line recording that a route was generated is an operational log. The route
is a route generation record. They expire six months apart.

## 4. Deletion

Deletion at the end of a retention period is automated where the system supports
it, and is scheduled quarterly where it is not. Deletion is logged, and the
deletion log is itself an operational log subject to the 18-month period.

Backups are excluded from immediate deletion. Northmark backup rotation is 35
days, so data deleted from production persists in backup for up to a further 35
days. This is documented to data subjects in the privacy notice.

## 5. Legal hold

Where litigation or a regulatory investigation is reasonably anticipated, Legal
issues a written legal hold that suspends deletion for the identified
categories. A legal hold overrides every period in section 2 without exception.
Holds are reviewed every 90 days and are lifted in writing.

## 6. Data subject requests

Erasure requests are honoured within 30 days except where a statutory retention
obligation applies, in which case the data is restricted rather than erased and
the requester is told which obligation applies and when it expires.

## 7. Cross-border

No Meridian personal data leaves Norway for storage purposes — see section 4 of
the Northmark Hosting Services Agreement. Meridian Automation Iberia S.L.
processes Spanish payroll locally; that processing is covered by a separate
intra-group agreement and is out of scope for this policy.
