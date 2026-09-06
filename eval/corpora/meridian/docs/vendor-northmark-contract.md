# Hosting Services Agreement — Northmark Hosting AS

Contract reference: MER-NMK-2025-003
Counterparty: Northmark Hosting AS, Trondheim, Norway
Meridian entity: Meridian Logistics GmbH
Commencement: 1 April 2025
Initial term: 36 months
Contract manager: Nadia Berensen, Head of Platform

## 1. Subject matter

Northmark provides managed compute, managed PostgreSQL, and object storage from
its Trondheim (NMK-TRD-1) and Stavanger (NMK-STV-2) facilities. All Meridian
production workloads other than the Kestrel on-device firmware build farm run on
Northmark infrastructure.

## 2. Commercial terms

Monthly fee: **€19,400**, comprising committed compute (€11,200), managed
PostgreSQL including the read replica (€5,700), and object storage with egress
allowance (€2,500).

Egress above the 40 TB monthly allowance is charged at €0.011 per GB.

Invoiced monthly in arrears, net 30 days.

## 3. Service level commitment

### 3.1 Availability target

Northmark commits to 99.95% monthly availability for managed compute and 99.9%
for managed PostgreSQL, measured per calendar month at the facility ingress.

### 3.2 Service credits

This clause is the operative one for incident cost recovery and is set out in
full.

Where a single continuous unavailability event exceeds **30 minutes**, Meridian
is entitled to a service credit of **4% of the monthly fee for each full hour of
unavailability beyond the first 30 minutes**, calculated on the fee for the
affected service component only, not on the total monthly fee.

Partial hours beyond the first 30 minutes are rounded down. Credits for any
single calendar month are capped at 40% of that month's fee for the affected
component.

Service credits are Meridian's sole financial remedy for availability failures
and must be claimed within 45 days of the end of the affected month. Claims made
after 45 days are not payable, irrespective of merit.

### 3.3 Exclusions

No credit is payable where unavailability arises from: Meridian's own
configuration or code; a Meridian-initiated change during a scheduled window;
scheduled maintenance notified at least 7 days in advance; or force majeure.

**A rate-limit or resource-exhaustion condition originating in Meridian
application code is a Meridian configuration matter and is expressly excluded
from the credit regime**, even where the resulting unavailability is observed at
the Northmark ingress.

## 4. Data location

All Meridian data at rest remains within Norway. Northmark shall not replicate,
back up, or fail over Meridian data outside Norwegian territory without
Meridian's prior written consent. Backups are held at NMK-STV-2.

## 5. Change control

Northmark shall give 7 days' notice of scheduled maintenance affecting Meridian
workloads, and 30 days' notice of any change to the underlying hypervisor or
managed-database major version.

## 6. Exit

On termination, Northmark shall provide a full data export in an open format
within 30 days and shall retain nothing beyond 60 days. Exit assistance is
charged at €1,450 per person-day, capped at 20 person-days.

## 7. Governing law

Norwegian law. Arbitration in Oslo under the rules of the Oslo Chamber of
Commerce.
