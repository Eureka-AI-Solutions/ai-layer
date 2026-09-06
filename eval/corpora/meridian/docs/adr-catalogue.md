# Architecture Decision Record Catalogue — Meridian Platform

Maintained by: Platform Engineering
Last updated: 2 June 2026

ADRs are immutable once accepted. A decision is changed by writing a new ADR
that supersedes the old one, never by editing the original.

---

## ADR-004 — Host production on Northmark rather than a hyperscaler

Status: Accepted
Date: 14 February 2025
Author: Nadia Berensen
Supersedes: ADR-001

### Context

Meridian's customer contracts with Nordvest Logistikk and Sagres Distribuição
both contain data-residency clauses requiring that operational data remain
within the EEA, and the Nordvest clause specifically requires Norway.

### Decision

All production workloads run on Northmark Hosting in Trondheim (NMK-TRD-1) with
backups at Stavanger (NMK-STV-2). This includes Tallow, Skiff, the Kestrel
Control Plane, and the shared ingest pipeline.

The Kestrel on-device firmware build farm is explicitly excluded and remains on
self-managed hardware at the Hamburg office, because the build farm requires
FPGA-attached hosts that Northmark does not offer.

### Consequences

We accept higher unit compute cost than a hyperscaler in exchange for a
contractual residency guarantee. We accept a smaller managed-service catalogue.
We are exposed to single-provider risk, mitigated only by the exit clause at
section 6 of the hosting agreement.

---

## ADR-007 — Tallow owns route generation; Skiff never computes routes

Status: Accepted
Date: 3 September 2025
Author: Tomas Weiss

### Context

Skiff had begun computing simplified routes client-side to reduce perceived
latency in the portal. This produced routes that disagreed with Tallow's,
because Skiff's simplification ignored vehicle capacity constraints.

### Decision

Route generation is Tallow's exclusive responsibility. Skiff must not compute,
approximate, or cache-and-recompute routes under any circumstance. Skiff may
display a stale route with a staleness indicator, but may not produce a new one.

### Consequences

Perceived latency in Skiff increases. Route correctness becomes single-sourced.
During a Tallow outage, Skiff shows stale data rather than wrong data — which is
what happened on 14 March 2026 and was the correct behaviour.

---

## ADR-011 — No squash merges on protected branches

Status: Accepted
Date: 20 October 2025
Author: Ana Ruiz

### Context

Meridian's incident investigations repeatedly required bisecting to a single
logical change. Squash merges had collapsed multi-commit changes into single
commits averaging 900 changed lines, making bisection useless.

### Decision

Squash merging is **disabled** on all protected branches across every Meridian
repository. Merges to protected branches use merge commits with the full commit
history preserved. Rebase-and-merge is permitted for single-commit branches
only.

This is a deliberate departure from the common default. Contributors arriving
from organisations that squash by policy should not attempt to re-enable it;
requests to do so have been declined three times and the decision stands until
superseded by a new ADR.

### Consequences

History is noisier. Bisection works. Contributors must keep individual commits
coherent, since they survive into the mainline.

---

## ADR-013 — PostgreSQL as the only primary datastore

Status: Accepted
Date: 8 January 2026
Author: Rafael Okonjo

### Context

Proposals had been made to introduce a document store for Kestrel telemetry and
a time-series database for warehouse sensor data.

### Decision

PostgreSQL remains the only primary datastore. Telemetry uses partitioned tables
with a 90-day retention window. No document store, no dedicated time-series
database, no message-queue-as-database.

Redis is permitted as a cache and as a coordination primitive but must never
hold the only copy of any data.

### Consequences

Some workloads are a poorer fit than they would be on a specialised store. In
exchange, the on-call surface stays small enough for a two-tier rotation of
eleven engineers, and backup and residency obligations apply to exactly one
system.

---

## ADR-015 — Kestrel Control Plane speaks only to Vantara arms via the diagnostics portal

Status: Accepted
Date: 12 May 2026
Author: Nadia Berensen

### Context

Direct socket access to VX-6 arms was being used for ad-hoc diagnostics,
bypassing Vantara's audit logging and potentially voiding the firmware support
obligation at section 6 of the Vantara agreement.

### Decision

All Control Plane interaction with Vantara hardware goes through the Vantara
remote diagnostics portal. Direct socket access is disabled at the network layer
on the warehouse VLANs.

### Consequences

Diagnostics are slower and depend on Vantara portal availability. Firmware
support obligations remain intact. Audit trail is complete.
