# Postmortem — INC-2026-0087, Tallow routing unavailability, 14 March 2026

Status: Closed
Severity: Sev-1
Author: Tomas Weiss, Platform Engineering
Reviewed by: Nadia Berensen (Head of Platform), Rafael Okonjo (CTO)
Published: 20 March 2026

## Summary

Between 06:52 and 09:41 CET on Saturday 14 March 2026, the Tallow routing
service returned HTTP 503 for between 60% and 100% of requests. Customers could
not generate delivery routes for 2 hours 49 minutes. The Skiff customer portal
remained available but displayed stale route data throughout.

Total customer-visible unavailability: **169 minutes**.

## Impact

- 1,204 route-generation requests failed.
- Four customers (Halden Freight, Bräuer Kühltransport, Sagres Distribuição,
  and Nordvest Logistikk) raised support tickets during the window.
- The Poznań facility ran its Saturday inbound shift on the previous day's
  routes, causing 31 mis-sequenced pallets that were corrected manually on
  Monday 16 March.
- No data was lost and no data was exposed.

## Root cause

The root cause was **Meridian application code**, specifically the token-bucket
rate limiter introduced to Tallow in release 2026.03.2 on 12 March.

The limiter was configured with a per-instance bucket rather than a shared
bucket. On 14 March a scheduled bulk re-route job issued 40,000 requests through
the internal service mesh. Each Tallow instance independently believed it was
under its own limit, so none shed load. The aggregate load exhausted the
PostgreSQL connection pool at 06:52. Connection acquisition then began timing
out at 30 seconds, and the health endpoint — which itself acquires a connection —
started failing, so the load balancer removed instances from rotation. Instances
that were removed stopped serving but did not release their pooled connections
for a further 90 seconds, which prolonged the exhaustion.

This was a resource-exhaustion condition originating entirely in Meridian code.
The Northmark platform did not fail; managed PostgreSQL was available and within
its own limits throughout the event, and Northmark's monitoring recorded no
availability failure at the facility ingress.

**Because the condition originated in Meridian application code, clause 3.3 of
the Northmark Hosting Services Agreement applies and no service credit is
payable.** Finance confirmed on 18 March that no claim would be submitted. Had
the same 169-minute outage been caused by Northmark, the credit would have been
calculated under clause 3.2 against the managed-compute and managed-PostgreSQL
components only.

## Timeline (CET)

| Time | Event |
|---|---|
| 06:41 | Scheduled bulk re-route job begins. |
| 06:52 | PostgreSQL connection pool exhausted. First 503s served. |
| 06:53 | Automated alert fires. Page sent to Tier 1 primary. |
| 07:05 | Page unacknowledged after 12 minutes. Auto-escalates to Tier 2. |
| 07:07 | Tier 2 (Tomas Weiss) acknowledges. Sev-2 declared. |
| 07:19 | Tallow instances confirmed healthy individually but failing in aggregate. Bulk job suspected. |
| 07:26 | Bulk re-route job killed. 503 rate falls to 60% but does not recover. |
| 07:44 | Severity raised to Sev-1 after customer tickets arrive. Exec on-call joined. |
| 08:02 | Connection-pool metrics reviewed; leaked connections from de-registered instances identified. |
| 08:30 | Decision taken to roll back release 2026.03.2 rather than reconfigure the limiter live. |
| 08:58 | Rollback begins. |
| 09:24 | Rollback complete across all instances. |
| 09:41 | Error rate returns to baseline. Incident declared resolved. |
| 10:15 | Bulk re-route job re-run successfully against the rolled-back build. |

Note on the 07:05 escalation: the primary on-call engineer for that week was
rostered correctly and was not at fault. The paging integration had been
reconfigured on 11 March and the primary's device was not receiving pages. This
is addressed by action item AI-3.

## Contributing factors

1. The per-instance limiter configuration was reviewed but the reviewer assumed
   a shared backing store, which the library does not provide by default.
2. Release 2026.03.2 shipped on a Thursday before a weekend with no on-call
   handover note flagging it, contrary to section 7 of the on-call runbook.
3. The health endpoint acquiring a database connection meant database pressure
   removed instances from rotation, amplifying the failure.
4. Connection release on instance de-registration took 90 seconds.

## What went well

- The rollback path worked and was rehearsed.
- No data integrity issue arose.
- The decision to roll back rather than to debug live was taken quickly.

## Action items

| ID | Action | Owner | Due |
|---|---|---|---|
| AI-1 | Move the rate limiter to a shared Redis-backed bucket | Tomas Weiss | 4 Apr 2026 |
| AI-2 | Health endpoint must not acquire a database connection | Ana Ruiz | 28 Mar 2026 |
| AI-3 | Paging integration change verification: mandatory test page after any routing change | Nadia Berensen | 21 Mar 2026 |
| AI-4 | Bulk jobs must run against a dedicated connection pool | Tomas Weiss | 18 Apr 2026 |
| AI-5 | Reduce connection release on de-registration from 90 s to 10 s | Ana Ruiz | 11 Apr 2026 |

All action items were closed by 20 April 2026.
