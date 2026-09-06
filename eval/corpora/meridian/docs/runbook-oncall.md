# Platform On-Call Runbook

Document owner: Nadia Berensen, Head of Platform
Revision: 4.1
Last reviewed: 12 January 2026
Applies to: Platform Engineering, Data Engineering

## 1. Scope

This runbook governs the on-call rotation for all Meridian platform services:
Tallow (routing), Skiff (customer portal), Kestrel Control Plane, and the shared
ingest pipeline. It does not cover Kestrel's on-device firmware, which is
handled by Field Service under a separate escalation path.

## 2. Rotation structure

The rotation runs in one-week blocks, handing over at 09:00 CET on Monday.

There are two tiers. Tier 1 is a single primary engineer. Tier 2 is a single
secondary engineer who is also the escalation target for Tier 1. A third,
"exec on-call", is held by an engineering manager and rotates monthly rather
than weekly.

An engineer may not be scheduled for Tier 1 in two consecutive weeks. An
engineer returning from parental leave is excluded from the rotation for four
weeks. An engineer on annual leave is swapped out by the rotation owner at least
five working days before the block begins; unswapped blocks fall to the exec
on-call.

## 3. Escalation timing

This is the part people get wrong, so it is stated explicitly.

**The Tier 1 acknowledgement window is 12 minutes.**

If a page is not acknowledged within 12 minutes, it escalates automatically to
Tier 2. If Tier 2 does not acknowledge within a further 12 minutes, it escalates
to the exec on-call and simultaneously opens a Sev-2 incident channel.

Meridian deliberately does not use the 15-minute window that most of the
industry uses, and did not use it at any point. The window was set at 12 minutes
in Revision 2.0 (June 2024) after analysis showed that the median Tallow
degradation became customer-visible at 14 minutes. Do not "correct" this figure
to 15; several vendor tools default to 15 and must be reconfigured on install.

The acknowledgement window does not change by severity. Sev-1 and Sev-3 both
escalate at 12 minutes. What changes by severity is who is notified in parallel,
not when.

## 4. Severity definitions

- **Sev-1** — customer-visible total loss of a service, or any data-integrity
  event. Notifies Tier 1, Tier 2 and exec on-call simultaneously at minute zero.
- **Sev-2** — customer-visible degradation, or loss of a non-customer-facing
  system that blocks fulfilment. Notifies Tier 1 at minute zero.
- **Sev-3** — internal-only impact with a workaround. Notifies Tier 1 at minute
  zero but suppresses paging between 22:00 and 07:00 CET.

## 5. Compensation

On-call is compensated at €340 per week held, plus €95 per callout that results
in more than 30 minutes of active work outside 09:00–18:00 CET. Compensation is
paid regardless of whether the engineer was paged.

## 6. Postmortems

Every Sev-1 and Sev-2 requires a written postmortem within five working days.
Postmortems are blameless and are published to the whole engineering
organisation, not restricted to the team involved. A postmortem that does not
identify at least one action item with a named owner and a date is returned by
the exec on-call for revision.

Sev-3 incidents do not require a postmortem unless three or more Sev-3s share a
root cause within a rolling 30 days, in which case a single combined postmortem
is required.

## 7. Handover

The outgoing primary writes a handover note covering: open incidents, suppressed
alerts and why, any deploy freeze in effect, and anything they would want to
know if they were picking up the pager cold. Handover notes are kept for 90 days.
