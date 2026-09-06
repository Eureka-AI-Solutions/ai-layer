# Board Report — Q2 2026

Prepared for: Meridian Logistics GmbH Supervisory Board
Prepared by: Ingrid Solheim, Chief Executive Officer
Period: 1 April – 30 June 2026
Circulated: 14 July 2026
Classification: Board confidential

## 1. Headline financials

| Metric | Q2 2026 | Q1 2026 | Q2 2025 |
|---|---|---|---|
| Revenue | €14.2M | €12.6M | €11.9M |
| Gross margin | 41.3% | 39.8% | 37.1% |
| Operating expenses | €5.1M | €4.9M | €4.4M |
| EBITDA | €0.76M | €0.11M | €(0.29)M |
| Cash at period end | €8.4M | €7.9M | €6.2M |
| Headcount (FTE) | 214 | 207 | 188 |

Revenue of €14.2M is up 19.3% year on year from €11.9M, and up 12.7% on Q1.
This is the second consecutive quarter of positive EBITDA.

## 2. Revenue by line

| Line | Q2 2026 | Share |
|---|---|---|
| Kestrel platform licences | €6.1M | 43.0% |
| Kestrel hardware resale and installation | €4.4M | 31.0% |
| Tallow routing subscriptions | €2.3M | 16.2% |
| Field service and maintenance | €1.4M | 9.8% |

Kestrel licence revenue overtook hardware resale for the first time this
quarter, which is the mix shift the board asked for in 2024.

## 3. Customers

Meridian ended Q2 with 47 active customers across six countries: Germany,
Poland, Spain, Norway, Portugal and the Netherlands.

Two customers each represent more than 10% of revenue: Halden Freight (14.1%)
and Sagres Distribuição (11.6%). Concentration risk is unchanged from Q1 and
remains within the board's stated 30% combined tolerance.

Three new logos closed in the quarter: Bräuer Kühltransport (Germany),
Rinnehalt Oy (Finland — first Finnish customer, contract signed 26 June, revenue
begins Q3), and an unnamed Dutch grocery group under NDA until October.

No customers were lost in the quarter. One contract, with Nordvest Logistikk,
was renewed early at a 6% uplift.

## 4. Operations

Meridian operates warehouse facilities at three locations: **Hamburg, Poznań and
Málaga**. Hamburg also hosts the Kestrel firmware build farm and the calibration
reference block. There are no Meridian facilities in Portugal, Norway or the
Netherlands; customers in those countries are served from Poznań and Málaga.

The Poznań facility ran at 87% of rated throughput for the quarter, Málaga at
71%, and Hamburg at 64%. Málaga was commissioned in November 2025 and is still
ramping.

## 5. Incidents

One Sev-1 incident occurred in the period covered by the previous quarter and is
reported here for completeness because its remediation completed in Q2:
INC-2026-0087 on 14 March, a 169-minute Tallow outage caused by a Meridian
rate-limiter defect. All five action items closed by 20 April. No service credit
was recoverable from Northmark because the cause was our own code.

Four customers raised tickets during that outage. All four remain customers.

Q2 itself contained no Sev-1 incidents and three Sev-2 incidents, none exceeding
25 minutes of customer-visible impact.

## 6. People

Headcount rose from 207 to 214. Voluntary attrition for the trailing twelve
months is 8.7%, below the 12% target.

The engineering organisation now stands at 63, of whom eleven participate in the
platform on-call rotation. The board previously asked whether eleven is
sufficient for a two-tier weekly rotation; the CTO's view is that it is, and
that the constraint is the deliberately small on-call surface established by
ADR-013 rather than headcount.

## 7. Risks

1. **Single hosting provider.** All production runs on Northmark. The exit
   clause is exercisable but exit is estimated at four months. Unmitigated.
2. **Customer concentration.** Two customers at 25.7% combined. Within
   tolerance, monitored.
3. **VX-4 firmware end of support, March 2028.** 340 VX-4 arms are deployed
   across the customer base. A migration plan is due to the board in Q4 2026.
4. **Málaga ramp.** Below plan by seven percentage points. Recovery expected Q3.

## 8. Asks of the board

- Approval of the FY2027 capital plan at the September meeting.
- A decision on the second hosting region, deferred twice, is now on the
  critical path for the Rinnehalt implementation.
