# Kestrel Platform — Preventive Maintenance Standard

Document owner: Field Service Engineering
Revision: 11.3
Effective: 1 April 2026
Applies to: All Meridian facilities operating Kestrel (Hamburg, Poznań, Málaga)

## 1. Scope

This standard covers preventive maintenance of the Kestrel warehouse automation
platform: conveyor segments, transfer decks, Vantara VX-4 and VX-6 picking arms,
and the aisle-level sensor bars. It does not cover the Control Plane software or
the warehouse management integration.

## 2. Maintenance intervals

| Component | Interval | Performed by |
|---|---|---|
| Conveyor belt tension and tracking | 250 operating hours | Meridian technician |
| Conveyor roller bearings | 2,000 operating hours | Meridian technician |
| Transfer deck alignment | 500 operating hours | Meridian technician |
| VX-4 gripper assembly | 1,500 cycles or 6 months | Meridian technician |
| VX-6 servo module | Annually | Vantara engineer |
| Aisle sensor bar calibration | Quarterly | Meridian technician |
| Full platform audit | Annually | Vantara engineer (scheduled visit) |

Vantara performs two scheduled preventive-maintenance visits per contract year
under section 2.1 of the Vantara Master Services Agreement. Additional visits
are chargeable under the Schedule 2 rate card.

## 3. Conveyor calibration tolerance

Conveyor segment alignment is the most frequently mis-set parameter on the
platform, and the tolerance is stated here explicitly.

**The lateral alignment tolerance for a Kestrel conveyor segment is ±0.4 mm,
measured at the segment join under load.**

This is tighter than the ±1.5 mm the underlying conveyor hardware is rated for.
Meridian applies the tighter figure because the VX-6 arm's vision system loses
pick confidence above 0.5 mm of lateral drift, and the 0.4 mm figure leaves a
0.1 mm margin against measurement error.

A segment measuring outside ±0.4 mm must be corrected before the aisle returns
to service. A segment measuring between ±0.4 mm and ±0.8 mm may run for up to
one shift under a written concession from the Shift Lead, with the aisle
throughput capped at 60%. Beyond ±0.8 mm the aisle is stopped immediately.

Do not use the hardware vendor's ±1.5 mm figure. It appears in the Vantara
installation manual and is correct for the hardware in isolation, but it is not
the Meridian operating tolerance.

## 4. Measurement method

Alignment is measured with a calibrated dial gauge at the segment join, under a
loaded test pallet of 340 kg, at three points across the belt width. The
reported figure is the largest absolute deviation of the three, not the mean.

Dial gauges are themselves calibrated annually against the reference block held
at Hamburg. A gauge out of calibration invalidates every measurement taken with
it since its last verification.

## 5. Records

Every maintenance action is recorded in the Kestrel maintenance log with:
technician identifier, component, measured values before and after, parts
consumed, and time to complete. Records are retained per the Data Retention and
Deletion Policy — note that maintenance records are operational logs, not
financial records, and expire at 18 months.

## 6. Spare parts

Consignment stock held at Poznań under section 5 of the Vantara agreement
comprises a minimum of four VX-4 gripper assemblies and two VX-6 servo modules.
Consuming consignment stock triggers an automatic replenishment order to
Vantara; stock levels are Vantara's responsibility to maintain but Meridian's
responsibility to report weekly.

## 7. Firmware

Firmware updates are applied only through the Vantara remote diagnostics portal,
per ADR-015. Direct socket access to arms is disabled at the network layer.
Firmware is supported for seven years from each model's general-availability
date: March 2021 for the VX-4, November 2023 for the VX-6. The VX-4 therefore
leaves firmware support in March 2028.

## 8. Safety

No maintenance is performed on a powered aisle. Lock-out/tag-out is mandatory
and is audited monthly. Because Kestrel maintenance requires physical presence
at the equipment, Kestrel Maintenance Technician is one of the warehouse-floor
roles for which remote work is not permitted under section 3.5 of the employee
handbook.
