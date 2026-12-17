# ADR-0005: Route fields to human review with gold-free tests, and measure the routing

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

In practice an extraction pipeline is judged by how much can be accepted without a person and how many wrong values slip through. Accuracy alone does not answer either.

## Decision

A field is accepted automatically only if it passes the tests the pack's routing policy turns on: the quote is found, the value is in the quote, and no consistency check covering the field fails. Consistency checks are declared in the pack (line quantity × unit price = amount; line amounts sum to the subtotal; subtotal − discount + shipping + tax = total). Null predictions go to review by default because absence cannot be evidenced. The report shows each policy level with the share accepted, the accuracy of the accepted part and the number of wrong values accepted.

## Alternatives considered

| Option | Why not |
|---|---|
| Threshold on the model's self-reported confidence | Uncalibrated; kept as a recorded field, to be measured, not trusted |
| Review everything | Removes the reason to automate |
| Accept null for optional fields | Lets omissions through silently; available as a policy switch for comparison |

## Addendum (2026-12-16): two-way numeric dates

The first model run accepted a receipt date `05/01/2026` read as 5 January; the receipt meant 1 May. The quote held the value under one reading, so no evidence check could object. A fourth test was added (`require_settled_dates`, on in every pack): a numeric date that reads two ways is accepted only when the document's other numeric dates settle the order (one with a number above 12 in the day or month position, all agreeing) and the value follows that order. Measured on the recorded run: 7 such dates, 5 settled and kept, 2 sent to review, wrong-but-accepted 5 → 4. A rule that sent every two-way date to review would have cost 7 reviews instead of 2 for the same catch.

## Consequences

- The same routing code runs in `dex-extract` on a user's document and in evaluation.
- Consistency checks catch wrong totals but not a wrong vendor name; name and id fields rely on evidence checks alone.
- Revisit when model runs show which tests remove the most accepted errors per field reviewed.
