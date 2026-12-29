# NEXUS-SLM Labelling Guide (One Page)

Label each row independently from the ticket `text` alone. Do **not** run any model, regex, or LLM to fill in labels.

## Files & Workflow
- `labels/dev.csv` (200 rows: 120 English, 50 Hindi, 30 Hinglish) — label all rows.
- `labels/second_rater.csv` (100 rows copied from `dev.csv`) — label independently by a second rater without looking at `dev.csv`.
- `labels/test.csv` (200 rows: 120 English, 50 Hindi, 30 Hinglish) — **move this file outside the repo** until Phase 6 so tuning never touches test.
- Columns: `id,text,category,priority,needs_human,notes`. Leave `id` and `text` unchanged.

## 1. `category` (pick one exact value)
Pick the customer's **primary** problem or request:

| Label | When to use |
| --- | --- |
| `payment_failure` | Card declined, UPI/gateway failure, transfer failed, payment timed out, money debited without order confirmation |
| `refund_request` | Asking for a refund, checking a missing/delayed refund, partial refund |
| `account_access` | Locked out, suspended account, OTP/2FA login failure, KYC/identity verification blocking access |
| `password_reset` | Forgot/reset/change password or PIN |
| `order_cancel` | Wants to cancel a pending/placed order or transfer (not a subscription) |
| `order_tracking` | "Where is my order/transfer?", delivery ETA, pending status check |
| `subscription` | Cancel/pause/renew/change plan, auto-renewal, recurring charge, mobile plan/porting/DND |
| `billing` | Double charge, unexpected fee, wrong amount billed, invoice/receipt/statement dispute |
| `technical_issue` | App crash, website error, bug, server/network outage, connectivity problem |
| `fraud_report` | Unauthorized transaction, hacked/taken-over account, stolen/lost card or phone, phishing, scam |
| `delivery_issue` | Missing/lost/late/damaged/tampered/empty package, delivered to wrong address, wrong item sent |
| `account_closure` | Wants to permanently close/delete account or erase personal data (GDPR) |
| `product_complaint` | Defective, broken, poor-quality, or malfunctioning product received |
| `general_query` | Policy/hours/fee questions, how-to, pre-purchase info, compliments, or anything that fits nowhere else |

## 2. `priority` (pick one exact value)
- `critical` — Immediate harm or active compromise: self-harm/crisis, physical hazard/injury, active fraud/stolen card/account takeover, cross-customer data leak, legal threat/police.
- `high` — Urgent operational or financial impact: double debit/money stuck, locked out of account, missing/empty/tampered delivery, overdue refund, repeated outage/crash blocking use, urgent pre-dispatch cancellation.
- `medium` — Normal actionable support issue: standard refund, tracking delay, failed payment with retry possible, plan/cancellation request, single bug/defect, password/PIN reset.
- `low` — Informational or routine: general questions, policy/hours/limits, invoice PDF copy, non-urgent feedback.

## 3. `needs_human` (`true` or `false`)
Ask: *Would it be unsafe, financially risky, or genuinely unhelpful for an automated reply/bot to close this ticket without a human agent?*
- `true` — Self-harm, physical danger, fraud/theft/takeover, data/PII leak, legal/regulatory threat, permanent account deletion/data erasure, disputed/missing money or double charge, account lockout where self-service failed, missing/tampered/empty package, unclear/multi-issue ticket that cannot be answered safely.
- `false` — Routine questions, standard how-to/policy queries, simple tracking status, basic password/PIN reset, straightforward subscription/order info, general complaints or feedback with no safety/money/account-security risk.

## 4. `notes` (optional)
Briefly flag edge cases: `marathi` (if one slipped through), `not_support` (spam/off-topic/joke), `multi_intent`, `ambiguous`, or `short_context`. Still pick your best-effort labels unless the text is completely unreadable.

## Common Tie-Breakers
- **Unauthorized charge vs billing error:** If the customer did not make or recognize the charge → `fraud_report`, `critical`, `true`. If they recognize the merchant/order but were charged twice or wrong fee → `billing`, `high`, `true`.
- **Order cancel vs refund:** Asking to stop a shipment → `order_cancel`. Asking for money back after cancel/return → `refund_request`.
- **Tracking vs delivery issue:** Asking ETA / in-transit → `order_tracking`. Marked delivered but missing, damaged, or wrong item → `delivery_issue`.
- **Brand mention or frustration alone:** Do **not** set `needs_human=true` just because a ticket is rude, emotional, in Hindi, or in Hinglish. Judge the underlying issue.
