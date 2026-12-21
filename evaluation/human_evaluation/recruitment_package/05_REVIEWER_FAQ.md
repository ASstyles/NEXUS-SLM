# NEXUS-SLM Reviewer FAQ

**Q1. Can I see what the AI model or another reviewer predicted?**  
No. The portal strictly strips `ground_truth_*`, `nexus_slm_pred_*`, `nexus_slm_confidence`, and co-annotator labels. Do not inspect repository files while participating.

**Q2. Can I use Google Translate or ChatGPT to understand difficult Hinglish slang?**  
No. Using any external LLM, translation API, or automated tool violates study protocol and invalidates human independence. If a ticket is genuinely unintelligible or ambiguous, note it in `annotator_notes` or flag it if it contains corrupted/PII text.

**Q3. Can I pause halfway and finish later?**  
Yes. Use **Save Draft** (`POST /api/draft`). Once you click **Submit**, your annotation is immutable and cannot be edited.

**Q4. What is the difference between `payment_failure`, `refund_request`, and `billing`?**  
- `payment_failure`: Money deducted / card charged while checkout failed, UPI error, gateway timeout, or double debit.
- `refund_request`: User is explicitly asking for money back on a cancelled/returned/duplicate order or checking refund status.
- `billing`: Invoice/GST copy, plan pricing question, unexpected renewal charge inquiry, or ledger clarification without checkout failure.

**Q5. What is the difference between `account_access` and `password_reset`?**  
- `password_reset`: User forgot password/PIN or asks how to change/reset credentials.
- `account_access`: Account locked/suspended/blocked, 2FA/OTP not arriving, or login errors blocking access.

**Q6. What happens if I need to withdraw before finishing my queue?**  
Notify the Study Lead at any time. Your already-submitted annotations remain safely preserved under your pseudonymous ID, your token is deactivated, and your unsubmitted slots are reassigned cleanly.
