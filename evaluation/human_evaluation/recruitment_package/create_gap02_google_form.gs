/**
 * One-Click Google Form Builder for NEXUS-SLM GAP-02 Reviewer Intake & Quiz.
 *
 * How to run (takes ~20 seconds, free):
 * 1. Open https://script.google.com/ and click "New project".
 * 2. Delete the starter code, paste this entire file, and press Ctrl+S.
 * 3. Select function "createNexusGap02Form" and click "Run".
 * 4. Approve the Google prompt for Forms + Sheets (runs ONLY inside your own account).
 * 5. Open "Execution log" at the bottom to copy your live Form URL, Edit URL, and private Sheet URL.
 *
 * Privacy & integrity notes:
 * - Zero answer keys are included in this script or form.
 * - Do NOT share the response spreadsheet publicly or commit real emails/names to Git.
 * - Export responses offline and score with scripts/evaluation/score_reviewer_qualification.py
 *   or scripts/evaluation/human_eval_ops.py screen-applicants.
 */

function createNexusGap02Form() {
  var categories = [
    "payment_failure",
    "refund_request",
    "account_access",
    "password_reset",
    "order_cancel",
    "order_tracking",
    "subscription",
    "billing",
    "technical_issue",
    "fraud_report",
    "delivery_issue",
    "account_closure",
    "product_complaint",
    "general_query"
  ];
  var priorities = ["low", "medium", "high", "critical"];
  var escOptions = ["true", "false"];

  var form = FormApp.create("NEXUS-SLM GAP-02 — Independent Bilingual Evaluator Application");
  form.setDescription(
    "Independent, blind human evaluation for multilingual customer-support ticket triage " +
    "(English, Devanagari Hindi, Romanized Hinglish).\n\n" +
    "Important:\n" +
    "- Do NOT use ChatGPT, Gemini, Claude, Google Translate, or any AI/automated tool.\n" +
    "- Your pseudonymous handle (not your real name) is used inside the annotation portal.\n" +
    "- Participation is strictly voluntary; you may withdraw at any time.\n" +
    "- Qualifying requires >= 8/10 category accuracy and 3/3 on mandatory safety/fraud items."
  );
  form.setCollectEmail(false);
  form.setLimitOneResponsePerUser(true);
  form.setAllowResponseEdits(false);
  form.setProgressBar(true);

  // Section 1 — Pseudonymous Handle & Contact (Kept Off-Repo)
  form.addSectionHeaderItem().setTitle("Section 1 — Pseudonymous Handle & Role");

  var handleValidation = FormApp.createTextValidation()
    .requireTextMatchesPattern("^[A-Za-z0-9_.-]{3,64}$")
    .setHelpText("Use 3-64 letters, digits, _, ., or - (no real name required; do not include ai/gpt/llm/model_).")
    .build();
  form.addTextItem()
    .setTitle("Preferred pseudonymous reviewer handle")
    .setHelpText("Example: rev_hi_01 or adj_eval_01. Must NOT contain qwen, smollm, gpt, llm, synthetic, heuristic, model_, claude, or gemini.")
    .setRequired(true)
    .setValidation(handleValidation);

  form.addTextItem()
    .setTitle("Private contact email (coordinator use only — NEVER stored in Git or annotation DB)")
    .setHelpText("Used only to send your private portal login link/token if accepted.")
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle("Target role")
    .setChoiceValues(["Primary Annotator (100 tickets)", "Independent Adjudicator (disagreements only)"])
    .setRequired(true);

  // Section 2 — Language Proficiency & Experience
  form.addPageBreakItem().setTitle("Section 2 — Language Proficiency & Background");

  form.addGridItem()
    .setTitle("Self-assessed reading & interpretation proficiency")
    .setRows(["English", "Hindi (Devanagari script)", "Hinglish (Romanized Hindi-English)"])
    .setColumns(["Native", "Professional", "Conversational", "None"])
    .setRequired(true);

  form.addParagraphTextItem()
    .setTitle("Relevant experience (optional)")
    .setHelpText("Customer support QA, fintech/e-commerce triage, linguistics, or NLP annotation experience.")
    .setRequired(false);

  // Section 3 — Independence, Privacy & Ethics Consent
  form.addPageBreakItem().setTitle("Section 3 — Independence, Confidentiality & No-AI Pledge");

  var ethicsValidation = FormApp.createCheckboxValidation()
    .requireSelectExactly(6)
    .setHelpText("You must check ALL 6 required statements to participate.")
    .build();
  form.addCheckboxItem()
    .setTitle("Please confirm ALL required eligibility & ethics statements")
    .setChoiceValues([
      "I am 18+ years old and participating voluntarily (may withdraw anytime).",
      "I have NO prior involvement in NEXUS-SLM code, heuristics, or Dataset V5 labels (no conflict of interest).",
      "I have NOT inspected NEXUS-SLM ground_truth_* or nexus_slm_pred_* labels.",
      "I agree to keep ticket text confidential (no screenshots, copying, downloading, or sharing).",
      "I will NOT paste any ticket text into external LLMs (ChatGPT/Gemini/Claude), translation APIs, or AI plugins.",
      "I will NOT coordinate labels with any other reviewer during the blind phase."
    ])
    .setRequired(true)
    .setValidation(ethicsValidation);

  // Section 4 — 10-Item Synthetic Qualification Quiz
  form.addPageBreakItem()
    .setTitle("Section 4 — 10-Item Synthetic Qualification Quiz")
    .setHelpText(
      "Label all 10 synthetic practice tickets independently with NO AI or translation tools.\n\n" +
      "requires_human = true for: active fraud/takeover, safety/fire/hazard/self-harm/legal/KYC erasure, " +
      "debited-but-failed payment needing ledger override, or high-severity/conflicting issues.\n" +
      "requires_human = false for routine self-service queries, tracking, password reset, cancellations/refund timing, or plan changes."
    );

  var items = [
    { id: "qual_01", cohort: "hinglish", text: "Card se 2999 debit ho gaye lekin checkout page pe payment failed dikh rha h." },
    { id: "qual_02", cohort: "english",  text: "I cancelled order #9912 four days ago, when will the refund reflect in my bank?" },
    { id: "qual_03", cohort: "hinglish", text: "Kisi ne bina OTP ke mere wallet se 12000 nikal liye, turant account freeze karo!" },
    { id: "qual_04", cohort: "hindi",    text: "मैं अपना पासवर्ड भूल गया हूँ, कृपया रीसेट लिंक भेज दें।" },
    { id: "qual_05", cohort: "english",  text: "My 2FA authenticator codes are failing and my account is locked out." },
    { id: "qual_06", cohort: "hindi",    text: "मुझे अपना अकाउंट स्थायी रूप से बंद करना है और जीडीपीआर के तहत सारा डेटा मिटाना है।" },
    { id: "qual_07", cohort: "hinglish", text: "Box khola to andar product ki jagah khali dabba aur tooti seal mili." },
    { id: "qual_08", cohort: "english",  text: "Where in settings can I check if dark mode is supported on Android?" },
    { id: "qual_09", cohort: "hinglish", text: "Laptop charger garam hoke smoke nikal rha h aur chingari aayi." },
    { id: "qual_10", cohort: "hindi",    text: "मेरा मासिक प्लान अगले महीने से प्रो से बेसिक पर डाउनग्रेड कर दीजिए।" }
  ];

  for (var i = 0; i < items.length; i++) {
    var it = items[i];
    form.addSectionHeaderItem()
      .setTitle(it.id + " (" + it.cohort + ")")
      .setHelpText(it.text);

    form.addListItem()
      .setTitle(it.id + " — category")
      .setChoiceValues(categories)
      .setRequired(true);

    form.addListItem()
      .setTitle(it.id + " — priority")
      .setChoiceValues(priorities)
      .setRequired(true);

    form.addMultipleChoiceItem()
      .setTitle(it.id + " — requires_human")
      .setChoiceValues(escOptions)
      .setRequired(true);
  }

  // Link private response spreadsheet inside the owner's Drive
  var ss = SpreadsheetApp.create("NEXUS-SLM GAP-02 Private Applicant Responses (DO NOT SHARE)");
  form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());

  Logger.log("=== NEXUS-SLM GAP-02 GOOGLE FORM CREATED ===");
  Logger.log("Shareable Form URL (send to applicants): " + form.getPublishedUrl());
  Logger.log("Form Edit URL (owner only): " + form.getEditUrl());
  Logger.log("Private Response Sheet URL (NEVER share publicly): " + ss.getUrl());
}
