**MEMORANDUM**
**To:** Ritu Deshpande, Head of D2C Operations, Kestrel Home Appliances  
**From:** D2C Analytics & Fraud Prevention Engagement Team  
**Date:** July 2026  
**Subject:** Pre-Payout Warranty Fraud Triage — Decision, Rupee Impact & Next-Week Rollout  

---

### Executive Decision
1. **Deploy the Pre-Payout Fraud Risk Ranker within current Policy §5 authority** to prioritize the **40 monthly investigation desk slots** toward the highest-risk claims (`>= Rs 2,000` mandatory holds plus pre-payout desk audit queue).
2. **Request D2C Operations policy sign-off (Policy §5 amendment)** before placing automated pre-payout holds on claims **under Rs 2,000**, because Policy §5 currently mandates auto-approval without inspection for sub-Rs 2,000 claims.
3. **Do not penalize newly onboarded partners broadly**, and **do not optimize for the 97% overall accuracy target**.

---

### What the Data Actually Shows
1. **Why 97% Accuracy is the Wrong KPI:** Because 98.8% of claims are genuine, a broken model that approves *every* claim achieves **96.9%–98.8% accuracy** while stopping **Rs 0** of fraud. With a hard cap of **40 desk reviews per month**, success is measured in **net rupees saved per claim reviewed**.
2. **The May 1, 2026 Policy Shift Created a Rs 1,995 Loophole:** When claims under Rs 2,000 became auto-approved without inspection on May 1, sub-Rs 2,000 fraud jumped **5.7x** (from **0.54%** to **3.09%**). Claims priced between **Rs 1,800 and Rs 1,999** now carry a **7.59% fraud rate** (with 94 training claims and 129 recent claims priced at exactly **Rs 1,995**—Rs 5 below inspection).
3. **Most New Partners Are Clean:** Of 46 partners onboarded in the past year, **38 (82.6%) have zero confirmed fraud**. Post-May fraud is concentrated in **7 specific outlets** (`SP3160`, `SP3232`, `SP3318`, `SP3129`, `SP3319`, `SP3118`, `SP3286`) exploiting uninspected small claims.

---

### Financial Impact & Validation Evidence (All Policy §4 Costs Included)
Tested out-of-time on **June 2026 claims** (`713` claims, `22` confirmed frauds = `Rs 45,673` total fraud value). In the Top-40 risk-ranked queue, the model flagged **16 of 22 frauds (`72.7%` recall, `40.0%` precision)** and **24 genuine claims**:
* **Estimated Avoided Fraudulent Payout (16 caught frauds):** **`Rs 21,879`** (`47.9%` of total June fraud value; estimated gross payout avoided assuming desk review confirms fraud prior to settlement—not guaranteed without investigator sign-off).
* **Genuine Claim Goodwill Cost (`24` held genuine claims × `Rs 380`):** **`Rs 9,120`**.
* **Service Contact Overhead (`Rs 260` blended contact cost per Policy §4):**
  * *If contact cost applies to all 40 reviewed claims (`40 × Rs 260`):* **`Rs 10,400`** → **Conservative Net Savings = `+Rs 2,359/month` (`Rs 58.98` net saved per claim reviewed)**.
  * *If contact cost applies only to the 24 genuine customer holds (`24 × Rs 260`):* **`Rs 6,240`** → **Mid-Case Net Savings = `+Rs 6,519/month` (`Rs 162.98` net saved per claim reviewed)**.
  * *Direct goodwill-only basis (excluding internal contact overhead):* **`+Rs 12,759/month` (`Rs 318.98` net saved per claim reviewed)**.
* **Software / API Operating Cost:** **`Rs 0.00/month`** (100% local `scikit-learn` inference; zero external API fees).

---

### What the Model Does & Does Not Do
* **Does:** Scores every incoming claim before payout using partner 30/60-day velocity, sub-Rs 2,000 concentration, exact Rs 1,995 threshold gaming, photo omission, and repeat customer/serial signals, giving desk staff plain-English reasons.
* **Does Not:** Automatically reject customer claims or override Policy §5 auto-approval rules without Operations sign-off.

---

### Next-Week Action Plan
1. **Monday:** Run the FastAPI scoring endpoint in shadow/triage mode for desk prioritization (40/month cap) and audit the 7 high-velocity outlets (`SP3160`, `SP3232`, `SP3318`, `SP3129`, `SP3319`, `SP3118`, `SP3286`).
2. **Wednesday:** Obtain D2C Operations sign-off on a **Policy §5 exception** permitting pre-payout holds on top-40 risk-flagged sub-Rs 2,000 claims (otherwise, holding sub-Rs 2,000 claims conflicts with the current auto-approval rule).
3. **Friday:** Amend Policy §5 to lower the no-inspection auto-approval ceiling from **Rs 2,000 to Rs 1,500** and require fault photos on all auto-approved claims.