
# FinVoice AI — Dataset Card

## 1. Dataset Information

| Parameter | Value |
|---|---|
| Dataset name | FinVoice Financial Intent Dataset |
| Final dataset version | V2.2 |
| Developer | Saikat Chakraborty |
| Data type | Synthetic multilingual text |
| Task | Financial intent classification |
| Supported languages | English, Hindi, Bengali |
| Intent classes | 15 |
| Final base samples | 900 |
| Development samples | 810 |
| Legacy held-out samples | 90 |
| Independent challenge samples | 90 |
| Intended use | Educational and prototype ML |

---

## 2. Dataset Purpose

The dataset was developed to train and evaluate
a multilingual financial customer-service intent
classification model.

It represents synthetic financial enquiries
covering general information, account services,
financial calculations, complaints and unsupported
requests.

The dataset does not originate from actual banking
customer conversations.

---

## 3. Dataset Sources

The financial text examples were constructed
for this project using synthetic customer queries
and semantic variations.

Supporting application data includes:

- A structured synthetic financial knowledge base.
- A synthetic SQLite customer database.
- Controlled evaluation examples.

Actual customer banking records are not required
for this project.

---

## 4. Dataset Development History

| Dataset version | Base samples | Augmented samples |
|---|---:|---:|
| V1.0 | 225 | — |
| V2.0 | 360 | 1,890 additional |
| V2.2 | 900 | Not part of the final base dataset |

The V2.0 experimental augmented dataset contains:

- 360 base examples.
- 1,890 augmented examples.
- 2,250 total examples.
- 360 unique augmentation groups.

The final V2.2 dataset contains:

- 360 examples from the expanded base dataset.
- 540 additional semantic examples.
- 900 total base examples.

---

## 5. Dataset Distribution

### Baseline V1.0

| Language | Samples |
|---|---:|
| English | 75 |
| Hindi | 75 |
| Bengali | 75 |
| Total | 225 |

- Intents: 15.
- Samples per intent: 15.

### Expanded V2.0 Base Dataset

| Language | Samples |
|---|---:|
| English | 120 |
| Hindi | 120 |
| Bengali | 120 |
| Total | 360 |

- Intents: 15.
- Samples per intent: 24.

### V2.0 Augmented Dataset

| Language | Samples |
|---|---:|
| English | 750 |
| Hindi | 750 |
| Bengali | 750 |
| Total | 2,250 |

- Intents: 15.
- Samples per intent: 150.
- Unique augmentation groups: 360.

### Final V2.2 Base Dataset

| Language | Samples |
|---|---:|
| English | 300 |
| Hindi | 300 |
| Bengali | 300 |
| Total | 900 |

- Intents: 15.
- Samples per intent: 60.
- Unique groups reported during preparation: 900.
- Missing values reported: 0.
- Duplicate examples reported: 0.

---

## 6. Dataset Schema

The dataset logically represents:

| Field | Description |
|---|---|
| Customer text | Multilingual financial query |
| Intent label | Expected financial intent |
| Language | English, Hindi or Bengali |
| Group identifier | Group information for validation |
| Split assignment | Development or held-out allocation |

The exact CSV column names and available metadata
are defined by the corresponding dataset preparation
scripts.

---

## 7. Representative Financial Intents

The supported intent vocabulary includes examples
such as:

- Personal loan.
- Gold loan.
- Loan eligibility.
- Interest rate.
- EMI calculation.
- EMI payment status.
- Payment due date.
- Loan status.
- Required documents.
- Loan foreclosure.
- Complaint registration.
- Human assistance.
- Out-of-scope requests.

The complete machine-readable class vocabulary
is defined by the actual prepared dataset and
trained classifier.

The intent dataset contains 15 classes, while
the financial knowledge base contains 13 documents.

These counts represent different application
components.

---

## 8. Representative Query Examples

| Language | Query | Expected intent |
|---|---|---|
| English | What is the interest rate? | interest_rate |
| English | When is my next EMI due? | payment_due |
| English | What is a personal loan? | personal_loan |
| Hindi | मेरी अगली किस्त कब है? | payment_due |
| Hindi | मुझे शिकायत दर्ज करनी है | complaint |
| Bengali | আমার ঋণের সুদের হার কত? | interest_rate |
| Bengali | আমার পরবর্তী কিস্তি কবে? | payment_due |
| Bengali | গোল্ড লোন কী? | gold_loan |
| English | I want to register a complaint | complaint |
| English | How do I bake a cake? | out_of_scope |

These are illustrative supported queries.

They should not be interpreted as an exact export
of individual training dataset records.

---

## 9. Data Augmentation

The V2.0 experimental dataset was expanded using
synthetic text variations.

Augmented records were associated with groups
to reduce the risk of closely related examples
being separated between training and validation.

The experimental results showed that increasing
the number of similar synthetic examples did not
necessarily improve independent generalization.

The later V2.2 development stage therefore focused
on semantic diversity rather than relying only
on augmentation volume.

---

## 10. Final Dataset Split

| Split | Samples | Percentage |
|---|---:|---:|
| Development | 810 | 90% |
| Legacy held-out | 90 | 10% |
| Total V2.2 dataset | 900 | 100% |

An additional 90-example independent synthetic
challenge dataset was used for evaluation.

The independent challenge dataset is not part
of the 900-example development and held-out total.

---

## 11. Data Quality Validation

Dataset preparation includes checks for:

- Missing values.
- Duplicate examples.
- Supported language coverage.
- Intent class coverage.
- Class distribution.
- Language distribution.
- Group structure.
- Development and evaluation split information.

The final V2.2 preparation reported zero missing
values and zero duplicate examples.

These checks improve dataset consistency but
do not establish complete semantic independence,
label accuracy or real-world representativeness.

---

## 12. Dataset Files

Important dataset files include:

- financial_intents.csv
- financial_intents_v2.csv
- financial_intents_augmented_v2.csv
- financial_intents_v22.csv

Supporting data preparation components include:

- src/prepare_dataset.py
- src/prepare_dataset_v2.py
- src/augment_dataset_v2.py
- src/prepare_dataset_v22.py
- src/validate_data.py

---

## 13. Supporting Financial Knowledge Base

The financial knowledge base is stored at:

knowledge_base/financial_kb.json

It contains:

- 13 financial information documents.
- 13 unique document identifiers.
- 13 covered financial knowledge intents.
- Zero duplicate document identifiers in the
  reported validation.

The knowledge base is separate from the
classification training dataset.

---

## 14. Supporting Synthetic Database

The application database is stored at:

data/finvoice.db

Its initial demonstration configuration includes:

- Five synthetic customers.
- Five synthetic loan records.
- Synthetic financial and account information.

The database supports controlled account enquiries
and complaint registration demonstrations.

It is not a source of real customer training data.

---

## 15. Privacy Considerations

The project uses synthetic demonstration records.

Training and evaluation datasets should not contain:

- Real banking credentials.
- Customer PINs or OTPs.
- Real account numbers.
- Personally identifiable customer records.
- Confidential financial documents.
- Private customer conversation recordings.

Any future real-world dataset collection would
require appropriate consent, anonymization,
security controls and legal review.

---

## 16. Dataset Limitations

The dataset has limited coverage of:

- Real-world multilingual customer conversations.
- Regional expressions and dialects.
- Unseen financial terminology.
- Informal spelling variations.
- Complex code-mixed queries.
- Multiple intents within one request.
- Ambiguous financial terminology.
- Real speech-recognition mistakes.
- Broad out-of-scope customer behaviour.

Balanced sample counts do not guarantee balanced
real-world performance.

---

## 17. Recommended Future Dataset Development

- Expand independently authored semantic examples.
- Add harder negative examples.
- Improve underperforming intent classes.
- Develop stronger out-of-scope examples.
- Add code-mixed Hindi-English and Bengali-English.
- Include representative transcribed speech.
- Introduce independent annotation review.
- Evaluate class-level and language-level metrics.
- Establish controlled dataset versioning.
- Record data provenance and collection permissions.

---

## 18. Dataset Usage

The dataset is intended for controlled educational
and prototype classification experiments.

It is not intended for:

- Real creditworthiness evaluation.
- Lending risk prediction.
- Production customer profiling.
- Automated financial authorization.
- Regulatory or demographic fairness conclusions.

---

## 19. Dataset Approval

| Validation | Status |
|---|---|
| Baseline dataset preparation | Completed |
| Dataset expansion | Completed |
| Augmentation experiments | Completed |
| Final semantic dataset preparation | Completed |
| Language and intent balancing | Completed |
| Missing-value checks | Passed |
| Duplicate checks | Passed |
| Independent challenge evaluation | Completed |
| Educational use | Supported |
| Production use | Not approved |

**End of Dataset Card**
