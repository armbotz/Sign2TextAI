# Sign2TextAI Infrastructure Receipt

_Last updated: 2026-04-05_

---

## Setup Progress

| Step | Status | Notes |
|---|---|---|
| GCP project `sign2text-ai` | ✅ Exists | Already created |
| Enable Cloud TTS API | ❌ Blocked | Billing account required |
| Enable Cloud Translation API | ❌ Blocked | Billing account required |
| Create API Key (`Sign2TextAI-Main-Key`) | ❌ Pending | |
| Configure OAuth Consent Screen | ❌ Pending | App name: `Sign2TextAI` |
| Create OAuth 2.0 Client ID (`Sign2Text-OAuth`) | ❌ Pending | Web application type |
| Supabase: Enable Google Auth Provider | ❌ Pending | Requires OAuth Client ID + Secret |
| Supabase: Add Callback URL to GCP | ❌ Pending | |
| Supabase: Add Redirect URLs | ❌ Pending | localhost, vercel, github.io |
| Collect all keys | ❌ Pending | |

---

## Keys (Pending Retrieval)

| Key | Value |
|---|---|
| Google API Key | `[PENDING]` |
| Google OAuth Client ID | `[PENDING]` |
| Google OAuth Client Secret | `[PENDING]` |
| Supabase Project URL | `[PENDING]` |
| Supabase Anon Key | `[PENDING]` |
| Supabase Service Role Key | `[PENDING]` |

---

## Cost Analysis

### Service Pricing (2026 Estimates)

| Service | Rate | Monthly Free Tier |
|---|---|---|
| Google Cloud TTS | $16–$30 / 1M chars | 1M chars |
| Google Cloud Translation | $20 / 1M chars | 500K chars |
| Google Cloud STT | $0.024 / min | 60 min |
| Video Intelligence API | $0.10–$0.12 / min | 1,000 min |
| Supabase | $0 (Free) / $25 (Pro) | 50,000 MAUs |

### Cost Per Run
_A "run" = 30s video + 30s speech + 100 char translation + 100 char TTS_

| Component | Cost |
|---|---|
| Video Analysis (30s) | $0.0500 |
| Speech-to-Text (30s) | $0.0120 |
| Translation (100 chars) | $0.0020 |
| Text-to-Speech (100 chars) | $0.0016 |
| **Total per run** | **~$0.0656** |

### Weekly Expense Projections

| Usage Level | Runs/Day | Weekly Cost | Monthly Total |
|---|---|---|---|
| Dev / Individual | 10 | ~$4.59 | ~$20 |
| Small Team Testing | 100 | ~$45.92 | ~$200 |
| Production Scale | 1,000 | ~$459.20 | ~$2,000 |

> **Note:** Within free tier limits (~120 runs/month for audio, ~5,000 for translation), cost is $0.