# ASL Synthetic Sentence Generation Prompt

## Context
I am building a Sign Language Translation model (Sign-to-Text). I have a vocabulary of individual ASL glosses from the ASL Citizen dataset. I need to generate thousands of synthetic pairs consisting of:
1. **ASL Glosses**: A sequence of glosses in ASL grammar/order (e.g., "ME EAT APPLE").
2. **English Translation**: A natural English sentence (e.g., "I am eating an apple").

## Constraints
- **ONLY** use words provided in the attached ASL Citizen Vocabulary list.
- ASL grammar often uses Topic-Comment structure or Time-Topic-Action. 
- Avoid English-like signing (Signed Exact English) unless it's natural for that specific phrase.
- Provide many variations for the same concepts.

## Vocabulary Selection (Samples)
{vocab_samples}

## Output Format
Provide the data in a CSV-ready format:
ASL_Glosses|English_Translation
"ME WANT GO STORE"|"I want to go to the store"
"NAME YOU WHAT"|"What is your name?"
...

---
(Note: Replace '{vocab_samples}' with the actual list when sending to LLM)
