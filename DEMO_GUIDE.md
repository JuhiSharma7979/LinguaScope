# Presentation demo guide (about 6 minutes)

Start the app with `streamlit run app.py`. Keep the Home page open first.

## 1. Home page (30 sec)
Say: "LinguaScope Pro is an offline multilingual assistant for daily life."
Point out the hero, the four metrics and the Phrase of the day.

## 2. Language detection (1 min)
Sidebar: Language Detection. Use the default sentence
`Let's go to the supermercado to buy some frutas for the party.`
Show that it detects a mix of English and Spanish.

## 3. Message Intelligence (2 min)  <-- the main attraction
Open Message Intelligence. Click Analyze on the "College notice" example.
Show: urgency pill, deadline and fee extracted, action items, reply suggestions.
Then choose "Hinglish chat" and "Hindi message" to show it handles Indian languages.

## 4. Scam Shield (1.5 min)  <-- the wow moment
Open Scam Shield. Analyze "Fake bank KYC" (score 100, Likely scam), then
"Genuine message" (score 0). Explain that every point has a reason, so it teaches users.

## 5. Everyday tools (30 sec)
Quickly open LifeLens and the Expense Tracker.

## 6. Engineering (30 sec)
Run `python -m pytest tests -q` and show the tests passing. Mention the model
metrics on the Analysis page and the honest limitations.

## Likely questions
- Why rules and not deep learning? Transparent and explainable, works offline, no API cost.
- How accurate is the language model? About 85% hold-out and 97% cross-validation on a small dataset.
- What would you improve? A larger dataset, more languages, and a transformer for tone.
