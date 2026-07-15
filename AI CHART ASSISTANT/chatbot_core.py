"""
chatbot_core.py
================
Core NLP engine for the AI Chat Assistant.

Objective
---------
Understand a user's typed message and respond with an appropriate,
relevant reply using intent classification.

Approach: Retrieval-based intent matching
------------------------------------------
1. All example phrases ("patterns") from intents.json are converted
   into TF-IDF vectors (numerical representations of text based on
   word importance).
2. When the user types a message, it is preprocessed and converted
   into the same TF-IDF vector space.
3. Cosine similarity is computed between the user's message and every
   known pattern. The intent whose pattern is most similar wins.
4. If the best similarity score is below a confidence threshold, the
   bot falls back to a generic "I didn't understand" response instead
   of guessing incorrectly.
5. A random response is picked from that intent's response list, so
   replies don't feel robotic/repetitive.

Why TF-IDF + cosine similarity instead of NLTK?
-------------------------------------------------
- scikit-learn's TfidfVectorizer works out-of-the-box with no extra
  data downloads (NLTK requires downloading 'punkt', 'stopwords', etc.
  which need an internet connection the first time).
- It's fast, lightweight, and easy to explain: words that are
  distinctive to a sentence get more weight than common words.
"""

import json
import random
import re
import string
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CONFIDENCE_THRESHOLD = 0.25  # below this similarity score -> fallback response


class ChatbotEngine:
    def __init__(self, intents_path="intents.json"):
        with open(intents_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.tags = []          # tag for each pattern (parallel list)
        self.raw_patterns = []  # original pattern text (parallel list)
        self._build_pattern_index()

        # Fit TF-IDF vectorizer on all known patterns
        self.vectorizer = TfidfVectorizer(preprocessor=self._preprocess)
        self.pattern_vectors = self.vectorizer.fit_transform(self.raw_patterns)

        # Simple conversation memory (used for basic context/history)
        self.history = []  # list of (user_message, bot_response, tag)

    # ---- setup -------------------------------------------------------
    def _build_pattern_index(self):
        for intent in self.data["intents"]:
            for pattern in intent["patterns"]:
                self.tags.append(intent["tag"])
                self.raw_patterns.append(pattern)

    # ---- preprocessing -------------------------------------------------
    def _preprocess(self, text):
        """
        Basic NLP preprocessing:
        - lowercase
        - remove punctuation
        - collapse extra whitespace
        (Lemmatization/stemming is skipped to avoid extra data downloads;
        TF-IDF handles minor word-form variation reasonably well for a
        small intent set like this.)
        """
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # ---- intent lookup helpers ---------------------------------------
    def _get_intent_by_tag(self, tag):
        for intent in self.data["intents"]:
            if intent["tag"] == tag:
                return intent
        return None

    def _dynamic_response(self, tag):
        """Handle intents whose response depends on runtime data."""
        if tag == "time":
            return f"The current time is {datetime.now().strftime('%I:%M %p')}."
        if tag == "date":
            return f"Today's date is {datetime.now().strftime('%A, %B %d, %Y')}."
        return None

    # ---- main API -------------------------------------------------------
    def get_response(self, user_message):
        """
        Takes a raw user message, returns (response_text, matched_tag, confidence).
        """
        if not user_message or not user_message.strip():
            return "Please type something so I can respond!", "empty", 0.0

        user_vector = self.vectorizer.transform([user_message])
        similarities = cosine_similarity(user_vector, self.pattern_vectors)[0]

        best_idx = similarities.argmax()
        best_score = similarities[best_idx]
        best_tag = self.tags[best_idx]

        if best_score < CONFIDENCE_THRESHOLD:
            intent = self._get_intent_by_tag("fallback")
            response = random.choice(intent["responses"])
            self.history.append((user_message, response, "fallback"))
            return response, "fallback", float(best_score)

        # Dynamic responses (time/date) override static ones
        dynamic = self._dynamic_response(best_tag)
        if dynamic:
            response = dynamic
        else:
            intent = self._get_intent_by_tag(best_tag)
            response = random.choice(intent["responses"])

        self.history.append((user_message, response, best_tag))
        return response, best_tag, float(best_score)

    def get_history(self):
        return self.history
