#!/usr/bin/env python3
"""Text classifier (bag of words + Naive Bayes) — zero-dep."""
import math, re
from collections import defaultdict, Counter

class TextClassifier:
    def __init__(self, smoothing=1.0):
        self.smoothing=smoothing; self.vocab=set()
        self.class_word_counts=defaultdict(Counter)
        self.class_counts=Counter(); self.total=0

    def tokenize(self, text): return re.findall(r"\w+", text.lower())

    def fit(self, texts, labels):
        for text,label in zip(texts,labels):
            words=self.tokenize(text); self.vocab.update(words)
            self.class_word_counts[label].update(words)
            self.class_counts[label]+=1; self.total+=1

    def predict(self, text):
        words=self.tokenize(text); best_c=None; best_p=float("-inf")
        for c in self.class_counts:
            lp=math.log(self.class_counts[c]/self.total)
            total_words=sum(self.class_word_counts[c].values())
            for w in words:
                lp+=math.log((self.class_word_counts[c][w]+self.smoothing)/(total_words+self.smoothing*len(self.vocab)))
            if lp>best_p: best_p=lp; best_c=c
        return best_c

if __name__=="__main__":
    texts=["great movie loved it","terrible waste of time","amazing performance","boring and dull",
           "fantastic story","worst film ever","brilliant acting","awful plot","wonderful experience","horrible ending"]
    labels=["pos","neg","pos","neg","pos","neg","pos","neg","pos","neg"]
    tc=TextClassifier(); tc.fit(texts,labels)
    tests=["great performance amazing","terrible boring waste","loved the brilliant story"]
    for t in tests: print(f"  '{t}' -> {tc.predict(t)}")
