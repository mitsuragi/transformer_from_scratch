import nltk

# nltk.download('punkt')
# nltk.download('punkt_tab')
# nltk.download('wordnet')
# nltk.download('omw-1.4')
# nltk.download('averaged_perceptron_tagger')
# nltk.download('averaged_perceptron_tagger_eng')

import re
from nltk.tokenize import word_tokenize 
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

class WordTokenizer:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()

    def _clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def _get_wordnet_pos(self, tag: str):
        if tag.startswith('J'):
            return wordnet.ADJ
        elif tag.startswith('V'):
            return wordnet.VERB
        elif tag.startswith('N'):
            return wordnet.NOUN
        elif tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN

    def tokenize(self, text: str) -> list:
        text = self._clean_text(text)
        
        tokens = word_tokenize(text)

        pos_tags = nltk.pos_tag(tokens)

        lemmas = [
            self.lemmatizer.lemmatize(token, self._get_wordnet_pos(pos)) for token, pos in pos_tags
        ]

        return lemmas
