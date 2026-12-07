"""Word tokenizer for the TF-IDF model. Lives in its own module so the saved joblib pipeline can find it."""

import re

# Keeps symbols that are part of technology names: c#, c++, .net, asp.net, objective-c, node.js.
# The scikit-learn default (r"(?u)\b\w\w+\b") turns "c#" and "c++" into "c", and drops one-letter words.
TECH_TOKEN_PATTERN = r"(?u)\.?\w[\w.+#-]*[\w+#]|\.?\w[+#]*"


def tokenize(text):
    return re.findall(TECH_TOKEN_PATTERN, text.lower())
