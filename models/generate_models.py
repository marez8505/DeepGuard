"""Generate pre-computed model data files for DeepGuard."""
import json
import math

# English word frequency data (top common words and their approximate log-probs)
# Based on typical English text distributions
COMMON_WORDS = [
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "it",
    "for", "not", "on", "with", "he", "as", "you", "do", "at", "this",
    "but", "his", "by", "from", "they", "we", "say", "her", "she", "or",
    "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "when", "make", "can", "like", "time", "no", "just", "him", "know",
    "take", "people", "into", "year", "your", "good", "some", "could",
    "them", "see", "other", "than", "then", "now", "look", "only", "come",
    "its", "over", "think", "also", "back", "after", "use", "two", "how",
    "our", "work", "first", "well", "way", "even", "new", "want", "because",
    "any", "these", "give", "day", "most", "us", "great", "between", "need",
    "large", "often", "hand", "high", "place", "hold", "turn", "help",
    "through", "much", "before", "line", "right", "too", "mean", "old",
    "any", "same", "tell", "boy", "follow", "came", "want", "show", "form",
    "three", "small", "set", "put", "end", "does", "another", "well", "large",
    "must", "big", "even", "such", "because", "turn", "here", "why", "ask",
    "went", "men", "read", "need", "land", "different", "home", "us", "move",
    "try", "kind", "hand", "picture", "again", "change", "off", "play",
    "spell", "air", "away", "animal", "house", "point", "page", "letter",
    "mother", "answer", "found", "study", "still", "learn", "plant", "cover",
    "food", "sun", "four", "between", "state", "keep", "eye", "never", "last",
    "let", "thought", "city", "tree", "cross", "farm", "hard", "start",
    "might", "story", "saw", "far", "sea", "draw", "left", "late", "run",
    "don't", "while", "press", "close", "night", "real", "life", "few",
    "north", "open", "seem", "together", "next", "white", "children", "begin",
    "got", "walk", "example", "ease", "paper", "group", "always", "music",
    "those", "both", "mark", "book", "carry", "took", "science", "eat",
    "room", "friend", "began", "idea", "fish", "mountain", "stop", "once",
    "base", "hear", "horse", "cut", "sure", "watch", "color", "face", "wood",
    "main", "enough", "plain", "girl", "usual", "young", "ready", "above",
    "ever", "red", "list", "though", "feel", "talk", "bird", "soon", "body",
    "dog", "family", "direct", "pose", "leave", "song", "measure", "door",
    "product", "black", "short", "numeral", "class", "wind", "question",
    "happen", "complete", "ship", "area", "half", "rock", "order", "fire",
    "south", "problem", "piece", "told", "knew", "pass", "since", "top",
    "whole", "king", "space", "heard", "best", "hour", "better", "true",
    "during", "hundred", "five", "remember", "step", "early", "hold",
    "west", "ground", "interest", "reach", "fast", "verb", "sing", "listen",
    "six", "table", "travel", "less", "morning", "ten", "simple", "several",
    "vowel", "toward", "war", "lay", "against", "pattern", "slow", "center",
    "love", "person", "money", "serve", "appear", "road", "map", "rain",
    "rule", "govern", "pull", "cold", "notice", "voice", "unit", "power",
    "town", "fine", "drive", "lead", "cry", "dark", "machine", "note",
    "wait", "plan", "figure", "star", "box", "noun", "field", "rest",
    "correct", "able", "pound", "done", "beauty", "drive", "stood",
    "contain", "front", "teach", "week", "final", "gave", "green", "oh",
    "quick", "develop", "ocean", "warm", "free", "minute", "strong",
    "special", "mind", "behind", "clear", "tail", "produce", "fact",
    "street", "inch", "multiply", "nothing", "course", "stay", "wheel",
    "full", "force", "blue", "object", "decide", "surface", "deep"
]

# Build n-gram frequency model
def build_ngram_model():
    # Character bigram frequencies (approximated from English text)
    char_bigrams = {}
    common_patterns = [
        ("th", 0.0356), ("he", 0.0307), ("in", 0.0243), ("er", 0.0205),
        ("an", 0.0199), ("re", 0.0185), ("on", 0.0176), ("en", 0.0175),
        ("at", 0.0149), ("es", 0.0145), ("or", 0.0143), ("nt", 0.0142),
        ("ti", 0.0134), ("ar", 0.0121), ("te", 0.0120), ("ng", 0.0118),
        ("al", 0.0117), ("it", 0.0100), ("as", 0.0099), ("is", 0.0098),
        ("ha", 0.0093), ("et", 0.0086), ("se", 0.0086), ("ou", 0.0087),
        ("to", 0.0086), ("st", 0.0078), ("io", 0.0083), ("le", 0.0083),
        ("ve", 0.0083), ("co", 0.0079), ("me", 0.0079), ("de", 0.0076),
        ("hi", 0.0076), ("ri", 0.0073), ("ro", 0.0073), ("ic", 0.0070),
        ("ne", 0.0069), ("ea", 0.0069), ("ra", 0.0069), ("ce", 0.0065),
        ("li", 0.0062), ("ch", 0.0060), ("ll", 0.0058), ("be", 0.0058),
        ("ma", 0.0057), ("si", 0.0055), ("om", 0.0055), ("ur", 0.0054),
        ("ca", 0.0053), ("el", 0.0050), ("ta", 0.0050), ("la", 0.0049),
        ("na", 0.0048), ("no", 0.0048), ("us", 0.0046), ("ss", 0.0046),
        ("pe", 0.0044), ("tr", 0.0044), ("ly", 0.0044), ("di", 0.0043),
        ("ed", 0.0043), ("fo", 0.0043), ("ho", 0.0043), ("pr", 0.0043),
        ("we", 0.0042), ("wi", 0.0042), ("ge", 0.0041), ("wa", 0.0040),
        ("ac", 0.0040), ("po", 0.0040), ("sp", 0.0040), ("wh", 0.0039),
        ("ot", 0.0038), ("pa", 0.0038), ("bu", 0.0037), ("so", 0.0037),
        ("ab", 0.0036), ("ad", 0.0036), ("ag", 0.0036), ("am", 0.0036)
    ]
    for bigram, freq in common_patterns:
        char_bigrams[bigram] = freq
    
    # Word bigram frequencies (common transitions)
    word_bigrams = {
        "the the": 0.001, "of the": 0.012, "in the": 0.010,
        "to the": 0.009, "and the": 0.006, "on the": 0.005,
        "for the": 0.005, "at the": 0.004, "to be": 0.004,
        "is a": 0.003, "with the": 0.003, "it is": 0.003,
        "from the": 0.003, "this is": 0.002, "by the": 0.002,
        "as a": 0.002, "that the": 0.002, "are the": 0.001,
        "we are": 0.001, "have been": 0.001, "has been": 0.001,
        "will be": 0.001, "can be": 0.001, "may be": 0.001,
        "there is": 0.001, "there are": 0.001, "one of": 0.002,
        "part of": 0.001, "out of": 0.001, "some of": 0.001,
        "all of": 0.001, "more than": 0.001, "more of": 0.001,
        "such as": 0.001, "as well": 0.001, "as well as": 0.001,
        "in order": 0.001, "in a": 0.002, "in an": 0.001,
        "do not": 0.001, "does not": 0.001, "did not": 0.001
    }
    
    # Build word unigram frequency model
    word_freq = {}
    total_words = len(COMMON_WORDS)
    for i, word in enumerate(COMMON_WORDS):
        # Zipf distribution approximation
        rank = i + 1
        freq = 1.0 / (rank * math.log(1.78 * total_words))
        word_freq[word] = round(freq, 6)
    
    return {
        "char_bigrams": char_bigrams,
        "word_bigrams": word_bigrams,
        "word_unigrams": word_freq,
        "vocab_size": 10000,
        "smoothing_alpha": 0.01,
        "description": "Pre-computed English n-gram frequency model for DeepGuard perplexity estimation",
        "version": "1.0.0"
    }

model = build_ngram_model()
with open("/home/user/workspace/DeepGuard/models/english_ngrams.json", "w") as f:
    json.dump(model, f, indent=2)

print(f"english_ngrams.json: {len(model['char_bigrams'])} char bigrams, {len(model['word_unigrams'])} word unigrams")
