"""
StringMatcher - our own fuzzy string comparison tool.

We needed "are these two strings basically the same" for two different
features (near-duplicate rows, and messy category values like "n/a" vs
"N/A" vs "not applicable"), so instead of writing that logic twice we
pulled it out into one reusable class. Both NearDuplicateDetector and
CategoryNormalizer use an instance of this internally.

The two techniques used here:
  - Levenshtein edit distance: classic dynamic programming algorithm,
    counts the minimum number of single-character edits (insert, delete,
    substitute) needed to turn one string into another.
    https://en.wikipedia.org/wiki/Levenshtein_distance
  - Jaccard similarity on character n-grams: chop both strings into
    overlapping chunks of n characters and measure how much those two
    sets of chunks overlap.

Neither of these is pandas or numpy doing the work for us - this is our
own code, which was kind of the point of rewriting this package.
"""


class StringMatcher:
    """Compares two strings and says how similar they are, from 0 to 1.

    Args:
        case_sensitive: if False (default), strings are lowercased and
            stripped before comparing. Most messy real-world text should
            use the default.
        ngram_size: size of the n-grams used for the Jaccard part. 2
            (character bigrams) works fine for short strings like names
            or category labels.
    """

    def __init__(self, case_sensitive=False, ngram_size=2):
        if ngram_size < 1:
            raise ValueError("ngram_size must be at least 1")
        self._case_sensitive = case_sensitive
        self._ngram_size = ngram_size

    @property
    def case_sensitive(self):
        return self._case_sensitive

    @property
    def ngram_size(self):
        return self._ngram_size

    def _normalize(self, s):
        s = str(s).strip()
        if not self._case_sensitive:
            s = s.lower()
        return s

    # ------------------------------------------------------------------
    # Levenshtein distance
    # ------------------------------------------------------------------

    def levenshtein(self, a, b):
        """Minimum number of edits to turn string a into string b.

        Standard dynamic-programming table, but we only ever need the
        previous row to compute the next one, so we keep two 1-D lists
        instead of a full 2-D table. Saves memory, same algorithm.
        """
        a, b = self._normalize(a), self._normalize(b)
        if a == b:
            return 0
        if len(a) == 0:
            return len(b)
        if len(b) == 0:
            return len(a)

        # previous_row[j] = edit distance between a[:0] and b[:j], to start
        previous_row = list(range(len(b) + 1))
        for i, char_a in enumerate(a, start=1):
            current_row = [i] + [0] * len(b)
            for j, char_b in enumerate(b, start=1):
                if char_a == char_b:
                    current_row[j] = previous_row[j - 1]
                else:
                    delete = previous_row[j] + 1
                    insert = current_row[j - 1] + 1
                    substitute = previous_row[j - 1] + 1
                    current_row[j] = min(delete, insert, substitute)
            previous_row = current_row
        return previous_row[-1]

    def levenshtein_ratio(self, a, b):
        """Levenshtein distance turned into a 0-1 similarity score.

        1.0 means identical, 0.0 means completely different (as different
        as two strings of that length can be). We normalize by the length
        of the longer string since that's the max possible distance.
        """
        a_n, b_n = self._normalize(a), self._normalize(b)
        longest = max(len(a_n), len(b_n))
        if longest == 0:
            return 1.0  # both empty strings - call that a perfect match
        return 1.0 - (self.levenshtein(a_n, b_n) / longest)

    # ------------------------------------------------------------------
    # Jaccard similarity on character n-grams
    # ------------------------------------------------------------------

    def _ngrams(self, s):
        if len(s) < self._ngram_size:
            return {s} if s else set()
        return {s[i:i + self._ngram_size] for i in range(len(s) - self._ngram_size + 1)}

    def jaccard(self, a, b):
        """Jaccard similarity between the n-gram sets of a and b.

        |intersection| / |union| of the two sets of n-grams. Two strings
        that share most of their n-grams score close to 1, even if they
        aren't an exact match.
        """
        set_a = self._ngrams(self._normalize(a))
        set_b = self._ngrams(self._normalize(b))
        if not set_a and not set_b:
            return 1.0
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    # ------------------------------------------------------------------
    # Combined score + clustering
    # ------------------------------------------------------------------

    def similarity(self, a, b):
        """Overall similarity score, blending both measures 50/50.

        We average Levenshtein ratio and Jaccard instead of picking just
        one - Levenshtein is good at catching typos/transpositions,
        Jaccard is good at catching reordered words. Using both covers
        more cases than either alone, without needing anything fancier
        like a trained model.
        """
        return (self.levenshtein_ratio(a, b) + self.jaccard(a, b)) / 2

    def is_match(self, a, b, threshold=0.85):
        """True if a and b are similar enough to count as "the same value"."""
        return self.similarity(a, b) >= threshold

    def cluster(self, values, threshold=0.85):
        """Group similar strings together.

        Goes through the values in order. For each one, checks it against
        the representative of every cluster found so far; if it's similar
        enough to one, it joins that cluster, otherwise it starts a new
        one. This is simpler than comparing every pair against every
        other pair (which would be a different, more complex clustering
        algorithm) and is good enough for the kind of small, mostly-clean
        category columns this package is meant for.

        Returns:
            A dict mapping every original value to the first value seen
            in its cluster (that first value acts as the "canonical" one).
        """
        clusters = []  # list of lists, first item in each is the representative
        mapping = {}
        for value in values:
            placed = False
            for group in clusters:
                if self.is_match(value, group[0], threshold):
                    group.append(value)
                    mapping[value] = group[0]
                    placed = True
                    break
            if not placed:
                clusters.append([value])
                mapping[value] = value
        return mapping

    def __repr__(self):
        """e.g. StringMatcher(case_sensitive=False, ngram_size=2)."""
        return (f"StringMatcher(case_sensitive={self._case_sensitive}, "
                f"ngram_size={self._ngram_size})")

    def __eq__(self, other):
        """Two matchers are equal if they were built with the same settings."""
        if not isinstance(other, StringMatcher):
            return NotImplemented
        return (self._case_sensitive == other._case_sensitive
                and self._ngram_size == other._ngram_size)

    __hash__ = None
