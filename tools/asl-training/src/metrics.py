def levenshtein_distance(ref: str, hyp: str) -> int:
    """
    Calculates the Levenshtein distance between two strings.
    """
    m = len(ref)
    n = len(hyp)
    d = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        d[i][0] = i
    for j in range(n + 1):
        d[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i - 1] == hyp[j - 1]:
                cost = 0
            else:
                cost = 1
            d[i][j] = min(d[i - 1][j] + 1,      # deletion
                          d[i][j - 1] + 1,      # insertion
                          d[i - 1][j - 1] + cost) # substitution
    return d[m][n]

def calculate_cer(reference: str, hypothesis: str) -> float:
    """
    Calculates Character Error Rate (CER).
    """
    if len(reference) == 0:
        return 1.0 if len(hypothesis) > 0 else 0.0
    dist = levenshtein_distance(reference, hypothesis)
    return dist / len(reference)

def calculate_wer(reference: str, hypothesis: str) -> float:
    """
    Calculates Word Error Rate (WER).
    """
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    
    if len(ref_words) == 0:
        return 1.0 if len(hyp_words) > 0 else 0.0
        
    # We can reuse levenshtein_distance by treating words as characters
    # But standard Levenshtein works on sequences, so we can just pass lists.
    # However, my implementation above expects strings (indexing).
    # Let's adapt it or write a generic one.
    
    return generic_levenshtein_distance(ref_words, hyp_words) / len(ref_words)

def generic_levenshtein_distance(ref: list, hyp: list) -> int:
    """
    Generic Levenshtein distance for any sequence type (e.g., list of words).
    """
    m = len(ref)
    n = len(hyp)
    d = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        d[i][0] = i
    for j in range(n + 1):
        d[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i - 1] == hyp[j - 1]:
                cost = 0
            else:
                cost = 1
            d[i][j] = min(d[i - 1][j] + 1,
                          d[i][j - 1] + 1,
                          d[i - 1][j - 1] + cost)
    return d[m][n]
