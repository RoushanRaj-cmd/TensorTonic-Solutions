import numpy as np

def bag_of_words_vector(tokens, vocab):
    """
    Returns: np.ndarray of shape (len(vocab),), dtype=int
    """
    ans=[]
    for word in vocab:
        count=0;
        for token in tokens:
            if token==word:
                count+=1;
        ans.append(count)
    return np.array(ans, dtype=int)