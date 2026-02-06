import numpy as np
import matplotlib.pyplot as plt

import string
import math
from collections import defaultdict, Counter

def evaluate_naive_bayes(emails, test, beta):
    # Helper: tokenize email into words
    def tokenize(text):
        return text.split()

    # Separate training data by label
    ham_emails = [email[1] for email in emails if email.split[0] == 'ham']
    spam_emails = [email[1] for email in emails if email.split[0] == 'spam']

    # Count words per class
    ham_word_counts = Counter()
    spam_word_counts = Counter()
    for email in ham_emails:
        ham_word_counts.update(tokenize(email))
    for email in spam_emails:
        spam_word_counts.update(tokenize(email))

    # Vocabulary and totals
    vocabulary = set(ham_word_counts.keys()) | set(spam_word_counts.keys())
    total_ham_words = sum(ham_word_counts.values())
    total_spam_words = sum(spam_word_counts.values())
    num_ham = len(ham_emails)
    num_spam = len(spam_emails)
    total_emails = num_ham + num_spam

    # Prior probabilities
    prior_ham = num_ham / total_emails
    prior_spam = num_spam / total_emails

    # Laplace smoothing
    def word_prob(word, label):
        if label == 'ham':
            return (ham_word_counts[word] + 1) / (total_ham_words + len(vocabulary))
        else:
            return (spam_word_counts[word] + 1) / (total_spam_words + len(vocabulary))

    # Predict label for a single email
    def predict(email):
        words = tokenize(email)
        log_ham = math.log(prior_ham)
        log_spam = math.log(prior_spam)
        for word in words:
            log_ham += math.log(word_prob(word, 'ham'))
            log_spam += math.log(word_prob(word, 'spam'))
        return 'ham' if log_ham > log_spam else 'spam'

    # Evaluate on test set
    tp_ham = tp_spam = fp_ham = fp_spam = fn_ham = fn_spam = 0
    for entry in test:
        text, true_label = entry.split('\t')
        pred_label = predict(text)
        if true_label == 'ham':
            if pred_label == 'ham':
                tp_ham += 1
            else:
                fn_ham += 1
                fp_spam += 1
        else:
            if pred_label == 'spam':
                tp_spam += 1
            else:
                fn_spam += 1
                fp_ham += 1

    # Precision, Recall, F-beta
    def precision(tp, fp):
        return tp / (tp + fp) if (tp + fp) > 0 else 0

    def recall(tp, fn):
        return tp / (tp + fn) if (tp + fn) > 0 else 0

    def fbeta(p, r, beta):
        if p + r == 0:
            return 0
        return (1 + beta**2) * p * r / (beta**2 * p + r)

    p_ham = precision(tp_ham, fp_ham)
    p_spam = precision(tp_spam, fp_spam)
    r_ham = recall(tp_ham, fn_ham)
    r_spam = recall(tp_spam, fn_spam)
    f_ham = fbeta(p_ham, r_ham, beta)
    f_spam = fbeta(p_spam, r_spam, beta)
    false_ham_rate = fp_ham / (fp_ham + tp_spam) if (fp_ham + tp_spam) > 0 else 0
    false_spam_rate = fp_spam / (fp_spam + tp_ham) if (fp_spam + tp_ham) > 0 else 0

    return (p_ham, p_spam, r_ham, r_spam, false_ham_rate, false_spam_rate, f_ham, f_spam)

beta=1
metrics = []

with open('spam.csv','r') as f:

    translator = str.maketrans('','',string.punctuation)

    data = f.readlines()
    data = [[datum[:datum.find(',')],datum[datum.find(',')+1:datum.find(",,,\n")]] for datum in data[1:]]
    
    for percentage in range(1,1000):
        kept = len(data)*percentage//1000
        emails = [[datum[0],datum[1].translate(translator).lower()] for datum in data[:kept]]
        test = [[datum[0],datum[1].translate(translator).lower()] for datum in data[kept:]] 

        metrics.append(tuple([percentage])+evaluate_naive_bayes(emails,test,beta))
        print(percentage)
    metrics = np.array(metrics)    

percentages = metrics[:,0]
precision_ham = metrics[:,1]
precision_spam = metrics[:,2]
recall_ham = metrics[:,3]
recall_spam = metrics[:,4]
false_ham_rate = metrics[:,5]
false_spam_rate = metrics[:,6]
F1_ham = metrics[:,7]
F1_spam = metrics[:,8]

plt.subplot(4,2,1)
plt.plot(percentages,precision_ham)
plt.title('Precision Ham')

plt.subplot(4,2,2)
plt.plot(percentages,precision_spam)
plt.title('Precision Spam')

plt.subplot(4,2,3)
plt.plot(percentages,recall_ham)
plt.title('Recall Ham')

plt.subplot(4,2,4)
plt.plot(percentages,recall_spam)
plt.title('Recall Spam')

plt.subplot(4,2,5)
plt.plot(percentages,false_ham_rate)
plt.title('False Ham Rate')

plt.subplot(4,2,6)
plt.plot(percentages,false_spam_rate)
plt.title('False Spam Rate')

plt.subplot(4,2,7)
plt.plot(percentages,F1_ham)
plt.title('Fbeta(ham)')

plt.subplot(4,2,8)
plt.plot(percentages,F1_spam)
plt.title('Fbeta(spam)')

plt.show()