import numpy as np
import matplotlib.pyplot as plt

import string
import collections

def naive_bayes(emails:list,test:list,beta:int) -> tuple:
    global_dictionary = set()
    for email in emails:
        for word in email[1].split():
            global_dictionary.add(word)
    global_dictionary = set(list(global_dictionary))

    ham_probabilities = {word:1 for word in global_dictionary}
    spam_probabilities = {word:1 for word in global_dictionary}

    for email in emails:
        for word in email[1].split():
            if email[0]=='ham':
                ham_probabilities[word]+=1
            else:
                spam_probabilities[word]+=1

    ham_total_count = sum(ham_probabilities.values())
    spam_total_count = sum(spam_probabilities.values())
    ham_probabilities = {word:ham_probabilities[word]/ham_total_count for word in ham_probabilities.keys()}
    spam_probabilities = {word:spam_probabilities[word]/spam_total_count for word in spam_probabilities.keys()}

    p_ham = len([0 for email in emails if email[0]=='ham'])
    p_spam = len([0 for email in emails if email[0]=='spam'])
    p_ham /= len(emails)
    p_spam /= len(emails)

    reclassifications = []
    for email in test:
        p_spam_calc = p_spam
        p_ham_calc = p_ham

        word_counts = collections.Counter(email[1].split())
        
        for word in word_counts.keys():
            if word in global_dictionary:
                p_ham_calc *= ham_probabilities[word]**word_counts[word]
                p_spam_calc *= spam_probabilities[word]**word_counts[word]

        reclassifications.append((email[0],'ham' if p_ham_calc>=p_spam_calc else 'spam'))

    t_ham = len([0 for verif in reclassifications if verif[0]=='ham' and verif[1]=='ham'])
    f_ham = len([0 for verif in reclassifications if verif[0]=='spam' and verif[1]=='ham'])
    t_spam = len([0 for verif in reclassifications if verif[0]=='spam' and verif[1]=='spam'])
    f_spam = len([0 for verif in reclassifications if verif[0]=='ham' and verif[1]=='spam'])

    precision_ham = t_ham*100/(t_ham+f_ham)
    precision_spam = t_spam*100/(t_spam+f_spam)
    recall_ham = t_ham*100/(t_ham+f_spam)
    recall_spam = t_spam*100/(t_spam+f_ham)
    false_ham_rate = f_ham*100/(f_ham+t_spam)
    false_spam_rate = f_spam*100/(f_spam+t_ham)
    F1_ham = (1+beta*beta)*precision_ham*recall_ham/(precision_ham*beta*beta+recall_ham)
    F1_spam = (1+beta*beta)*precision_spam*recall_spam/(precision_spam*beta*beta+recall_spam)

    return (precision_ham,precision_spam,recall_ham,recall_spam,false_ham_rate,false_spam_rate,F1_ham,F1_spam)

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

        metrics.append(tuple([percentage])+naive_bayes(emails=emails,test=test,beta=beta))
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