def honest_score(predictions, answers, trained_on):
    correct_pred = 0
    seen = 0
    for i in range(len(predictions)):
        if trained_on[i] == 1:
            seen+=1
            continue
        if predictions[i] == answers[i]:
            correct_pred +=1
    return correct_pred/(len(trained_on)-seen)
