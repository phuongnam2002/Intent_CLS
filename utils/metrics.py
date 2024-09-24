from sklearn.metrics import accuracy_score


def accuracy(predict: list[str], ground_truth: list[str]) -> float:
    accuracy = accuracy_score(predict, ground_truth)

    return accuracy
