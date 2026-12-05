from churnlab.metrics import classification_metrics


def test_metrics_expose_confusion_matrix_counts():
    result = classification_metrics([0, 0, 1, 1], [0.1, 0.8, 0.7, 0.2], threshold=0.5)
    assert result["true_negative"] == 1
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1
    assert result["true_positive"] == 1
    assert result["f1"] == 0.5
