from model_pipeline import DROP_COLS, prepare_data


def test_prepare_data_drops_leaky_columns():
    X_train, X_test, y_train, y_test = prepare_data("data/houses.csv")
    for col in DROP_COLS:
        assert col not in X_train.columns
    assert len(X_train) > len(X_test)
