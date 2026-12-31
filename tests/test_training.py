import mlflow
import pytest

from src.training.train import ModelTrainer, load_csv_data, train_production_model

PARAMS = {"n_estimators": 10, "max_depth": 4, "random_state": 0}


def test_train_and_evaluate(tracking):
    trainer = ModelTrainer("unit")
    X_train, X_test, y_train, y_test = trainer.prepare_data(n_samples=200)

    with pytest.raises(ValueError):
        trainer.evaluate(X_test, y_test)

    trainer.train(X_train, y_train, PARAMS)
    assert trainer.model_uri is not None
    assert trainer.evaluate(X_test, y_test)["test_accuracy"] > 0.6

    loaded = mlflow.sklearn.load_model(trainer.model_uri)
    assert (loaded.predict(X_test) == trainer.model.predict(X_test)).all()


def test_hyperparameter_tuning(tracking):
    trainer = ModelTrainer("tuning")
    X_train, _, y_train, _ = trainer.prepare_data(n_samples=200)
    result = trainer.hyperparameter_tuning(
        X_train, y_train, {"n_estimators": [5, 10], "max_depth": [2]}
    )
    assert result["best_params"]["n_estimators"] in (5, 10)
    assert 0 <= result["best_score"] <= 1


def test_load_csv_data(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text(
        "a,b,target\n" + "".join(f"{i},{i * 2},{i % 2}\n" for i in range(10))
    )
    X_train, X_test, y_train, _ = load_csv_data(str(path))
    assert X_train.shape == (8, 2) and X_test.shape == (2, 2)
    assert len(y_train) == 8

    with pytest.raises(ValueError):
        load_csv_data(str(path), target_column="label")


def test_train_production_model_registers_version(tracking):
    train_production_model(experiment_name="prod")
    client = mlflow.MlflowClient()
    versions = client.search_model_versions("name='ProductionModel'")
    assert len(versions) == 1
