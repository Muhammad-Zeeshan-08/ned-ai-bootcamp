"""Verify all redesigned Week 3 Day 1 demos, mini-projects, and slide-synced metrics."""

import importlib.util
import subprocess
import sys
from pathlib import Path

DAY1 = Path(__file__).resolve().parent.parent


def load_module(rel_path: str):
    """Dynamically import one Day 1 script by relative path."""
    path = DAY1 / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_cli(rel_path: str, *args: str) -> str:
    """Run a Day 1 script as a fresh Python subprocess and return stdout."""
    proc = subprocess.run(
        [sys.executable, str(DAY1 / rel_path), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def test_section_01_all_demos_and_metrics(capsys):
    """Verify Section 01 demos run cleanly and match Saturday slide numbers."""
    m1 = load_module("01_ml_foundations/01_first_model_and_parameters.py")
    m1.demo_1_written_rule_vs_pizza_orders()
    m1.demo_2_2d_shape_and_first_fit()
    m1.demo_3_break_with_rainy_orders()
    out1 = capsys.readouterr().out
    assert "PKR 200" in out1
    assert "2.00 min/km" in out1
    assert "10.00 minutes" in out1
    assert "MSE = 2.60" in out1
    assert "MSE = 2.21" in out1

    m2 = load_module("01_ml_foundations/02_splits_baselines_and_leakage.py")
    m2.demo_1_inspect_and_separate_x_y()
    m2.demo_2_train_val_test_split()
    m2.demo_3_dummy_baseline_vs_linear()
    m2.demo_4_checkout_leakage_trap()
    out2 = capsys.readouterr().out
    assert "5.37 min" in out2
    assert "3.67 min" in out2

    cli_out = run_cli("01_ml_foundations/03_mini_leakage_detective.py", "--demo")
    assert "5.37" in cli_out
    assert "3.67" in cli_out
    assert "NO (future leak!)" in cli_out


def test_section_02_all_demos_and_metrics(capsys):
    """Verify Section 02 CarPrice demos and CLI match Saturday slide MAE numbers."""
    m1 = load_module("02_linear_regression/01_linear_regression_basics.py")
    m1.demo_1_inspect_and_split_cars()
    m1.demo_2_multi_feature_fit_and_weights()
    m1.demo_3_predict_a_new_car()
    out1 = capsys.readouterr().out
    assert "train=90, validation=30, sealed test=30" in out1
    assert "exact match!" in out1

    m2 = load_module("02_linear_regression/02_regression_metrics_and_errors.py")
    m2.demo_1_mae_mse_rmse_by_hand()
    m2.demo_2_baseline_vs_2_vs_3_features()
    m2.demo_3_signed_residuals_and_worst_misses()
    out2 = capsys.readouterr().out
    assert "5.89" in out2
    assert "3.52" in out2
    assert "2.03" in out2

    cli_out = run_cli("02_linear_regression/03_mini_car_price.py", "--demo")
    assert "5.89" in cli_out
    assert "3.52" in cli_out
    assert "2.03" in cli_out


def test_section_03_all_demos_and_metrics(capsys):
    """Verify Section 03 DeliveryCheck demos match Saturday confusion matrix counts."""
    m1 = load_module("03_logistic_regression/01_logistic_regression_basics.py")
    m1.demo_1_class_imbalance_and_stratified_split()
    m1.demo_2_fit_and_probabilities()
    m1.demo_3_custom_threshold()
    out1 = capsys.readouterr().out
    assert "[0, 1]" in out1
    assert "caught late=6/7" in out1

    m2 = load_module("03_logistic_regression/02_metrics_and_thresholds.py")
    m2.demo_1_accuracy_trap()
    m2.demo_2_confusion_matrix_precision_recall_f1()
    m2.demo_3_threshold_sweep_and_error_rows()
    out2 = capsys.readouterr().out
    assert "TN = 51" in out2
    assert "FP =  2" in out2
    assert "FN =  4" in out2
    assert "TP =  3" in out2

    cli_out = run_cli("03_logistic_regression/03_mini_delivery_check.py", "--demo")
    assert "0.35" in cli_out
    assert "0.50" in cli_out


def test_section_04_all_demos_and_metrics(capsys):
    """Verify Section 04 DecisionLab demos match Saturday depth and arena F1 scores."""
    m1 = load_module("04_trees_and_random_forest/01_decision_tree_basics.py")
    m1.demo_1_fit_tree_and_export_text()
    m1.demo_2_depth_experiment_train_vs_val()
    out1 = capsys.readouterr().out
    assert "0.65" in out1
    assert "0.46" in out1
    assert "0.42" in out1

    m2 = load_module("04_trees_and_random_forest/02_random_forest_and_model_arena.py")
    m2.demo_1_random_forest_probability_averaging()
    m2.demo_2_model_arena_fair_comparison()
    m2.demo_3_cross_validation_preview()
    out2 = capsys.readouterr().out
    assert "exact match!" in out2
    assert "0.5" in out2

    cli_out = run_cli("04_trees_and_random_forest/03_mini_decision_lab.py", "--demo")
    assert "0.46" in cli_out
    assert "0.5" in cli_out


def test_default_main_execution_all_basics():
    """Verify every basics script executes cleanly via python <script> out of the box."""
    basics = [
        "01_ml_foundations/01_first_model_and_parameters.py",
        "01_ml_foundations/02_splits_baselines_and_leakage.py",
        "02_linear_regression/01_linear_regression_basics.py",
        "02_linear_regression/02_regression_metrics_and_errors.py",
        "03_logistic_regression/01_logistic_regression_basics.py",
        "03_logistic_regression/02_metrics_and_thresholds.py",
        "04_trees_and_random_forest/01_decision_tree_basics.py",
        "04_trees_and_random_forest/02_random_forest_and_model_arena.py",
    ]
    for script in basics:
        out = run_cli(script)
        assert "=== Demo 1:" in out
