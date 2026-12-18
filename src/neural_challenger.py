# ================================================== 
# Script Name : neural_challenger.py  # Names the neural challenger module.
# Owner       : Ganesh Sharma  # Identifies the project owner.
# Purpose     : Train and compare a cancellation neural network  # Summarizes the module's job.
# Used In     : Part B Commit 9 neural challenger workflow  # Shows where the module is used.
# ================================================== 

import json  
import os  
import sys  

import joblib  # Loads the fitted Stage 2 pipeline.
import numpy as np  # Converts features and computes measured metrics.
import pandas as pd  # Reads the existing train and test tables.
import torch  # Builds and trains the neural network.
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix  # Measures prediction quality and cost.
from sklearn.metrics import precision_score, recall_score  # Measures cancellation precision and recall.
from sklearn.model_selection import train_test_split  # Makes the required validation split.
from torch import nn  # Supplies neural network layers and loss functions.
from torch.utils.data import DataLoader, TensorDataset  # Creates shuffled mini-batches for training.

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root.
if ROOT_DIR not in sys.path:  # Checks whether project imports will work.
    sys.path.insert(0, ROOT_DIR)  # Adds the repository root for project imports.

TRAIN_PATH = os.path.join(ROOT_DIR, "data", "train.csv")  # Uses the existing training split.
TEST_PATH = os.path.join(ROOT_DIR, "data", "test.csv")  # Keeps the existing test split untouched.
STAGE_TWO_MODEL_PATH = os.path.join(ROOT_DIR, "models", "cancel_pipeline.joblib")  # Reuses the fitted Stage 2 model.
THRESHOLD_PATH = os.path.join(ROOT_DIR, "models", "cancel_threshold.json")  # Reuses the Stage 2 cost threshold.
CHECKPOINT_PATH = os.path.join(ROOT_DIR, "models", "cancel_mlp.pt")  # Stores the best neural network weights.
REPORT_PATH = os.path.join(ROOT_DIR, "reports", "partB_neural_challenger.md")  # Stores measured training and test results.
RANDOM_SEED = 42  # Makes the training split and network initialization repeatable.
BATCH_SIZE = 256  # Sets the number of orders processed in one training batch.
MAX_EPOCHS = 60  # Limits the longest training run.
EARLY_STOPPING_PATIENCE = 8  # Stops when validation PR-AUC stops improving for eight epochs.


def build_layers(input_features):  # Creates the requested 64-32-1 network layers.
    return nn.Sequential(nn.Linear(input_features, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 1))  # Places BatchNorm before ReLU and returns one logit.


def initialize_linear(layer):  # Initializes weights and biases in a linear layer.
    nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")  # Uses He/Kaiming weights for every linear layer.
    nn.init.zeros_(layer.bias)  # Starts every linear bias at zero.


def initialize_batch_norm(layer):  # Initializes weights and biases in batch normalization.
    nn.init.ones_(layer.weight)  # Starts batch-normalization weights at one.
    nn.init.zeros_(layer.bias)  # Starts batch-normalization biases at zero.


def initialize_layer(layer):  # Applies the blueprint's initial values to each layer.
    if isinstance(layer, nn.Linear): initialize_linear(layer)  # Initializes fully connected layers.
    if isinstance(layer, nn.BatchNorm1d): initialize_batch_norm(layer)  # Initializes batch-normalization layers.


class CancellationMLP(nn.Module):  # Defines the one class required by the PyTorch blueprint.
    def __init__(self, input_features):  # Builds a network for the transformed feature count.
        super().__init__()  # Initializes PyTorch's model base class.
        self.layers = build_layers(input_features)  # Adds the specified hidden and output layers.
        self.apply(initialize_layer)  # Applies the approved weight and bias initialization.

    def forward(self, features):  # Converts a feature batch into one cancellation logit per order.
        return self.layers(features)  # Returns raw scores for BCEWithLogitsLoss.


def formula_parameter_count(input_features):  # Calculates the expected parameter count from the blueprint.
    linear_count = (input_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)  # Counts all linear weights and biases.
    batch_norm_count = (64 * 2) + (32 * 2)  # Counts batch-normalization weights and biases.
    return linear_count + batch_norm_count  # Adds both parameter groups.


def verify_parameter_count(model, input_features):  # Checks both required parameter-count calculations.
    formula_count = formula_parameter_count(input_features)  # Calculates the count using the written formula.
    torch_count = sum(parameter.numel() for parameter in model.parameters())  # Calculates the count from PyTorch.
    print(f"Parameter count: formula={formula_count:,}; PyTorch={torch_count:,}")  # Prints both measured counts.
    assert formula_count == torch_count, "The model parameter counts do not match."  # Stops if the architecture is wrong.
    return formula_count, torch_count  # Returns both verified values.


def build_model(input_features):  # Creates and verifies the neural network.
    model = CancellationMLP(input_features)  # Builds the required PyTorch model.
    counts = verify_parameter_count(model, input_features)  # Checks the formula against the real model.
    return model, counts  # Returns the ready-to-train model and its verified counts.


def load_inputs():  # Reads existing data and saved Stage 2 artifacts.
    train_df = pd.read_csv(TRAIN_PATH)  # Reads the original Part A training split.
    test_df = pd.read_csv(TEST_PATH)  # Reads the original Part A test split.
    pipeline = joblib.load(STAGE_TWO_MODEL_PATH)  # Loads the fitted Stage 2 model and preprocessing.
    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file: threshold = json.load(file)["threshold"]  # Reads the fixed Stage 2 threshold.
    return train_df, test_df, pipeline, float(threshold)  # Returns the untouched inputs and saved artifacts.


def validate_inputs(train_df, test_df, threshold):  # Stops early if the expected input data is incomplete.
    assert "cancelled" in train_df and "cancelled" in test_df, "Both datasets need the cancelled target."  # Checks the target column.
    assert train_df["cancelled"].notna().all() and test_df["cancelled"].notna().all(), "Target labels cannot be missing."  # Checks both label columns.
    assert set(train_df["cancelled"].unique()) == {0, 1}, "Training labels must contain both classes."  # Checks binary training labels.
    assert 0 <= threshold <= 1, "The saved Stage 2 threshold must be between zero and one."  # Checks threshold validity.


def get_fitted_preprocessor(pipeline):  # Separates the already-fitted feature steps from the Stage 2 classifier.
    return pipeline[:-1]  # Keeps feature engineering and preprocessing without refitting them.


def to_dense_array(matrix):  # Converts sparse or dense transformed data into a dense NumPy array.
    dense_matrix = matrix.toarray() if hasattr(matrix, "toarray") else matrix  # Converts sparse matrices only when needed.
    return np.asarray(dense_matrix, dtype=np.float32)  # Uses the compact number format expected by PyTorch.


def transform_features(train_df, test_df, pipeline):  # Applies the same fitted Stage 2 transforms to both splits.
    preprocessor = get_fitted_preprocessor(pipeline)  # Reuses the transformation steps fitted by Stage 2.
    train_features = to_dense_array(preprocessor.transform(train_df))  # Transforms training rows without refitting.
    test_features = to_dense_array(preprocessor.transform(test_df))  # Transforms test rows without refitting.
    return train_features, test_features  # Returns the dense and consistently ordered feature arrays.


def split_training_data(features, labels):  # Creates the validation split from training rows only.
    return train_test_split(features, labels, test_size=0.2, random_state=RANDOM_SEED, stratify=labels)  # Preserves the class ratio with the requested seed.


def make_loaders(x_train, x_validation, y_train, y_validation):  # Builds training and validation mini-batches.
    train_set = TensorDataset(torch.tensor(x_train), torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1))  # Pairs training features with one-column labels.
    validation_set = TensorDataset(torch.tensor(x_validation), torch.tensor(y_validation, dtype=torch.float32).reshape(-1, 1))  # Pairs validation features and one-column labels.
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)  # Shuffles only the training batches.
    validation_loader = DataLoader(validation_set, batch_size=BATCH_SIZE, shuffle=False)  # Keeps validation rows in a fixed order.
    return train_loader, validation_loader  # Returns both required data loaders.


def positive_class_weight(labels):  # Gives cancellations extra weight in the training loss.
    negatives = np.count_nonzero(labels == 0)  # Counts completed orders in the training subset.
    positives = np.count_nonzero(labels == 1)  # Counts cancelled orders in the training subset.
    assert positives > 0, "The training subset must contain cancelled orders."  # Prevents an invalid class weight.
    return float(negatives / positives)  # Returns the required negative-to-positive ratio.


def create_training_data(features, labels):  # Prepares the train/validation data and loaders.
    x_train, x_validation, y_train, y_validation = split_training_data(features, labels)  # Makes the 80/20 stratified split.
    train_loader, validation_loader = make_loaders(x_train, x_validation, y_train, y_validation)  # Creates both DataLoaders.
    weight = positive_class_weight(y_train)  # Calculates positive weighting using training rows only.
    return x_train, x_validation, y_train, y_validation, train_loader, validation_loader, weight  # Returns data and the loss weight.


def set_random_seed():  # Fixes the random state before model creation and batch shuffling.
    np.random.seed(RANDOM_SEED)  # Sets NumPy's random seed.
    # Match the reference CPU reduction order across hosts with different core counts.
    torch.set_num_threads(4)
    torch.manual_seed(RANDOM_SEED)  # Sets PyTorch's random seed.


def create_training_objects(input_features, positive_weight):  # Creates the model, loss, optimizer, and scheduler.
    model, counts = build_model(input_features)  # Builds the model and checks both parameter counts.
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([positive_weight], dtype=torch.float32))  # Weights cancelled orders in the loss.
    optimizer = torch.optim.Adam(model.parameters())  # Uses the requested Adam optimizer.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)  # Reduces learning rate when validation PR-AUC stalls.
    return model, counts, loss_function, optimizer, scheduler  # Returns all objects needed for training.


def train_batch(model, features, labels, loss_function, optimizer):  # Runs the five required steps for one batch.
    optimizer.zero_grad()  # Clears gradients left by the previous batch.
    loss = loss_function(model(features), labels)  # Runs the forward pass and calculates the loss.
    loss.backward()  # Calculates gradients for the model weights.
    optimizer.step()  # Updates the model weights.
    return float(loss.item())  # Returns this batch's loss for the epoch average.


def train_epoch(model, loader, loss_function, optimizer):  # Trains over all batches and returns sample-weighted loss.
    model.train()  # Enables training behavior for batch normalization.
    weighted_losses = []  # Stores each batch loss multiplied by its number of rows.
    for features, labels in loader: weighted_losses.append(train_batch(model, features, labels, loss_function, optimizer) * len(features))  # Learns from every shuffled batch.
    return float(sum(weighted_losses) / len(loader.dataset))  # Calculates average loss per training example.


def add_validation_batch(model, features, labels, probabilities, actual_labels):  # Saves predictions and labels from one validation batch.
    probabilities.extend(torch.sigmoid(model(features)).numpy().ravel())  # Converts logits into cancellation probabilities.
    actual_labels.extend(labels.numpy().ravel())  # Collects the matching true labels.


def validation_pr_auc(model, loader):  # Measures validation PR-AUC without updating the model.
    model.eval()  # Switches off training behavior for batch normalization.
    probabilities, actual_labels = [], []  # Starts lists for validation outputs.
    with torch.no_grad():  # Prevents validation from calculating gradients.
        for features, labels in loader: add_validation_batch(model, features, labels, probabilities, actual_labels)  # Scores each validation batch.
    return float(average_precision_score(actual_labels, probabilities))  # Calculates PR-AUC from probabilities.


def make_epoch_record(epoch, training_loss, validation_score, optimizer):  # Stores the required values for one epoch.
    return {"epoch": epoch, "training_loss": training_loss, "validation_pr_auc": validation_score, "learning_rate": optimizer.param_groups[0]["lr"]}  # Records the current optimizer learning rate.


def update_learning_rate(scheduler, validation_score, optimizer):  # Steps the scheduler and reports whether it lowered the rate.
    old_rate = optimizer.param_groups[0]["lr"]  # Reads the rate before the scheduler step.
    scheduler.step(validation_score)  # Monitors validation PR-AUC as requested.
    return optimizer.param_groups[0]["lr"] < old_rate  # Reports a scheduler reduction.


def run_epoch(model, train_loader, validation_loader, loss_function, optimizer, scheduler, epoch):  # Trains and validates for one epoch.
    training_loss = train_epoch(model, train_loader, loss_function, optimizer)  # Learns from all training batches.
    validation_score = validation_pr_auc(model, validation_loader)  # Measures validation PR-AUC.
    reduced = update_learning_rate(scheduler, validation_score, optimizer)  # Lets the scheduler adjust the next learning rate.
    record = make_epoch_record(epoch, training_loss, validation_score, optimizer)  # Saves this epoch's measured values.
    return record, reduced  # Returns the row and whether the rate changed.


def initial_training_state():  # Creates clear tracking values for early stopping.
    return {"best_validation_pr_auc": -1.0, "best_epoch": 0, "stale_epochs": 0, "scheduler_was_reduced": False, "stopped_early": False}  # Sets training's starting state.


def mark_best_epoch(state, record):  # Stores the validation result whenever it improves.
    state["best_validation_pr_auc"] = record["validation_pr_auc"]  # Saves the best validation score so far.
    state["best_epoch"] = record["epoch"]  # Remembers which epoch achieved that score.
    state["stale_epochs"] = 0  # Resets the early-stopping counter after an improvement.


def save_best_weights(model, state, record):  # Saves only the weights for a new best validation score.
    if record["validation_pr_auc"] <= state["best_validation_pr_auc"]: return False  # Skips epochs without improvement.
    mark_best_epoch(state, record)  # Updates the best score and patience counter.
    torch.save(model.state_dict(), CHECKPOINT_PATH)  # Saves the requested PyTorch state dictionary.
    return True  # Confirms that this epoch improved validation PR-AUC.


def update_early_stopping(state, improved):  # Updates the patience counter and checks its limit.
    if not improved: state["stale_epochs"] += 1  # Counts one more epoch without a new best score.
    return state["stale_epochs"] >= EARLY_STOPPING_PATIENCE  # Stops after eight consecutive non-improving epochs.


def record_epoch(model, state, record):  # Saves an improved model and checks whether training should stop.
    improved = save_best_weights(model, state, record)  # Saves the checkpoint only when validation PR-AUC improves.
    return update_early_stopping(state, improved)  # Returns whether early stopping has reached its limit.


def mark_training_stop(state, should_stop):  # Remembers whether the run ended from early stopping.
    if should_stop: state["stopped_early"] = True  # Records an early stop in the final report.
    return should_stop  # Passes the stop decision back to the epoch loop.


def run_one_training_epoch(model, state, history, loaders, objects, epoch):  # Runs one full epoch and updates training history.
    record, reduced = run_epoch(model, loaders[0], loaders[1], objects[0], objects[1], objects[2], epoch)  # Trains and validates once.
    state["scheduler_was_reduced"] = state["scheduler_was_reduced"] or reduced  # Remembers every scheduler reduction.
    history.append(record)  # Adds the required epoch details to the report data.
    return mark_training_stop(state, record_epoch(model, state, record))  # Saves improvements and checks early stopping.


def run_training_loop(model, state, history, loaders, objects):  # Repeats training until stopping or the epoch limit.
    for epoch in range(1, MAX_EPOCHS + 1):  # Uses no more than the requested 60 epochs.
        if run_one_training_epoch(model, state, history, loaders, objects, epoch): return  # Stops after eight stale epochs.


def train_model(model, train_loader, validation_loader, loss_function, optimizer, scheduler):  # Runs the full early-stopped training process.
    history, state = [], initial_training_state()  # Starts the epoch table and tracking values.
    loaders, objects = (train_loader, validation_loader), (loss_function, optimizer, scheduler)  # Groups inputs for clear helper calls.
    run_training_loop(model, state, history, loaders, objects)  # Trains until the scheduler/early-stopping workflow ends.
    return history, state  # Returns measured history and stopping details.


def load_weights(model, checkpoint_path):  # Loads a locally created weights-only checkpoint.
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))  # Restores the saved model parameters.


def predict_logits(model, features):  # Returns model logits without tracking gradients.
    model.eval()  # Uses evaluation behavior for batch normalization.
    with torch.no_grad(): logits = model(torch.tensor(features, dtype=torch.float32)).numpy().ravel()  # Calculates validation logits.
    return logits  # Returns one raw score for every order.


def load_and_predict(model, checkpoint_path, features):  # Loads checkpoint weights and scores the same rows.
    load_weights(model, checkpoint_path)  # Restores the saved best weights.
    return predict_logits(model, features)  # Returns the checkpoint's logits.


def assert_logits_match(original_logits, reloaded_logits):  # Measures and checks checkpoint prediction consistency.
    difference = float(np.max(np.abs(original_logits - reloaded_logits)))  # Measures the largest logit difference.
    assert difference <= 1e-6, f"Checkpoint logits differ by {difference:.8g}."  # Enforces the required checkpoint tolerance.
    return difference  # Returns the measured difference for the report.


def verify_checkpoint(model, checkpoint_path, validation_features):  # Checks saved weights against a fresh network.
    original_logits = load_and_predict(model, checkpoint_path, validation_features)  # Restores and scores the best original model.
    fresh_model = CancellationMLP(validation_features.shape[1])  # Builds a fresh network with the same input size.
    reloaded_logits = load_and_predict(fresh_model, checkpoint_path, validation_features)  # Loads and scores the fresh network.
    return assert_logits_match(original_logits, reloaded_logits)  # Enforces and returns the maximum logit difference.


def predict_probabilities(model, features):  # Converts network logits into cancellation probabilities.
    return torch.sigmoid(torch.tensor(predict_logits(model, features))).numpy()  # Applies sigmoid to each raw logit.


def business_cost_per_thousand(labels, predictions):  # Calculates business cost per 1,000 orders.
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()  # Reads the four confusion counts.
    total_cost = false_negative * 120 + false_positive * 15  # Applies the requested false-negative and false-positive costs.
    return float(total_cost / len(labels) * 1000)  # Scales cost to 1,000 test orders.


def score_predictions(labels, probabilities, threshold):  # Measures each model with one shared threshold.
    predictions = (probabilities >= threshold).astype(int)  # Applies the saved Stage 2 threshold.
    return {"accuracy": accuracy_score(labels, predictions), "pr_auc": average_precision_score(labels, probabilities), "recall": recall_score(labels, predictions, zero_division=0), "precision": precision_score(labels, predictions, zero_division=0), "cost": business_cost_per_thousand(labels, predictions)}  # Returns required metrics from probabilities and labels.


def compare_test_models(test_df, test_features, pipeline, model, threshold):  # Evaluates both models on the same untouched test set.
    labels = test_df["cancelled"].to_numpy(dtype=int)  # Reads test labels only for the final comparison.
    stage_two_probabilities = pipeline.predict_proba(test_df)[:, 1]  # Gets Stage 2 cancellation probabilities.
    neural_probabilities = predict_probabilities(model, test_features)  # Gets neural network cancellation probabilities.
    return score_predictions(labels, stage_two_probabilities, threshold), score_predictions(labels, neural_probabilities, threshold)  # Applies the exact same threshold to each model.


def markdown_table(headers, rows):  # Formats a simple Markdown table.
    heading = "| " + " | ".join(headers) + " |"  # Creates the table headings.
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"  # Creates the divider row.
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]  # Formats measured values as rows.
    return "\n".join([heading, divider] + body)  # Returns the complete table.


def format_epoch_table(history):  # Formats all training epochs for the report.
    rows = [[item["epoch"], f"{item['training_loss']:.6f}", f"{item['validation_pr_auc']:.6f}", f"{item['learning_rate']:.8f}"] for item in history]  # Formats every recorded epoch.
    return markdown_table(["Epoch", "Training Loss", "Validation PR-AUC", "Learning Rate"], rows)  # Returns the required epoch table.


def training_report_lines(state):  # Builds the report's training and checkpoint section.
    history_table = format_epoch_table(state["history"])  # Formats all epoch measurements.
    status = "Yes" if state["training"]["stopped_early"] else "No (maximum epochs reached)"  # Describes how training stopped.
    scheduler = "Yes" if state["training"]["scheduler_was_reduced"] else "No"  # Describes observed scheduler behavior.
    return ["## Training and validation", "", history_table, "", f"Best epoch: {state['training']['best_epoch']}; best validation PR-AUC: {state['training']['best_validation_pr_auc']:.6f}.", f"Early stopping occurred: {status}; training stopped at epoch {len(state['history'])}.", f"Scheduler reduced the learning rate: {scheduler}. The table records the rate after each epoch's scheduler step.", f"Parameter count: formula={state['parameter_counts'][0]:,}; PyTorch={state['parameter_counts'][1]:,}.", f"Checkpoint reload assertion passed: Yes; maximum validation-logit difference: {state['checkpoint_difference']:.10f}."]  # Returns the measured training results.


def metric_comparison_table(stage_two, neural):  # Creates the five requested test comparisons.
    names = [("Accuracy", "accuracy"), ("PR-AUC", "pr_auc"), ("Recall", "recall"), ("Precision", "precision"), ("Cost per 1,000 orders (INR)", "cost")]  # Lists all required metrics.
    rows = [[name, f"{stage_two[key]:.4f}", f"{neural[key]:.4f}"] for name, key in names]  # Formats both models' scores.
    return markdown_table(["Metric", "Stage 2 Best Model", "Neural Network"], rows)  # Returns the comparison table.


def model_decision(stage_two, neural):  # Chooses the model with the lower measured business cost.
    if neural["cost"] < stage_two["cost"]: return "Neural Network"  # Uses the challenger only when test cost is lower.
    return "Stage 2 Logistic Regression"  # Keeps the more interpretable Stage 2 model otherwise.


def metric_comparison_sentence(stage_two, neural):  # Summarizes PR-AUC, recall, and cost comparisons.
    pr_text = "improves" if neural["pr_auc"] > stage_two["pr_auc"] else "does not improve"  # Compares probability-based PR-AUC.
    recall_text = "improves" if neural["recall"] > stage_two["recall"] else "does not improve"  # Compares cancellation recall.
    cost_text = "reduces" if neural["cost"] < stage_two["cost"] else "does not reduce"  # Compares the required operating cost.
    return f"The neural network {pr_text} PR-AUC, {recall_text} recall, and {cost_text} business cost on the test set."  # Returns a factual summary.


def recommendation_text(stage_two, neural):  # Writes a concise recommendation based on test results.
    sentence = metric_comparison_sentence(stage_two, neural)  # Summarizes measured performance.
    serving_model = model_decision(stage_two, neural)  # Selects by measured business cost.
    cost_reason = "because it has the lower measured test cost" if serving_model == "Neural Network" else "because the neural network does not lower measured test cost"  # Explains the cost-based decision.
    text = f"{sentence} The Stage 2 model is Logistic Regression and is easier to explain through its coefficients; the neural network is less interpretable. Serve the {serving_model} {cost_reason}. These results come from one untouched test split and should be confirmed before production rollout."  # Explains interpretability and serving choice.
    return validate_recommendation(text)  # Checks the word limit before returning the paragraph.


def validate_recommendation(text):  # Ensures the recommendation meets the blueprint's word limit.
    assert len(text.split()) <= 150, "The recommendation must stay within 150 words."  # Enforces the blueprint's word limit.
    return text  # Returns the verified short recommendation.


def comparison_report_lines(state):  # Builds the report's final test comparison section.
    table = metric_comparison_table(state["stage_two_metrics"], state["neural_metrics"])  # Formats all five final metrics.
    recommendation = recommendation_text(state["stage_two_metrics"], state["neural_metrics"])  # Uses only measured test values.
    return ["## Final test comparison", "", f"Threshold reused from Stage 2: {state['threshold']:.4f}. No threshold was tuned on the test set.", "", table, "", "## Recommendation", "", recommendation]  # Returns test results and recommendation.


def report_text(state):  # Combines all measured results into the final report.
    header = ["# Zomato Order Intelligence Platform · Part B – Neural Network Challenger", "", "The network uses the Part A split and the frozen Stage 2 transformations and threshold. The internal validation rows contributed to the Stage 2 preprocessing fit, so validation measures early stopping with those transformations fixed. The test data did not take part in training or threshold selection.", ""]  # Adds a concise report introduction.
    return "\n".join(header + training_report_lines(state) + [""] + comparison_report_lines(state))  # Joins report sections in reading order.


def write_report(state):  # Saves the complete report after successful model evaluation.
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)  # Creates the report folder when needed.
    with open(REPORT_PATH, "w", encoding="utf-8") as report_file: report_file.write(report_text(state))  # Writes measured results as Markdown.


def prepare_loaded_data():  # Loads and transforms the existing project data.
    train_df, test_df, pipeline, threshold = load_inputs()  # Reads the splits and Stage 2 artifacts.
    validate_inputs(train_df, test_df, threshold)  # Checks labels and the saved threshold.
    train_features, test_features = transform_features(train_df, test_df, pipeline)  # Reuses the fitted transformations.
    return {"train_df": train_df, "test_df": test_df, "pipeline": pipeline, "threshold": threshold, "train_features": train_features, "test_features": test_features}  # Returns data without refitting preprocessing.


def prepare_training_data(data):  # Splits training rows and builds the required DataLoaders.
    labels = data["train_df"]["cancelled"].to_numpy(dtype=np.int64)  # Separates cancellation labels from transformed features.
    split = create_training_data(data["train_features"], labels)  # Creates the stratified split and calculates positive weight.
    return {"x_train": split[0], "x_validation": split[1], "y_train": split[2], "y_validation": split[3], "train_loader": split[4], "validation_loader": split[5], "positive_weight": split[6]}  # Returns each training input by name.


def train_challenger(training_data):  # Builds, trains, and checkpoint-checks the challenger.
    objects = create_training_objects(training_data["x_train"].shape[1], training_data["positive_weight"])  # Creates model, weighted loss, Adam, and scheduler.
    model, counts, loss_function, optimizer, scheduler = objects  # Names each training object for clarity.
    history, state = train_model(model, training_data["train_loader"], training_data["validation_loader"], loss_function, optimizer, scheduler)  # Trains with validation PR-AUC and early stopping.
    difference = verify_checkpoint(model, CHECKPOINT_PATH, training_data["x_validation"])  # Verifies saved weights on validation logits.
    return {"model": model, "parameter_counts": counts, "history": history, "training": state, "checkpoint_difference": difference}  # Returns the best model and measured training facts.


def save_results(data, training, metrics):  # Creates and saves the measured final report.
    state = {"threshold": data["threshold"], "parameter_counts": training["parameter_counts"], "history": training["history"], "training": training["training"], "checkpoint_difference": training["checkpoint_difference"], "stage_two_metrics": metrics[0], "neural_metrics": metrics[1]}  # Collects only observed values.
    write_report(state)  # Writes the final comparison and recommendation.
    return state  # Returns the report state for a concise console summary.


def run_neural_challenger_workflow():  # Runs the complete Commit 9 challenger workflow.
    set_random_seed()  # Makes training initialization repeatable.
    data, training = prepare_and_train()  # Loads inputs, creates loaders, trains, and checks the checkpoint.
    results = evaluate_and_save(data, training)  # Scores both models and saves the measured report.
    print_output_locations()  # Shows where the generated files were saved.
    return results  # Returns measured outcomes for callers.


def prepare_and_train():  # Prepares data and trains the neural challenger.
    data = prepare_loaded_data()  # Loads existing files and applies fitted preprocessing.
    training_data = prepare_training_data(data)  # Makes the validation split and DataLoaders.
    return data, train_challenger(training_data)  # Trains the model and verifies its checkpoint.


def evaluate_and_save(data, training):  # Evaluates both models and writes the final report.
    metrics = compare_test_models(data["test_df"], data["test_features"], data["pipeline"], training["model"], data["threshold"])  # Evaluates both models on the same test split.
    return save_results(data, training, metrics)  # Saves results after all checks pass.


def print_output_locations():  # Prints the paths of the generated deliverables.
    print(f"Saved model: {CHECKPOINT_PATH}")  # Prints the checkpoint location.
    print(f"Saved report: {REPORT_PATH}")  # Prints the final report location.

if __name__ == "__main__":
    run_neural_challenger_workflow()
